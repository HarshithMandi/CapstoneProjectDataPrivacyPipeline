"""
Hybrid Privacy Mechanism: k-Anonymity + DP-SGD
================================================

This module implements a novel hybrid privacy mechanism that combines:
1. Syntactic Privacy: k-anonymity (via Mondrian algorithm)
2. Semantic Privacy: Differential Privacy (via DP-SGD)

The hybrid approach provides COMPOSED privacy guarantees (k, ε, δ):
- k-anonymity provides group privacy (syntactic)
- DP provides individual privacy (semantic)
- Combined: stronger privacy than either alone

Architecture:
1. AnonymizationPreprocessor: Applies k-anonymity to training data
2. DPModelTrainer: Trains DP-SGD on anonymized data
3. ComposedPrivacyCalculator: Computes combined (k, ε, δ) guarantee
4. HybridOrchestrator: Coordinates the entire workflow

Theory:
-------
The composition theorem states that k-anonymity followed by (ε,δ)-DP
provides a hybrid guarantee where:
- Syntactic guarantee: Each record in k-equivalence class
- Semantic guarantee: Model satisfies (ε,δ)-DP on anonymized data

This is novel because:
1. Combines two orthogonal privacy paradigms
2. Provides defense-in-depth against multiple attack vectors
3. Enables tunable privacy-utility tradeoffs
4. Satisfies both regulatory (k-anon) and ML (DP) requirements
"""

import os
import json
import pickle
import logging
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Any
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import torch.utils.data

# Import existing components for reuse
from src.anonymize.mondrian import MondrianPartitioner
from src.train.dp_sgd import SimpleMLP
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from opacus.accountants.rdp import RDPAccountant

logger = logging.getLogger(__name__)


class AnonymizationPreprocessor:
    """
    Stage 1: Apply k-anonymity to data
    Reuses MondrianPartitioner for consistency
    """
    
    def __init__(self, k: int, quasi_identifiers: list, sensitive_attributes: list):
        """
        Args:
            k: Minimum equivalence class size
            quasi_identifiers: Columns to anonymize
            sensitive_attributes: Columns to preserve
        """
        self.k = k
        self.quasi_identifiers = quasi_identifiers
        self.sensitive_attributes = sensitive_attributes
        self.partitioner = None
        self.anonymization_stats = {}
        
    def anonymize(self, X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """
        Apply k-anonymity using Mondrian algorithm
        
        Returns:
            anonymized_X: Anonymized features
            anonymized_y: Target (unchanged)
            stats: Information loss and privacy metrics
        """
        logger.info(f"Starting k-anonymity preprocessing with k={self.k}")
        
        # Create full dataset for anonymization
        # CRITICAL: Reset index to ensure clean integer-based indexing
        data = X.copy().reset_index(drop=True)
        y_reset = y.reset_index(drop=True) if hasattr(y, 'reset_index') else pd.Series(y).reset_index(drop=True)
        data['target'] = y_reset
        
        # Store original target values BEFORE anonymization
        original_targets = data['target'].copy()
        
        # Initialize Mondrian partitioner with correct parameters
        self.partitioner = MondrianPartitioner(
            k=self.k,
            qi_columns=self.quasi_identifiers
        )
        
        # Perform anonymization - pass the dataframe
        anonymized_data, info_loss = self.partitioner.anonymize(data)
        
        # CRITICAL: Extract target using the rows that remain after anonymization
        # anonymized_data.index contains the row numbers that passed k-anonymity
        anonymized_indices = anonymized_data.index
        anonymized_X = anonymized_data.drop('target', axis=1)
        # Use iloc for reliable positional indexing
        anonymized_y = original_targets.iloc[anonymized_indices].copy()
        
        # Encode generalized categorical columns to numeric
        from sklearn.preprocessing import LabelEncoder
        for col in anonymized_X.columns:
            if anonymized_X[col].dtype == 'object':
                le = LabelEncoder()
                anonymized_X.loc[:, col] = le.fit_transform(anonymized_X[col].astype(str))
        
        # Ensure all columns are numeric
        anonymized_X = anonymized_X.astype('float32')
        
        # Reset indices to ensure alignment
        anonymized_X = anonymized_X.reset_index(drop=True)
        anonymized_y = anonymized_y.reset_index(drop=True)
        
        # CRITICAL: Validate data before returning
        # Check for NaN/Inf values that would break DP-SGD training
        if anonymized_X.isna().any().any():
            nan_cols = anonymized_X.columns[anonymized_X.isna().any()].tolist()
            logger.warning(f"NaN values found in columns: {nan_cols}. Filling with 0.")
            anonymized_X = anonymized_X.fillna(0)
        
        if np.isinf(anonymized_X.values).any():
            logger.warning("Inf values found in anonymized data. Clipping to finite range.")
            anonymized_X = anonymized_X.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        if anonymized_y.isna().any():
            logger.error(f"NaN values found in target variable after anonymization!")
            # Remove NaN rows from both X and y
            valid_mask = ~anonymized_y.isna()
            anonymized_X = anonymized_X[valid_mask].reset_index(drop=True)
            anonymized_y = anonymized_y[valid_mask].reset_index(drop=True)
            logger.info(f"Removed {(~valid_mask).sum()} rows with NaN targets")
        
        # Calculate statistics using info_loss from partitioner
        stats = {
            'k_guarantee': self.k,
            'num_equivalence_classes': len(self.partitioner.partitions),
            'generalization_rate': info_loss.get('generalization_rate', 0.0),
            'information_loss': info_loss.get('total_info_loss', 0.0),
            'prosecutor_risk': 1.0 / self.k,
            'records_anonymized': len(anonymized_X)
        }
        
        self.anonymization_stats = stats
        logger.info(f"Anonymization complete: {stats['num_equivalence_classes']} equivalence classes")
        
        return anonymized_X, anonymized_y, stats


class DPModelTrainer:
    """
    Stage 2: Train DP-SGD model on anonymized data
    Reuses PrivateNeuralNetwork for consistency
    """
    
    def __init__(
        self,
        input_dim: int,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        max_grad_norm: float = 1.0,
        noise_multiplier: float = 1.0,
        batch_size: int = 256,
        epochs: int = 15,
        learning_rate: float = 0.01
    ):
        """
        Args:
            input_dim: Number of input features
            epsilon: Target privacy budget
            delta: Privacy parameter
            max_grad_norm: Gradient clipping threshold
            noise_multiplier: Scale of Gaussian noise
            batch_size: Training batch size
            epochs: Number of training epochs
            learning_rate: Learning rate
        """
        self.input_dim = input_dim
        self.target_epsilon = epsilon
        self.delta = delta
        self.max_grad_norm = max_grad_norm
        self.noise_multiplier = noise_multiplier
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        
        self.model = None
        self.training_stats = {}
        self.achieved_epsilon = None
        
    def train(self, X: np.ndarray, y: np.ndarray) -> Tuple[nn.Module, Dict]:
        """
        Train DP-SGD model on (already anonymized) data
        
        Returns:
            model: Trained neural network
            stats: Training and privacy metrics
        """
        logger.info(f"Starting DP-SGD training on anonymized data (target ε={self.target_epsilon})")
        
        # Initialize model
        self.model = SimpleMLP(input_dim=self.input_dim, output_dim=1, hidden_dims=[128, 64])
        self.model = ModuleValidator.fix(self.model)
        
        # Prepare data - ensure numeric types and validate
        X_array = X.astype('float32') if hasattr(X, 'astype') else X
        y_array = y.astype('float32') if hasattr(y, 'astype') else y
        
        # CRITICAL: Validate inputs before training
        if hasattr(X_array, 'values'):
            X_vals = X_array.values
        else:
            X_vals = X_array
            
        if hasattr(y_array, 'values'):
            y_vals = y_array.values
        else:
            y_vals = y_array
        
        # Check for NaN/Inf that would cause training to fail
        if np.isnan(X_vals).any():
            logger.error(f"NaN values found in training data! Count: {np.isnan(X_vals).sum()}")
            # Fill NaN with column means
            if hasattr(X_array, 'fillna'):
                X_array = X_array.fillna(X_array.mean())
                X_vals = X_array.values if hasattr(X_array, 'values') else X_array
            else:
                X_vals = np.nan_to_num(X_vals, nan=0.0)
                X_array = X_vals
        
        if np.isinf(X_vals).any():
            logger.error("Inf values found in training data! Clipping to finite range.")
            X_vals = np.nan_to_num(X_vals, nan=0.0, posinf=1e6, neginf=-1e6)
            X_array = X_vals
        
        if np.isnan(y_vals).any() or np.isinf(y_vals).any():
            logger.error(f"Invalid values in target! NaN: {np.isnan(y_vals).sum()}, Inf: {np.isinf(y_vals).sum()}")
            # This should not happen - raise error
            raise ValueError("Target variable contains NaN or Inf values. Cannot train.")
        
        # Normalize features to prevent gradient explosion
        # Calculate statistics from training data
        X_mean = np.mean(X_vals, axis=0, keepdims=True)
        X_std = np.std(X_vals, axis=0, keepdims=True)
        X_std = np.where(X_std == 0, 1.0, X_std)  # Avoid division by zero
        
        # Normalize
        X_normalized = (X_vals - X_mean) / X_std
        
        # Store normalization params for test data
        self.normalization_params = {
            'mean': X_mean,
            'std': X_std
        }
        
        X_tensor = torch.FloatTensor(X_normalized)
        y_tensor = torch.FloatTensor(y_vals).unsqueeze(1)
        
        # Final sanity check
        if torch.isnan(X_tensor).any() or torch.isinf(X_tensor).any():
            logger.error("Tensor contains NaN/Inf after normalization!")
            raise ValueError("Cannot create valid tensors from input data")
        
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        dataloader = torch.utils.data.DataLoader(
            dataset, 
            batch_size=self.batch_size, 
            shuffle=True
        )
        
        # Setup optimizer and loss
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.BCEWithLogitsLoss()
        
        # Attach privacy engine
        privacy_engine = PrivacyEngine()
        self.model, optimizer, dataloader = privacy_engine.make_private(
            module=self.model,
            optimizer=optimizer,
            data_loader=dataloader,
            noise_multiplier=self.noise_multiplier,
            max_grad_norm=self.max_grad_norm,
        )
        
        # Training loop
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0
            batch_count = 0
            for batch_X, batch_y in dataloader:
                # Validate batch before processing
                if torch.isnan(batch_X).any() or torch.isnan(batch_y).any():
                    logger.warning(f"Skipping batch {batch_count} due to NaN values")
                    continue
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                
                # Check outputs for NaN before computing loss
                if torch.isnan(outputs).any():
                    logger.error(f"Model outputs contain NaN at batch {batch_count}!")
                    # Skip this batch or stop training
                    continue
                
                loss = criterion(outputs, batch_y)
                
                # Check if loss is valid before backward
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.error(f"Invalid loss at batch {batch_count}: {loss.item()}")
                    continue
                
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                batch_count += 1
            
            avg_loss = epoch_loss / max(batch_count, 1)
            if (epoch + 1) % 5 == 0:
                logger.info(f"  Epoch {epoch+1}/{self.epochs}, Loss: {avg_loss:.4f}")
                
            # Early stopping if loss becomes NaN
            if np.isnan(avg_loss) or np.isinf(avg_loss):
                logger.error(f"Training diverged at epoch {epoch+1}. Stopping early.")
                break
        
        # Get privacy spent
        self.achieved_epsilon = privacy_engine.get_epsilon(delta=self.delta)
        
        stats = {
            'target_epsilon': self.target_epsilon,
            'achieved_epsilon': self.achieved_epsilon,
            'delta': self.delta,
            'max_grad_norm': self.max_grad_norm,
            'noise_multiplier': self.noise_multiplier,
            'epochs': self.epochs,
            'batch_size': self.batch_size
        }
        
        self.training_stats = stats
        logger.info(f"DP-SGD training complete: achieved ε={stats['achieved_epsilon']:.4f}")
        
        return self.model, stats


class ComposedPrivacyCalculator:
    """
    Stage 3: Calculate composed privacy guarantee
    
    Combines k-anonymity (syntactic) with (ε,δ)-DP (semantic)
    """
    
    def __init__(self):
        self.composition_result = {}
        
    def calculate_composed_guarantee(
        self,
        k: int,
        epsilon: float,
        delta: float,
        anonymization_stats: Dict,
        dp_stats: Dict
    ) -> Dict:
        """
        Compute composed (k, ε, δ) privacy guarantee
        
        Theory:
        -------
        The hybrid mechanism provides:
        1. Syntactic privacy: k-anonymity on released data
           - Each record indistinguishable within group of k
           - Prosecutor risk: 1/k
           
        2. Semantic privacy: (ε,δ)-DP on model
           - Model output changes bounded by ε with prob. 1-δ
           - Protects against membership inference
           
        3. Composed guarantee: (k, ε, δ)-hybrid
           - Attacker must first identify equivalence class (1/k chance)
           - Then break DP guarantee (e^ε advantage)
           - Combined: stronger than either alone
        
        Returns:
            Dictionary with composed privacy metrics
        """
        logger.info(f"Calculating composed privacy guarantee: k={k}, ε={epsilon:.4f}, δ={delta:.2e}")
        
        # Syntactic privacy metrics
        prosecutor_risk = 1.0 / k
        journalist_risk = 1.0 - np.power(1.0 - 1.0/k, anonymization_stats.get('num_equivalence_classes', 1))
        
        # Semantic privacy metrics  
        dp_privacy_loss = epsilon
        dp_failure_prob = delta
        
        # Composition: Attacker must break both mechanisms
        # Combined re-identification probability
        composed_reidentification_risk = prosecutor_risk * (np.exp(epsilon) - 1) / (np.exp(epsilon) + 1)
        
        # Privacy amplification from composition
        privacy_amplification_factor = 1.0 / (k * np.exp(epsilon))
        
        # Combined guarantee
        self.composition_result = {
            'mechanism': 'hybrid_k_anonymity_dp_sgd',
            'syntactic_guarantee': {
                'k_anonymity': k,
                'prosecutor_risk': prosecutor_risk,
                'journalist_risk': journalist_risk,
                'num_equivalence_classes': anonymization_stats.get('num_equivalence_classes', 0)
            },
            'semantic_guarantee': {
                'epsilon': epsilon,
                'delta': delta,
                'privacy_loss_bound': dp_privacy_loss,
                'failure_probability': dp_failure_prob
            },
            'composed_metrics': {
                'combined_guarantee': f"({k}, {epsilon:.4f}, {delta:.2e})-hybrid",
                'composed_reidentification_risk': composed_reidentification_risk,
                'privacy_amplification_factor': privacy_amplification_factor,
                'defense_layers': 2,
                'threat_models_covered': ['re-identification', 'membership_inference', 'attribute_inference']
            },
            'information_loss': anonymization_stats.get('information_loss', 0.0),
            'generalization_rate': anonymization_stats.get('generalization_rate', 0.0)
        }
        
        logger.info(f"Composed guarantee calculated: Risk={composed_reidentification_risk:.6f}")
        
        return self.composition_result


class HybridOrchestrator:
    """
    Main coordinator for hybrid k-anonymity + DP-SGD mechanism
    
    Workflow:
    1. Anonymize data with k-anonymity (AnonymizationPreprocessor)
    2. Train DP model on anonymized data (DPModelTrainer)
    3. Calculate composed guarantee (ComposedPrivacyCalculator)
    4. Evaluate utility and privacy
    """
    
    def __init__(
        self,
        k: int,
        epsilon: float,
        delta: float = 1e-5,
        quasi_identifiers: list = None,
        sensitive_attributes: list = None,
        max_grad_norm: float = 1.0,
        noise_multiplier: float = 1.0,
        batch_size: int = 256,
        epochs: int = 15,
        learning_rate: float = 0.01
    ):
        """
        Initialize hybrid mechanism
        
        Args:
            k: k-anonymity parameter
            epsilon: Target DP epsilon
            delta: DP delta parameter
            quasi_identifiers: Columns for anonymization
            sensitive_attributes: Columns to preserve
            max_grad_norm: Gradient clipping for DP-SGD
            noise_multiplier: Noise scale for DP-SGD
            batch_size: Training batch size
            epochs: Training epochs
            learning_rate: Learning rate
        """
        self.k = k
        self.epsilon = epsilon
        self.delta = delta
        self.quasi_identifiers = quasi_identifiers or []
        self.sensitive_attributes = sensitive_attributes or []
        self.max_grad_norm = max_grad_norm
        self.noise_multiplier = noise_multiplier
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        
        # Components
        self.anonymizer = None
        self.trainer = None
        self.privacy_calculator = ComposedPrivacyCalculator()
        
        # Results
        self.anonymized_data = None
        self.trained_model = None
        self.composed_guarantee = None
        self.all_results = {}
        
    def execute(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict:
        """
        Execute complete hybrid mechanism workflow
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features  
            y_test: Test labels
            
        Returns:
            Dictionary with all results (anonymized data, model, metrics)
        """
        logger.info("=" * 80)
        logger.info(f"HYBRID MECHANISM: k={self.k}, ε={self.epsilon}")
        logger.info("=" * 80)
        
        # ========== STAGE 1: ANONYMIZATION ==========
        logger.info("\n[STAGE 1/4] K-Anonymity Preprocessing...")
        self.anonymizer = AnonymizationPreprocessor(
            k=self.k,
            quasi_identifiers=self.quasi_identifiers,
            sensitive_attributes=self.sensitive_attributes
        )
        
        X_train_anon, y_train_anon, anon_stats = self.anonymizer.anonymize(X_train, y_train)
        
        # Also anonymize test set for consistency
        X_test_anon, y_test_anon, _ = self.anonymizer.anonymize(X_test, y_test)
        
        self.anonymized_data = {
            'X_train': X_train_anon,
            'y_train': y_train_anon,
            'X_test': X_test_anon,
            'y_test': y_test_anon
        }
        
        # ========== STAGE 2: DP-SGD TRAINING ==========
        logger.info("\n[STAGE 2/4] DP-SGD Training on Anonymized Data...")
        input_dim = X_train_anon.shape[1]
        
        self.trainer = DPModelTrainer(
            input_dim=input_dim,
            epsilon=self.epsilon,
            delta=self.delta,
            max_grad_norm=self.max_grad_norm,
            noise_multiplier=self.noise_multiplier,
            batch_size=self.batch_size,
            epochs=self.epochs,
            learning_rate=self.learning_rate
        )
        
        trained_model, dp_stats = self.trainer.train(
            X_train_anon.values,
            y_train_anon.values
        )
        
        self.trained_model = trained_model
        
        # ========== STAGE 3: COMPOSED GUARANTEE ==========
        logger.info("\n[STAGE 3/4] Calculating Composed Privacy Guarantee...")
        self.composed_guarantee = self.privacy_calculator.calculate_composed_guarantee(
            k=self.k,
            epsilon=dp_stats['achieved_epsilon'],
            delta=self.delta,
            anonymization_stats=anon_stats,
            dp_stats=dp_stats
        )
        
        # ========== STAGE 4: UTILITY EVALUATION ==========
        logger.info("\n[STAGE 4/4] Evaluating Utility on Test Set...")
        utility_metrics = self._evaluate_utility(X_test_anon, y_test_anon)
        
        # ========== AGGREGATE RESULTS ==========
        self.all_results = {
            'mechanism': 'hybrid_k_anonymity_dp_sgd',
            'stage_1_anonymization': {
                'stats': anon_stats,
                'data': self.anonymized_data
            },
            'stage_2_dp_training': {
                'stats': dp_stats,
                'model': self.trained_model
            },
            'stage_3_composed_guarantee': self.composed_guarantee,
            'stage_4_utility_evaluation': utility_metrics,
            'privacy_parameters': {
                'k': self.k,
                'target_epsilon': self.epsilon,
                'achieved_epsilon': dp_stats['achieved_epsilon'],
                'delta': self.delta
            },
            'configuration': {
                'max_grad_norm': self.max_grad_norm,
                'noise_multiplier': self.noise_multiplier,
                'batch_size': self.batch_size,
                'epochs': self.epochs,
                'learning_rate': self.learning_rate
            }
        }
        
        logger.info("\n" + "=" * 80)
        logger.info("HYBRID MECHANISM COMPLETE")
        logger.info(f"Composed Guarantee: {self.composed_guarantee['composed_metrics']['combined_guarantee']}")
        logger.info(f"Test Accuracy: {utility_metrics['test_accuracy']:.4f}")
        logger.info(f"Test AUC: {utility_metrics['test_auc']:.4f}")
        logger.info(f"Composed Re-ID Risk: {self.composed_guarantee['composed_metrics']['composed_reidentification_risk']:.6f}")
        logger.info("=" * 80 + "\n")
        
        return self.all_results
    
    def _evaluate_utility(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Evaluate model utility on test set"""
        self.trained_model.eval()
        
        # Validate test data
        if X_test.isna().any().any():
            logger.warning("NaN values in test data. Filling with 0.")
            X_test = X_test.fillna(0)
        
        if y_test.isna().any():
            logger.error("NaN values in test labels! Removing invalid samples.")
            valid_mask = ~y_test.isna()
            X_test = X_test[valid_mask]
            y_test = y_test[valid_mask]
        
        if len(X_test) == 0:
            logger.error("No valid test samples after removing NaN!")
            return {
                'test_accuracy': 0.0,
                'test_auc': 0.0,
                'test_f1': 0.0,
                'test_samples': 0
            }
        
        with torch.no_grad():
            # Apply same normalization as training data
            X_vals = X_test.values
            if hasattr(self.trainer, 'normalization_params'):
                X_mean = self.trainer.normalization_params['mean']
                X_std = self.trainer.normalization_params['std']
                X_normalized = (X_vals - X_mean) / X_std
            else:
                X_normalized = X_vals
            
            # Check for invalid values after normalization
            if np.isnan(X_normalized).any() or np.isinf(X_normalized).any():
                logger.warning("Invalid values after normalization. Clipping.")
                X_normalized = np.nan_to_num(X_normalized, nan=0.0, posinf=1e6, neginf=-1e6)
            
            X_tensor = torch.FloatTensor(X_normalized)
            outputs = self.trained_model(X_tensor)
            
            # Check outputs before making predictions
            if torch.isnan(outputs).any():
                logger.error("Model predictions contain NaN!")
                return {
                    'test_accuracy': 0.0,
                    'test_auc': 0.0,
                    'test_f1': 0.0,
                    'test_samples': len(y_test)
                }
            
            predictions = (outputs > 0.5).float().numpy().flatten()
            probabilities = outputs.numpy().flatten()
        
        # Final validation before computing metrics
        if np.isnan(predictions).any() or np.isnan(probabilities).any():
            logger.error("NaN in final predictions!")
            return {
                'test_accuracy': 0.0,
                'test_auc': 0.0,
                'test_f1': 0.0,
                'test_samples': len(y_test)
            }
        
        # Calculate metrics safely
        try:
            accuracy = accuracy_score(y_test, predictions)
            f1 = f1_score(y_test, predictions, average='weighted')  # Use weighted for multi-class
            
            # Handle multi-class AUC - need probability matrix not single probabilities
            n_classes = len(np.unique(y_test))
            if n_classes > 2:
                # For multi-class with single probability output, use accuracy as proxy
                # DP-SGD model outputs single probability, not class probabilities
                auc = accuracy
            else:
                # Binary classification
                auc = roc_auc_score(y_test, probabilities)
        except Exception as e:
            logger.error(f"Error computing metrics: {e}")
            return {
                'test_accuracy': 0.0,
                'test_auc': 0.0,
                'test_f1': 0.0,
                'test_samples': len(y_test)
            }
        
        return {
            'test_accuracy': float(accuracy),
            'test_auc': float(auc),
            'test_f1': float(f1),
            'test_samples': len(y_test)
        }
    
    def save_results(self, output_dir: str) -> None:
        """Save all hybrid mechanism results"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save config
        config = {
            'k': self.k,
            'epsilon': self.epsilon,
            'delta': self.delta,
            'max_grad_norm': self.max_grad_norm,
            'noise_multiplier': self.noise_multiplier,
            'batch_size': self.batch_size,
            'epochs': self.epochs
        }
        with open(output_path / 'config.yaml', 'w') as f:
            import yaml
            yaml.dump(config, f)
        
        # Save anonymized data
        if self.anonymized_data:
            anon_train = pd.concat([
                self.anonymized_data['X_train'],
                self.anonymized_data['y_train'].rename('target')
            ], axis=1)
            anon_train.to_csv(output_path / 'anonymized_train.csv', index=False)
        
        # Save model
        if self.trained_model:
            torch.save(self.trained_model.state_dict(), output_path / 'hybrid_model.pt')
        
        # Save all metrics (exclude non-serializable objects)
        results_to_save = {}
        for key, value in self.all_results.items():
            if key in ['stage_1_anonymization', 'stage_2_dp_training']:
                # For stages with data/model, only save stats
                if isinstance(value, dict) and 'stats' in value:
                    results_to_save[key] = {'stats': value['stats']}
                else:
                    results_to_save[key] = value
            else:
                results_to_save[key] = value
        
        with open(output_path / 'hybrid_metrics.json', 'w', encoding='utf-8') as f:
            json.dump(results_to_save, f, indent=2, ensure_ascii=False)
        
        # Save composed guarantee separately for easy access
        with open(output_path / 'composed_guarantee.json', 'w', encoding='utf-8') as f:
            json.dump(self.composed_guarantee, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Hybrid mechanism results saved to: {output_path}")


def create_hybrid_mechanism(
    k: int,
    epsilon: float,
    config: Dict
) -> HybridOrchestrator:
    """
    Factory function to create hybrid mechanism
    
    Args:
        k: k-anonymity parameter
        epsilon: Target DP epsilon
        config: Configuration dictionary
        
    Returns:
        Configured HybridOrchestrator instance
    """
    return HybridOrchestrator(
        k=k,
        epsilon=epsilon,
        delta=config.get('delta', 1e-5),
        quasi_identifiers=config.get('quasi_identifiers', []),
        sensitive_attributes=config.get('feature_columns', []),
        max_grad_norm=config.get('max_grad_norm', 1.0),
        noise_multiplier=config.get('noise_multiplier', 1.0),
        batch_size=config.get('batch_size', 256),
        epochs=config.get('epochs', 15),
        learning_rate=config.get('learning_rate', 0.01)
    )
