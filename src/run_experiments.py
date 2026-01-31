"""
Main experiment orchestrator.
Bridges Gap 1: Unified benchmarking framework.
Updated to include downstream ML evaluation on anonymized data.
"""

import yaml
import pandas as pd
import subprocess
import json
from pathlib import Path
from datetime import datetime
import argparse
import logging
import sys

sys.path.append(str(Path(__file__).parent.parent))
from src.data.loader import DataLoader
from src.decision.tradeoff_analyzer import TradeoffAnalyzer
from src.decision.recommender import PrivacyRecommender
from src.train.hybrid import create_hybrid_mechanism  # Naive hybrid mechanism
from src.train.hybrid_amplified import AmplifiedHybridMechanism  # NEW: Amplified hybrid

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Orchestrate all privacy experiments."""
    
    def __init__(self, config_path: str):
        """
        Initialize experiment runner.
        
        Args:
            config_path: Path to configuration YAML
        """
        self.config_path = config_path
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        self.results = []
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_base = Path(self.config['output']['base_dir']) / f"run_{self.run_id}"
        self.output_base.mkdir(parents=True, exist_ok=True)
        
        # Store data loader for reuse
        self.loader = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        logger.info(f"Experiment Run ID: {self.run_id}")
        logger.info(f"Output directory: {self.output_base}")
    
    def run_all(self):
        """Run complete experiment pipeline."""
        logger.info("\n" + "="*80)
        logger.info("UNIFIED PRIVACY BENCHMARKING FRAMEWORK")
        logger.info("Addresses Gap 1: Systematic comparison of k-anonymity vs DP-SGD vs HYBRID")
        logger.info("="*80)
        
        # Save config snapshot
        self._save_config_snapshot()
        
        # Load and prepare data once
        self._prepare_data()
        
        # Run experiments
        self._run_baseline()
        self._run_kanonymity_experiments()
        self._run_dpsgd_experiments()
        self._run_hybrid_experiments()  # Naive hybrid mechanism experiments
        self._run_amplified_hybrid_experiments()  # NEW: Amplified hybrid with privacy amplification
        
        # Aggregate results
        self._aggregate_results()
        
        # Generate analysis
        self._generate_analysis()
        
        logger.info("\n" + "="*80)
        logger.info("✅ EXPERIMENT PIPELINE COMPLETE")
        logger.info(f"Results available in: {self.output_base}")
        logger.info("="*80 + "\n")
    
    def _save_config_snapshot(self):
        """Save configuration snapshot for reproducibility."""
        config_file = self.output_base / "config_snapshot.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(self.config, f)
        logger.info(f"✓ Saved config snapshot: {config_file}")
    
    def _prepare_data(self):
        """Load and prepare data once for all experiments."""
        logger.info("\n" + "="*80)
        logger.info("PREPARING DATA")
        logger.info("="*80)
        
        self.loader = DataLoader(self.config_path)
        self.loader.load_data()
        self.X_train, self.X_test, self.y_train, self.y_test = self.loader.get_train_test_split()
        
        # Create full dataframes for methods that need them (e.g., amplified hybrid)
        self.train_data = self.X_train.copy()
        self.train_data[self.config['dataset']['target_column']] = self.y_train.values
        self.test_data = self.X_test.copy()
        self.test_data[self.config['dataset']['target_column']] = self.y_test.values
        
        logger.info(f"✓ Train: {len(self.train_data):,} | Test: {len(self.test_data):,}")
        
        # Save processed data for reproducibility
        self.loader.save_processed_data(output_dir=str(self.output_base / "processed_data"))
        
        logger.info("✓ Data preparation complete\n")
    
    def _run_baseline(self):
        """Run baseline (non-private) experiment."""
        logger.info("\n" + "="*80)
        logger.info("[1/3] RUNNING BASELINE (NO PRIVACY)")
        logger.info("="*80)
        
        output_dir = self.output_base / "baseline"
        
        cmd = [
            sys.executable, "src/train/baseline.py",
            "--config", self.config_path,
            "--output", str(output_dir)
        ]
        
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            logger.error(f"Baseline training failed: {e}")
            raise
        
        # Load results
        metrics_file = output_dir / "metrics.json"
        with open(metrics_file) as f:
            metrics = json.load(f)
        
        self.results.append({
            'method': 'Baseline',
            'privacy_param': 'None',
            'k': None,
            'epsilon': None,
            'delta': None,
            **metrics
        })
        
        logger.info("✓ Baseline complete\n")
    
    def _run_kanonymity_experiments(self):
        """Run k-anonymity experiments with downstream ML evaluation."""
        logger.info("\n" + "="*80)
        logger.info("[2/3] RUNNING K-ANONYMITY EXPERIMENTS")
        logger.info("Includes downstream ML training on anonymized data")
        logger.info("="*80)
        
        k_values = self.config['experiments']['k_values']
        target_col = self.config['dataset']['target_column']
        feature_cols = self.config['dataset']['feature_columns']
        
        for i, k in enumerate(k_values, 1):
            logger.info(f"\n[2.{i}] k={k}")
            logger.info("-" * 40)
            
            output_dir = self.output_base / f"kanon_k{k}"
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Step 1: Run anonymization
            logger.info(f"  Anonymizing data with k={k}...")
            anon_csv, info_loss = self._anonymize_data(k, output_dir)
            
            # Step 2: Train ML model on anonymized data
            logger.info(f"  Training downstream ML model on anonymized data...")
            ml_metrics = self._evaluate_anonymized_data(anon_csv, target_col, feature_cols)
            
            # Step 3: Assess re-identification risk
            logger.info(f"  Assessing re-identification risk...")
            risk_metrics = self._assess_kanon_risk(k, info_loss, anon_csv, output_dir)
            
            # Store results
            self.results.append({
                'method': 'k-anonymity',
                'privacy_param': f"k={k}",
                'k': k,
                'epsilon': None,
                'delta': None,
                **ml_metrics,
                **info_loss,
                **risk_metrics
            })
            
            logger.info(f"  ✓ k={k} complete")
        
        logger.info("\n✓ k-Anonymity experiments complete\n")
    
    def _anonymize_data(self, k: int, output_dir: Path) -> tuple:
        """
        Anonymize training data using Mondrian k-anonymity.
        
        Args:
            k: k-anonymity parameter
            output_dir: Output directory
        
        Returns:
            (anonymized_csv_path, info_loss_metrics)
        """
        from src.anonymize.mondrian import MondrianPartitioner
        
        # Prepare data for anonymization
        train_df = self.X_train.copy()
        train_df[self.config['dataset']['target_column']] = self.y_train
        
        # Get quasi-identifiers
        qi_cols = self.config['dataset']['quasi_identifiers']
        
        # Anonymize
        partitioner = MondrianPartitioner(k=k, qi_columns=qi_cols)
        anon_df, info_loss = partitioner.anonymize(train_df)
        
        # Save anonymized data
        anon_csv = output_dir / f"anonymized_k{k}.csv"
        anon_df.to_csv(anon_csv, index=False)
        
        # Save info loss metrics
        with open(output_dir / f"info_loss_k{k}.json", 'w') as f:
            json.dump(info_loss, f, indent=2)
        
        # Save partition information for risk assessment
        partition_info = {
            'k': k,
            'partitions': [list(p) for p in partitioner.partitions],
            'num_records': len(anon_df)
        }
        with open(output_dir / f"partitions_k{k}.json", 'w') as f:
            json.dump(partition_info, f, indent=2)
        
        return anon_csv, info_loss
    
    def _evaluate_anonymized_data(self, anon_csv: Path, target_col: str, 
                                  feature_cols: list) -> dict:
        """
        Train and evaluate ML model on anonymized data.
        
        Args:
            anon_csv: Path to anonymized CSV
            target_col: Target column name
            feature_cols: Feature column names
        
        Returns:
            Dictionary of ML metrics
        """
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler, LabelEncoder
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
        
        # Load anonymized training data
        anon_df = pd.read_csv(anon_csv)
        
        # Extract features and target
        X_anon = anon_df[[col for col in feature_cols if col in anon_df.columns]].copy()
        y_anon = anon_df[target_col].copy()
        
        # Drop rows with missing target values
        valid_idx = ~y_anon.isna()
        X_anon = X_anon[valid_idx]
        y_anon = y_anon[valid_idx]
        
        # Handle generalized features (convert ranges to numeric)
        X_anon = self._convert_generalized_features(X_anon)
        
        # Handle categorical features
        for col in X_anon.columns:
            if X_anon[col].dtype == 'object':
                le = LabelEncoder()
                X_anon[col] = le.fit_transform(X_anon[col].astype(str))
        
        # Encode target if needed
        if y_anon.dtype == 'object':
            le = LabelEncoder()
            y_anon = le.fit_transform(y_anon)
        
        # Standardize features
        scaler = StandardScaler()
        X_anon_scaled = scaler.fit_transform(X_anon)
        
        # Prepare test data
        X_test_proc = self.X_test[[col for col in feature_cols if col in self.X_test.columns]].copy()
        
        # Apply same transformations to test data
        for col in X_test_proc.columns:
            if X_test_proc[col].dtype == 'object':
                le = LabelEncoder()
                X_test_proc[col] = le.fit_transform(X_test_proc[col].astype(str))
        
        X_test_scaled = scaler.transform(X_test_proc)
        y_test = self.y_test.values
        
        # Train model
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_anon_scaled, y_anon)
        
        # Evaluate on test set
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)
        
        # Compute metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        n_classes = len(np.unique(y_test))
        if n_classes == 2:
            auc = roc_auc_score(y_test, y_proba[:, 1])
        else:
            try:
                auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
            except:
                auc = 0.0
        
        metrics = {
            'test_accuracy': float(accuracy),
            'test_f1': float(f1),
            'test_auc': float(auc),
            'n_train_samples': int(len(X_anon)),
            'n_test_samples': int(len(X_test_scaled))
        }
        
        logger.info(f"    Downstream ML Results: Acc={accuracy:.4f}, F1={f1:.4f}, AUC={auc:.4f}")
        
        return metrics
    
    def _convert_generalized_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Convert generalized ranges to numeric midpoints.
        
        Args:
            X: DataFrame with potentially generalized features
        
        Returns:
            DataFrame with numeric features
        """
        import re
        
        X_converted = X.copy()
        
        for col in X.columns:
            if X[col].dtype == 'object':
                # Check if values are numeric ranges like "[25,30]"
                sample_val = str(X[col].dropna().iloc[0]) if len(X[col].dropna()) > 0 else ""
                
                if re.match(r'\[[\d.]+,[\d.]+\]', sample_val):
                    # Extract range values and compute midpoint
                    def extract_midpoint(val):
                        if pd.isna(val):
                            return np.nan
                        match = re.match(r'\[([\d.]+),([\d.]+)\]', str(val))
                        if match:
                            low, high = float(match.group(1)), float(match.group(2))
                            return (low + high) / 2
                        return val
                    
                    X_converted[col] = X[col].apply(extract_midpoint)
        
        return X_converted
    
    def _assess_kanon_risk(self, k: int, info_loss: dict, anon_csv: Path, 
                          output_dir: Path) -> dict:
        """
        Assess re-identification risk for k-anonymized data.
        
        Args:
            k: k-anonymity parameter
            info_loss: Info loss metrics from anonymization
            anon_csv: Path to anonymized CSV
            output_dir: Output directory
        
        Returns:
            Risk metrics dictionary
        """
        from src.risk.reidentification import ReidentificationRiskAssessor
        
        # Load partition info
        partition_file = output_dir / f"partitions_k{k}.json"
        if partition_file.exists():
            with open(partition_file) as f:
                partition_info = json.load(f)
            partitions = partition_info['partitions']
        else:
            # Create dummy partitions if not available
            num_classes = info_loss['num_equivalence_classes']
            avg_size = int(info_loss['avg_class_size'])
            partitions = []
            idx = 0
            for i in range(num_classes):
                partitions.append(list(range(idx, idx + avg_size)))
                idx += avg_size
        
        # Load anonymized data
        anon_df = pd.read_csv(anon_csv)
        
        # Assess risk
        assessor = ReidentificationRiskAssessor(k=k, partitions=partitions)
        sensitive_attrs = self.config['dataset'].get('sensitive_attributes', [])
        risk_metrics = assessor.assess_risk(anon_df, sensitive_attributes=sensitive_attrs)
        
        # Save risk report
        risk_file = output_dir / f"risk_assessment_k{k}.json"
        assessor.save_risk_report(risk_metrics, str(risk_file))
        
        # Return subset of metrics for results table
        return {
            'prosecutor_risk': risk_metrics['prosecutor_risk'],
            'num_equivalence_classes': risk_metrics['num_equivalence_classes'],
            'avg_class_size': risk_metrics['avg_class_size']
        }
    
    def _run_dpsgd_experiments(self):
        """Run DP-SGD experiments."""
        logger.info("\n" + "="*80)
        logger.info("[3/3] RUNNING DP-SGD EXPERIMENTS")
        logger.info("="*80)
        
        dp_configs = self.config['experiments']['dp_configs']
        
        for i, dp_config in enumerate(dp_configs, 1):
            logger.info(f"\n[3.{i}] {dp_config['name']}")
            logger.info(f"  Target ε: {dp_config['target_epsilon']}")
            logger.info(f"  Noise: {dp_config['noise_multiplier']}, "
                       f"Clip: {dp_config['max_grad_norm']}")
            logger.info("-" * 40)
            
            output_dir = self.output_base / dp_config['name']
            
            # Run DP-SGD training
            cmd = [
                sys.executable, "src/train/dp_sgd.py",
                "--config", self.config_path,
                "--dp-config", dp_config['name'],
                "--output", str(output_dir)
            ]
            
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                logger.error(f"DP-SGD training failed for {dp_config['name']}: {e}")
                continue
            
            # Load results
            metrics_file = output_dir / "privacy_metrics.json"
            with open(metrics_file) as f:
                metrics = json.load(f)
            
            self.results.append({
                'method': 'DP-SGD',
                'privacy_param': f"ε={metrics['epsilon']:.1f}",
                'k': None,
                **metrics
            })
            
            logger.info(f"  ✓ {dp_config['name']} complete")
        
        logger.info("\n✓ DP-SGD experiments complete\n")
    
    def _run_hybrid_experiments(self):
        """Run Hybrid k-Anonymity + DP-SGD experiments."""
        logger.info("\n" + "="*80)
        logger.info("[4/4] RUNNING HYBRID MECHANISM EXPERIMENTS")
        logger.info("Sequential composition: k-anonymity → DP-SGD")
        logger.info("="*80)
        
        # Check if hybrid configs exist
        if 'hybrid_configs' not in self.config['experiments']:
            logger.warning("No hybrid configurations found in config. Skipping hybrid experiments.")
            return
        
        hybrid_configs = self.config['experiments']['hybrid_configs']
        
        for i, hybrid_config in enumerate(hybrid_configs, 1):
            k = hybrid_config['k_anonymity']
            eps = hybrid_config['dp_epsilon']
            
            logger.info(f"\n[4.{i}] {hybrid_config['name']}")
            logger.info(f"  {hybrid_config['description']}")
            logger.info(f"  Stage 1: k-anonymity (k={k})")
            logger.info(f"  Stage 2: DP-SGD (ε={eps})")
            logger.info("-" * 40)
            
            output_dir = self.output_base / hybrid_config['name']
            output_dir.mkdir(parents=True, exist_ok=True)
            
            try:
                # Create hybrid mechanism
                hybrid = create_hybrid_mechanism(
                    k=k,
                    epsilon=eps,
                    config={
                        'delta': self.config['privacy_assessment']['target_delta'],
                        'quasi_identifiers': self.config['dataset']['quasi_identifiers'],
                        'feature_columns': self.config['dataset']['feature_columns'],
                        'max_grad_norm': hybrid_config['max_grad_norm'],
                        'noise_multiplier': hybrid_config['noise_multiplier'],
                        'batch_size': hybrid_config['batch_size'],
                        'epochs': hybrid_config['epochs'],
                        'learning_rate': hybrid_config['learning_rate']
                    }
                )
                
                # Execute hybrid mechanism
                results = hybrid.execute(
                    X_train=self.X_train,
                    y_train=self.y_train,
                    X_test=self.X_test,
                    y_test=self.y_test
                )
                
                # Save results
                hybrid.save_results(str(output_dir))
                
                # Extract metrics for aggregation - use new structure
                composed = results['stage_3_composed_guarantee']['composed_metrics']
                utility = results['stage_4_utility_evaluation']
                privacy_params = results['privacy_parameters']
                
                self.results.append({
                    'method': 'Hybrid (k-anon + DP)',
                    'privacy_param': f"k={k}, ε={privacy_params['achieved_epsilon']:.2f}",
                    'k': k,
                    'epsilon': privacy_params['achieved_epsilon'],
                    'delta': privacy_params['delta'],
                    'test_accuracy': utility['test_accuracy'],
                    'test_auc': utility['test_auc'],
                    'test_f1': utility['test_f1'],
                    'composed_reid_risk': composed['composed_reidentification_risk'],
                    'privacy_amplification': composed['privacy_amplification_factor'],
                    'defense_layers': composed['defense_layers'],
                    'n_test_samples': utility['test_samples']
                })
                
                logger.info(f"  ✓ {hybrid_config['name']} complete")
                logger.info(f"  Composed guarantee: {composed['combined_guarantee']}")
                logger.info(f"  Test accuracy: {utility['test_accuracy']:.4f}")
                logger.info(f"  Composed re-ID risk: {composed['composed_reidentification_risk']:.6f}")
                
            except Exception as e:
                logger.error(f"Hybrid experiment failed for {hybrid_config['name']}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                continue
        
        logger.info("\n✓ Hybrid mechanism experiments complete\n")
    
    def _run_amplified_hybrid_experiments(self):
        """Run amplified hybrid privacy mechanism experiments (k-anonymity + DP-SGD with privacy amplification)."""
        logger.info("\n" + "="*80)
        logger.info("AMPLIFIED HYBRID MECHANISM EXPERIMENTS")
        logger.info("Novel approach: Privacy Amplification via Group Subsampling")
        logger.info("="*80)
        
        # Test configurations: different k values for amplification
        # Strategy: Use higher base epsilon, get strong amplified epsilon via subsampling
        amplified_configs = [
            {'name': 'amplified_k5_eps0.6', 'k': 5, 'epsilon': 3.0},   # 3.0/5 ≈ 0.6
            {'name': 'amplified_k10_eps0.3', 'k': 10, 'epsilon': 3.0}, # 3.0/10 = 0.3
            {'name': 'amplified_k20_eps0.15', 'k': 20, 'epsilon': 3.0} # 3.0/20 = 0.15
        ]
        
        for amp_config in amplified_configs:
            try:
                logger.info(f"\n{'-'*80}")
                logger.info(f"Running: {amp_config['name']}")
                logger.info(f"k={amp_config['k']}, base_ε={amp_config['epsilon']}, "
                           f"expected_amplified_ε≈{amp_config['epsilon']/amp_config['k']:.2f}")
                logger.info(f"{'-'*80}")
                
                output_dir = self.output_base / amp_config['name']
                output_dir.mkdir(parents=True, exist_ok=True)
                
                # Save configuration
                config_file = output_dir / "config.yaml"
                with open(config_file, 'w') as f:
                    yaml.dump(amp_config, f)
                
                # Create amplified hybrid mechanism
                mechanism = AmplifiedHybridMechanism(
                    k=amp_config['k'],
                    epsilon=amp_config['epsilon'],
                    delta=1e-5,
                    qi_columns=self.config['dataset']['quasi_identifiers'],
                    feature_columns=[col for col in self.train_data.columns 
                                    if col not in self.config['dataset']['quasi_identifiers'] + 
                                    self.config['dataset']['sensitive_attributes'] + ['readmitted']],
                    target_column='readmitted',
                    max_grad_norm=1.0,
                    epochs=20,
                    batch_size=32,
                    lr=0.01,
                    device='cpu'
                )
                
                # Run experiment
                results = mechanism.execute(
                    train_df=self.train_data,
                    test_df=self.test_data,
                    output_dir=output_dir
                )
                
                # Extract key metrics
                amplified_guarantee = results['stage_4_amplified_guarantee']
                evaluation = results['stage_5_evaluation']
                subsampling = results['stage_2_subsampling']
                partitioning = results['stage_1_partitioning']
                
                # Record results
                self.results.append({
                    'method': 'amplified_hybrid',
                    'privacy_param': amp_config['name'],
                    'k': amp_config['k'],
                    'base_epsilon': amplified_guarantee['base_epsilon'],
                    'base_delta': amplified_guarantee['base_delta'],
                    'epsilon': amplified_guarantee['amplified_epsilon'],  # Use amplified as main epsilon
                    'delta': amplified_guarantee['amplified_delta'],
                    'amplified_epsilon': amplified_guarantee['amplified_epsilon'],
                    'amplified_delta': amplified_guarantee['amplified_delta'],
                    'amplification_factor': amplified_guarantee['amplification_factor'],
                    'sampling_rate': amplified_guarantee['actual_sampling_rate'],
                    'test_accuracy': evaluation['accuracy'],
                    'test_auc': evaluation['auc_roc'],
                    'test_f1': evaluation['f1_weighted'],
                    'test_precision': evaluation['precision'],
                    'test_recall': evaluation['recall'],
                    'n_train_samples': subsampling['subsample_size'],
                    'n_test_samples': len(self.test_data),
                    'data_reduction_pct': subsampling['data_reduction_pct'],
                    'num_groups': partitioning['num_groups']
                })
                
                logger.info(f"\n✓ {amp_config['name']} complete:")
                logger.info(f"  Base guarantee: (ε={amplified_guarantee['base_epsilon']:.3f}, "
                           f"δ={amplified_guarantee['base_delta']:.6f})")
                logger.info(f"  AMPLIFIED guarantee: (ε={amplified_guarantee['amplified_epsilon']:.3f}, "
                           f"δ={amplified_guarantee['amplified_delta']:.6f})")
                logger.info(f"  Privacy improvement: ~{amplified_guarantee['amplification_factor']:.1f}x")
                logger.info(f"  Test accuracy: {evaluation['accuracy']:.4f}")
                logger.info(f"  Test F1-score: {evaluation['f1_weighted']:.4f}")
                
            except Exception as e:
                logger.error(f"Amplified hybrid experiment failed for {amp_config['name']}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                continue
        
        logger.info("\n✓ Amplified hybrid mechanism experiments complete\n")
    
    def _aggregate_results(self):
        """Aggregate all results into unified table."""
        logger.info("\n" + "="*80)
        logger.info("AGGREGATING RESULTS")
        logger.info("="*80)
        
        # Create DataFrame
        results_df = pd.DataFrame(self.results)
        
        # Reorder columns for better readability
        column_order = [
            'method', 'privacy_param', 'k', 'epsilon', 'delta',
            'test_accuracy', 'test_auc', 'test_f1',
            'train_accuracy', 'n_train_samples', 'n_test_samples'
        ]
        
        # Keep only columns that exist
        existing_cols = [col for col in column_order if col in results_df.columns]
        other_cols = [col for col in results_df.columns if col not in column_order]
        final_cols = existing_cols + other_cols
        
        results_df = results_df[final_cols]
        
        # Save to CSV
        results_file = self.output_base / "experiment_results.csv"
        results_df.to_csv(results_file, index=False)
        
        logger.info(f"✓ Saved unified results: {results_file}")
        
        # Print summary table
        logger.info("\n" + "-"*80)
        logger.info("RESULTS SUMMARY")
        logger.info("-"*80)
        
        display_cols = ['method', 'privacy_param', 'test_accuracy', 'test_auc', 'test_f1']
        existing_display = [col for col in display_cols if col in results_df.columns]
        
        if existing_display:
            summary = results_df[existing_display].round(4)
            print(summary.to_string(index=False))
        
        logger.info("-"*80 + "\n")
        
        # Calculate and display utility losses
        self._display_utility_comparison(results_df)
    
    def _display_utility_comparison(self, results_df: pd.DataFrame):
        """Display utility comparison table."""
        baseline_row = results_df[results_df['method'] == 'Baseline']
        
        if len(baseline_row) == 0:
            return
        
        baseline_acc = baseline_row['test_accuracy'].iloc[0]
        
        logger.info("-"*80)
        logger.info("UTILITY LOSS COMPARISON")
        logger.info("-"*80)
        
        print(f"{'Method':<15} {'Param':<12} {'Accuracy':<12} {'Loss':<12} {'Retention':<12}")
        print("-" * 80)
        
        for _, row in results_df.iterrows():
            if row['method'] == 'Baseline':
                continue
            
            acc = row['test_accuracy']
            loss = baseline_acc - acc
            retention = (acc / baseline_acc) * 100
            
            print(f"{row['method']:<15} {row['privacy_param']:<12} "
                  f"{acc:>11.4f} {loss:>11.4f} {retention:>10.1f}%")
        
        logger.info("-"*80 + "\n")
    
    def _generate_analysis(self):
        """Generate trade-off analysis and recommendations."""
        logger.info("\n" + "="*80)
        logger.info("GENERATING ANALYSIS & VISUALIZATIONS")
        logger.info("="*80)
        
        # Load results
        results_file = self.output_base / "experiment_results.csv"
        results_df = pd.read_csv(results_file)
        
        # Generate trade-off plots
        logger.info("Generating privacy-utility trade-off plots...")
        analyzer = TradeoffAnalyzer(results_df)
        plots_dir = self.output_base / "plots"
        analyzer.plot_tradeoffs(output_dir=str(plots_dir))
        
        # Generate summary table
        logger.info("Generating summary table...")
        summary_table = analyzer.generate_summary_table()
        summary_file = self.output_base / "summary_table.csv"
        summary_table.to_csv(summary_file, index=False)
        logger.info(f"✓ Saved summary table: {summary_file}")
        
        # Identify Pareto frontier
        logger.info("Identifying Pareto-optimal configurations...")
        pareto_df = analyzer.identify_pareto_frontier()
        if len(pareto_df) > 0:
            pareto_file = self.output_base / "pareto_optimal.csv"
            pareto_df.to_csv(pareto_file, index=False)
            logger.info(f"✓ Saved Pareto frontier: {pareto_file}")
        
        # Generate recommendations
        logger.info("Generating privacy mechanism recommendations...")
        recommender = PrivacyRecommender(results_df, self.config_path)
        report_file = self.output_base / "decision_recommendations.txt"
        report = recommender.generate_recommendation_report(output_path=str(report_file))
        
        logger.info("✓ Analysis complete\n")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Run unified privacy benchmarking experiments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default config
  python src/run_experiments.py
  
  # Run with custom config
  python src/run_experiments.py --config configs/custom_dataset.yaml
  
  # Test with quick run (fewer epochs)
  python src/run_experiments.py --quick
        """
    )
    parser.add_argument(
        '--config',
        default='configs/diabetes_schema.yaml',
        help='Path to configuration file (default: configs/diabetes_schema.yaml)'
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick test run with reduced parameters'
    )
    
    args = parser.parse_args()
    
    # Validate config exists
    if not Path(args.config).exists():
        logger.error(f"Config file not found: {args.config}")
        sys.exit(1)
    
    # Modify config for quick test if requested
    if args.quick:
        logger.info("Running in QUICK TEST mode (reduced parameters)")
        with open(args.config) as f:
            config = yaml.safe_load(f)
        
        # Reduce k values
        config['experiments']['k_values'] = [5, 10]
        
        # Reduce DP configs
        config['experiments']['dp_configs'] = [config['experiments']['dp_configs'][1]]  # Only moderate
        config['experiments']['dp_configs'][0]['epochs'] = 5
        
        # Save temporary config
        temp_config = Path('configs/temp_quick_test.yaml')
        with open(temp_config, 'w') as f:
            yaml.dump(config, f)
        
        args.config = str(temp_config)
        logger.info(f"Using temporary config: {temp_config}")
    
    # Run experiments
    try:
        runner = ExperimentRunner(args.config)
        runner.run_all()
    except KeyboardInterrupt:
        logger.warning("\n\n⚠️ Experiment interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n\n❌ Experiment failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        # Cleanup temporary config if created
        if args.quick:
            temp_config = Path('configs/temp_quick_test.yaml')
            if temp_config.exists():
                temp_config.unlink()


if __name__ == "__main__":
    main()
