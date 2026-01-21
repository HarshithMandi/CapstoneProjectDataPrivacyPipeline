"""
Membership inference attack for DP models.
Bridges Gap 3: Empirical privacy evaluation beyond theoretical epsilon.
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score
from typing import Dict, Tuple
import json
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MembershipInferenceAttack:
    """Perform membership inference attacks on DP models."""
    
    def __init__(self, model: nn.Module, device: str = 'cpu'):
        """
        Initialize MIA attacker.
        
        Args:
            model: Trained model to attack
            device: Device to run on ('cpu' or 'cuda')
        """
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
    
    def confidence_based_attack(self, 
                               train_data: torch.Tensor,
                               test_data: torch.Tensor,
                               train_labels: torch.Tensor = None,
                               test_labels: torch.Tensor = None) -> Dict:
        """
        Simple confidence-based membership inference attack.
        
        Intuition: Models tend to be more confident on training data.
        
        Args:
            train_data: Training features
            test_data: Test features
            train_labels: Training labels (optional, for correctness check)
            test_labels: Test labels (optional, for correctness check)
        
        Returns:
            Attack metrics
        """
        logger.info("\n" + "="*60)
        logger.info("MEMBERSHIP INFERENCE ATTACK")
        logger.info("Addresses Gap 3: Adversarial privacy evaluation")
        logger.info("="*60)
        
        with torch.no_grad():
            # Get model predictions
            train_outputs = self.model(train_data.to(self.device))
            test_outputs = self.model(test_data.to(self.device))
            
            # Confidence = max probability
            train_confidence = torch.softmax(train_outputs, dim=1).max(dim=1).values.cpu().numpy()
            test_confidence = torch.softmax(test_outputs, dim=1).max(dim=1).values.cpu().numpy()
        
        # Labels: 1 = member (train), 0 = non-member (test)
        true_labels = np.concatenate([
            np.ones(len(train_confidence)),
            np.zeros(len(test_confidence))
        ])
        
        # Attack scores = confidence values
        attack_scores = np.concatenate([train_confidence, test_confidence])
        
        # Evaluate attack
        attack_auc = roc_auc_score(true_labels, attack_scores)
        
        # Threshold-based accuracy (using median as threshold)
        threshold = np.median(attack_scores)
        attack_predictions = (attack_scores >= threshold).astype(int)
        attack_accuracy = accuracy_score(true_labels, attack_predictions)
        
        # Compute advantage (how much better than random guessing)
        advantage = attack_auc - 0.5
        
        metrics = {
            'attack_type': 'confidence_based',
            'attack_auc': float(attack_auc),
            'attack_accuracy': float(attack_accuracy),
            'attack_advantage': float(advantage),
            'train_confidence_mean': float(train_confidence.mean()),
            'test_confidence_mean': float(test_confidence.mean()),
            'confidence_gap': float(train_confidence.mean() - test_confidence.mean()),
            'interpretation': self._interpret_attack_results(attack_auc)
        }
        
        # Print results
        self._print_attack_summary(metrics)
        
        return metrics
    
    def loss_based_attack(self,
                         train_data: torch.Tensor,
                         test_data: torch.Tensor,
                         train_labels: torch.Tensor,
                         test_labels: torch.Tensor) -> Dict:
        """
        Loss-based membership inference attack.
        
        Intuition: Training examples tend to have lower loss.
        
        Args:
            train_data: Training features
            test_data: Test features
            train_labels: Training labels
            test_labels: Test labels
        
        Returns:
            Attack metrics
        """
        criterion = nn.CrossEntropyLoss(reduction='none')
        
        with torch.no_grad():
            # Compute per-sample loss
            train_outputs = self.model(train_data.to(self.device))
            train_losses = criterion(train_outputs, train_labels.to(self.device)).cpu().numpy()
            
            test_outputs = self.model(test_data.to(self.device))
            test_losses = criterion(test_outputs, test_labels.to(self.device)).cpu().numpy()
        
        # Labels: 1 = member, 0 = non-member
        true_labels = np.concatenate([
            np.ones(len(train_losses)),
            np.zeros(len(test_losses))
        ])
        
        # Attack scores = negative loss (higher loss = less likely to be member)
        attack_scores = np.concatenate([-train_losses, -test_losses])
        
        # Evaluate
        attack_auc = roc_auc_score(true_labels, attack_scores)
        
        metrics = {
            'attack_type': 'loss_based',
            'attack_auc': float(attack_auc),
            'train_loss_mean': float(train_losses.mean()),
            'test_loss_mean': float(test_losses.mean()),
            'loss_gap': float(test_losses.mean() - train_losses.mean())
        }
        
        return metrics
    
    def _interpret_attack_results(self, auc: float) -> str:
        """Generate interpretation of attack results."""
        if auc < 0.55:
            risk_level = "Very Low"
            explanation = "Attack barely better than random guessing. Strong privacy protection."
        elif auc < 0.60:
            risk_level = "Low"
            explanation = "Attack slightly better than random. Good privacy protection."
        elif auc < 0.70:
            risk_level = "Moderate"
            explanation = "Attack moderately successful. Some membership leakage present."
        elif auc < 0.80:
            risk_level = "High"
            explanation = "Attack quite successful. Significant membership leakage."
        else:
            risk_level = "Very High"
            explanation = "Attack very successful. Substantial privacy leakage."
        
        return (
            f"Risk Level: {risk_level} (AUC={auc:.3f}). {explanation} "
            f"AUC=0.5 means no leakage; AUC=1.0 means perfect attack."
        )
    
    def _print_attack_summary(self, metrics: Dict):
        """Print formatted attack summary."""
        logger.info(f"\n{'─'*60}")
        logger.info("ATTACK RESULTS")
        logger.info(f"{'─'*60}")
        logger.info(f"Attack Type:           {metrics['attack_type']}")
        logger.info(f"Attack AUC:            {metrics['attack_auc']:.4f}")
        logger.info(f"Attack Accuracy:       {metrics.get('attack_accuracy', 0):.4f}")
        logger.info(f"Attack Advantage:      {metrics.get('attack_advantage', 0):.4f}")
        logger.info(f"\nConfidence Analysis:")
        logger.info(f"  Train confidence:    {metrics.get('train_confidence_mean', 0):.4f}")
        logger.info(f"  Test confidence:     {metrics.get('test_confidence_mean', 0):.4f}")
        logger.info(f"  Gap:                 {metrics.get('confidence_gap', 0):.4f}")
        logger.info(f"\nInterpretation:")
        logger.info(f"  {metrics['interpretation']}")
        logger.info("="*60 + "\n")
    
    def save_attack_results(self, metrics: Dict, output_path: str):
        """Save attack results to JSON."""
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"✓ Saved attack results to: {output_path}")


def run_membership_inference_attack(model_path: str,
                                   train_data: torch.Tensor,
                                   test_data: torch.Tensor,
                                   train_labels: torch.Tensor = None,
                                   test_labels: torch.Tensor = None,
                                   output_path: str = None) -> Dict:
    """
    Standalone function to run membership inference attack.
    
    Args:
        model_path: Path to saved model
        train_data: Training features
        test_data: Test features  
        train_labels: Training labels (optional)
        test_labels: Test labels (optional)
        output_path: Path to save results
    
    Returns:
        Attack metrics
    """
    # Load model (note: need model architecture)
    # This is a simplified version - in practice you'd need to recreate architecture
    
    attacker = MembershipInferenceAttack(None)  # Placeholder
    
    # Run confidence-based attack
    metrics = attacker.confidence_based_attack(train_data, test_data, 
                                              train_labels, test_labels)
    
    # Save results
    if output_path:
        attacker.save_attack_results(metrics, output_path)
    
    return metrics
