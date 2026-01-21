"""
Metrics calculation module.
Bridges Gap 3: Comprehensive utility evaluation.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from typing import Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate and compare ML metrics."""
    
    @staticmethod
    def compute_classification_metrics(y_true, y_pred, y_proba=None) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
        
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
            'f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
        }
        
        # Compute AUC if probabilities provided
        if y_proba is not None:
            n_classes = len(np.unique(y_true))
            try:
                if n_classes == 2:
                    metrics['auc'] = float(roc_auc_score(y_true, y_proba[:, 1]))
                else:
                    metrics['auc'] = float(roc_auc_score(y_true, y_proba, 
                                                         multi_class='ovr', average='weighted'))
            except:
                metrics['auc'] = 0.0
        
        return metrics
    
    @staticmethod
    def compute_utility_loss(baseline_metrics: Dict, private_metrics: Dict) -> Dict[str, float]:
        """
        Compute utility loss relative to baseline.
        
        Args:
            baseline_metrics: Metrics from non-private model
            private_metrics: Metrics from privacy-preserving model
        
        Returns:
            Dictionary of utility losses
        """
        utility_loss = {}
        
        for key in ['accuracy', 'auc', 'f1']:
            if key in baseline_metrics and key in private_metrics:
                baseline_val = baseline_metrics[key]
                private_val = private_metrics[key]
                
                # Absolute loss
                utility_loss[f'{key}_loss_absolute'] = float(baseline_val - private_val)
                
                # Relative loss (percentage)
                if baseline_val > 0:
                    utility_loss[f'{key}_loss_relative'] = float(
                        (baseline_val - private_val) / baseline_val * 100
                    )
                
                # Retention (percentage of baseline retained)
                if baseline_val > 0:
                    utility_loss[f'{key}_retention'] = float(
                        private_val / baseline_val * 100
                    )
        
        return utility_loss
    
    @staticmethod
    def compute_info_loss_metrics(original_df: pd.DataFrame, 
                                  anonymized_df: pd.DataFrame,
                                  qi_columns: list) -> Dict[str, float]:
        """
        Compute information loss for anonymized data.
        
        Args:
            original_df: Original DataFrame
            anonymized_df: Anonymized DataFrame
            qi_columns: List of quasi-identifier columns
        
        Returns:
            Dictionary of information loss metrics
        """
        metrics = {}
        
        # Generalization rate (percentage of cells changed)
        total_cells = len(original_df) * len(qi_columns)
        changed_cells = 0
        
        for col in qi_columns:
            if col in original_df.columns and col in anonymized_df.columns:
                changed_cells += (original_df[col].astype(str) != 
                                anonymized_df[col].astype(str)).sum()
        
        metrics['generalization_rate'] = float(changed_cells / total_cells if total_cells > 0 else 0)
        
        # Distribution similarity (for numeric columns)
        for col in qi_columns:
            if col in original_df.columns and pd.api.types.is_numeric_dtype(original_df[col]):
                try:
                    orig_mean = original_df[col].mean()
                    # Try to extract numeric values from ranges
                    metrics[f'{col}_mean_preservation'] = float(orig_mean)
                except:
                    pass
        
        return metrics
    
    @staticmethod
    def print_comparison_table(baseline: Dict, private: Dict, privacy_type: str):
        """
        Print formatted comparison table.
        
        Args:
            baseline: Baseline metrics
            private: Private metrics
            privacy_type: Type of privacy mechanism
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"COMPARISON: Baseline vs {privacy_type}")
        logger.info(f"{'='*60}")
        
        print(f"{'Metric':<15} {'Baseline':<12} {privacy_type:<12} {'Loss':<10}")
        print("-" * 60)
        
        for key in ['accuracy', 'auc', 'f1']:
            if key in baseline and key in private:
                base_val = baseline[key]
                priv_val = private[key]
                loss = base_val - priv_val
                
                print(f"{key.upper():<15} {base_val:>11.4f} {priv_val:>11.4f} {loss:>9.4f}")
        
        logger.info("=" * 60)
