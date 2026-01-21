"""
Downstream ML evaluation on anonymized data.
Completes the Utility Evaluation component from architecture.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DownstreamMLEvaluator:
    """Train and evaluate ML models on anonymized data."""
    
    def __init__(self, anonymized_csv: str, test_data: pd.DataFrame, test_labels: pd.Series):
        """
        Initialize evaluator.
        
        Args:
            anonymized_csv: Path to anonymized training data
            test_data: Test features (not anonymized)
            test_labels: Test labels
        """
        self.anon_df = pd.read_csv(anonymized_csv)
        self.X_test = test_data
        self.y_test = test_labels
    
    def evaluate(self, target_col: str, feature_cols: list) -> dict:
        """
        Train model on anonymized data and evaluate on test set.
        
        Args:
            target_col: Name of target column
            feature_cols: List of feature column names
        
        Returns:
            Dictionary of metrics
        """
        logger.info(f"Training on anonymized data: {len(self.anon_df)} records")
        
        # Extract features and target
        X_anon = self.anon_df[feature_cols]
        y_anon = self.anon_df[target_col]
        
        # Handle generalized values (convert ranges to midpoints)
        X_anon = self._convert_generalized_features(X_anon)
        
        # Train model
        model = LogisticRegression(max_iter=1000)
        model.fit(X_anon, y_anon)
        
        # Evaluate on test set
        y_pred = model.predict(self.X_test)
        y_proba = model.predict_proba(self.X_test)
        
        # Compute metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred, average='weighted')
        
        if len(np.unique(self.y_test)) == 2:
            auc = roc_auc_score(self.y_test, y_proba[:, 1])
        else:
            auc = roc_auc_score(self.y_test, y_proba, multi_class='ovr', average='weighted')
        
        metrics = {
            'test_accuracy': float(accuracy),
            'test_f1': float(f1),
            'test_auc': float(auc)
        }
        
        logger.info(f"Results: Accuracy={accuracy:.4f}, F1={f1:.4f}, AUC={auc:.4f}")
        
        return metrics
    
    def _convert_generalized_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Convert generalized ranges to numeric values."""
        X_converted = X.copy()
        
        for col in X.columns:
            if X[col].dtype == 'object':
                # Check if values are ranges like "[25,30]"
                if X[col].str.contains(r'\[.*,.*\]', na=False).any():
                    # Extract midpoint
                    X_converted[col] = X[col].str.extract(r'\[([\d.]+),([\d.]+)\]')[0].astype(float)
        
        return X_converted
