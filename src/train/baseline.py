"""
Baseline (non-private) training module.
Establishes comparison baseline for Gap 1.
"""

import yaml
import json
import argparse
from pathlib import Path
from datetime import datetime
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report
import logging
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from src.data.loader import DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaselineTrainer:
    """Non-private baseline model trainer."""
    
    def __init__(self, config_path: str):
        """
        Initialize baseline trainer.
        
        Args:
            config_path: Path to configuration YAML
        """
        self.config_path = config_path
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.loader = DataLoader(config_path)
        self.model = None
        self.preprocessor = None
        self.metrics = {}
    
    def train(self):
        """Train baseline model without privacy protection."""
        logger.info("\n" + "="*60)
        logger.info("BASELINE TRAINING (No Privacy)")
        logger.info("="*60)
        
        # Load and split data
        self.loader.load_data()
        X_train, X_test, y_train, y_test = self.loader.get_train_test_split()
        
        # Build preprocessor
        self.preprocessor = self.loader.build_preprocessor(X_train)
        X_train_proc = self.preprocessor.fit_transform(X_train)
        X_test_proc = self.preprocessor.transform(X_test)
        
        # Train model
        model_config = self.config['model']['baseline']
        self.model = LogisticRegression(
            max_iter=model_config['max_iter'],
            random_state=model_config['random_state']
        )
        
        logger.info("Training baseline model...")
        self.model.fit(X_train_proc, y_train)
        
        # Evaluate on train set
        y_train_pred = self.model.predict(X_train_proc)
        train_acc = accuracy_score(y_train, y_train_pred)
        
        # Evaluate on test set
        y_test_pred = self.model.predict(X_test_proc)
        y_test_proba = self.model.predict_proba(X_test_proc)
        
        test_acc = accuracy_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred, average='weighted')
        
        # Compute AUC
        n_classes = len(np.unique(y_train))
        if n_classes == 2:
            test_auc = roc_auc_score(y_test, y_test_proba[:, 1])
        else:
            test_auc = roc_auc_score(y_test, y_test_proba, multi_class='ovr', average='weighted')
        
        # Store metrics
        self.metrics = {
            'train_accuracy': float(train_acc),
            'test_accuracy': float(test_acc),
            'test_auc': float(test_auc),
            'test_f1': float(test_f1),
            'privacy_mechanism': 'none',
            'n_train_samples': int(len(X_train)),
            'n_test_samples': int(len(X_test)),
            'n_features': int(X_train_proc.shape[1]),
            'n_classes': int(n_classes),
            'timestamp': datetime.now().isoformat()
        }
        
        # Print results
        logger.info(f"\n{'─'*60}")
        logger.info("BASELINE RESULTS")
        logger.info(f"{'─'*60}")
        logger.info(f"Train Accuracy: {train_acc:.4f}")
        logger.info(f"Test Accuracy:  {test_acc:.4f}")
        logger.info(f"Test AUC:       {test_auc:.4f}")
        logger.info(f"Test F1:        {test_f1:.4f}")
        logger.info(f"{'='*60}\n")
        
        # Classification report
        logger.info("\nClassification Report:")
        logger.info("\n" + classification_report(y_test, y_test_pred))
        
        return self.metrics
    
    def save(self, output_dir: str = "outputs/baseline"):
        """
        Save model artifacts.
        
        Args:
            output_dir: Directory to save artifacts
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        joblib.dump(self.model, output_path / "model.pkl")
        
        # Save preprocessor
        joblib.dump(self.preprocessor, output_path / "preprocessor.pkl")
        
        # Save metrics
        with open(output_path / "metrics.json", 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        # Save config snapshot
        with open(output_path / "config.yaml", 'w') as f:
            yaml.dump(self.config, f)
        
        logger.info(f"✓ Saved baseline artifacts to: {output_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train baseline model')
    parser.add_argument('--config', default='configs/diabetes_schema.yaml', 
                       help='Path to config file')
    parser.add_argument('--output', default='outputs/baseline',
                       help='Output directory')
    
    args = parser.parse_args()
    
    trainer = BaselineTrainer(args.config)
    trainer.train()
    trainer.save(args.output)


if __name__ == "__main__":
    main()
