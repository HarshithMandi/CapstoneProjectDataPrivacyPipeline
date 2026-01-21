"""
DP-SGD training module with privacy accounting.
Bridges Gap 1 & 3: Formal privacy guarantees via differential privacy.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader as TorchDataLoader
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
import yaml
import json
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import logging
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from src.data.loader import DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimpleMLP(nn.Module):
    """Simple MLP for tabular data (compatible with Opacus)."""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: list = [128, 64]):
        """
        Initialize MLP.
        
        Args:
            input_dim: Number of input features
            output_dim: Number of output classes
            hidden_dims: List of hidden layer dimensions
        """
        super(SimpleMLP, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        """Forward pass."""
        return self.network(x)


class DPTrainer:
    """DP-SGD trainer with formal privacy accounting."""
    
    def __init__(self, config_path: str, dp_config_name: str):
        """
        Initialize DP trainer.
        
        Args:
            config_path: Path to configuration YAML
            dp_config_name: Name of DP config to use
        """
        self.config_path = config_path
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Get DP configuration
        self.dp_config = None
        for cfg in self.config['experiments']['dp_configs']:
            if cfg['name'] == dp_config_name:
                self.dp_config = cfg
                break
        
        if self.dp_config is None:
            raise ValueError(f"DP config '{dp_config_name}' not found")
        
        self.loader = DataLoader(config_path)
        self.model = None
        self.privacy_engine = None
        self.metrics = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def train(self):
        """Train model with DP-SGD."""
        logger.info("\n" + "="*60)
        logger.info(f"DP-SGD TRAINING: {self.dp_config['name']}")
        logger.info(f"Noise: {self.dp_config['noise_multiplier']}, "
                   f"Clip: {self.dp_config['max_grad_norm']}")
        logger.info("="*60)
        
        # Load data
        self.loader.load_data()
        X_train, X_test, y_train, y_test = self.loader.get_train_test_split()
        
        # Preprocess
        preprocessor = self.loader.build_preprocessor(X_train)
        X_train_proc = preprocessor.fit_transform(X_train)
        X_test_proc = preprocessor.transform(X_test)
        
        # Convert to PyTorch tensors
        X_train_t = torch.FloatTensor(X_train_proc).to(self.device)
        y_train_t = torch.LongTensor(y_train.values).to(self.device)
        X_test_t = torch.FloatTensor(X_test_proc).to(self.device)
        y_test_t = torch.LongTensor(y_test.values).to(self.device)
        
        # Create data loaders
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = TorchDataLoader(
            train_dataset,
            batch_size=self.dp_config['batch_size'],
            shuffle=True
        )
        
        # Initialize model
        input_dim = X_train_proc.shape[1]
        output_dim = len(np.unique(y_train))
        hidden_dims = self.config['model']['dp_model']['hidden_dims']
        
        self.model = SimpleMLP(input_dim, output_dim, hidden_dims).to(self.device)
        
        # Validate model is compatible with Opacus
        self.model = ModuleValidator.fix(self.model)
        
        # Optimizer
        lr = self.config['model']['dp_model']['learning_rate']
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Privacy engine
        self.privacy_engine = PrivacyEngine()
        
        self.model, optimizer, train_loader = self.privacy_engine.make_private(
            module=self.model,
            optimizer=optimizer,
            data_loader=train_loader,
            noise_multiplier=self.dp_config['noise_multiplier'],
            max_grad_norm=self.dp_config['max_grad_norm'],
        )
        
        # Training loop
        epochs = self.dp_config['epochs']
        target_delta = self.config['privacy_assessment']['target_delta']
        
        logger.info(f"Training for {epochs} epochs...")
        
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            # Compute current epsilon
            epsilon = self.privacy_engine.get_epsilon(delta=target_delta)
            
            if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                avg_loss = epoch_loss / len(train_loader)
                logger.info(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | "
                           f"ε: {epsilon:.2f} (δ={target_delta})")
        
        # Final evaluation
        self.model.eval()
        with torch.no_grad():
            # Test predictions
            y_test_pred = self.model(X_test_t).argmax(dim=1).cpu().numpy()
            y_test_proba = torch.softmax(self.model(X_test_t), dim=1).cpu().numpy()
            
            # Train predictions (for overfitting gap)
            y_train_pred = self.model(X_train_t).argmax(dim=1).cpu().numpy()
        
        # Compute metrics
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        test_f1 = f1_score(y_test, y_test_pred, average='weighted')
        
        # AUC
        if output_dim == 2:
            test_auc = roc_auc_score(y_test, y_test_proba[:, 1])
        else:
            test_auc = roc_auc_score(y_test, y_test_proba, multi_class='ovr', average='weighted')
        
        # Final privacy budget
        final_epsilon = self.privacy_engine.get_epsilon(delta=target_delta)
        
        # Store metrics
        self.metrics = {
            'config_name': self.dp_config['name'],
            'train_accuracy': float(train_acc),
            'test_accuracy': float(test_acc),
            'test_auc': float(test_auc),
            'test_f1': float(test_f1),
            'epsilon': float(final_epsilon),
            'delta': float(target_delta),
            'noise_multiplier': float(self.dp_config['noise_multiplier']),
            'max_grad_norm': float(self.dp_config['max_grad_norm']),
            'privacy_mechanism': 'DP-SGD',
            'epochs': int(epochs),
            'batch_size': int(self.dp_config['batch_size']),
            'n_train_samples': int(len(X_train)),
            'n_test_samples': int(len(X_test)),
            'overfitting_gap': float(train_acc - test_acc),
            'timestamp': datetime.now().isoformat()
        }
        
        # Print results
        logger.info(f"\n{'─'*60}")
        logger.info("DP-SGD RESULTS")
        logger.info(f"{'─'*60}")
        logger.info(f"Final ε:        {final_epsilon:.2f} (δ={target_delta})")
        logger.info(f"Train Accuracy: {train_acc:.4f}")
        logger.info(f"Test Accuracy:  {test_acc:.4f}")
        logger.info(f"Test AUC:       {test_auc:.4f}")
        logger.info(f"Test F1:        {test_f1:.4f}")
        logger.info(f"Overfitting:    {self.metrics['overfitting_gap']:.4f}")
        logger.info(f"{'='*60}\n")
        
        return self.metrics
    
    def save(self, output_dir: str):
        """
        Save model and privacy metrics.
        
        Args:
            output_dir: Directory to save artifacts
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        torch.save(self.model.state_dict(), output_path / "dp_model.pt")
        
        # Save privacy metrics
        with open(output_path / "privacy_metrics.json", 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        # Save config snapshot
        with open(output_path / "config.yaml", 'w') as f:
            yaml.dump(self.config, f)
        
        logger.info(f"✓ Saved DP model artifacts to: {output_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Train DP-SGD model')
    parser.add_argument('--config', default='configs/diabetes_schema.yaml',
                       help='Path to config file')
    parser.add_argument('--dp-config', required=True,
                       help='Name of DP config to use (e.g., dp_moderate_privacy)')
    parser.add_argument('--output', required=True,
                       help='Output directory')
    
    args = parser.parse_args()
    
    trainer = DPTrainer(args.config, args.dp_config)
    trainer.train()
    trainer.save(args.output)


if __name__ == "__main__":
    main()
