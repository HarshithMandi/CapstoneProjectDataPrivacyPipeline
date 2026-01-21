"""
Data loading and preprocessing module.
Bridges Gap 2: Reproducible preprocessing with schema-driven design.
"""

import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Schema-driven data loader for privacy-preserving analytics."""
    
    def __init__(self, config_path: str):
        """
        Initialize DataLoader with configuration.
        
        Args:
            config_path: Path to YAML configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data = None
        self.preprocessor = None
        self.label_encoder = None
        
    def load_data(self) -> pd.DataFrame:
        """
        Load raw data and apply basic preprocessing.
        
        Returns:
            DataFrame with direct identifiers removed
        """
        logger.info(f"Loading data from: {self.config['dataset']['data_path']}")
        
        # Load CSV
        df = pd.read_csv(self.config['dataset']['data_path'])
        logger.info(f"✓ Loaded {len(df):,} records with {len(df.columns)} columns")
        
        # Replace missing value indicators
        if 'replace_values' in self.config['preprocessing']:
            for old_val, new_val in self.config['preprocessing']['replace_values'].items():
                df = df.replace(old_val, new_val)
        
        # Drop direct identifiers
        drop_cols = self.config['dataset']['drop_columns']
        existing_drop_cols = [col for col in drop_cols if col in df.columns]
        df = df.drop(columns=existing_drop_cols)
        logger.info(f"✓ Dropped direct identifiers: {existing_drop_cols}")
        
        # Handle missing values only in columns we're using
        # (feature_columns + target + quasi_identifiers + sensitive_attributes)
        if self.config['preprocessing']['handle_missing'] == 'drop':
            original_len = len(df)
            # Get all columns that will be used
            used_cols = set()
            used_cols.update(self.config['dataset']['feature_columns'])
            used_cols.add(self.config['dataset']['target_column'])
            used_cols.update(self.config['dataset'].get('quasi_identifiers', []))
            # Only drop rows with missing values in used columns
            used_cols_existing = [col for col in used_cols if col in df.columns]
            df = df.dropna(subset=used_cols_existing)
            logger.info(f"✓ Dropped {original_len - len(df):,} rows with missing values in used columns")
            logger.info(f"✓ Remaining rows: {len(df):,}")
        
        self.data = df
        
        logger.info(f"✓ Quasi-identifiers: {self.config['dataset']['quasi_identifiers']}")
        logger.info(f"✓ Sensitive attributes: {self.config['dataset']['sensitive_attributes']}")
        logger.info(f"✓ Target: {self.config['dataset']['target_column']}")
        
        return df
    
    def preprocess(self, df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Preprocess data for ML.
        
        Args:
            df: DataFrame to preprocess (uses self.data if None)
        
        Returns:
            (X, y): Features and target
        """
        if df is None:
            df = self.data
        
        target_col = self.config['dataset']['target_column']
        feature_cols = self.config['dataset']['feature_columns']
        
        # Extract features and target
        X = df[[col for col in feature_cols if col in df.columns]].copy()
        y = df[target_col].copy()
        
        # Encode target if categorical
        if y.dtype == 'object':
            if self.label_encoder is None:
                self.label_encoder = LabelEncoder()
                y = pd.Series(self.label_encoder.fit_transform(y), name=target_col)
                logger.info(f"✓ Encoded target classes: {self.label_encoder.classes_}")
            else:
                y = pd.Series(self.label_encoder.transform(y), name=target_col)
        
        return X, y
    
    def get_train_test_split(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Get reproducible train/test split.
        
        Returns:
            (X_train, X_test, y_train, y_test)
        """
        X, y = self.preprocess()
        
        test_size = self.config['preprocessing']['test_size']
        random_state = self.config['preprocessing']['random_state']
        stratify_target = y if self.config['preprocessing'].get('stratify', False) else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=stratify_target
        )
        
        logger.info(f"✓ Train: {len(X_train):,} | Test: {len(X_test):,}")
        
        return X_train, X_test, y_train, y_test
    
    def build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        """
        Build sklearn preprocessor for features.
        
        Args:
            X: Feature DataFrame
        
        Returns:
            ColumnTransformer for numeric/categorical features
        """
        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        transformers = []
        
        if numeric_features:
            transformers.append(('num', StandardScaler(), numeric_features))
        
        if categorical_features:
            transformers.append(('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), 
                               categorical_features))
        
        preprocessor = ColumnTransformer(transformers=transformers)
        self.preprocessor = preprocessor
        
        logger.info(f"✓ Preprocessor built: {len(numeric_features)} numeric, {len(categorical_features)} categorical")
        
        return preprocessor
    
    def save_processed_data(self, output_dir: str = "data/processed"):
        """Save train/test splits for reproducibility."""
        X_train, X_test, y_train, y_test = self.get_train_test_split()
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        train_df = X_train.copy()
        train_df[self.config['dataset']['target_column']] = y_train
        test_df = X_test.copy()
        test_df[self.config['dataset']['target_column']] = y_test
        
        train_df.to_csv(output_path / "train.csv", index=False)
        test_df.to_csv(output_path / "test.csv", index=False)
        
        logger.info(f"✓ Saved processed data to: {output_dir}")


if __name__ == "__main__":
    # Test the loader
    loader = DataLoader("configs/diabetes_schema.yaml")
    df = loader.load_data()
    X_train, X_test, y_train, y_test = loader.get_train_test_split()
    print(f"\nTrain shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")
