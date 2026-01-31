"""
Mondrian multidimensional k-anonymity implementation.
Bridges Gap 1 & 3: Unified comparison with formal privacy assessment.

Based on: LeFevre et al., "Mondrian Multidimensional K-Anonymity" (2006)
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Dict
import yaml
import json
from pathlib import Path
import logging
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from src.data.loader import DataLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MondrianPartitioner:
    """Implements Mondrian k-anonymity algorithm."""
    
    def __init__(self, k: int, qi_columns: List[str]):
        """
        Initialize Mondrian partitioner.
        
        Args:
            k: Minimum equivalence class size
            qi_columns: List of quasi-identifier column names
        """
        self.k = k
        self.qi_columns = qi_columns
        self.partitions = []
    
    def anonymize(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Anonymize dataset using Mondrian partitioning.
        
        Args:
            df: Input DataFrame
        
        Returns:
            (anonymized_df, info_loss_metrics)
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"MONDRIAN k-ANONYMITY (k={self.k})")
        logger.info(f"{'='*60}")
        
        # Extract QI and non-QI data
        qi_data = df[self.qi_columns].copy()
        non_qi_cols = [col for col in df.columns if col not in self.qi_columns]
        non_qi_data = df[non_qi_cols].copy()
        
        # Partition recursively
        self.partitions = []
        self._partition(qi_data, qi_data.index.tolist())
        
        logger.info(f"✓ Created {len(self.partitions)} equivalence classes")
        
        # Generalize each partition
        anonymized_qi = self._generalize_partitions(qi_data)
        
        # Combine with non-QI columns
        anonymized_df = pd.concat([anonymized_qi, non_qi_data], axis=1)
        
        # Compute information loss (Gap 3: rigorous evaluation)
        info_loss = self._compute_info_loss(qi_data, anonymized_qi)
        
        return anonymized_df, info_loss
    
    def _partition(self, data: pd.DataFrame, indices: List[int]):
        """
        Recursive partitioning (Mondrian greedy algorithm).
        
        Args:
            data: QI DataFrame
            indices: Current partition indices
        """
        # Base case: can't split further while maintaining k-anonymity
        if len(indices) < 2 * self.k:
            self.partitions.append(indices)
            return
        
        # Find dimension with widest range
        best_dim = None
        best_width = -1
        
        for col in self.qi_columns:
            if col not in data.columns:
                continue
                
            col_data = data.loc[indices, col]
            
            if pd.api.types.is_numeric_dtype(col_data):
                # Numeric: use range
                width = col_data.max() - col_data.min()
            else:
                # Categorical: use number of unique values
                width = col_data.nunique()
            
            if width > best_width:
                best_width = width
                best_dim = col
        
        # If no dimension can be split
        if best_width == 0 or best_dim is None:
            self.partitions.append(indices)
            return
        
        # Split at median
        subset = data.loc[indices, best_dim]
        
        if pd.api.types.is_numeric_dtype(subset):
            median_val = subset.median()
            left_indices = [idx for idx in indices if data.loc[idx, best_dim] <= median_val]
            right_indices = [idx for idx in indices if data.loc[idx, best_dim] > median_val]
        else:
            # For categorical, split by most frequent value
            mode_val = subset.mode()[0] if len(subset.mode()) > 0 else subset.iloc[0]
            left_indices = [idx for idx in indices if data.loc[idx, best_dim] == mode_val]
            right_indices = [idx for idx in indices if data.loc[idx, best_dim] != mode_val]
        
        # Check if split maintains k-anonymity
        if len(left_indices) >= self.k and len(right_indices) >= self.k:
            self._partition(data, left_indices)
            self._partition(data, right_indices)
        else:
            self.partitions.append(indices)
    
    def _generalize_partitions(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generalize QI values within each equivalence class.
        
        Args:
            data: Original QI DataFrame
        
        Returns:
            Generalized QI DataFrame
        """
        anonymized = data.copy()
        
        for partition in self.partitions:
            for col in self.qi_columns:
                if col not in data.columns:
                    continue
                
                col_data = data.loc[partition, col]
                
                if pd.api.types.is_numeric_dtype(col_data):
                    # Numeric: replace with range [min, max]
                    min_val = col_data.min()
                    max_val = col_data.max()
                    anonymized.loc[partition, col] = f"[{min_val},{max_val}]"
                else:
                    # Categorical: replace with most common value or "*"
                    if len(col_data.mode()) > 0:
                        mode_val = col_data.mode()[0]
                        anonymized.loc[partition, col] = mode_val
                    else:
                        anonymized.loc[partition, col] = "*"
        
        return anonymized
    
    def partition_into_groups(self, df: pd.DataFrame) -> List[pd.DataFrame]:
        """
        Partition dataset into k-anonymity groups WITHOUT generalization.
        Returns list of DataFrames preserving original values for subsampling.
        Used for privacy amplification via group subsampling.
        
        Args:
            df: Input DataFrame
        
        Returns:
            List of DataFrames, one per equivalence class (each has >= k records)
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"MONDRIAN GROUP PARTITIONING (k={self.k})")
        logger.info(f"Creating groups for privacy amplification")
        logger.info(f"{'='*60}")
        
        # Reset partitions
        self.partitions = []
        
        # Extract QI columns
        qi_data = df[self.qi_columns].copy()
        
        # Build partitions
        logger.info(f"Building k-anonymity partitions (k={self.k})...")
        all_indices = list(df.index)
        self._partition(qi_data, all_indices)
        
        logger.info(f"Created {len(self.partitions)} equivalence classes")
        
        # Convert partitions to list of DataFrames (preserving original values)
        groups = []
        for i, partition_indices in enumerate(self.partitions):
            group_df = df.loc[partition_indices].copy()
            groups.append(group_df)
        
        logger.info(f"Total groups: {len(groups)}")
        logger.info(f"Min group size: {min(len(g) for g in groups)}")
        logger.info(f"Max group size: {max(len(g) for g in groups)}")
        logger.info(f"Mean group size: {np.mean([len(g) for g in groups]):.2f}")
        logger.info(f"{'='*60}\n")
        
        return groups
    
    def _compute_info_loss(self, original: pd.DataFrame, anonymized: pd.DataFrame) -> Dict:
        """
        Compute information loss metrics (Gap 3: rigorous utility evaluation).
        
        Args:
            original: Original QI data
            anonymized: Anonymized QI data
        
        Returns:
            Dictionary of info-loss metrics
        """
        # Equivalence class size distribution
        class_sizes = [len(p) for p in self.partitions]
        
        # Generalization intensity
        num_qi = len(self.qi_columns)
        total_cells = len(original) * num_qi
        
        # Count generalized cells (only check columns that exist in both)
        generalized_cells = 0
        for col in self.qi_columns:
            if col in original.columns and col in anonymized.columns:
                generalized_cells += (original[col].astype(str) != anonymized[col].astype(str)).sum()
        
        generalization_rate = generalized_cells / total_cells if total_cells > 0 else 0
        
        metrics = {
            'k_guarantee': self.k,
            'num_equivalence_classes': len(self.partitions),
            'avg_class_size': float(np.mean(class_sizes)),
            'min_class_size': int(np.min(class_sizes)),
            'max_class_size': int(np.max(class_sizes)),
            'std_class_size': float(np.std(class_sizes)),
            'generalization_rate': float(generalization_rate),
            'num_records': len(original)
        }
        
        logger.info(f"✓ Equivalence classes: {metrics['num_equivalence_classes']}")
        logger.info(f"✓ Avg class size: {metrics['avg_class_size']:.1f}")
        logger.info(f"✓ Generalization rate: {metrics['generalization_rate']:.2%}")
        
        return metrics


def anonymize_dataset(config_path: str, k: int, output_dir: str) -> Tuple[pd.DataFrame, Dict]:
    """
    Main function to anonymize dataset.
    
    Args:
        config_path: Path to configuration YAML
        k: k-anonymity parameter
        output_dir: Output directory for results
    
    Returns:
        (anonymized_df, info_loss_metrics)
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load data
    loader = DataLoader(config_path)
    df = loader.load_data()
    
    # Anonymize
    qi_cols = config['dataset']['quasi_identifiers']
    partitioner = MondrianPartitioner(k=k, qi_columns=qi_cols)
    anon_df, info_loss = partitioner.anonymize(df)
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    anon_df.to_csv(output_path / f"anonymized_k{k}.csv", index=False)
    
    with open(output_path / f"info_loss_k{k}.json", 'w') as f:
        json.dump(info_loss, f, indent=2)
    
    logger.info(f"\n✓ Saved anonymized data to: {output_dir}")
    logger.info(f"{'='*60}\n")
    
    return anon_df, info_loss


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Mondrian k-Anonymity')
    parser.add_argument('--config', default='configs/diabetes_schema.yaml', help='Config file path')
    parser.add_argument('--k', type=int, required=True, help='k-anonymity parameter')
    parser.add_argument('--output', default='outputs/anonymized', help='Output directory')
    
    args = parser.parse_args()
    
    anonymize_dataset(args.config, args.k, args.output)
