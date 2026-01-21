"""
Re-identification risk assessment for k-anonymity.
Bridges Gap 3: Rigorous privacy risk evaluation beyond simple k parameter.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReidentificationRiskAssessor:
    """Assess re-identification risk for k-anonymized data."""
    
    def __init__(self, k: int, partitions: List[List[int]]):
        """
        Initialize risk assessor.
        
        Args:
            k: k-anonymity parameter
            partitions: List of equivalence class partitions
        """
        self.k = k
        self.partitions = partitions
    
    def assess_risk(self, anonymized_df: pd.DataFrame, 
                   sensitive_attributes: List[str] = None) -> Dict:
        """
        Comprehensive risk assessment.
        
        Args:
            anonymized_df: Anonymized DataFrame
            sensitive_attributes: List of sensitive attribute columns
        
        Returns:
            Dictionary of risk metrics
        """
        logger.info("\n" + "="*60)
        logger.info("RE-IDENTIFICATION RISK ASSESSMENT")
        logger.info("Addresses Gap 3: Formal risk evaluation beyond simple k")
        logger.info("="*60)
        
        # Basic risk metrics
        prosecutor_risk = self._prosecutor_risk()
        journalist_risk = self._journalist_risk()
        marketer_risk = self._marketer_risk()
        
        # Equivalence class analysis
        class_analysis = self._analyze_equivalence_classes()
        
        # Sensitive attribute disclosure (if provided)
        disclosure_risk = {}
        if sensitive_attributes:
            disclosure_risk = self._analyze_attribute_disclosure(
                anonymized_df, sensitive_attributes
            )
        
        # Compile results
        risk_metrics = {
            'k_guarantee': self.k,
            'num_equivalence_classes': len(self.partitions),
            'prosecutor_risk': prosecutor_risk,
            'journalist_risk': journalist_risk,
            'marketer_risk': marketer_risk,
            **class_analysis,
            **disclosure_risk,
            'interpretation': self._generate_interpretation(prosecutor_risk)
        }
        
        # Print summary
        self._print_risk_summary(risk_metrics)
        
        return risk_metrics
    
    def _prosecutor_risk(self) -> float:
        """
        Prosecutor attack scenario: adversary knows record is in dataset.
        Returns probability of correctly re-identifying a record.
        """
        return 1.0 / self.k
    
    def _journalist_risk(self) -> float:
        """
        Journalist attack scenario: probability of re-identifying at least one record.
        """
        num_classes = len(self.partitions)
        prosecutor_risk = self._prosecutor_risk()
        
        # P(at least one success) = 1 - P(all failures)
        return 1.0 - (1.0 - prosecutor_risk) ** num_classes
    
    def _marketer_risk(self) -> float:
        """
        Marketer attack scenario: expected fraction of re-identifiable records.
        """
        return self._prosecutor_risk()
    
    def _analyze_equivalence_classes(self) -> Dict:
        """Analyze distribution of equivalence class sizes."""
        class_sizes = [len(p) for p in self.partitions]
        
        return {
            'avg_class_size': float(np.mean(class_sizes)),
            'min_class_size': int(np.min(class_sizes)),
            'max_class_size': int(np.max(class_sizes)),
            'median_class_size': float(np.median(class_sizes)),
            'std_class_size': float(np.std(class_sizes)),
            'class_size_distribution': {
                'q25': float(np.percentile(class_sizes, 25)),
                'q50': float(np.percentile(class_sizes, 50)),
                'q75': float(np.percentile(class_sizes, 75))
            }
        }
    
    def _analyze_attribute_disclosure(self, df: pd.DataFrame, 
                                     sensitive_attributes: List[str]) -> Dict:
        """
        Analyze sensitive attribute disclosure risk.
        
        Args:
            df: Anonymized DataFrame with partition info
            sensitive_attributes: List of sensitive columns
        
        Returns:
            Attribute disclosure metrics
        """
        disclosure_metrics = {}
        
        for attr in sensitive_attributes:
            if attr not in df.columns:
                continue
            
            # Compute entropy for each equivalence class
            entropies = []
            diversities = []
            
            for partition_indices in self.partitions:
                partition_values = df.loc[partition_indices, attr]
                
                # Skip if all missing
                if partition_values.isna().all():
                    continue
                
                # Diversity (number of unique values)
                diversity = partition_values.nunique()
                diversities.append(diversity)
                
                # Entropy
                value_counts = partition_values.value_counts(normalize=True)
                entropy = -sum(p * np.log2(p) for p in value_counts if p > 0)
                entropies.append(entropy)
            
            if entropies:
                disclosure_metrics[f'{attr}_avg_entropy'] = float(np.mean(entropies))
                disclosure_metrics[f'{attr}_avg_diversity'] = float(np.mean(diversities))
        
        return disclosure_metrics
    
    def _generate_interpretation(self, prosecutor_risk: float) -> str:
        """Generate human-readable interpretation."""
        risk_pct = prosecutor_risk * 100
        
        return (
            f"With k={self.k}, an adversary who knows a record is in the dataset "
            f"has a {risk_pct:.1f}% chance of correctly re-identifying it. "
            f"Each record is indistinguishable from at least {self.k-1} others."
        )
    
    def _print_risk_summary(self, metrics: Dict):
        """Print formatted risk summary."""
        logger.info(f"\n{'─'*60}")
        logger.info("RISK METRICS")
        logger.info(f"{'─'*60}")
        logger.info(f"k-anonymity guarantee:     k={metrics['k_guarantee']}")
        logger.info(f"Prosecutor risk (record):  {metrics['prosecutor_risk']:.4f} "
                   f"({metrics['prosecutor_risk']*100:.2f}%)")
        logger.info(f"Journalist risk (dataset): {metrics['journalist_risk']:.4f}")
        logger.info(f"Marketer risk (expected):  {metrics['marketer_risk']:.4f}")
        logger.info(f"\nEquivalence Classes:")
        logger.info(f"  Total classes:           {metrics['num_equivalence_classes']}")
        logger.info(f"  Average size:            {metrics['avg_class_size']:.1f}")
        logger.info(f"  Min size:                {metrics['min_class_size']}")
        logger.info(f"  Max size:                {metrics['max_class_size']}")
        logger.info(f"\nInterpretation:")
        logger.info(f"  {metrics['interpretation']}")
        logger.info("="*60 + "\n")
    
    def save_risk_report(self, metrics: Dict, output_path: str):
        """Save risk assessment report."""
        with open(output_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"✓ Saved risk assessment to: {output_path}")


def assess_reidentification_risk(anonymized_csv: str, info_loss_json: str, 
                                 output_path: str = None) -> Dict:
    """
    Standalone function to assess re-identification risk.
    
    Args:
        anonymized_csv: Path to anonymized CSV
        info_loss_json: Path to info loss JSON (contains partitions info)
        output_path: Optional path to save results
    
    Returns:
        Risk metrics dictionary
    """
    # Load info loss metrics
    with open(info_loss_json) as f:
        info_loss = json.load(f)
    
    k = info_loss['k_guarantee']
    
    # Load anonymized data
    anon_df = pd.read_csv(anonymized_csv)
    
    # Note: This simplified version doesn't have access to original partitions
    # In practice, you'd save partition info and reload it
    # For now, create dummy partitions based on class count
    num_classes = info_loss['num_equivalence_classes']
    avg_size = info_loss['avg_class_size']
    
    # Create approximate partitions
    partitions = []
    current_idx = 0
    remaining = len(anon_df)
    
    for i in range(num_classes):
        if i == num_classes - 1:
            size = remaining
        else:
            size = int(avg_size)
        
        partitions.append(list(range(current_idx, current_idx + size)))
        current_idx += size
        remaining -= size
    
    # Assess risk
    assessor = ReidentificationRiskAssessor(k, partitions)
    risk_metrics = assessor.assess_risk(anon_df)
    
    # Save if output path provided
    if output_path:
        assessor.save_risk_report(risk_metrics, output_path)
    
    return risk_metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Assess re-identification risk')
    parser.add_argument('--anonymized', required=True, help='Anonymized CSV path')
    parser.add_argument('--info-loss', required=True, help='Info loss JSON path')
    parser.add_argument('--output', help='Output JSON path')
    
    args = parser.parse_args()
    
    assess_reidentification_risk(args.anonymized, args.info_loss, args.output)
