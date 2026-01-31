"""
Privacy mechanism recommendation system.
Bridges Gap 4: Actionable decision guidance for practitioners.
"""

import pandas as pd
import yaml
from typing import Dict, Optional
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PrivacyRecommender:
    """Recommend privacy mechanisms based on requirements."""
    
    def __init__(self, results_df: pd.DataFrame, config_path: str = None):
        """
        Initialize recommender.
        
        Args:
            results_df: DataFrame with experiment results
            config_path: Optional path to config file
        """
        self.results = results_df
        self.config = None
        
        if config_path and Path(config_path).exists():
            with open(config_path) as f:
                self.config = yaml.safe_load(f)
    
    def recommend(self, 
                 utility_threshold: float = 0.90,
                 privacy_requirement: str = 'moderate',
                 interpretability_required: bool = False) -> Dict:
        """
        Recommend privacy mechanism based on requirements.
        
        Args:
            utility_threshold: Minimum acceptable utility (as fraction of baseline)
            privacy_requirement: 'low', 'moderate', 'high'
            interpretability_required: Whether mechanism must be interpretable
        
        Returns:
            Recommendation dictionary
        """
        logger.info("\n" + "="*80)
        logger.info("PRIVACY MECHANISM RECOMMENDATION")
        logger.info("Addresses Gap 4: Practical decision guidance for organizations")
        logger.info("="*80)
        
        # Get baseline accuracy
        baseline = self.results[self.results['method'] == 'Baseline']
        if len(baseline) == 0:
            logger.error("No baseline results found")
            return {}
        
        baseline_acc = baseline['test_accuracy'].iloc[0]
        min_accuracy = baseline_acc * utility_threshold
        
        logger.info(f"\nRequirements:")
        logger.info(f"  Minimum utility threshold:  {utility_threshold:.1%} of baseline")
        logger.info(f"  Minimum accuracy required:  {min_accuracy:.4f}")
        logger.info(f"  Privacy requirement:        {privacy_requirement}")
        logger.info(f"  Interpretability required:  {interpretability_required}")
        
        # Filter viable options
        viable = self.results[
            (self.results['test_accuracy'] >= min_accuracy) & 
            (self.results['method'] != 'Baseline')
        ].copy()
        
        if len(viable) == 0:
            logger.warning("\n⚠ No mechanism meets utility threshold")
            return self._no_viable_recommendation(min_accuracy)
        
        logger.info(f"\n✓ Found {len(viable)} viable options:")
        self._print_viable_options(viable, baseline_acc)
        
        # Apply decision logic
        recommendation = self._apply_decision_logic(
            viable, privacy_requirement, interpretability_required, baseline_acc
        )
        
        # Generate detailed recommendation
        detailed_rec = self._generate_detailed_recommendation(recommendation, baseline_acc)
        
        return detailed_rec
    
    def _apply_decision_logic(self, viable: pd.DataFrame, 
                             privacy_req: str,
                             interpretability: bool,
                             baseline_acc: float) -> pd.Series:
        """Apply decision logic to select best option."""
        
        # If interpretability required, prefer k-anonymity (NOT hybrid)
        if interpretability:
            kanon = viable[viable['method'] == 'k-anonymity']
            if len(kanon) > 0:
                # Choose highest k (strongest protection)
                return kanon.nlargest(1, 'k').iloc[0]
        
        # Decision based on privacy requirement
        if privacy_req == 'high':
            # Need MAXIMUM formal guarantees: prefer Hybrid with lowest composed risk
            hybrid = viable[viable['method'].str.contains('Hybrid', na=False)]
            if len(hybrid) > 0 and 'composed_reid_risk' in hybrid.columns:
                # Choose hybrid with lowest composed re-identification risk
                return hybrid.nsmallest(1, 'composed_reid_risk').iloc[0]
            
            # Fallback: DP-SGD with lowest epsilon
            dp = viable[viable['method'] == 'DP-SGD']
            if len(dp) > 0:
                return dp.nsmallest(1, 'epsilon').iloc[0]
            else:
                # Fall back to highest k-anonymity
                kanon = viable[viable['method'] == 'k-anonymity']
                if len(kanon) > 0:
                    return kanon.nlargest(1, 'k').iloc[0]
        
        elif privacy_req == 'moderate':
            # Balance privacy and utility: consider hybrid for best of both worlds
            hybrid = viable[viable['method'].str.contains('Hybrid', na=False)]
            if len(hybrid) > 0:
                # Choose hybrid with best accuracy
                return hybrid.nlargest(1, 'test_accuracy').iloc[0]
            # Otherwise choose highest utility overall
            return viable.nlargest(1, 'test_accuracy').iloc[0]
        
        else:  # low
            # Maximize utility (typically DP-SGD or Hybrid)
            return viable.nlargest(1, 'test_accuracy').iloc[0]
        
        # Default: highest utility
        return viable.nlargest(1, 'test_accuracy').iloc[0]
    
    def _generate_detailed_recommendation(self, rec: pd.Series, 
                                         baseline_acc: float) -> Dict:
        """Generate detailed recommendation with justification."""
        
        utility_loss = baseline_acc - rec['test_accuracy']
        utility_retention = (rec['test_accuracy'] / baseline_acc * 100)
        
        # Privacy description
        if rec['method'] == 'k-anonymity':
            privacy_desc = f"k={int(rec['k'])} (each record indistinguishable from ≥{int(rec['k'])-1} others)"
            privacy_guarantee = f"k-anonymity with k={int(rec['k'])}"
        elif 'Hybrid' in rec['method']:
            # NEW: Handle hybrid mechanisms
            k_val = int(rec['k']) if 'k' in rec and pd.notna(rec['k']) else 0
            eps_val = rec['epsilon'] if 'epsilon' in rec else 0
            composed_risk = rec.get('composed_reid_risk', 0)
            privacy_desc = (f"Hybrid: k={k_val} + ε={eps_val:.2f} "
                          f"(combined syntactic + semantic privacy, "
                          f"composed re-ID risk: {composed_risk:.6f})")
            privacy_guarantee = f"({k_val}, {eps_val:.2f}, {rec.get('delta', 1e-5)})-hybrid"
        else:
            privacy_desc = f"ε={rec['epsilon']:.2f}, δ={rec.get('delta', 1e-5)} (formal differential privacy)"
            privacy_guarantee = f"({rec['epsilon']:.2f}, {rec.get('delta', 1e-5)})-differential privacy"
        
        # Generate justification
        justification = self._generate_justification(rec)
        
        recommendation = {
            'recommended_method': rec['method'],
            'privacy_parameter': rec.get('privacy_param', 'N/A'),
            'privacy_guarantee': privacy_guarantee,
            'privacy_description': privacy_desc,
            'test_accuracy': float(rec['test_accuracy']),
            'baseline_accuracy': float(baseline_acc),
            'utility_loss_absolute': float(utility_loss),
            'utility_loss_percentage': float(utility_loss / baseline_acc * 100),
            'utility_retention_percentage': float(utility_retention),
            'justification': justification,
            'risk_profile': self._get_risk_profile(rec)
        }
        
        # Print recommendation
        self._print_recommendation(recommendation)
        
        return recommendation
    
    def _generate_justification(self, rec: pd.Series) -> str:
        """Generate human-readable justification."""
        if rec['method'] == 'k-anonymity':
            return (
                f"k-anonymity with k={int(rec['k'])} provides intuitive protection that "
                f"stakeholders can easily understand: each individual's data is hidden "
                f"among at least {int(rec['k'])-1} others. This approach enables flexible "
                f"downstream analytics on the anonymized dataset while maintaining "
                f"{rec['test_accuracy']*100:.1f}% of baseline utility."
            )
        else:
            return (
                f"DP-SGD with ε={rec['epsilon']:.2f} provides formal differential privacy "
                f"guarantees required for high-stakes scenarios and regulatory compliance. "
                f"The trained model maintains {rec['test_accuracy']*100:.1f}% accuracy while "
                f"ensuring provable protection against arbitrary inference attacks. "
                f"Lower epsilon values indicate stronger privacy protection."
            )
    
    def _get_risk_profile(self, rec: pd.Series) -> str:
        """Describe risk profile of recommendation."""
        if rec['method'] == 'k-anonymity':
            prosecutor_risk = 1.0 / rec['k']
            return (
                f"Re-identification risk: {prosecutor_risk:.1%} per record. "
                f"Vulnerable to background knowledge attacks if adversary has "
                f"auxiliary information."
            )
        else:
            epsilon = rec['epsilon']
            if epsilon < 1:
                risk_level = "Very Low"
            elif epsilon < 3:
                risk_level = "Low"
            elif epsilon < 6:
                risk_level = "Moderate"
            else:
                risk_level = "Higher"
            
            return (
                f"Membership inference risk: {risk_level} (ε={epsilon:.2f}). "
                f"Formal guarantee against all possible inference attacks. "
                f"Lower epsilon provides stronger protection."
            )
    
    def _print_viable_options(self, viable: pd.DataFrame, baseline_acc: float):
        """Print table of viable options."""
        print(f"\n{'Method':<15} {'Privacy Param':<15} {'Accuracy':<12} {'Retention':<12}")
        print("-" * 60)
        
        for _, row in viable.iterrows():
            retention = (row['test_accuracy'] / baseline_acc * 100)
            print(f"{row['method']:<15} {str(row.get('privacy_param', 'N/A')):<15} "
                  f"{row['test_accuracy']:>11.4f} {retention:>10.1f}%")
    
    def _print_recommendation(self, rec: Dict):
        """Print formatted recommendation."""
        logger.info(f"\n{'='*80}")
        logger.info("📋 RECOMMENDATION")
        logger.info(f"{'='*80}")
        logger.info(f"\nRecommended Method:  {rec['recommended_method']}")
        logger.info(f"Privacy Parameter:   {rec['privacy_parameter']}")
        logger.info(f"Privacy Guarantee:   {rec['privacy_guarantee']}")
        logger.info(f"\nPerformance:")
        logger.info(f"  Test Accuracy:     {rec['test_accuracy']:.4f}")
        logger.info(f"  Baseline Accuracy: {rec['baseline_accuracy']:.4f}")
        logger.info(f"  Utility Loss:      {rec['utility_loss_absolute']:.4f} "
                   f"({rec['utility_loss_percentage']:.2f}%)")
        logger.info(f"  Utility Retention: {rec['utility_retention_percentage']:.1f}%")
        logger.info(f"\nJustification:")
        logger.info(f"  {rec['justification']}")
        logger.info(f"\nRisk Profile:")
        logger.info(f"  {rec['risk_profile']}")
        logger.info(f"{'='*80}\n")
    
    def _no_viable_recommendation(self, min_accuracy: float) -> Dict:
        """Handle case where no mechanism meets requirements."""
        return {
            'recommended_method': None,
            'message': f'No privacy mechanism meets minimum accuracy threshold of {min_accuracy:.4f}',
            'suggestion': 'Consider: (1) Relaxing utility requirements, (2) Collecting more data, '
                         '(3) Feature engineering to improve baseline, (4) Using weaker privacy parameters'
        }
    
    def generate_recommendation_report(self, 
                                      scenarios: list = None,
                                      output_path: str = None) -> str:
        """
        Generate comprehensive recommendation report for multiple scenarios.
        
        Args:
            scenarios: List of scenario dicts with requirements
            output_path: Optional path to save report
        
        Returns:
            Report text
        """
        if scenarios is None:
            # Default scenarios
            scenarios = [
                {
                    'name': 'High Privacy (HIPAA/GDPR)',
                    'utility_threshold': 0.80,
                    'privacy_requirement': 'high',
                    'interpretability_required': False
                },
                {
                    'name': 'Moderate Privacy + Interpretability',
                    'utility_threshold': 0.90,
                    'privacy_requirement': 'moderate',
                    'interpretability_required': True
                },
                {
                    'name': 'Maximum Utility',
                    'utility_threshold': 0.95,
                    'privacy_requirement': 'low',
                    'interpretability_required': False
                }
            ]
        
        report_lines = []
        report_lines.append("="*80)
        report_lines.append("PRIVACY MECHANISM RECOMMENDATION REPORT")
        report_lines.append("="*80)
        report_lines.append("")
        
        for scenario in scenarios:
            report_lines.append(f"\nSCENARIO: {scenario['name']}")
            report_lines.append("-" * 80)
            
            rec = self.recommend(
                utility_threshold=scenario['utility_threshold'],
                privacy_requirement=scenario['privacy_requirement'],
                interpretability_required=scenario.get('interpretability_required', False)
            )
            
            if rec.get('recommended_method'):
                report_lines.append(f"Recommended: {rec['recommended_method']} "
                                  f"({rec['privacy_parameter']})")
                report_lines.append(f"Accuracy: {rec['test_accuracy']:.4f} "
                                  f"(Retention: {rec['utility_retention_percentage']:.1f}%)")
                report_lines.append(f"Justification: {rec['justification']}")
            else:
                report_lines.append(rec.get('message', 'No recommendation available'))
            
            report_lines.append("")
        
        report_text = "\n".join(report_lines)
        
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            logger.info(f"✓ Saved recommendation report to: {output_path}")
        
        return report_text


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate privacy recommendations')
    parser.add_argument('--results', required=True, help='Path to experiment results CSV')
    parser.add_argument('--config', help='Path to config YAML')
    parser.add_argument('--output', help='Path to save recommendation report')
    
    args = parser.parse_args()
    
    results = pd.read_csv(args.results)
    recommender = PrivacyRecommender(results, args.config)
    
    report = recommender.generate_recommendation_report(output_path=args.output)
    print(report)
