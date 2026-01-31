"""
Privacy-utility trade-off analysis and visualization.
Bridges Gap 4: Decision guidance through trade-off curves.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 5)
plt.rcParams['font.size'] = 11


class TradeoffAnalyzer:
    """Analyze and visualize privacy-utility trade-offs."""
    
    def __init__(self, results_df: pd.DataFrame):
        """
        Initialize analyzer.
        
        Args:
            results_df: DataFrame with all experiment results
        """
        self.results = results_df
    
    def plot_tradeoffs(self, output_dir: str = "outputs/plots"):
        """
        Generate privacy-utility trade-off plots.
        
        Args:
            output_dir: Directory to save plots
        """
        logger.info("\n" + "="*60)
        logger.info("GENERATING PRIVACY-UTILITY TRADE-OFF PLOTS")
        logger.info("Addresses Gap 4: Visual decision guidance")
        logger.info("="*60)
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Check if we have hybrid results
        has_hybrid = len(self.results[self.results['method'].str.contains('Hybrid', na=False)]) > 0
        
        # Create figure with appropriate subplots
        if has_hybrid:
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            ax3 = None
        
        # Plot 1: k-Anonymity trade-off
        self._plot_kanon_tradeoff(ax1)
        
        # Plot 2: DP-SGD trade-off
        self._plot_dp_tradeoff(ax2)
        
        # Plot 3: Hybrid trade-off (if available)
        if has_hybrid:
            self._plot_hybrid_tradeoff(ax3)
        
        plt.tight_layout()
        
        # Save
        plot_path = output_path / "privacy_utility_tradeoffs.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        logger.info(f"✓ Saved trade-off plots to: {plot_path}")
        
        plt.close()
        
        # Generate individual detailed plots
        self._plot_detailed_comparison(output_path)
    
    def _plot_kanon_tradeoff(self, ax):
        """Plot k-anonymity trade-off curve."""
        # Filter k-anonymity results
        kanon_df = self.results[self.results['method'] == 'k-anonymity'].copy()
        baseline = self.results[self.results['method'] == 'Baseline']
        
        if len(kanon_df) == 0:
            ax.text(0.5, 0.5, 'No k-anonymity results', 
                   ha='center', va='center', transform=ax.transAxes)
            return
        
        # Sort by k
        kanon_df = kanon_df.sort_values('k')
        
        # Plot accuracy vs k
        ax.plot(kanon_df['k'], kanon_df['test_accuracy'], 
               'o-', linewidth=2, markersize=8, label='k-Anonymity', color='#2E86AB')
        
        # Baseline horizontal line
        if len(baseline) > 0:
            baseline_acc = baseline['test_accuracy'].iloc[0]
            ax.axhline(baseline_acc, linestyle='--', color='gray', 
                      label='Baseline (No Privacy)', alpha=0.7)
        
        # Formatting
        ax.set_xlabel('k (Privacy Parameter)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Test Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('k-Anonymity: Privacy vs Utility', fontsize=13, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True)
        ax.grid(alpha=0.3)
        
        # Annotations
        for idx, row in kanon_df.iterrows():
            ax.annotate(f"k={int(row['k'])}\n{row['test_accuracy']:.3f}",
                       xy=(row['k'], row['test_accuracy']),
                       xytext=(5, -15), textcoords='offset points',
                       fontsize=9, ha='left',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))
    
    def _plot_dp_tradeoff(self, ax):
        """Plot DP-SGD trade-off curve."""
        # Filter DP results
        dp_df = self.results[self.results['method'] == 'DP-SGD'].copy()
        baseline = self.results[self.results['method'] == 'Baseline']
        
        if len(dp_df) == 0:
            ax.text(0.5, 0.5, 'No DP-SGD results',
                   ha='center', va='center', transform=ax.transAxes)
            return
        
        # Sort by epsilon
        dp_df = dp_df.sort_values('epsilon')
        
        # Plot accuracy vs epsilon
        ax.plot(dp_df['epsilon'], dp_df['test_accuracy'],
               's-', linewidth=2, markersize=8, label='DP-SGD', color='#A23B72')
        
        # Baseline
        if len(baseline) > 0:
            baseline_acc = baseline['test_accuracy'].iloc[0]
            ax.axhline(baseline_acc, linestyle='--', color='gray',
                      label='Baseline (No Privacy)', alpha=0.7)
        
        # Formatting
        ax.set_xlabel('ε (Privacy Budget)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Test Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('DP-SGD: Privacy vs Utility', fontsize=13, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True)
        ax.grid(alpha=0.3)
        
        # Annotations
        for idx, row in dp_df.iterrows():
            ax.annotate(f"ε={row['epsilon']:.1f}\n{row['test_accuracy']:.3f}",
                       xy=(row['epsilon'], row['test_accuracy']),
                       xytext=(5, -15), textcoords='offset points',
                       fontsize=9, ha='left',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.3))
    
    def _plot_hybrid_tradeoff(self, ax):
        """Plot Hybrid mechanism trade-off curve."""
        # Filter hybrid results
        hybrid_df = self.results[self.results['method'].str.contains('Hybrid', na=False)].copy()
        baseline = self.results[self.results['method'] == 'Baseline']
        
        if len(hybrid_df) == 0:
            ax.text(0.5, 0.5, 'No Hybrid results',
                   ha='center', va='center', transform=ax.transAxes)
            return
        
        # Extract composed risk if available
        if 'composed_reid_risk' in hybrid_df.columns:
            # Sort by composed re-ID risk (lower is better)
            hybrid_df = hybrid_df.sort_values('composed_reid_risk')
            x_vals = hybrid_df['composed_reid_risk']
            x_label = 'Composed Re-ID Risk'
        else:
            # Fallback: use k*epsilon as combined metric
            hybrid_df['combined_param'] = hybrid_df['k'] * hybrid_df['epsilon']
            hybrid_df = hybrid_df.sort_values('combined_param')
            x_vals = hybrid_df['combined_param']
            x_label = 'k × ε (Combined Privacy)'
        
        # Plot accuracy vs privacy metric
        ax.plot(x_vals, hybrid_df['test_accuracy'],
               'D-', linewidth=2, markersize=10, label='Hybrid (k-anon + DP)',
               color='#00BCD4', markeredgecolor='black', markeredgewidth=1.5)
        
        # Baseline
        if len(baseline) > 0:
            baseline_acc = baseline['test_accuracy'].iloc[0]
            ax.axhline(baseline_acc, linestyle='--', color='gray',
                      label='Baseline (No Privacy)', alpha=0.7)
        
        # Formatting
        ax.set_xlabel(x_label, fontsize=12, fontweight='bold')
        ax.set_ylabel('Test Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Hybrid: Composed Privacy vs Utility', fontsize=13, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True)
        ax.grid(alpha=0.3)
        
        # Annotations
        for idx, row in hybrid_df.iterrows():
            k_val = int(row['k']) if 'k' in row else 0
            eps_val = row['epsilon'] if 'epsilon' in row else 0
            ax.annotate(f"k={k_val}, ε={eps_val:.1f}\n{row['test_accuracy']:.3f}",
                       xy=(x_vals[idx], row['test_accuracy']),
                       xytext=(5, -15), textcoords='offset points',
                       fontsize=8, ha='left',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='cyan', alpha=0.3))
    
    def _plot_detailed_comparison(self, output_path: Path):
        """Generate detailed comparison plots."""
        # Utility retention comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        
        baseline_acc = self.results[self.results['method'] == 'Baseline']['test_accuracy'].iloc[0]
        
        methods = []
        retentions = []
        colors = []
        
        # k-anonymity
        for _, row in self.results[self.results['method'] == 'k-anonymity'].iterrows():
            methods.append(f"k={int(row['k'])}")
            # Cap at 100% - no privacy method should exceed baseline
            retentions.append(min(row['test_accuracy'] / baseline_acc * 100, 100.0))
            colors.append('#2E86AB')
        
        # DP-SGD
        for _, row in self.results[self.results['method'] == 'DP-SGD'].iterrows():
            methods.append(f"ε={row['epsilon']:.1f}")
            retentions.append(min(row['test_accuracy'] / baseline_acc * 100, 100.0))
            colors.append('#A23B72')
        
        # Hybrid
        hybrid_df = self.results[self.results['method'].str.contains('Hybrid', na=False)]
        for _, row in hybrid_df.iterrows():
            k_val = int(row['k']) if 'k' in row else 0
            eps_val = row['epsilon'] if 'epsilon' in row else 0
            methods.append(f"Hybrid k={k_val},ε={eps_val:.1f}")
            retentions.append(min(row['test_accuracy'] / baseline_acc * 100, 100.0))
            colors.append('#00BCD4')
        
        # Plot bars
        bars = ax.barh(methods, retentions, color=colors, alpha=0.7)
        
        # 100% line
        ax.axvline(100, color='gray', linestyle='--', label='Baseline (100%)')
        
        # Formatting
        ax.set_xlabel('Utility Retention (%)', fontsize=12, fontweight='bold')
        ax.set_title('Utility Retention Comparison', fontsize=13, fontweight='bold')
        ax.legend()
        ax.grid(axis='x', alpha=0.3)
        
        # Value labels
        for bar, val in zip(bars, retentions):
            ax.text(val + 1, bar.get_y() + bar.get_height()/2, 
                   f'{val:.1f}%', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(output_path / "utility_retention_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Saved detailed comparison to: {output_path}")
    
    def identify_pareto_frontier(self) -> pd.DataFrame:
        """
        Identify Pareto-optimal points (best utility for given privacy level).
        
        Returns:
            DataFrame of Pareto-optimal configurations
        """
        pareto_points = []
        
        # For each method, find points where no other point has both
        # better privacy AND better utility
        for idx, row in self.results.iterrows():
            is_pareto = True
            
            for _, other in self.results.iterrows():
                if row['method'] != other['method']:
                    continue
                
                # Check if other dominates row
                better_privacy = False
                better_utility = other['test_accuracy'] > row['test_accuracy']
                
                if row['method'] == 'k-anonymity':
                    better_privacy = other['k'] > row['k']
                elif row['method'] == 'DP-SGD':
                    better_privacy = other['epsilon'] < row['epsilon']
                
                if better_privacy and better_utility:
                    is_pareto = False
                    break
            
            if is_pareto and row['method'] != 'Baseline':
                pareto_points.append(row)
        
        return pd.DataFrame(pareto_points)
    
    def generate_summary_table(self) -> pd.DataFrame:
        """Generate summary table for report."""
        summary = self.results.copy()
        
        # Add utility loss column
        baseline_acc = summary[summary['method'] == 'Baseline']['test_accuracy'].iloc[0]
        summary['utility_loss'] = baseline_acc - summary['test_accuracy']
        # Cap utility retention at 100% (privacy methods should not exceed baseline)
        summary['utility_retention_pct'] = np.minimum(summary['test_accuracy'] / baseline_acc * 100, 100.0)
        
        # Select relevant columns
        cols = ['method', 'privacy_param', 'test_accuracy', 'test_auc', 'test_f1',
               'utility_loss', 'utility_retention_pct']
        
        display_cols = [col for col in cols if col in summary.columns]
        
        return summary[display_cols].round(4)
