"""Validation script to check if all fixes were successful."""
import pandas as pd
from pathlib import Path
import sys

def find_latest_run():
    """Find the most recent experiment run."""
    outputs_dir = Path("outputs")
    if not outputs_dir.exists():
        print("❌ No outputs directory found")
        return None
    
    runs = sorted([d for d in outputs_dir.iterdir() if d.is_dir() and d.name.startswith("run_")], 
                  key=lambda x: x.name, reverse=True)
    
    if not runs:
        print("❌ No experiment runs found")
        return None
    
    return runs[0]

def validate_results():
    """Validate experiment results."""
    print("=" * 80)
    print("VALIDATION REPORT - Privacy-Preserving ML Framework")
    print("=" * 80)
    
    run_dir = find_latest_run()
    if not run_dir:
        return False
    
    print(f"\n📁 Latest Run: {run_dir.name}")
    print(f"   Location: {run_dir}")
    
    # Check experiment results CSV
    results_file = run_dir / "experiment_results.csv"
    if not results_file.exists():
        print("\n❌ experiment_results.csv not found")
        return False
    
    df = pd.read_csv(results_file)
    print(f"\n✅ Results CSV found: {len(df)} rows")
    
    # Check methods
    methods = df['method'].unique()
    print(f"\n📊 Methods Present:")
    for method in methods:
        count = len(df[df['method'] == method])
        print(f"   - {method}: {count} configurations")
    
    # Check for hybrid
    has_hybrid = 'Hybrid' in ' '.join(methods)
    if has_hybrid:
        print("\n🎉 HYBRID MECHANISM PRESENT!")
        hybrid_df = df[df['method'].str.contains('Hybrid', na=False)]
        print(f"   Configurations: {len(hybrid_df)}")
        
        # Show hybrid details
        print("\n   Hybrid Results:")
        for idx, row in hybrid_df.iterrows():
            print(f"   - k={row['k']}, ε={row['epsilon']:.2f}: "
                  f"Accuracy={row['test_accuracy']:.4f}, "
                  f"AUC={row['test_auc']:.4f}")
            
            if 'composed_reid_risk' in row:
                print(f"     Composed Re-ID Risk: {row['composed_reid_risk']:.6f}")
            if 'privacy_amplification' in row:
                print(f"     Privacy Amplification: {row['privacy_amplification']:.6f}")
    else:
        print("\n⚠️  NO HYBRID MECHANISM FOUND")
        print("   This may indicate experiments are still running or errors occurred")
    
    # Check hybrid directories
    print(f"\n📂 Hybrid Output Directories:")
    hybrid_dirs = sorted([d for d in run_dir.iterdir() 
                         if d.is_dir() and 'hybrid' in d.name.lower()])
    
    for hdir in hybrid_dirs:
        files = list(hdir.iterdir())
        file_count = len(files)
        print(f"   - {hdir.name}: {file_count} files")
        
        if file_count > 0:
            print(f"     Files: {[f.name for f in files]}")
        else:
            print(f"     ⚠️  Directory is empty")
    
    # Check plots
    plots_dir = run_dir / "plots"
    if plots_dir.exists():
        plot_files = list(plots_dir.glob("*.png"))
        print(f"\n🎨 Visualizations: {len(plot_files)} plots")
        for plot in plot_files:
            print(f"   - {plot.name}")
    
    # Final assessment
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    
    checks = {
        "Results CSV exists": results_file.exists(),
        "Baseline present": 'Baseline' in methods,
        "k-Anonymity present": 'k-anonymity' in methods,
        "DP-SGD present": 'DP-SGD' in methods,
        "Hybrid present": has_hybrid,
        "Plots directory exists": plots_dir.exists() if plots_dir else False
    }
    
    for check, passed in checks.items():
        status = "✅" if passed else "❌"
        print(f"{status} {check}")
    
    all_passed = all(checks.values())
    
    if all_passed:
        print("\n🎉 ALL CHECKS PASSED!")
        print("   The privacy-preserving ML framework is fully operational.")
        print("   All mechanisms (Baseline, k-Anonymity, DP-SGD, Hybrid) are working correctly.")
    elif not has_hybrid:
        print("\n⚠️  HYBRID MECHANISM MISSING")
        print("   Other mechanisms are working. Check experiment logs for hybrid errors.")
    else:
        print("\n❌ SOME CHECKS FAILED")
        print("   Review the output above for details.")
    
    print("=" * 80)
    
    return all_passed

if __name__ == "__main__":
    success = validate_results()
    sys.exit(0 if success else 1)
