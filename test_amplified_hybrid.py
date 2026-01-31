"""
Quick validation test for amplified hybrid implementation.
Tests basic functionality without running full experiments.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

# Test imports
print("Testing imports...")
try:
    from src.anonymize.mondrian import MondrianPartitioner
    from src.train.hybrid_amplified import AmplifiedHybridMechanism
    print("✓ Imports successful")
except Exception as e:
    print(f"✗ Import error: {e}")
    sys.exit(1)

# Create sample data
print("\nCreating sample data...")
np.random.seed(42)
n_samples = 1000
n_features = 10

# Generate synthetic data
X = np.random.randn(n_samples, n_features)
y = np.random.choice(['A', 'B', 'C'], size=n_samples)

# Create DataFrame
feature_cols = [f'feature_{i}' for i in range(n_features)]
qi_cols = feature_cols[:3]  # First 3 features as quasi-identifiers

df = pd.DataFrame(X, columns=feature_cols)
df['target'] = y

train_df = df.iloc[:800].copy()
test_df = df.iloc[800:].copy()

print(f"✓ Created train set: {len(train_df)} samples")
print(f"✓ Created test set: {len(test_df)} samples")

# Test 1: Mondrian partitioning
print("\n" + "="*60)
print("TEST 1: Mondrian Group Partitioning")
print("="*60)

try:
    partitioner = MondrianPartitioner(k=10, qi_columns=qi_cols)
    groups = partitioner.partition_into_groups(train_df)
    
    print(f"✓ Created {len(groups)} groups")
    print(f"✓ Min group size: {min(len(g) for g in groups)}")
    print(f"✓ Max group size: {max(len(g) for g in groups)}")
    print(f"✓ Mean group size: {np.mean([len(g) for g in groups]):.2f}")
    
    # Verify all groups have >= k records
    min_size = min(len(g) for g in groups)
    assert min_size >= 10, f"Group size {min_size} < k=10"
    print(f"✓ All groups satisfy k-anonymity constraint")
    
except Exception as e:
    print(f"✗ Mondrian test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 2: Amplified Hybrid Mechanism (minimal run)
print("\n" + "="*60)
print("TEST 2: Amplified Hybrid Mechanism")
print("="*60)

try:
    output_dir = Path("outputs/test_amplified")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    mechanism = AmplifiedHybridMechanism(
        k=10,
        epsilon=3.0,
        delta=1e-5,
        qi_columns=qi_cols,
        feature_columns=feature_cols,
        target_column='target',
        max_grad_norm=1.0,
        epochs=2,  # Just 2 epochs for quick test
        batch_size=16,
        lr=0.01,
        device='cpu'
    )
    
    print("✓ Mechanism initialized")
    
    # Run execution
    results = mechanism.execute(train_df, test_df, output_dir)
    
    print("\n✓ Execution completed!")
    
    # Verify results structure
    assert 'stage_1_partitioning' in results
    assert 'stage_2_subsampling' in results
    assert 'stage_3_dp_training' in results
    assert 'stage_4_amplified_guarantee' in results
    assert 'stage_5_evaluation' in results
    print("✓ Results structure valid")
    
    # Check amplification
    base_eps = results['stage_4_amplified_guarantee']['base_epsilon']
    amp_eps = results['stage_4_amplified_guarantee']['amplified_epsilon']
    amp_factor = results['stage_4_amplified_guarantee']['amplification_factor']
    
    print(f"\n✓ Base epsilon: {base_eps:.3f}")
    print(f"✓ Amplified epsilon: {amp_eps:.3f}")
    print(f"✓ Amplification factor: {amp_factor:.1f}x")
    print(f"✓ Test accuracy: {results['stage_5_evaluation']['accuracy']:.4f}")
    
    # Verify amplification is working
    expected_amp = base_eps / 10  # Should be roughly base_eps / k
    assert abs(amp_eps - expected_amp) / expected_amp < 0.2, \
        f"Amplification not working: {amp_eps} vs expected {expected_amp}"
    print(f"✓ Amplification working correctly")
    
except Exception as e:
    print(f"✗ Amplified hybrid test failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Check file outputs
print("\n" + "="*60)
print("TEST 3: File Outputs")
print("="*60)

try:
    expected_files = [
        'subsampled_train.csv',
        'amplified_model.pt',
        'amplified_metrics.json'
    ]
    
    for filename in expected_files:
        filepath = output_dir / filename
        assert filepath.exists(), f"Missing file: {filename}"
        print(f"✓ Found: {filename}")
    
    print("✓ All expected files created")
    
except Exception as e:
    print(f"✗ File check failed: {e}")
    sys.exit(1)

# Test 4: JSON serialization check
print("\n" + "="*60)
print("TEST 4: JSON Serialization")
print("="*60)

try:
    import json
    with open(output_dir / 'amplified_metrics.json', 'r') as f:
        loaded_results = json.load(f)
    
    print(f"✓ JSON loads successfully")
    print(f"✓ Contains {len(loaded_results)} stages")
    
    # Check for non-serializable types
    def check_types(obj, path=""):
        if isinstance(obj, dict):
            for key, value in obj.items():
                check_types(value, f"{path}.{key}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                check_types(item, f"{path}[{i}]")
        elif not isinstance(obj, (int, float, str, bool, type(None))):
            raise ValueError(f"Non-JSON-serializable type at {path}: {type(obj)}")
    
    check_types(loaded_results)
    print(f"✓ All types are JSON-serializable")
    
except Exception as e:
    print(f"✗ JSON check failed: {e}")
    sys.exit(1)

print("\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
print("\nAmplified hybrid implementation is ready.")
print("You can now run full experiments with: python -B -m src.run_experiments")
