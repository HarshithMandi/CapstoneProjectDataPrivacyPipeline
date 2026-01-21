"""Unit tests for Mondrian k-anonymity."""

import pytest
import pandas as pd
import numpy as np
from src.anonymize.mondrian import MondrianPartitioner


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    return pd.DataFrame({
        'age': [25, 26, 30, 31, 45, 46, 50, 51, 60, 61],
        'gender': ['M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', 'F'],
        'salary': [50000, 52000, 60000, 62000, 70000, 72000, 80000, 82000, 90000, 92000],
        'disease': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
    })


def test_mondrian_initialization():
    """Test Mondrian partitioner initialization."""
    partitioner = MondrianPartitioner(k=2, qi_columns=['age', 'gender'])
    assert partitioner.k == 2
    assert partitioner.qi_columns == ['age', 'gender']


def test_mondrian_anonymization(sample_data):
    """Test basic anonymization."""
    partitioner = MondrianPartitioner(k=2, qi_columns=['age', 'gender'])
    anon_df, info_loss = partitioner.anonymize(sample_data)
    
    # Check output shape
    assert len(anon_df) == len(sample_data)
    
    # Check k-anonymity guarantee
    assert info_loss['k_guarantee'] == 2
    assert info_loss['min_class_size'] >= 2


def test_generalization_rate(sample_data):
    """Test that generalization increases with k."""
    k_values = [2, 3, 5]
    gen_rates = []
    
    for k in k_values:
        partitioner = MondrianPartitioner(k=k, qi_columns=['age', 'gender'])
        _, info_loss = partitioner.anonymize(sample_data)
        gen_rates.append(info_loss['generalization_rate'])
    
    # Higher k should lead to more generalization
    assert gen_rates[1] >= gen_rates[0]
    assert gen_rates[2] >= gen_rates[1]


if __name__ == "__main__":
    pytest.main([__file__])
