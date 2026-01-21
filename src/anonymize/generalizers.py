"""
Generalization utilities for k-anonymity.
"""

import pandas as pd
import numpy as np
from typing import List, Union


class NumericGeneralizer:
    """Generalizes numeric attributes using ranges."""
    
    @staticmethod
    def generalize(values: pd.Series) -> str:
        """
        Generalize numeric values to [min, max] range.
        
        Args:
            values: Series of numeric values
        
        Returns:
            String representation of range
        """
        if len(values) == 0:
            return "*"
        
        min_val = values.min()
        max_val = values.max()
        
        if min_val == max_val:
            return str(min_val)
        
        return f"[{min_val},{max_val}]"
    
    @staticmethod
    def get_width(values: pd.Series) -> float:
        """Calculate normalized width of numeric attribute."""
        if len(values) == 0:
            return 0.0
        return float(values.max() - values.min())


class CategoricalGeneralizer:
    """Generalizes categorical attributes."""
    
    @staticmethod
    def generalize(values: pd.Series, method: str = 'mode') -> str:
        """
        Generalize categorical values.
        
        Args:
            values: Series of categorical values
            method: 'mode' (most common) or 'suppress' (use *)
        
        Returns:
            Generalized value
        """
        if len(values) == 0:
            return "*"
        
        if method == 'mode':
            mode_vals = values.mode()
            if len(mode_vals) > 0:
                return str(mode_vals[0])
            return "*"
        
        elif method == 'suppress':
            return "*"
        
        return str(values.iloc[0])
    
    @staticmethod
    def get_width(values: pd.Series) -> int:
        """Calculate diversity (number of unique values)."""
        return int(values.nunique())


class HierarchicalGeneralizer:
    """Generalizes using predefined hierarchies (e.g., age groups)."""
    
    def __init__(self, hierarchy: dict):
        """
        Initialize with hierarchy definition.
        
        Args:
            hierarchy: Dict mapping values to generalized forms
        """
        self.hierarchy = hierarchy
    
    def generalize(self, values: pd.Series, level: int = 1) -> pd.Series:
        """
        Generalize using hierarchy at specified level.
        
        Args:
            values: Series to generalize
            level: Generalization level (1 = least general)
        
        Returns:
            Generalized series
        """
        return values.map(lambda x: self.hierarchy.get(x, {}).get(level, "*"))


# Example hierarchy for age
AGE_HIERARCHY = {
    '[0-10)': {1: '[0-20)', 2: '[0-50)', 3: '*'},
    '[10-20)': {1: '[0-20)', 2: '[0-50)', 3: '*'},
    '[20-30)': {1: '[20-40)', 2: '[0-50)', 3: '*'},
    '[30-40)': {1: '[20-40)', 2: '[0-50)', 3: '*'},
    '[40-50)': {1: '[40-60)', 2: '[50-100)', 3: '*'},
    '[50-60)': {1: '[40-60)', 2: '[50-100)', 3: '*'},
    '[60-70)': {1: '[60-80)', 2: '[50-100)', 3: '*'},
    '[70-80)': {1: '[60-80)', 2: '[50-100)', 3: '*'},
    '[80-90)': {1: '[80-100)', 2: '[50-100)', 3: '*'},
    '[90-100)': {1: '[80-100)', 2: '[50-100)', 3: '*'},
}
