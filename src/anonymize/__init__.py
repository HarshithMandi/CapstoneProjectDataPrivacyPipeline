"""Anonymization module (k-anonymity)."""
from .mondrian import MondrianPartitioner, anonymize_dataset

__all__ = ['MondrianPartitioner', 'anonymize_dataset']
