"""
Shared preprocessing classes for the Housing Price Prediction pipeline.

Import this module wherever the trained pipeline is used (training or inference)
so that joblib can deserialize the custom BinaryMapper transformer correctly.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class BinaryMapper(BaseEstimator, TransformerMixin):
    """
    Maps yes/no string columns to 1/0 integers.

    Compatible with sklearn's ColumnTransformer. Must be importable
    from the same module path at both serialization and deserialization time.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return (X == 'yes').astype(int).values
