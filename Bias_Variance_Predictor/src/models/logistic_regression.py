"""Logistic regression wrapper for the bias-variance sweep.

Complexity is controlled by the inverse regularisation strength ``C``: small
``C`` heavily shrinks the coefficients (high bias), large ``C`` lets the model
fit the training set closely (higher variance).
"""
from sklearn.linear_model import LogisticRegression
from .base_model import BaseModel

class LogisticRegressionModel(BaseModel):
    """L2-regularised linear classifier whose flexibility is set by ``C``."""

    def __init__(self):
        super().__init__(name="Logistic Regression")

    def get_model_instance(self, complexity_param: int):
        """Return an unfitted logistic regression with ``C=complexity_param``.

        ``liblinear`` is used because it handles the small binary dataset well
        without scaling warnings; ``max_iter`` is raised to ensure convergence.
        """
        return LogisticRegression(C=complexity_param, solver='liblinear', max_iter=5000, random_state=42)
