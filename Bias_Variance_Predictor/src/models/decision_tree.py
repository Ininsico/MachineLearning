"""Decision tree estimator wrapper for the bias-variance sweep.

Complexity is controlled by ``max_depth``: depth 1 is a high-bias stump, larger
depths fit the training data ever more closely and add variance.
"""
from sklearn.tree import DecisionTreeClassifier
from .base_model import BaseModel

class DecisionTreeModel(BaseModel):
    """Single decision tree whose flexibility is set by ``max_depth``."""

    def __init__(self):
        super().__init__(name="Decision Tree")

    def get_model_instance(self, complexity_param: int):
        """Return an unfitted tree with ``max_depth=complexity_param`` (None means unlimited)."""
        return DecisionTreeClassifier(max_depth=complexity_param, random_state=42)
