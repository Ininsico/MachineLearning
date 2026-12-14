"""Random forest wrapper for the bias-variance sweep.

Uses a fixed ensemble of 100 trees and varies only ``max_depth``; averaging over
trees lowers variance compared with a single tree at the same depth.
"""
from sklearn.ensemble import RandomForestClassifier
from .base_model import BaseModel

class RandomForestModel(BaseModel):
    """Bagged tree ensemble whose flexibility is set by ``max_depth``."""

    def __init__(self):
        super().__init__(name="Random Forest")

    def get_model_instance(self, complexity_param: int):
        """Return an unfitted 100-tree forest with ``max_depth=complexity_param``."""
        return RandomForestClassifier(
            max_depth=complexity_param,
            n_estimators=100,
            random_state=42
        )
