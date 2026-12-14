"""K-nearest-neighbours wrapper for the bias-variance sweep.

Complexity is inverted relative to the tree models: a small ``k`` means a very
flexible (low-bias, high-variance) model, a large ``k`` a smooth high-bias one.
"""
from sklearn.neighbors import KNeighborsClassifier
from .base_model import BaseModel

class KNNModel(BaseModel):
    """KNN classifier whose flexibility is set by the number of neighbours ``k``."""

    def __init__(self):
        super().__init__(name="K-Nearest Neighbors")

    def get_model_instance(self, complexity_param: int):
        """Return an unfitted KNN with ``n_neighbors=max(1, complexity_param)``.

        The lower clamp keeps sklearn from rejecting ``k=0``.
        """
        k = max(1, complexity_param)
        return KNeighborsClassifier(n_neighbors=k)
