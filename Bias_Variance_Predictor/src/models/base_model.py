"""Abstract base class shared by every model in the bias-variance sweep.

Subclasses only implement ``get_model_instance`` (complexity value -> unfitted
estimator); the base class runs ``mlxtend``'s bias-variance decomposition for
each complexity value and accumulates the loss, bias and variance series.
"""
from abc import ABC, abstractmethod
from mlxtend.evaluate import bias_variance_decomp
from utils.logger import get_logger

logger = get_logger(__name__)

class BaseModel(ABC):
    """Common interface for every estimator used in the sweep.

    Args:
        name: Human-readable model name used in plots and result files.
    """

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def get_model_instance(self, complexity_param: int):
        """Return an unfitted estimator configured for ``complexity_param``.

        Args:
            complexity_param: Model-specific flexibility value (depth, k or C).
        """
        pass
        
    def compute_bias_variance(self, X_train, y_train, X_test, y_test, complexities: list[int]):
        """Decompose the 0-1 test loss into bias and variance for each complexity value.

        Args:
            X_train: Training features.
            y_train: Training labels.
            X_test: Test features used for the decomposition.
            y_test: Test labels.
            complexities: Complexity values fed to ``get_model_instance``; the
                same list is echoed back in the result.

        Returns:
            Dict with ``complexities`` and the aligned ``loss``, ``bias`` and
            ``variance`` lists (expected loss == bias + variance for 0-1 loss).
        """
        results = {
            'complexities': complexities,
            'loss': [],
            'bias': [],
            'variance': []
        }

        for c in complexities:
            model = self.get_model_instance(c)
            # num_rounds controls how many bootstrap resamples approximate the
            # sampling variance; loss is reported on the 0-1 (misclassification) scale.
            avg_expected_loss, avg_bias, avg_var = bias_variance_decomp(
                model, X_train, y_train, X_test, y_test, 
                loss='0-1_loss',
                random_seed=42,
                num_rounds=10
            )
            results['loss'].append(avg_expected_loss)
            results['bias'].append(avg_bias)
            results['variance'].append(avg_var)
            
        return results
