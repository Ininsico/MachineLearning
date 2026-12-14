"""Matplotlib rendering of the bias-variance tradeoff curves.

Draws expected loss, bias and variance against model complexity on one axis and
marks the complexity value that minimises the expected loss.
"""
import matplotlib.pyplot as plt
import numpy as np

def create_bias_variance_plot(results, model_name, x_title="Model Complexity"):
    """Build the bias-variance tradeoff figure for one model.

    Args:
        results: Dict with ``complexities`` plus aligned ``loss``, ``bias`` and
            ``variance`` lists, as returned by ``BaseModel.compute_bias_variance``.
        model_name: Name shown in the title and legend context.
        x_title: Axis label describing the complexity parameter.

    Returns:
        The matplotlib ``Figure`` (not closed; the caller decides whether to
        save or display it).
    """
    complexities = results['complexities']
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(complexities, results['loss'], 'o-', color='black', linewidth=2.5,
            markersize=8, label='Expected Loss (Total Error)')
    ax.plot(complexities, results['bias'], 's--', color='blue', linewidth=2,
            markersize=8, label='Bias')
    ax.plot(complexities, results['variance'], '^-.', color='red', linewidth=2,
            markersize=8, label='Variance')

    # Mark the complexity with the lowest expected loss: that is where bias and
    # variance balance best for this estimator.
    min_loss_idx = int(np.argmin(results['loss']))
    optimal_complexity = complexities[min_loss_idx]
    ax.axvline(x=optimal_complexity, color='green', linestyle='--', linewidth=2,
               label=f'Optimal Complexity = {optimal_complexity}')

    ax.set_xlabel(x_title, fontsize=12)
    ax.set_ylabel('Error', fontsize=12)
    ax.set_title(f'Bias-Variance Tradeoff: {model_name} on Breast Cancer Wisconsin',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)

    # Logistic regression sweeps C over several orders of magnitude, so a
    # logarithmic x-axis keeps those points readable. Float values imply that.
    if isinstance(complexities[0], float):
        ax.set_xscale('log')

    plt.tight_layout()
    return fig
