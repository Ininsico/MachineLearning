"""Model zoo and optional hyper-parameter tuning."""

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import DEFAULT_CV_FOLDS, DEFAULT_SEED

TUNING_SPACES = {
    "random_forest": {
        "n_estimators": [200, 400, 600],
        "min_samples_leaf": [1, 2, 4],
        "max_features": [1.0, "sqrt"],
    },
    "hist_gradient_boosting": {
        "max_iter": [200, 400, 600],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_leaf_nodes": [15, 31, 63],
    },
    "xgboost": {
        "n_estimators": [300, 500, 700],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [3, 5, 7],
        "subsample": [0.8, 1.0],
    },
}


def build_model_zoo(seed: int = DEFAULT_SEED, names: list[str] | None = None) -> dict:
    """Return the candidate estimators keyed by short names."""
    zoo = {
        "linear_regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "ridge": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=seed,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            random_state=seed,
        ),
        "xgboost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
            verbosity=0,
        ),
    }

    if names is None:
        return zoo

    unknown = [name for name in names if name not in zoo]
    if unknown:
        raise ValueError(
            f"Unknown model(s): {', '.join(unknown)}. "
            f"Available: {', '.join(zoo)}"
        )
    return {name: zoo[name] for name in names}


def tune_model(
    name: str,
    model,
    X,
    y,
    folds: int = DEFAULT_CV_FOLDS,
    seed: int = DEFAULT_SEED,
    n_iter: int = 15,
):
    """Randomized-search tuning for models with a declared search space."""
    space = TUNING_SPACES.get(name)
    if space is None:
        return model

    search = RandomizedSearchCV(
        model,
        param_distributions=space,
        n_iter=n_iter,
        cv=KFold(n_splits=folds, shuffle=True, random_state=seed),
        scoring="neg_root_mean_squared_error",
        random_state=seed,
        n_jobs=-1,
        refit=False,
    )
    search.fit(X, y)
    return search.best_estimator_
