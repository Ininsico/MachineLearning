import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import FEATURE_COLUMNS, build_features, get_target, load_raw


def test_dataset_loads():
    frame = load_raw()
    assert len(frame) == 1797
    assert set(FEATURE_COLUMNS) <= set(frame.columns)


def test_features_are_numeric_and_complete():
    features = build_features(load_raw())
    assert features.shape[1] == 64
    assert features.select_dtypes(include="number").shape[1] == 64
    assert not features.isna().any().any()


def test_pca_projection_shape_and_variance():
    features = build_features(load_raw()).head(300)
    scaled = StandardScaler().fit_transform(features)
    pca = PCA(n_components=10, random_state=0).fit(scaled)
    transformed = pca.transform(scaled)
    assert transformed.shape == (300, 10)
    assert 0.0 < pca.explained_variance_ratio_.sum() <= 1.0


def test_more_components_reduce_reconstruction_error():
    features = build_features(load_raw()).head(300)
    scaled = StandardScaler().fit_transform(features)
    small = PCA(n_components=2, random_state=0).fit(scaled)
    large = PCA(n_components=20, random_state=0).fit(scaled)
    small_error = np.mean((scaled - small.inverse_transform(small.transform(scaled))) ** 2)
    large_error = np.mean((scaled - large.inverse_transform(large.transform(scaled))) ** 2)
    assert large_error < small_error


def test_downstream_pipeline_learns():
    features = build_features(load_raw()).head(300)
    target = get_target(load_raw()).head(300)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=10, random_state=0)),
            ("model", LogisticRegression(max_iter=2000)),
        ]
    )
    pipeline.fit(features, target)
    assert pipeline.predict(features).shape == (300,)
