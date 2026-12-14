from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import FEATURE_COLUMNS, build_features, load_raw


def test_dataset_loads():
    frame = load_raw()
    assert len(frame) >= 200
    assert set(FEATURE_COLUMNS) <= set(frame.columns)


def test_features_are_numeric_and_complete():
    features = build_features(load_raw())
    assert not features.empty
    assert features.select_dtypes(include="number").shape[1] == features.shape[1]
    assert not features.isna().any().any()


def test_kmeans_clusters_produce_valid_silhouette():
    features = build_features(load_raw()).head(60)
    scaled = StandardScaler().fit_transform(features)
    model = KMeans(n_clusters=4, n_init=10, random_state=0).fit(scaled)
    assert len(set(model.labels_)) == 4
    assert -1.0 <= silhouette_score(scaled, model.labels_) <= 1.0
