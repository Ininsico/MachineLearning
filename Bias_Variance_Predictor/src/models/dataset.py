"""Loader for the Breast Cancer Wisconsin dataset used by every experiment.

Wraps ``sklearn.datasets.load_breast_cancer`` and returns one fixed, stratified
70/30 split so all four models are trained and scored on identical data.
"""
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

class BreastCancerDataset:
    """Provides the shared train/test split of the Breast Cancer dataset."""

    @staticmethod
    @st.cache_data(show_spinner="Loading Breast Cancer dataset...")
    def get_data():
        """Return the cached ``(X_train, X_test, y_train, y_test)`` split.

        The split uses ``test_size=0.3``, ``random_state=42`` and ``stratify=y``,
        which keeps the malignant/benign ratio identical in both parts.

        Returns:
            Tuple of two feature matrices (569 x 30 total) and two label vectors.

        Notes:
            ``st.cache_data`` memoises the result so repeated calls during
            Streamlit reruns (or per model run) reuse the same split.
        """
        data = load_breast_cancer()
        X, y = data.data, data.target
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        return X_train, X_test, y_train, y_test
