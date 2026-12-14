"""TF-IDF text-classification pipelines."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def _vectorizer(max_features: int = 20000) -> TfidfVectorizer:
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_features=max_features,
        sublinear_tf=True,
    )


def build_models(seed: int = 42) -> dict:
    return {
        "naive_bayes": Pipeline(
            [("tfidf", _vectorizer()), ("model", MultinomialNB())]
        ),
        "logistic_regression": Pipeline(
            [
                ("tfidf", _vectorizer()),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "linear_svc": Pipeline(
            [
                ("tfidf", _vectorizer()),
                ("model", LinearSVC(class_weight="balanced", random_state=seed)),
            ]
        ),
    }
