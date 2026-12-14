"""BERT-style embedding tier of the log-classification pipeline.

Encodes a log message with the all-MiniLM-L6-v2 sentence-transformer and
classifies that embedding with a scikit-learn model trained offline and stored
in models/log_classifier.joblib. Messages whose best class probability is below
0.5 are reported as "Unclassified" instead of forcing a label.

Both models are loaded at import time (the joblib file is resolved relative to
the working directory), so importing this module is relatively expensive and
needs the models/ directory present. Runnable standalone with
"python processor_bert.py".
"""
import joblib
from sentence_transformers import SentenceTransformer

# Loaded once at import time and reused for every message; the classifier
# below is a small joblib file.
model_embedding = SentenceTransformer('all-MiniLM-L6-v2')  # Lightweight embedding model
model_classification = joblib.load("models/log_classifier.joblib")


def classify_with_bert(log_message):
    """Return the predicted label for log_message, or "Unclassified" when the best
    class probability is below 0.5.
    """
    embeddings = model_embedding.encode([log_message])
    # predict_proba gives the per-class probabilities needed for the confidence check.
    probabilities = model_classification.predict_proba(embeddings)[0]
    # Low-confidence predictions are reported as Unclassified rather than guessed.
    if max(probabilities) < 0.5:
        return "Unclassified"
    predicted_label = model_classification.predict(embeddings)[0]
    
    return predicted_label


if __name__ == "__main__":
    logs = [
        "alpha.osapi_compute.wsgi.server - 12.10.11.1 - API returned 404 not found error",
        "GET /v2/3454/servers/detail HTTP/1.1 RCODE   404 len: 1583 time: 0.1878400",
        "System crashed due to drivers errors when restarting the server",
        "Hey bro, chill ya!",
        "Multiple login failures occurred on user 6454 account",
        "Server A790 was restarted unexpectedly during the process of data transfer"
    ]
    for log in logs:
        label = classify_with_bert(log)
        print(log, "->", label)
