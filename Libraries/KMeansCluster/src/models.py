"""Next-semester performance prediction model.

Pairing every semester with the one that follows it turns the aggregated
history table into a supervised regression problem; a standardised Ridge
regression predicts the next semester's average marks.
"""

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from src.config import RANDOM_STATE, N_ESTIMATORS, N_CLUSTERS

class PerformancePredictor:
    """Predict a student's next-semester average marks from the current semester."""
    def __init__(self):
        """Create an untrained Ridge model (alpha=5.0) and a feature scaler."""
        self.model = Ridge(alpha=5.0)
        self.scaler = StandardScaler()
    
    def prepare_training_data(self, sem_df):
        """Build the supervised (features, targets) arrays from the semester table.

        For every student each semester is paired with the following one: the
        earlier semester's aggregates are the features and the later semester's
        average marks is the target. The last semester of each student only serves
        as a target, so it produces no sample of its own.
        """
        features, targets = [], []
        for student in sem_df['student_id'].unique():
            history = sem_df[sem_df['student_id'] == student]
            # Sliding window of two consecutive semesters (current -> next).
            for i in range(len(history) - 1):
                curr = history.iloc[i]
                nxt = history.iloc[i+1]
                # Added Cumulative GPA as a stabilizing feature
                features.append([
                    curr['avg_marks'], 
                    curr['gpa'], 
                    curr['cum_gpa'],
                    curr['gpa_change'],
                    curr['prog_ratio'],
                    curr['total_credits'], 
                    curr['retakes'], 
                    nxt['semester']
                ])
                targets.append(nxt['avg_marks'])
        return np.array(features), np.array(targets)

    def train(self, X, y):
        """Fit the feature scaler and the Ridge model on the training data."""
        # Scaler statistics come from the training data only.
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)

    def evaluate(self, X, y):
        """Return R2, MAE and a 10%-tolerance accuracy score.

        Accuracy is the share of predictions that land within 10% of the true
        value, expressed in percent. The scaler fitted during train() is reused so
        the evaluation data is transformed with the training statistics.
        """
        from sklearn.metrics import mean_absolute_error, r2_score
        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        return {
            "r2": r2_score(y, y_pred),
            "mae": mean_absolute_error(y, y_pred),
            "accuracy": np.mean(np.abs((y - y_pred) / y) < 0.1) * 100
        }
