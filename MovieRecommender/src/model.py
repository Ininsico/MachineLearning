"""Biased matrix factorization trained with SGD."""

import numpy as np
import pandas as pd


class MatrixFactorization:
    """Rating model: global mean + user/item biases + latent factors."""

    def __init__(
        self,
        n_factors: int = 12,
        epochs: int = 20,
        learning_rate: float = 0.01,
        reg: float = 0.05,
        seed: int = 42,
    ):
        self.n_factors = n_factors
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.reg = reg
        self.seed = seed

    def fit(self, ratings: pd.DataFrame) -> "MatrixFactorization":
        users = np.sort(ratings["user_id"].unique())
        items = np.sort(ratings["movie_id"].unique())
        self.user_index_ = {int(user): index for index, user in enumerate(users)}
        self.item_index_ = {int(item): index for index, item in enumerate(items)}
        self.global_mean_ = float(ratings["rating"].mean())

        rng = np.random.default_rng(self.seed)
        self.user_bias_ = np.zeros(len(users))
        self.item_bias_ = np.zeros(len(items))
        self.user_factors_ = rng.normal(0.0, 0.1, (len(users), self.n_factors))
        self.item_factors_ = rng.normal(0.0, 0.1, (len(items), self.n_factors))

        data = ratings[["user_id", "movie_id", "rating"]].to_numpy(dtype=float)
        history = []
        for _ in range(self.epochs):
            order = rng.permutation(len(data))
            for index in order:
                user_raw, item_raw, rating = data[index]
                user = self.user_index_[int(user_raw)]
                item = self.item_index_[int(item_raw)]

                prediction = (
                    self.global_mean_
                    + self.user_bias_[user]
                    + self.item_bias_[item]
                    + float(self.user_factors_[user] @ self.item_factors_[item])
                )
                error = rating - prediction

                self.user_bias_[user] += self.learning_rate * (
                    error - self.reg * self.user_bias_[user]
                )
                self.item_bias_[item] += self.learning_rate * (
                    error - self.reg * self.item_bias_[item]
                )
                user_vector = self.user_factors_[user].copy()
                self.user_factors_[user] += self.learning_rate * (
                    error * self.item_factors_[item] - self.reg * self.user_factors_[user]
                )
                self.item_factors_[item] += self.learning_rate * (
                    error * user_vector - self.reg * self.item_factors_[item]
                )
            history.append(self._train_rmse(ratings))

        self.history_ = history
        return self

    def _score(self, user_id, movie_id) -> float:
        user = self.user_index_.get(int(user_id))
        item = self.item_index_.get(int(movie_id))
        if user is None or item is None:
            return self.global_mean_
        return (
            self.global_mean_
            + self.user_bias_[user]
            + self.item_bias_[item]
            + float(self.user_factors_[user] @ self.item_factors_[item])
        )

    def predict(self, pairs) -> np.ndarray:
        if isinstance(pairs, pd.DataFrame):
            pairs = pairs[["user_id", "movie_id"]].to_numpy()
        scores = [self._score(user, item) for user, item in pairs]
        return np.clip(scores, 1.0, 5.0)

    def _train_rmse(self, ratings: pd.DataFrame) -> float:
        predictions = self.predict(ratings)
        errors = ratings["rating"].to_numpy(dtype=float) - predictions
        return float(np.sqrt(np.mean(errors**2)))
