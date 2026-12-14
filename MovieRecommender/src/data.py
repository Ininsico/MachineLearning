"""Synthetic movie-rating dataset with latent genre preferences."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "ratings.csv"
TARGET = "rating"
USER_COLUMN = "user_id"
MOVIE_COLUMN = "movie_id"


def load_raw(path=None) -> pd.DataFrame:
    """Generate a reproducible 300-user x 80-movie rating matrix (~65% dense)."""
    if path is not None:
        return pd.read_csv(path)

    rng = np.random.default_rng(11)
    n_users = 300
    n_movies = 80
    n_genres = 5

    user_genre_a = rng.integers(0, n_genres, n_users)
    user_genre_b = (user_genre_a + rng.integers(1, n_genres, n_users)) % n_genres
    movie_genre = rng.integers(0, n_genres, n_movies)
    user_bias = rng.normal(0.0, 0.4, n_users)
    movie_bias = rng.normal(0.0, 0.4, n_movies)

    pairs = np.argwhere(rng.random((n_users, n_movies)) < 0.65)
    users = pairs[:, 0]
    movies = pairs[:, 1]
    matches = (movie_genre[movies] == user_genre_a[users]) | (
        movie_genre[movies] == user_genre_b[users]
    )

    ratings = (
        3.4
        + user_bias[users]
        + movie_bias[movies]
        + np.where(matches, 0.9, -0.5)
        + rng.normal(0.0, 0.55, len(users))
    )
    ratings = np.clip(np.rint(ratings), 1, 5).astype(int)

    return pd.DataFrame(
        {
            USER_COLUMN: users,
            MOVIE_COLUMN: movies,
            TARGET: ratings,
            "genre": movie_genre[movies],
        }
    )
