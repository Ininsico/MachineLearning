# Data

The rating dataset is synthetic and generated deterministically by `src/data.py` (`numpy.random.default_rng(11)`): 300 users, 80 movies, 5 latent genres, and ~65% rating density. Ratings include per-user and per-movie biases, genre affinity, and Gaussian noise, then are clipped to the 1-5 star range. No external download or real user data is used.
