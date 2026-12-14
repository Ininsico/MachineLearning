# Data

The dataset is synthetic and generated deterministically by `src/data.py` (`numpy.random.default_rng(7)`): 5,000 hourly readings of temperature, pressure, and vibration, with ~3% anomalies injected as shifted temperature/pressure and vibration spikes. No external download is required; the generated stream is not committed.
