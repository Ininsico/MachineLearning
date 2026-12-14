"""Lab 3: acquiring the near-Earth-object dataset.

Reads spaceexploration/data/neo.csv with pandas and prints the first and
last rows, the column names and the shape of the frame.
"""

from pathlib import Path

import pandas as pd

filepath = Path(__file__).resolve().parents[3] / "spaceexploration" / "data" / "neo.csv"
data = pd.read_csv(filepath)

print(data.head())
print(data.tail())
print(data.columns)
print(data.shape)