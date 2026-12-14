"""Lab 3: acquiring a CSV served over local HTTP.

Reads neo.csv from a localhost web server and prints a short profile of
the resulting dataframe.
"""

import pandas as pd

# Served by a local HTTP server started in the folder holding neo.csv.
data_py = pd.read_csv("http://localhost:8000/neo.csv")

print(data_py.head(10))
print(data_py.shape)
print(list(data_py.columns))
print(data_py.isnull().sum())