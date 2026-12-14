"""NumPy array creation and broadcasting demo.

Shows the common constructors (array, zeros, ones, empty, full, eye,
arange) and the sample 1-D/2-D arrays kept for broadcasting and indexing
practice. Nothing is printed, so the file mostly documents the API.
"""

import numpy as np
# 1-D sample arrays, each of shape (3,).
aq = np.array([1,2,3])
be = np.array([4,5,6])
# Array creation routines: the shape is passed as a tuple.
zeros = np.zeros((3,4))
ones = np.ones((5,4))
empty = np.empty((4,5))
full = np.full((2,3),5)
i = np.eye(3)
range = np.arange(0,10,4)
# 2-D array plus a 1-D array, ready for broadcasting.
a = np.array([[1, 2, 3], [4, 5, 6]])
b = np.array([10, 20, 30])
# Same 2-D data kept for indexing / slicing practice.
arr = np.array([[1, 2, 3], [4, 5, 6]])
