"""Model registry for the bias-variance analysis.

Maps a readable name to a complexity parameter that monotonically increases
model flexibility, so the shared ``BaseModel.compute_bias_variance`` loop can
sweep the under- to over-fitting regime for any estimator.
"""
# models package
