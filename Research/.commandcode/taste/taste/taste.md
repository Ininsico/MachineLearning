# Taste
- Requires machine-learning pipelines to be fully reproducible: fixed random seeds, logged/tunable hyperparameters (e.g. via a config file), and clear staged console output. Confidence: 0.7
- Wants deliverables to document their own data sources and accessions, preprocessing parameters, model architecture, hyperparameters, cross-validation and validation results (e.g. in a README). Confidence: 0.6
- Values honest, caveat-explicit reporting: expects an explicit limitations section and honest comparison of predicted vs. observed results rather than optimistic framing (label noise, batch effects, compositional-data caveats, small-n generalization limits). Confidence: 0.65
- Chooses model architecture to match the data structure and rejects unjustified complexity — e.g. excludes CNN/LSTM/Transformer for static, non-sequential/non-image (tabular snapshot) data. Confidence: 0.6
- Builds research-grade/"thesis-quality" pipelines that include model comparison against baselines (e.g. Random Forest, XGBoost, logistic regression) and saved artifacts (trained model, scaler, feature names, plots, metrics). Confidence: 0.55
- Wants available hardware accelerators (e.g. a local CUDA GPU) put to use rather than left idle, and expects the choice to be justified/measured (benchmarked) rather than applied blindly. Confidence: 0.55
- When the CPU is under strain, explicitly directs the workload to the GPU to avoid overloading the CPU / risking OOM — accepting a slower GPU path if it keeps CPU and memory pressure down. Confidence: 0.6
ified/measured (benchmarked) rather than applied blindly when it isn't actually faster. Confidence: 0.5
- Wants finished work committed and pushed to GitHub (remote repo) as the closing step of a task, rather than leaving it local. Confidence: 0.5
