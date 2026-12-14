# MachineLearning

A collection of standalone machine-learning projects. Each subfolder is an
independent project with its own code, README, and `requirements.txt` where
applicable.

## Projects

| Project | Description | Status |
| --- | --- | --- |
| `AirPollutionDataTraining` | AQI regression benchmark (5 models, 5-fold CV, CLI train/predict, tests) | Keep |
| `ANOMOLY_DETECTION_FOR_IOT` | IoT anomaly detection (GAN + MLP) with evaluation | Keep |
| `Bias_Variance_Predictor` | Streamlit bias/variance decomposition demo | Keep |
| `ECommereceFraudDetection` | E-commerce fraud detection (LR/RF/SVM) + EDA | Keep (reference project) |
| `Language` | Experimental custom LLM / transformer research | Keep / document |
| `Libraries` | Library learning snippets (numpy/pandas/sklearn/...) | Keep / study folder |
| `LogClassificationSystem` | Hybrid log classifier (regex/BERT/LLM) + API | Keep |

## Mini ML and RL projects

Twenty-five self-contained projects with the same layout: validated data
loading, a real model benchmark, saved model bundles or policies, prediction or
play CLIs, tests, and a project-specific README. Each runs with
`python -m src.train` from its folder.

| Project | Task | Best model | Headline result |
| --- | --- | --- | --- |
| `IrisSpeciesClassifier` | 3-class classification | Logistic regression | 0.958 CV macro F1 |
| `BreastCancerDiagnosis` | Binary classification | Logistic regression | 0.974 hold-out accuracy, 0.995 ROC AUC |
| `DiabetesProgression` | Regression | Ridge | 0.454 hold-out R² |
| `DigitsRecognizer` | 10-class classification | Hist gradient boosting | 0.961 hold-out accuracy |
| `CaliforniaHousingPrices` | Regression | Hist gradient boosting | 0.846 hold-out R² |
| `TitanicSurvival` | Binary classification | Hist gradient boosting | 0.821 hold-out accuracy |
| `HeartDiseaseRisk` | Binary classification | Logistic regression | 0.833 hold-out accuracy, 0.950 ROC AUC |
| `WineQualityRating` | Regression | Random forest | 0.524 hold-out R² |
| `PalmerPenguinsClassifier` | 3-class classification | Logistic regression | 0.985 hold-out accuracy |
| `CreditCardFraudDetection` | Imbalanced classification | Random forest | 0.919 ROC AUC, 0.396 average precision |
| `CustomerSegmentation` | KMeans clustering | k = 5 | 0.555 silhouette |
| `SmsSpamDetector` | Text classification | Linear SVC | 0.928 hold-out spam F1 |
| `SensorAnomalyDetection` | Anomaly detection | Isolation Forest | 0.929 F1, 0.999 ROC AUC |
| `AirPassengersForecast` | Time-series regression | Ridge | RMSE 19.9 vs 50.0 seasonal naive |
| `MovieRecommender` | Matrix factorization | Biased MF (SGD) | RMSE 0.717 vs 1.040 baseline |
| `WineTypeClassifier` | 3-class classification | Random forest | 0.979 CV macro F1 |
| `BikeSharingDemand` | Regression | Hist gradient boosting | 0.894 hold-out R² |
| `StudentPerformance` | Regression | Random forest | 0.199 hold-out R² |
| `PulsarStarDetection` | Imbalanced classification | Random forest | 0.934 hold-out macro F1, 0.970 ROC AUC |
| `DigitsPCA` | Dimensionality reduction | PCA (40 components) | 95.1% variance, 0.968 CV accuracy |
| `GridWorldQLearning` | Tabular RL | Q-learning | 100% success, optimal 10-step route |
| `CliffWalkingSARSA` | On/off-policy RL | SARSA and Q-learning | Q-learning -13 optimal, SARSA -17 safe |
| `MultiArmedBandit` | Bandit algorithms | Thompson sampling | 58.2 regret vs 70.5 / 152.3 |
| `TicTacToeQLearning` | Self-play RL | Tabular Q-learning | 99.0% wins vs random |
| `BlackjackMonteCarlo` | Monte Carlo control | Every-visit MC | -0.048 mean reward per hand |

## Removed during cleanup

`AntiMatter`, `BrainTumorDetection`, `GPT-OSS80B`, `ResumeAnalyzerAi`,
`Velocity`, `XLR8`, `VoiceCloner`, `NanoGpt`, `ImageProcessor`,
`OBJECTDETECTION`, `ProductConusmptionAI`, `eman`, `Extension`,
`clothdetection`, `facedetection`, `SimpleImageRecognitionNeuralNetwork`,
`MedicalAI`, `Edge`. History was reset to a single clean commit — all garbage
projects, committed secrets, and PHI were removed in the process.

## Notes

- Secrets (MongoDB URI, HuggingFace / Kaggle tokens) are loaded from
  environment variables — never hardcode credentials. If you see a leaked
  token anywhere, rotate it immediately.
- Large artifacts, models, datasets, caches, and `.env` files are gitignored.
