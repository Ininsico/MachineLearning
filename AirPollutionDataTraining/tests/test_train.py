import json

from src.predict import parse_args as parse_predict_args
from src.predict import run_prediction
from src.train import parse_args, run_training


def test_training_pipeline_smoke(synthetic_df, tmp_path):
    data_path = tmp_path / "data.csv"
    synthetic_df.to_csv(data_path, index=False)
    out_dir = tmp_path / "results"

    args = parse_args(
        [
            "--data",
            str(data_path),
            "--out",
            str(out_dir),
            "--folds",
            "3",
            "--models",
            "linear_regression",
            "--test-size",
            "0.25",
            "--seed",
            "1",
        ]
    )
    metrics = run_training(args)

    assert metrics["best_model"] == "linear_regression"
    assert metrics["dataset"]["train_rows"] > 0
    assert metrics["dataset"]["test_rows"] > 0
    assert metrics["test_metrics"]["rmse"] >= 0.0

    metrics_path = out_dir / "metrics.json"
    assert metrics_path.exists()
    stored = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert stored["best_model"] == "linear_regression"

    bundle_path = out_dir / "models" / "best_model.joblib"
    assert bundle_path.exists()
    assert (out_dir / "predictions_test.csv").exists()
    assert (out_dir / "figures" / "model_comparison.png").exists()

    prediction_args = parse_predict_args(
        [
            "--model",
            str(bundle_path),
            "--input",
            str(data_path),
            "--output",
            str(out_dir / "predictions.csv"),
        ]
    )
    predictions = run_prediction(prediction_args)
    assert "predicted_AQI" in predictions.columns
    assert len(predictions) == len(synthetic_df)
