from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student_scores.csv"
MODEL_PATH = ROOT / "artifacts" / "linear_regression.joblib"
FEATURES = ["hours_studied", "attendance", "assignments_completed", "previous_score"]
TARGET = "exam_score"


def generate_data(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = rng.uniform(0, 20, n_samples)
    attendance = rng.uniform(50, 100, n_samples)
    assignments = rng.integers(0, 11, n_samples)
    previous = rng.uniform(0, 10, n_samples)
    noise = rng.normal(0, 0.55, n_samples)
    exam = np.clip(0.12 * hours + 0.025 * attendance + 0.18 * assignments + 0.42 * previous - 2.0 + noise, 0, 10)
    df = pd.DataFrame({
        "hours_studied": hours.round(2),
        "attendance": attendance.round(2),
        "assignments_completed": assignments,
        "previous_score": previous.round(2),
        "exam_score": exam.round(2),
    })
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def main() -> None:
    df = generate_data()
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=42)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression()),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "mae": round(float(mean_absolute_error(y_test, pred)), 4),
        "rmse": round(float(mean_squared_error(y_test, pred) ** 0.5), 4),
        "r2": round(float(r2_score(y_test, pred)), 4),
    }
    artifact = {
        "model": model,
        "feature_names": FEATURES,
        "target_name": TARGET,
        "metrics": metrics,
        "sklearn_version": sklearn.__version__,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH, compress=3)
    print(f"Đã tạo {DATA_PATH} và lưu mô hình {MODEL_PATH}")
    print(metrics)


if __name__ == "__main__":
    main()