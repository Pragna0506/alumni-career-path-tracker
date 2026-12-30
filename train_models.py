"""Train all Career Intelligence Platform models using the project's CSV datasets.

Run from the project root:
    python train_models.py

The script saves sklearn Pipelines (preprocessing + estimator) into models/.
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data3"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

EDU_PATH = DATA_DIR / "education_career_success.csv"
PLACEMENT_PATH = DATA_DIR / "job_placement.csv"

if not EDU_PATH.exists() or not PLACEMENT_PATH.exists():
    raise FileNotFoundError(
        "Required datasets were not found. Expected data3/education_career_success.csv "
        "and data3/job_placement.csv."
    )

education = pd.read_csv(EDU_PATH)
placement = pd.read_csv(PLACEMENT_PATH)

# Predictors deliberately exclude each model's target column.
model_specs = {
    "salary_model": {
        "data": education,
        "target": "Starting_Salary",
        "features": [
            "Age", "Gender", "High_School_GPA", "SAT_Score", "University_GPA",
            "Field_of_Study", "Internships_Completed", "Projects_Completed",
            "Certifications", "Soft_Skills_Score", "Networking_Score",
            "Job_Offers", "Current_Job_Level", "Work_Life_Balance",
        ],
        "kind": "regression",
    },
    "promotion_model": {
        "data": education,
        "target": "Years_to_Promotion",
        "features": [
            "Age", "Gender", "University_GPA", "Field_of_Study",
            "Internships_Completed", "Projects_Completed", "Certifications",
            "Soft_Skills_Score", "Networking_Score", "Current_Job_Level",
            "Work_Life_Balance", "Starting_Salary",
        ],
        "kind": "regression",
    },
    "satisfaction_model": {
        "data": education,
        "target": "Career_Satisfaction",
        "features": [
            "Age", "Gender", "High_School_GPA", "SAT_Score", "University_GPA",
            "Field_of_Study", "Internships_Completed", "Projects_Completed",
            "Certifications", "Soft_Skills_Score", "Networking_Score",
            "Job_Offers", "Current_Job_Level", "Work_Life_Balance",
            "Starting_Salary",
        ],
        "kind": "regression",
    },
    "placement_model": {
        "data": placement,
        "target": "placement_status",
        "features": [
            "age", "gender", "degree", "stream", "college_name", "gpa",
            "years_of_experience",
        ],
        "kind": "classification",
    },
}

metrics = {"scikit_learn_version": sklearn.__version__, "models": {}}

for model_name, spec in model_specs.items():
    df = spec["data"].copy()
    target = spec["target"]
    features = spec["features"]
    missing = [c for c in features + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"{model_name}: missing required columns: {missing}")

    # Keep only rows with a known target. Impute missing feature values inside pipeline.
    df = df.dropna(subset=[target])
    X = df[features].copy()
    y = df[target].copy()

    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [c for c in features if c not in numeric_features]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    if spec["kind"] == "regression":
        estimator = RandomForestRegressor(
            n_estimators=300, random_state=42, min_samples_leaf=2, n_jobs=-1
        )
    else:
        estimator = RandomForestClassifier(
            n_estimators=300, random_state=42, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1
        )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
    stratify = y if spec["kind"] == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    if spec["kind"] == "regression":
        model_metrics = {
            "MAE": float(mean_absolute_error(y_test, predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "R2": float(r2_score(y_test, predictions)),
        }
    else:
        model_metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_weighted": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
            "recall_weighted": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
            "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        }

    joblib.dump(pipeline, MODEL_DIR / f"{model_name}.pkl")
    metrics["models"][model_name] = {
        "target": target,
        "features": features,
        "kind": spec["kind"],
        "test_rows": int(len(y_test)),
        **model_metrics,
    }
    print(f"Saved {model_name}.pkl | {model_metrics}")

metrics_path = MODEL_DIR / "model_metrics.json"
metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(f"\nAll models saved to: {MODEL_DIR}")
print(f"Metrics saved to: {metrics_path}")
print(f"Training scikit-learn version: {sklearn.__version__}")
