import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.reference_data import SHIP_MODE_TRANSIT_MILES_PER_DAY

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "lead_time_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

CATEGORICAL_FEATURES = [
    "Ship Mode",
    "Region",
    "Division",
    "Product Name",
    "Current Factory",
]
NUMERIC_FEATURES = [
    "Units",
    "Order Month",
    "Order Quarter",
    "Order DayOfWeek",
    "Distance Miles",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "Lead Time Days"


def _build_pipelines():
    ohe_pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    ord_pre = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    return {
        "Ridge Regression": Pipeline([("pre", ohe_pre), ("model", Ridge(alpha=1.0))]),
        "Random Forest": Pipeline(
            [
                ("pre", ohe_pre),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=120, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("pre", ord_pre),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=150, max_depth=6, learning_rate=0.06, random_state=42
                    ),
                ),
            ]
        ),
    }


def _extract_feature_importance(best_name, pipeline):
    if best_name == "Random Forest":
        names = list(pipeline.named_steps["pre"].get_feature_names_out())
        vals = pipeline.named_steps["model"].feature_importances_
    elif best_name == "Ridge Regression":
        names = list(pipeline.named_steps["pre"].get_feature_names_out())
        vals = np.abs(pipeline.named_steps["model"].coef_)
    else:
        return []

    grouped = {}
    for name, val in zip(names, vals):
        clean = name.replace("cat__", "").replace("num__", "")
        base = clean.split("_")[0] if "_" in clean else clean
        grouped[base] = grouped.get(base, 0.0) + float(val)

    total = sum(grouped.values()) or 1.0
    items = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    return [{"feature": k, "importance": round(v / total * 100.0, 2)} for k, v in items]


def train_and_save_models(df: pd.DataFrame, save_to_disk: bool = True) -> dict:
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results = {}
    fitted = {}
    for name, pipe in _build_pipelines().items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        results[name] = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4),
        }
        fitted[name] = pipe

    best_name = min(results, key=lambda n: results[n]["mae"])
    best_model = fitted[best_name]

    rf_imp = _extract_feature_importance("Random Forest", fitted["Random Forest"])
    payload = {
        "best_model": best_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "target": TARGET_COLUMN,
        "models": results,
        "feature_importance_rf": rf_imp,
        "distance_lead_corr": round(float(df["Distance Miles"].corr(df[TARGET_COLUMN])), 4),
        "note": (
            "Historical lead time is primarily driven by Ship Mode; cross-factory "
            "simulations combine the trained model with a distance-based transit adjustment."
        ),
    }

    if save_to_disk:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(payload, indent=2))
    else:
        payload["_fitted_model"] = best_model

    return payload


def load_model_and_metrics():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        return None, None
    try:
        model = joblib.load(MODEL_PATH)
        metrics = json.loads(METRICS_PATH.read_text())
        return model, metrics
    except Exception:
        return None, None


def predict_scenario_lead_time(model, df: pd.DataFrame, target_factories: pd.Series) -> np.ndarray:
    if df.empty:
        return np.array([], dtype=float)

    current_dist = df["Distance Miles"].values
    target_dist = np.array(
        [df[f"Dist_{f}"].values[i] for i, f in enumerate(target_factories)],
        dtype=float,
    )

    if model is not None:
        X = df[FEATURE_COLUMNS].copy()
        X["Distance Miles"] = target_dist
        X["Current Factory"] = target_factories.values
        base_pred = model.predict(X)
    else:
        base_pred = df["Lead Time Days"].astype(float).values

    speed = df["Ship Mode"].map(SHIP_MODE_TRANSIT_MILES_PER_DAY).fillna(450.0).values
    transit_delta = (target_dist - current_dist) / speed
    adjusted = np.maximum(0.0, base_pred + transit_delta)
    return adjusted
