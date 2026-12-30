"""Lead-time data validation, training and evaluation for Nassau Candy.

Important: the source CSV currently contains shipping lags between 904 and 1642 days.
Those values are not silently rewritten or clipped. The app filters records against a
visible, configurable plausibility threshold and disables forecasting when too few
valid rows remain.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "nassau_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
FEATURES = ["Ship Mode", "Region", "Division"]
DATE_FORMAT = "%d-%m-%Y"


def prepare_lead_time_data(source: pd.DataFrame, max_lead_days: int = 90):
    """Calculate lead time and return valid rows plus transparent quality diagnostics."""
    required = FEATURES + ["Order Date", "Ship Date"]
    missing = [column for column in required if column not in source.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))

    frame = source.copy()
    frame["_order_date"] = pd.to_datetime(
        frame["Order Date"].astype(str).str.strip(),
        format=DATE_FORMAT,
        errors="coerce",
    )
    frame["_ship_date"] = pd.to_datetime(
        frame["Ship Date"].astype(str).str.strip(),
        format=DATE_FORMAT,
        errors="coerce",
    )
    frame["Lead Time"] = (frame["_ship_date"] - frame["_order_date"]).dt.days

    parse_invalid = frame["_order_date"].isna() | frame["_ship_date"].isna()
    negative = frame["Lead Time"].notna() & (frame["Lead Time"] < 0)
    over_limit = frame["Lead Time"].notna() & (frame["Lead Time"] > max_lead_days)
    within_limit = (
        frame["Lead Time"].notna()
        & (frame["Lead Time"] >= 0)
        & (frame["Lead Time"] <= max_lead_days)
        & frame[FEATURES].notna().all(axis=1)
    )
    valid = frame.loc[within_limit].copy()

    observed = frame.loc[frame["Lead Time"].notna(), "Lead Time"]
    diagnostics = {
        "total_rows": int(len(frame)),
        "valid_rows": int(within_limit.sum()),
        "invalid_date_rows": int(parse_invalid.sum()),
        "negative_lead_rows": int(negative.sum()),
        "over_threshold_rows": int(over_limit.sum()),
        "max_lead_days": int(max_lead_days),
        "observed_min_days": float(observed.min()) if len(observed) else None,
        "observed_median_days": float(observed.median()) if len(observed) else None,
        "observed_max_days": float(observed.max()) if len(observed) else None,
    }
    return valid, diagnostics


def build_model():
    """One-hot encode categories; tree models do not require numeric scaling."""
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                FEATURES,
            )
        ],
        remainder="drop",
    )
    estimator = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(
        [
            ("preprocess", preprocessing),
            ("model", estimator),
        ]
    )


def train_and_evaluate(valid_rows: pd.DataFrame):
    """Evaluate with grouped out-of-fold predictions, then fit on all valid rows."""
    if len(valid_rows) < 10:
        raise ValueError(
            f"Only {len(valid_rows)} valid rows remain. At least 10 are required to train."
        )

    X = valid_rows[FEATURES].copy()
    for column in FEATURES:
        X[column] = X[column].fillna("Unknown").astype(str)
    y = valid_rows["Lead Time"].astype(float).to_numpy()

    # Keep line items from the same order in the same fold to reduce leakage.
    if "Order ID" in valid_rows.columns:
        groups = valid_rows["Order ID"].copy()
        missing_groups = groups.isna()
        groups.loc[missing_groups] = valid_rows.index[missing_groups].astype(str)
        groups = groups.astype(str)
        n_groups = int(groups.nunique())
        if n_groups >= 5:
            cv = GroupKFold(n_splits=5)
            rf_oof = cross_val_predict(build_model(), X, y, cv=cv, groups=groups)
            baseline_oof = cross_val_predict(
                DummyRegressor(strategy="median"), X, y, cv=cv, groups=groups
            )
            validation_method = "5-fold GroupKFold (grouped by Order ID)"
        else:
            cv = KFold(n_splits=5, shuffle=True, random_state=42)
            rf_oof = cross_val_predict(build_model(), X, y, cv=cv)
            baseline_oof = cross_val_predict(
                DummyRegressor(strategy="median"), X, y, cv=cv
            )
            validation_method = "5-fold shuffled cross-validation"
    else:
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
        rf_oof = cross_val_predict(build_model(), X, y, cv=cv)
        baseline_oof = cross_val_predict(
            DummyRegressor(strategy="median"), X, y, cv=cv
        )
        validation_method = "5-fold shuffled cross-validation"

    def metrics(actual, predicted):
        return {
            "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)),
        }

    rf_metrics = metrics(y, rf_oof)
    baseline_metrics = metrics(y, baseline_oof)

    final_model = build_model()
    final_model.fit(X, y)

    feature_names = final_model.named_steps["preprocess"].get_feature_names_out()
    importances = final_model.named_steps["model"].feature_importances_
    feature_importance = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(12)
    )
    result = {
        "random_forest": rf_metrics,
        "baseline": baseline_metrics,
        "validation_method": validation_method,
        "n_valid_rows": int(len(valid_rows)),
        "rf_beats_baseline": bool(rf_metrics["mae"] < baseline_metrics["mae"]),
    }
    return final_model, result, feature_importance


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    source = pd.read_csv(DATA_PATH)
    valid_rows, diagnostics = prepare_lead_time_data(source, max_lead_days=90)
    print("Lead-time data quality:")
    print(json.dumps(diagnostics, indent=2))

    if len(valid_rows) < 10:
        raise SystemExit(
            "Training stopped: fewer than 10 records have a lead time between 0 and 90 days. "
            "Correct the source Order Date / Ship Date values before training. "
            "No dates were modified automatically."
        )

    model, metrics, feature_importance = train_and_evaluate(valid_rows)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "lead_time_pipeline.joblib")
    (MODEL_DIR / "model_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    feature_importance.to_csv(MODEL_DIR / "feature_importance.csv", index=False)

    print("\nCross-validated model performance:")
    print(json.dumps(metrics, indent=2))
    print("\nTop feature importances:")
    print(feature_importance.to_string(index=False))
    print("\nModel files saved in:", MODEL_DIR)


if __name__ == "__main__":
    main()
