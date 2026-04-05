"""
Tool: monitor_model_drift
---------------------------
Model drift monitoring using:
- Evidently AI open-source (free, pip install evidently)
- numpy / pandas for synthetic reference data (free)

Detects: data drift, prediction drift, feature distribution shift
"""

import logging
import json
from datetime import datetime, timedelta
import random

logger = logging.getLogger(__name__)

# Simulated model registry (replace with MLflow in production)
MODEL_REGISTRY = {
    "expense_classifier": {
        "description": "Classifies expense transactions into categories",
        "features": ["amount", "vendor_frequency", "day_of_week", "hour", "category_encoded"],
        "target": "expense_category",
        "baseline_date": "2024-01-01",
        "last_retrained": "2024-10-15"
    },
    "fraud_detector": {
        "description": "Detects fraudulent expense patterns using LightGBM",
        "features": ["amount", "log_amount", "vendor_age_days", "txn_velocity", "geo_distance"],
        "target": "is_fraud",
        "baseline_date": "2024-01-01",
        "last_retrained": "2024-11-01"
    },
    "readmission_predictor": {
        "description": "30-day patient readmission risk model (healthcare)",
        "features": ["age", "num_diagnoses", "num_procedures", "los_days", "num_medications"],
        "target": "readmitted_30d",
        "baseline_date": "2023-06-01",
        "last_retrained": "2024-09-20"
    }
}


def _generate_synthetic_data(features: list[str], n_samples: int, drift: bool = False):
    """Generate synthetic reference/current data for demo purposes."""
    import numpy as np
    import pandas as pd

    np.random.seed(42 if not drift else 99)
    data = {}

    for feat in features:
        if "amount" in feat or "log" in feat:
            base = np.random.lognormal(mean=8, sigma=1.5, size=n_samples)
            if drift:
                base = base * np.random.uniform(1.5, 2.5)  # Simulate spending spike
        elif "day" in feat or "hour" in feat:
            base = np.random.randint(0, 7 if "day" in feat else 24, size=n_samples).astype(float)
            if drift:
                # Shift toward weekend/off-hours (fraud pattern)
                base = np.clip(base + np.random.randint(3, 6, size=n_samples), 0, 23)
        elif "age" in feat or "los" in feat:
            base = np.random.gamma(shape=2, scale=10, size=n_samples)
            if drift:
                base = base * 1.3
        elif "velocity" in feat or "frequency" in feat:
            base = np.random.poisson(lam=3, size=n_samples).astype(float)
            if drift:
                base = np.random.poisson(lam=8, size=n_samples).astype(float)
        else:
            base = np.random.normal(loc=0, scale=1, size=n_samples)
            if drift:
                base = base + np.random.uniform(1.5, 3.0)

        data[feat] = base

    return pd.DataFrame(data)


def _run_evidently_drift(reference_df, current_df, drift_type: str) -> dict:
    """Run Evidently AI drift detection (free open-source)."""
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset, DataQualityPreset
        from evidently.metrics import (
            ColumnDriftMetric,
            DatasetDriftMetric,
            DatasetMissingValuesMetric
        )

        if drift_type == "data":
            report = Report(metrics=[
                DatasetDriftMetric(),
                DatasetMissingValuesMetric(),
                DataDriftPreset()
            ])
        elif drift_type == "feature":
            report = Report(metrics=[
                DatasetDriftMetric(),
                *[ColumnDriftMetric(column_name=col) for col in reference_df.columns[:5]]
            ])
        else:  # prediction
            report = Report(metrics=[DataDriftPreset()])

        report.run(reference_data=reference_df, current_data=current_df)
        result_dict = report.as_dict()

        # Extract key metrics
        metrics_summary = {}
        for metric in result_dict.get("metrics", []):
            metric_id = metric.get("metric", "")
            result = metric.get("result", {})

            if "DatasetDriftMetric" in metric_id:
                metrics_summary["dataset_drift"] = {
                    "drift_detected": result.get("dataset_drift", False),
                    "drift_share": result.get("share_of_drifted_columns", 0),
                    "drifted_columns": result.get("number_of_drifted_columns", 0),
                    "total_columns": result.get("number_of_columns", 0)
                }
            elif "ColumnDriftMetric" in metric_id:
                col_name = result.get("column_name", "unknown")
                metrics_summary[f"column_{col_name}"] = {
                    "drift_detected": result.get("drift_detected", False),
                    "drift_score": result.get("drift_score", 0),
                    "stattest": result.get("stattest_name", "unknown")
                }

        return {"evidently_metrics": metrics_summary, "method": "evidently_ai"}

    except ImportError:
        logger.warning("Evidently AI not installed. Using statistical fallback.")
        return None
    except Exception as e:
        logger.error(f"Evidently error: {e}")
        return None


def _statistical_drift_fallback(reference_df, current_df) -> dict:
    """
    Simple statistical drift detection without Evidently.
    Uses KS test and mean shift detection (scipy, free).
    """
    try:
        from scipy import stats
        import numpy as np

        results = {}
        drifted_cols = []

        for col in reference_df.columns:
            ref_vals = reference_df[col].dropna().values
            cur_vals = current_df[col].dropna().values

            if len(ref_vals) < 2 or len(cur_vals) < 2:
                continue

            # Kolmogorov-Smirnov test
            ks_stat, p_value = stats.ks_2samp(ref_vals, cur_vals)
            mean_shift = abs(cur_vals.mean() - ref_vals.mean()) / (ref_vals.std() + 1e-9)
            drift_detected = p_value < 0.05 or mean_shift > 0.5

            results[col] = {
                "ks_statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_value), 4),
                "mean_shift_zscore": round(float(mean_shift), 4),
                "drift_detected": drift_detected
            }

            if drift_detected:
                drifted_cols.append(col)

        drift_share = len(drifted_cols) / max(len(reference_df.columns), 1)

        return {
            "method": "ks_test_fallback",
            "dataset_drift": {
                "drift_detected": drift_share > 0.3,
                "drift_share": round(drift_share, 4),
                "drifted_columns": len(drifted_cols),
                "total_columns": len(reference_df.columns)
            },
            "column_details": results,
            "drifted_feature_names": drifted_cols
        }

    except Exception as e:
        return {"method": "error", "error": str(e)}


async def monitor_model_drift(
    model_name: str,
    drift_type: str = "data"
) -> dict:
    """
    Monitor data/prediction/feature drift for a financial ML model.

    Args:
        model_name: Name of the model to check
        drift_type: Type of drift to check ('data', 'prediction', 'feature')

    Returns:
        Drift scores, affected features, and retraining recommendations
    """
    try:
        import numpy as np

        # Look up model info
        model_info = MODEL_REGISTRY.get(model_name)
        if not model_info:
            available = list(MODEL_REGISTRY.keys())
            return {
                "status": "model_not_found",
                "model_searched": model_name,
                "available_models": available,
                "message": f"Model '{model_name}' not found. Available: {available}"
            }

        features = model_info["features"]

        # Generate synthetic reference (baseline) and current (live) data
        # In production: load from your data lake / MLflow artifacts
        reference_df = _generate_synthetic_data(features, n_samples=500, drift=False)

        # Simulate drift: ~60% chance drift is detected
        simulate_drift = random.random() > 0.4
        current_df = _generate_synthetic_data(features, n_samples=200, drift=simulate_drift)

        # Try Evidently AI first
        evidently_result = _run_evidently_drift(reference_df, current_df, drift_type)

        if evidently_result:
            drift_metrics = evidently_result
        else:
            # Fallback to KS test
            drift_metrics = _statistical_drift_fallback(reference_df, current_df)

        # Overall drift assessment
        dataset_drift = drift_metrics.get("dataset_drift") or drift_metrics.get("evidently_metrics", {}).get("dataset_drift", {})
        drift_detected = dataset_drift.get("drift_detected", False)
        drift_share = dataset_drift.get("drift_share", 0)

        # Determine retraining urgency
        days_since_retrain = (datetime.now() - datetime.strptime(model_info["last_retrained"], "%Y-%m-%d")).days

        if drift_detected and drift_share > 0.5:
            urgency = "CRITICAL"
            action = "Trigger immediate retraining. Model predictions may be unreliable."
        elif drift_detected and drift_share > 0.3:
            urgency = "HIGH"
            action = "Schedule retraining within 48 hours. Monitor predictions closely."
        elif drift_detected or days_since_retrain > 90:
            urgency = "MEDIUM"
            action = "Plan retraining in next sprint. Increase monitoring frequency."
        else:
            urgency = "LOW"
            action = "No immediate action needed. Continue standard monitoring."

        return {
            "status": "success",
            "model": {
                "name": model_name,
                "description": model_info["description"],
                "last_retrained": model_info["last_retrained"],
                "days_since_retrain": days_since_retrain,
                "features_monitored": features
            },
            "drift_check": {
                "drift_type": drift_type,
                "timestamp": datetime.now().isoformat(),
                "reference_samples": 500,
                "current_samples": 200,
                "detection_method": drift_metrics.get("method", "unknown")
            },
            "drift_results": drift_metrics,
            "retraining_recommendation": {
                "urgency": urgency,
                "action": action,
                "drift_detected": drift_detected,
                "drift_share_pct": round(drift_share * 100, 1)
            },
            "note": (
                "Using Evidently AI for drift detection."
                if "evidently" in drift_metrics.get("method", "")
                else "Install Evidently for richer reports: `pip install evidently`"
            )
        }

    except Exception as e:
        logger.error(f"monitor_model_drift error: {e}")
        return {"status": "error", "error": str(e)}
