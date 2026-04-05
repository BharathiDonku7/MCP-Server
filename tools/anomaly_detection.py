"""
Tool: analyze_expense_pattern
------------------------------
Anomaly detection using:
- scikit-learn IsolationForest 
- pandas for data processing 

Detects: duplicate invoices, split transactions, unusual amounts,
         new vendor spikes, off-hours transactions
"""

import logging
import json
from datetime import datetime

logger = logging.getLogger(__name__)


def _engineer_features(transactions: list[dict]) -> tuple:
    """Extract numerical features from transaction list."""
    import pandas as pd
    import numpy as np

    df = pd.DataFrame(transactions)

    # Fill missing fields with defaults
    defaults = {
        "amount": 0.0,
        "category": "unknown",
        "vendor": "unknown",
        "date": datetime.now().isoformat()
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["hour"] = df["date"].dt.hour.fillna(12)
    df["day_of_week"] = df["date"].dt.dayofweek.fillna(0)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_off_hours"] = ((df["hour"] < 8) | (df["hour"] > 20)).astype(int)

    # Vendor-level stats
    vendor_counts = df["vendor"].value_counts()
    df["vendor_frequency"] = df["vendor"].map(vendor_counts).fillna(1)

    # Amount-based features
    df["log_amount"] = np.log1p(df["amount"])
    df["amount_zscore"] = (
        (df["amount"] - df["amount"].mean()) / (df["amount"].std() + 1e-9)
    )

    # Duplicate/split transaction detection
    df["same_vendor_same_day"] = df.groupby(
        [df["vendor"], df["date"].dt.date]
    )["amount"].transform("count")

    feature_cols = [
        "log_amount", "amount_zscore", "hour", "is_weekend",
        "is_off_hours", "vendor_frequency", "same_vendor_same_day"
    ]

    return df, df[feature_cols].fillna(0).values


def _rule_based_flags(df) -> dict:
    """Apply hard-coded business rules for obvious anomalies."""
    flags = {}

    for idx, row in df.iterrows():
        row_flags = []

        # Rule 1: Large transaction
        if row.get("amount", 0) > 50000:
            row_flags.append("HIGH_VALUE: Exceeds $50,000 dual-auth threshold")

        # Rule 2: Off-hours transaction
        if row.get("is_off_hours", 0):
            row_flags.append("OFF_HOURS: Transaction outside business hours")

        # Rule 3: Weekend transaction
        if row.get("is_weekend", 0):
            row_flags.append("WEEKEND: Transaction on weekend")

        # Rule 4: Split transaction pattern
        if row.get("same_vendor_same_day", 1) > 3:
            row_flags.append(f"SPLIT_TXN: {int(row['same_vendor_same_day'])} transactions to same vendor today")

        if row_flags:
            flags[idx] = row_flags

    return flags


async def analyze_expense_pattern(
    transactions: list[dict],
    threshold: float = 0.7
) -> dict:
    """
    Detect anomalous expense patterns using IsolationForest + business rules.

    Args:
        transactions: List of dicts with keys: amount, category, vendor, date
        threshold: Anomaly score threshold (0.0-1.0). Higher = stricter.

    Returns:
        Dict with flagged transactions, risk scores, and explanations.
    """
    try:
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler
        import numpy as np
        import pandas as pd

        if not transactions:
            return {"status": "error", "error": "No transactions provided"}

        if len(transactions) < 3:
            return {
                "status": "insufficient_data",
                "message": "Need at least 3 transactions for anomaly detection",
                "transactions_provided": len(transactions)
            }

        # Feature engineering
        df, features = _engineer_features(transactions)

        # Scale features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)

        # IsolationForest (free, no API key needed)
        # contamination=0.1 means we expect ~10% anomalies
        contamination = min(0.3, max(0.05, threshold / 3))
        model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=42
        )
        model.fit(features_scaled)

        # Get anomaly scores (-1 = anomaly, 1 = normal)
        raw_scores = model.decision_function(features_scaled)
        predictions = model.predict(features_scaled)

        # Normalize scores to 0-1 (1 = most anomalous)
        min_score, max_score = raw_scores.min(), raw_scores.max()
        if max_score > min_score:
            normalized_scores = 1 - (raw_scores - min_score) / (max_score - min_score)
        else:
            normalized_scores = np.zeros(len(raw_scores))

        # Apply business rules
        rule_flags = _rule_based_flags(df)

        # Build results
        flagged = []
        clean = []

        for i, (score, pred) in enumerate(zip(normalized_scores, predictions)):
            txn = transactions[i]
            risk_score = float(score)
            is_anomaly = (pred == -1) or (risk_score >= threshold)
            rules = rule_flags.get(i, [])

            entry = {
                "transaction_index": i,
                "transaction": txn,
                "anomaly_score": round(risk_score, 4),
                "is_anomaly": is_anomaly,
                "rule_flags": rules,
                "risk_level": (
                    "HIGH" if risk_score >= 0.8 or len(rules) >= 2
                    else "MEDIUM" if risk_score >= threshold or rules
                    else "LOW"
                )
            }

            if is_anomaly or rules:
                flagged.append(entry)
            else:
                clean.append(entry)

        # Summary stats
        high_risk = [f for f in flagged if f["risk_level"] == "HIGH"]
        medium_risk = [f for f in flagged if f["risk_level"] == "MEDIUM"]

        return {
            "status": "success",
            "summary": {
                "total_transactions": len(transactions),
                "flagged_count": len(flagged),
                "clean_count": len(clean),
                "high_risk_count": len(high_risk),
                "medium_risk_count": len(medium_risk),
                "anomaly_rate": round(len(flagged) / len(transactions) * 100, 2),
                "threshold_used": threshold,
                "model": "IsolationForest (sklearn)"
            },
            "flagged_transactions": flagged,
            "recommendation": (
                "Immediate review required for HIGH risk transactions. "
                "Schedule batch review for MEDIUM risk."
                if high_risk else
                "No high-risk anomalies detected. Review MEDIUM risk transactions during next audit cycle."
            )
        }

    except Exception as e:
        logger.error(f"analyze_expense_pattern error: {e}")
        return {"status": "error", "error": str(e)}
