"""
Tests for Financial MCP Server Tools
--------------------------------------
Run with: pytest tests/ -v
All tests use free tools — no API keys needed.
"""

import asyncio
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.anomaly_detection import analyze_expense_pattern
from tools.vendor_graph import get_vendor_relationships
from tools.contract_summary import summarize_contract
from tools.drift_monitor import monitor_model_drift


# ── Helpers ───────────────────────────────────────────────────────

def run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


SAMPLE_TRANSACTIONS = [
    {"amount": 1200.00,  "category": "Technology", "vendor": "TechVendor Solutions", "date": "2024-11-01T10:30:00"},
    {"amount": 450.50,   "category": "Travel",     "vendor": "Delta Airlines",       "date": "2024-11-02T14:00:00"},
    {"amount": 85000.00, "category": "Consulting",  "vendor": "LegalEagle Partners",  "date": "2024-11-03T23:45:00"},
    {"amount": 320.00,   "category": "Technology", "vendor": "TechVendor Solutions", "date": "2024-11-03T09:00:00"},
    {"amount": 315.00,   "category": "Technology", "vendor": "TechVendor Solutions", "date": "2024-11-03T09:05:00"},
    {"amount": 310.00,   "category": "Technology", "vendor": "TechVendor Solutions", "date": "2024-11-03T09:10:00"},
    {"amount": 99.99,    "category": "Office",     "vendor": "Staples",              "date": "2024-11-04T11:00:00"},
]

SAMPLE_CONTRACT = """
MASTER SERVICE AGREEMENT

PARTIES
This Agreement is between ACME Financial Corp ("Client") and TechVendor Solutions ("Vendor").
Effective date: January 1, 2025.

TERM
Initial term: 2 years. Auto-renewal: 1-year increments unless 90-day notice given.
Early termination fee: 25% of remaining contract value.

PAYMENT TERMS
Monthly invoicing. Payment due Net-30. Late payment: 1.5% per month.
2% discount available if paid within 10 days (2/10 Net-30).

OBLIGATIONS
Vendor shall maintain 99.9% uptime SLA.
Client must provide accurate usage data for billing.
Both parties shall comply with GDPR and HIPAA data standards.

LIABILITY
Maximum liability capped at 12 months of fees. Excludes gross negligence and data breaches.
Vendor indemnifies Client against third-party IP infringement claims.
"""


# ── Tests: Anomaly Detection ──────────────────────────────────────

class TestAnomalyDetection:

    def test_basic_detection(self):
        result = run(analyze_expense_pattern(SAMPLE_TRANSACTIONS))
        assert result["status"] == "success"
        assert "summary" in result
        assert result["summary"]["total_transactions"] == len(SAMPLE_TRANSACTIONS)

    def test_high_value_flagged(self):
        result = run(analyze_expense_pattern(SAMPLE_TRANSACTIONS))
        flagged = result.get("flagged_transactions", [])
        # $85,000 transaction should be flagged
        amounts = [f["transaction"]["amount"] for f in flagged]
        assert 85000.00 in amounts, "High-value transaction should be flagged"

    def test_split_transaction_flagged(self):
        result = run(analyze_expense_pattern(SAMPLE_TRANSACTIONS))
        flagged = result.get("flagged_transactions", [])
        # Multiple TechVendor transactions on same day should be flagged
        split_flags = [
            f for f in flagged
            if any("SPLIT" in flag for flag in f.get("rule_flags", []))
        ]
        assert len(split_flags) > 0, "Split transactions should be flagged"

    def test_insufficient_data(self):
        result = run(analyze_expense_pattern([{"amount": 100, "vendor": "A", "category": "X", "date": "2024-01-01"}]))
        assert result["status"] == "insufficient_data"

    def test_empty_input(self):
        result = run(analyze_expense_pattern([]))
        assert result["status"] == "error"

    def test_threshold_respected(self):
        result_strict = run(analyze_expense_pattern(SAMPLE_TRANSACTIONS, threshold=0.9))
        result_lenient = run(analyze_expense_pattern(SAMPLE_TRANSACTIONS, threshold=0.3))
        assert result_strict["summary"]["flagged_count"] <= result_lenient["summary"]["flagged_count"]


# ── Tests: Vendor Graph ───────────────────────────────────────────

class TestVendorGraph:

    def test_known_vendor_found(self):
        result = run(get_vendor_relationships("TechVendor Solutions"))
        assert result["status"] == "success"
        assert result["found"] is True

    def test_high_risk_vendor(self):
        result = run(get_vendor_relationships("OffshoreSupply"))
        assert result["status"] == "success"
        if result.get("found"):
            risk = result.get("risk_assessment", {})
            assert risk.get("risk_level") == "HIGH"

    def test_unknown_vendor(self):
        result = run(get_vendor_relationships("NonExistentVendorXYZ999"))
        assert result["status"] == "success"
        assert result.get("found") is False
        assert "available_vendors" in result

    def test_depth_parameter(self):
        result_d1 = run(get_vendor_relationships("TechVendor Solutions", depth=1))
        result_d2 = run(get_vendor_relationships("TechVendor Solutions", depth=2))
        assert result_d1["status"] == "success"
        assert result_d2["status"] == "success"
        # Depth 2 should find at least as many relationships as depth 1
        rel_d1 = len(result_d1.get("relationships", {}))
        rel_d2 = len(result_d2.get("relationships", {}))
        assert rel_d2 >= rel_d1

    def test_short_vendor_name(self):
        result = run(get_vendor_relationships("A"))
        assert result["status"] == "error"


# ── Tests: Contract Summary ───────────────────────────────────────

class TestContractSummary:

    def test_basic_extraction(self):
        result = run(summarize_contract(SAMPLE_CONTRACT))
        assert result["status"] == "success"
        assert "extracted_clauses" in result

    def test_document_stats(self):
        result = run(summarize_contract(SAMPLE_CONTRACT))
        assert result["document_stats"]["word_count"] > 0
        assert result["document_stats"]["char_count"] > 0

    def test_empty_contract(self):
        result = run(summarize_contract(""))
        assert result["status"] == "error"

    def test_short_contract(self):
        result = run(summarize_contract("Short text."))
        assert result["status"] == "error"

    def test_custom_focus_areas(self):
        result = run(summarize_contract(
            SAMPLE_CONTRACT,
            focus_areas=["liability", "penalties"]
        ))
        assert result["status"] == "success"
        assert result["focus_areas_requested"] == ["liability", "penalties"]

    def test_regex_fallback_finds_payment_terms(self):
        result = run(summarize_contract(SAMPLE_CONTRACT, focus_areas=["payment terms"]))
        assert result["status"] == "success"
        clauses = result.get("extracted_clauses", {})
        # Should find Net-30 or similar
        payment_info = str(clauses.get("payment_terms", ""))
        assert len(payment_info) > 0


# ── Tests: Drift Monitor ──────────────────────────────────────────

class TestDriftMonitor:

    def test_known_model(self):
        result = run(monitor_model_drift("fraud_detector"))
        assert result["status"] == "success"
        assert "drift_results" in result
        assert "retraining_recommendation" in result

    def test_model_info_returned(self):
        result = run(monitor_model_drift("expense_classifier"))
        assert result["status"] == "success"
        assert result["model"]["name"] == "expense_classifier"
        assert "last_retrained" in result["model"]

    def test_unknown_model(self):
        result = run(monitor_model_drift("nonexistent_model"))
        assert result["status"] == "model_not_found"
        assert "available_models" in result

    def test_drift_types(self):
        for drift_type in ["data", "feature", "prediction"]:
            result = run(monitor_model_drift("fraud_detector", drift_type=drift_type))
            assert result["status"] == "success"

    def test_recommendation_urgency_values(self):
        result = run(monitor_model_drift("fraud_detector"))
        urgency = result["retraining_recommendation"]["urgency"]
        assert urgency in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


# ── Run all tests ─────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
