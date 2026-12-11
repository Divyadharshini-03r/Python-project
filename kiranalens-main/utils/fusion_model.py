"""
utils/fusion_model.py
Multimodal Fusion Model for KiranaLens.
XGBoost with quantile regression for cash flow range estimation.
Includes fraud detection, loan sizing, and peer benchmarking.
"""

import numpy as np
import json
from typing import Optional


# ── Synthetic Training Data Generator ─────────────────────────────────────────
def _generate_synthetic_data(n: int = 2000, seed: int = 42):
    """
    Generate synthetic kirana store data for model training.
    Based on real-world distributions from Indian MSME research.
    """
    rng = np.random.default_rng(seed)

    # Feature distributions (based on field research)
    sdi          = rng.beta(4, 2, n)           # Skewed right — most stores fairly stocked
    sku          = rng.beta(3, 2, n)
    inv_value    = sdi * sku * rng.uniform(50000, 250000, n)
    geo_footfall = rng.beta(3, 3, n)
    competition  = rng.beta(2, 3, n)           # Most stores have moderate competition
    catchment    = rng.integers(3000, 25000, n).astype(float) / 25000.0
    road_score   = rng.choice([0.4, 0.6, 0.75, 0.9], n, p=[0.4, 0.3, 0.2, 0.1])
    store_age    = rng.integers(1, 25, n).astype(float)
    rent         = rng.uniform(3000, 25000, n)
    area_sqft    = rng.uniform(80, 600, n)

    # Ground truth daily sales (₹) — economic model
    # Base: inventory turnover × margin × geo multiplier
    base_daily = (
        sdi * 6000 +               # Shelf density → stock velocity
        sku * 4000 +               # Diversity → broader customer base
        geo_footfall * 5000 +      # Footfall → walk-in customers
        catchment * 3000 +         # Population → market size
        road_score * 2000 +        # Road type → accessibility
        (1 - competition) * 1500 + # Less competition → higher share
        np.log1p(store_age) * 200  # Older = more established
    )

    # Add realistic noise
    noise = rng.normal(0, base_daily * 0.15, n)
    daily_sales = np.clip(base_daily + noise, 500, 50000)

    X = np.column_stack([
        sdi, sku, inv_value / 250000,
        geo_footfall, competition, catchment,
        road_score, store_age / 25, rent / 25000, area_sqft / 600
    ])
    y = daily_sales

    return X, y


# ── Model Training ─────────────────────────────────────────────────────────────
_model_cache = {}

def _get_model():
    """Load or train the XGBoost quantile regression model."""
    if "model" in _model_cache:
        return _model_cache["model"]

    try:
        from xgboost import XGBRegressor
        from sklearn.model_selection import train_test_split

        X, y = _generate_synthetic_data(2000)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Three models: median, lower bound (10th pct), upper bound (90th pct)
        models = {}
        for q, label in [(0.1, "low"), (0.5, "mid"), (0.9, "high")]:
            m = XGBRegressor(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                objective="reg:quantileerror",
                quantile_alpha=q,
                random_state=42,
                verbosity=0,
            )
            m.fit(X_train, y_train)
            models[label] = m

        _model_cache["model"] = models
        _model_cache["feature_importance"] = models["mid"].feature_importances_.tolist()
        return models

    except Exception as e:
        _model_cache["model"] = None
        return None


FEATURE_NAMES = [
    "Shelf Density (SDI)",
    "SKU Diversity",
    "Inventory Value",
    "Geo Footfall",
    "Competition",
    "Catchment Pop.",
    "Road Score",
    "Store Age",
    "Rent",
    "Store Area",
]


def build_feature_vector(cv_data: dict, geo_data: dict,
                          store_age: int = 5, rent: float = 8000,
                          area_sqft: float = 200) -> np.ndarray:
    """Assemble feature vector from CV and Geo outputs."""
    sdi          = cv_data.get("shelf_density", {}).get("sdi", 0.5)
    sku          = cv_data.get("sku_diversity", {}).get("score", 0.5)
    inv_val      = cv_data.get("inventory", {}).get("total_value", 100000) / 250000
    geo_footfall = geo_data.get("pois", {}).get("footfall_score", 0.5)
    competition  = geo_data.get("competition", {}).get("score", 0.5)
    catchment    = min(geo_data.get("catchment", {}).get("population_estimate", 10000) / 25000, 1.0)
    road_score   = geo_data.get("road", {}).get("score", 0.4)

    return np.array([[
        sdi, sku, inv_val,
        geo_footfall, competition, catchment,
        road_score, store_age / 25, rent / 25000, area_sqft / 600
    ]])


def predict_cash_flow(feature_vector: np.ndarray) -> dict:
    """
    Run quantile regression. Returns daily, monthly ranges + confidence.
    Falls back to economic formula if XGBoost not available.
    """
    models = _get_model()

    if models is not None:
        try:
            low_daily  = float(models["low"].predict(feature_vector)[0])
            mid_daily  = float(models["mid"].predict(feature_vector)[0])
            high_daily = float(models["high"].predict(feature_vector)[0])
        except Exception:
            low_daily, mid_daily, high_daily = _fallback_predict(feature_vector)
    else:
        low_daily, mid_daily, high_daily = _fallback_predict(feature_vector)

    # Smooth and clip
    low_daily  = max(500,   int(low_daily  * 0.9))
    high_daily = max(low_daily + 500, int(high_daily * 1.1))
    mid_daily  = int((low_daily + high_daily) / 2)

    # Monthly (26 working days)
    low_monthly  = low_daily  * 26
    high_monthly = high_daily * 26
    mid_monthly  = mid_daily  * 26

    # Net income (20-30% margin for kirana)
    margin = 0.22
    low_income  = int(low_monthly  * margin)
    high_income = int(high_monthly * margin)

    # Confidence score based on prediction spread
    spread_ratio = (high_daily - low_daily) / max(mid_daily, 1)
    confidence = round(max(0.4, min(0.95, 1.0 - spread_ratio * 0.5)), 2)

    return {
        "daily_sales_range":    [low_daily, high_daily],
        "daily_sales_mid":      mid_daily,
        "monthly_revenue_range": [low_monthly, high_monthly],
        "monthly_revenue_mid":  mid_monthly,
        "monthly_income_range": [low_income, high_income],
        "confidence_score":     confidence,
        "model_used": "XGBoost Quantile Regression" if models else "Economic Formula",
    }


def _fallback_predict(fv: np.ndarray):
    """Economic formula fallback when XGBoost unavailable."""
    sdi, sku, inv, geo, comp, pop, road = fv[0, :7]
    mid = sdi*6000 + sku*4000 + geo*5000 + pop*3000 + road*2000 + (1-comp)*1500
    return mid * 0.7, mid, mid * 1.35


def get_feature_importance() -> dict:
    """Return feature importance scores from trained model."""
    _get_model()
    fi = _model_cache.get("feature_importance")
    if fi is None:
        # Sensible defaults based on domain knowledge
        fi = [0.22, 0.15, 0.18, 0.20, 0.10, 0.08, 0.04, 0.01, 0.01, 0.01]
    return dict(zip(FEATURE_NAMES, [round(f, 4) for f in fi]))


# ── Fraud Detection ────────────────────────────────────────────────────────────
def run_fraud_detection(cv_data: dict, geo_data: dict) -> dict:
    """
    Cross-signal fraud detection.
    Compares visual signals against geo signals for contradictions.
    """
    flags = []
    warnings = []

    sdi          = cv_data.get("shelf_density", {}).get("sdi", 0.5)
    sku          = cv_data.get("sku_diversity", {}).get("score", 0.5)
    geo_footfall = geo_data.get("pois", {}).get("footfall_score", 0.5)
    competition  = geo_data.get("competition", {}).get("score", 0.5)
    consistency  = cv_data.get("consistency", {})
    refill       = cv_data.get("refill_signal", {})

    # Rule 1: High inventory, low footfall area
    if sdi > 0.75 and geo_footfall < 0.35:
        flags.append({
            "code": "inventory_footfall_mismatch",
            "severity": "HIGH",
            "description": f"High shelf density ({sdi:.2f}) inconsistent with low footfall area ({geo_footfall:.2f})",
            "action": "Request physical verification visit",
        })

    # Rule 2: High SKU diversity in low-population area
    if sku > 0.70 and geo_data.get("catchment", {}).get("population_estimate", 10000) < 4000:
        flags.append({
            "code": "sku_catchment_mismatch",
            "severity": "MEDIUM",
            "description": "High product diversity inconsistent with small catchment population",
            "action": "Verify store age and customer base",
        })

    # Rule 3: Image consistency issues
    for f in consistency.get("flags", []):
        flags.append({
            "code": f.replace(" — ", "_").replace(" ", "_").lower(),
            "severity": "MEDIUM",
            "description": f,
            "action": "Request additional images from different angles",
        })

    # Rule 4: Overstocked signal
    if refill.get("signal") == "OVERSTOCKED":
        warnings.append({
            "code": "possible_inspection_stocking",
            "severity": "LOW",
            "description": "Uniformly full shelves detected — possible pre-inspection restocking",
            "action": "Schedule unannounced follow-up or request video",
        })

    # Rule 5: High inventory but zero competition in area
    if sdi > 0.7 and geo_data.get("competition", {}).get("count", 1) == 0:
        warnings.append({
            "code": "monopoly_high_stock_check",
            "severity": "LOW",
            "description": "Very high inventory with no nearby competition — verify actual demand",
            "action": "Cross-check with kirana association records",
        })

    # Overall fraud risk score
    high_flags   = sum(1 for f in flags if f["severity"] == "HIGH")
    medium_flags = sum(1 for f in flags if f["severity"] == "MEDIUM")
    low_flags    = len(warnings)

    fraud_score = min(1.0, high_flags * 0.35 + medium_flags * 0.15 + low_flags * 0.05)
    fraud_risk  = "HIGH" if fraud_score > 0.5 else ("MEDIUM" if fraud_score > 0.2 else "LOW")

    return {
        "flags": flags,
        "warnings": warnings,
        "fraud_score": round(fraud_score, 3),
        "fraud_risk": fraud_risk,
        "total_issues": len(flags) + len(warnings),
        "recommendation": _fraud_recommendation(fraud_risk, flags),
    }


def _fraud_recommendation(risk: str, flags: list) -> str:
    if risk == "HIGH":
        return "needs_verification — Do not approve without physical inspection"
    if risk == "MEDIUM":
        return "conditional_approval — Additional documentation required"
    return "approved_for_processing — Proceed with standard underwriting"


# ── Loan Sizing ────────────────────────────────────────────────────────────────
def compute_loan_sizing(cash_flow: dict, fraud: dict,
                         tenor_months: int = 24,
                         interest_rate_pa: float = 0.18) -> dict:
    """
    Compute recommended loan amount and EMI based on cash flow estimate.
    Conservative: uses lower bound of income range.
    Standard NBFC underwriting: max 50% of net monthly income for EMI.
    """
    low_income, high_income = cash_flow["monthly_income_range"]
    confidence = cash_flow["confidence_score"]

    # Conservative: use lower bound, adjusted by confidence
    effective_income = low_income * (0.7 + confidence * 0.3)

    # Max EMI = 50% of monthly income
    max_emi = effective_income * 0.50

    # Fraud risk adjustment
    if fraud["fraud_risk"] == "HIGH":
        max_emi *= 0.5
    elif fraud["fraud_risk"] == "MEDIUM":
        max_emi *= 0.75

    # Loan amount from EMI
    monthly_rate = interest_rate_pa / 12
    if monthly_rate > 0:
        loan_amount = max_emi * (1 - (1 + monthly_rate) ** (-tenor_months)) / monthly_rate
    else:
        loan_amount = max_emi * tenor_months

    # Round to nearest ₹5000
    loan_amount = round(loan_amount / 5000) * 5000
    actual_emi  = loan_amount * monthly_rate / (1 - (1 + monthly_rate) ** (-tenor_months))

    eligibility = "ELIGIBLE" if loan_amount > 10000 else "BELOW_MINIMUM"
    if fraud["fraud_risk"] == "HIGH":
        eligibility = "NEEDS_VERIFICATION"

    return {
        "recommended_loan": int(loan_amount),
        "recommended_loan_fmt": f"₹{int(loan_amount):,}",
        "monthly_emi": int(actual_emi),
        "monthly_emi_fmt": f"₹{int(actual_emi):,}",
        "tenor_months": tenor_months,
        "interest_rate_pa": f"{interest_rate_pa*100:.1f}%",
        "max_emi": int(max_emi),
        "eligibility": eligibility,
        "emi_to_income_ratio": round(actual_emi / max(effective_income, 1), 2),
    }


# ── Peer Benchmarking ──────────────────────────────────────────────────────────
def peer_benchmark(cv_data: dict, geo_data: dict, cash_flow: dict) -> dict:
    """
    Compare store against synthetic peer group of similar stores.
    Peers: same road type ± 1 tier, similar catchment, similar SKU range.
    """
    import random
    random.seed(42)

    sdi          = cv_data.get("shelf_density", {}).get("sdi", 0.5)
    sku          = cv_data.get("sku_diversity", {}).get("score", 0.5)
    geo_footfall = geo_data.get("pois", {}).get("footfall_score", 0.5)
    road_score   = geo_data.get("road", {}).get("score", 0.4)

    # Generate 10 synthetic peers
    peers = []
    for i in range(10):
        peer_sdi = max(0.1, min(1.0, sdi + random.gauss(0, 0.15)))
        peer_sku = max(0.1, min(1.0, sku + random.gauss(0, 0.12)))
        peer_geo = max(0.1, min(1.0, geo_footfall + random.gauss(0, 0.10)))
        peer_daily_mid = int(
            peer_sdi*6000 + peer_sku*4000 + peer_geo*5000 + road_score*2000 + 1500
        )
        peers.append({
            "id": f"Peer-{i+1:02d}",
            "sdi": round(peer_sdi, 2),
            "sku": round(peer_sku, 2),
            "geo": round(peer_geo, 2),
            "daily_mid": peer_daily_mid,
            "monthly_income": int(peer_daily_mid * 26 * 0.22),
        })

    peer_daily_values = [p["daily_mid"] for p in peers]
    our_daily = cash_flow["daily_sales_mid"]

    percentile = sum(1 for p in peer_daily_values if p < our_daily) / len(peer_daily_values) * 100
    peer_avg   = int(np.mean(peer_daily_values))
    peer_median = int(np.median(peer_daily_values))

    return {
        "peers": peers,
        "our_daily_mid": our_daily,
        "peer_avg_daily": peer_avg,
        "peer_median_daily": peer_median,
        "percentile": round(percentile, 1),
        "vs_avg_pct": round((our_daily - peer_avg) / max(peer_avg, 1) * 100, 1),
        "interpretation": _peer_label(percentile),
    }


def _peer_label(pct: float) -> str:
    if pct >= 75: return "Top performer — well above peer average"
    if pct >= 50: return "Above average — performing better than most peers"
    if pct >= 25: return "Below average — underperforming compared to peers"
    return "Bottom quartile — significantly below peer group"


# ── Master Pipeline ────────────────────────────────────────────────────────────
def run_full_pipeline(cv_data: dict, geo_data: dict,
                       store_age: int = 5,
                       rent: float = 8000,
                       area_sqft: float = 200,
                       tenor_months: int = 24) -> dict:
    """
    End-to-end pipeline: CV + Geo → Cash Flow → Fraud → Loan → Benchmark.
    Returns complete underwriting report as JSON-serialisable dict.
    """
    fv = build_feature_vector(cv_data, geo_data, store_age, rent, area_sqft)

    cash_flow = predict_cash_flow(fv)
    fraud     = run_fraud_detection(cv_data, geo_data)
    loan      = compute_loan_sizing(cash_flow, fraud, tenor_months)
    benchmark = peer_benchmark(cv_data, geo_data, cash_flow)
    fi        = get_feature_importance()

    # Final recommendation
    if fraud["fraud_risk"] == "HIGH":
        recommendation = "needs_verification"
    elif cash_flow["confidence_score"] < 0.55:
        recommendation = "needs_verification"
    elif fraud["fraud_risk"] == "MEDIUM":
        recommendation = "conditional_approval"
    else:
        recommendation = "approved_for_processing"

    return {
        "cash_flow":         cash_flow,
        "fraud":             fraud,
        "loan":              loan,
        "benchmark":         benchmark,
        "feature_importance": fi,
        "recommendation":    recommendation,
        "confidence_score":  cash_flow["confidence_score"],
        "risk_flags": [f["code"] for f in fraud["flags"]],
        "model_metadata": {
            "model_type": cash_flow["model_used"],
            "features_used": len(FEATURE_NAMES),
            "version": "1.0.0",
        }
    }
