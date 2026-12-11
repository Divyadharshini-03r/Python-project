"""
pages/analyse.py — Main store analysis workflow
"""
import streamlit as st
import json
from PIL import Image
import io
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.cv_engine import run_cv_pipeline
from utils.geo_engine import run_geo_pipeline, get_mock_geo
from utils.fusion_model import run_full_pipeline


def render():
    st.markdown("## 🔍 Analyse a Kirana Store")
    st.markdown("Upload 3–5 images of the store and enter GPS coordinates. KiranaLens will estimate cash flow in seconds.")

    # ── Input Form ──────────────────────────────────────────────────────────────
    with st.form("analyse_form"):
        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.markdown("### 📷 Store Images")
            uploaded = st.file_uploader(
                "Upload 3–5 images (interior, counter, exterior, street view)",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
            )
            if uploaded:
                cols = st.columns(min(len(uploaded), 3))
                for i, f in enumerate(uploaded[:5]):
                    with cols[i % 3]:
                        img = Image.open(f).convert("RGB")
                        st.image(img, caption=f.name, use_container_width=True)

        with col2:
            st.markdown("### 📍 Location")
            lat = st.number_input("Latitude",  value=11.0168, format="%.6f", step=0.001)
            lon = st.number_input("Longitude", value=76.9558, format="%.6f", step=0.001)
            st.caption("📌 Default: Karur, Tamil Nadu")

            use_mock_geo = st.checkbox(
                "Use demo geo data (offline mode)",
                value=True,
                help="Uncheck to fetch live OpenStreetMap data (requires internet)"
            )

            st.markdown("### ⚙️ Store Details *(optional)*")
            store_age   = st.slider("Store age (years)", 1, 30, 5)
            rent        = st.number_input("Monthly rent (₹)", value=8000, step=1000)
            area_sqft   = st.number_input("Approx. area (sq ft)", value=200, step=50)
            tenor       = st.selectbox("Loan tenor (months)", [12, 18, 24, 36], index=2)

        submitted = st.form_submit_button("🚀 Run KiranaLens Analysis", use_container_width=True)

    # ── Run Pipeline ────────────────────────────────────────────────────────────
    if submitted:
        if not uploaded:
            st.warning("⚠️ Please upload at least 1 store image to continue.")
            return

        images = [Image.open(f).convert("RGB") for f in uploaded[:5]]

        st.markdown("---")
        st.markdown("### ⚙️ Processing...")

        progress = st.progress(0)
        status   = st.empty()

        # Step 1: CV
        status.markdown("**Step 1/3** — Running Computer Vision analysis...")
        progress.progress(15)
        cv_data = run_cv_pipeline(images)
        progress.progress(40)

        # Step 2: Geo
        status.markdown("**Step 2/3** — Fetching geo-spatial signals...")
        if use_mock_geo:
            geo_data = get_mock_geo(lat, lon)
        else:
            geo_data = run_geo_pipeline(lat, lon)
        progress.progress(65)

        # Step 3: Fusion + Output
        status.markdown("**Step 3/3** — Running fusion model and fraud detection...")
        result = run_full_pipeline(
            cv_data, geo_data,
            store_age=store_age,
            rent=float(rent),
            area_sqft=float(area_sqft),
            tenor_months=tenor,
        )
        progress.progress(100)
        status.empty()

        # Store in session
        st.session_state["last_cv"]     = cv_data
        st.session_state["last_geo"]    = geo_data
        st.session_state["last_result"] = result

        _render_results(cv_data, geo_data, result)


def _render_results(cv_data, geo_data, result):
    """Render full results dashboard."""
    st.markdown("---")
    st.markdown("## 📊 Underwriting Report")

    cf    = result["cash_flow"]
    fraud = result["fraud"]
    loan  = result["loan"]

    # ── Headline Metrics ────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Daily Sales (est.)",
                  f"₹{cf['daily_sales_mid']:,}",
                  f"Range: ₹{cf['daily_sales_range'][0]:,}–{cf['daily_sales_range'][1]:,}")
    with c2:
        st.metric("Monthly Revenue",
                  f"₹{cf['monthly_revenue_mid']:,}",
                  f"Range: ₹{cf['monthly_revenue_range'][0]:,}–{cf['monthly_revenue_range'][1]:,}")
    with c3:
        st.metric("Net Monthly Income",
                  f"₹{int((cf['monthly_income_range'][0]+cf['monthly_income_range'][1])/2):,}",
                  f"₹{cf['monthly_income_range'][0]:,}–{cf['monthly_income_range'][1]:,}")
    with c4:
        conf = cf["confidence_score"]
        color = "normal" if conf >= 0.65 else "inverse"
        st.metric("Confidence Score", f"{conf:.0%}", delta=None)

    # ── Verdict ─────────────────────────────────────────────────────────────────
    rec = result["recommendation"]
    if rec == "approved_for_processing":
        st.success(f"✅ **APPROVED FOR PROCESSING** — Proceed with standard underwriting")
    elif rec == "conditional_approval":
        st.warning(f"⚠️ **CONDITIONAL APPROVAL** — Additional documentation required")
    else:
        st.error(f"🔴 **NEEDS VERIFICATION** — Physical inspection recommended")

    # ── Loan Sizing ─────────────────────────────────────────────────────────────
    st.markdown("### 💰 Loan Sizing Recommendation")
    lc1, lc2, lc3, lc4 = st.columns(4)
    with lc1:
        st.metric("Recommended Loan", loan["recommended_loan_fmt"])
    with lc2:
        st.metric("Monthly EMI", loan["monthly_emi_fmt"])
    with lc3:
        st.metric("Tenor", f"{loan['tenor_months']} months")
    with lc4:
        st.metric("EMI/Income Ratio", f"{loan['emi_to_income_ratio']:.0%}")

    # ── CV Signals ──────────────────────────────────────────────────────────────
    st.markdown("### 👁️ Computer Vision Signals")
    vc1, vc2 = st.columns(2)

    with vc1:
        sdi = cv_data.get("shelf_density", {})
        st.markdown("**Shelf Density Index (SDI)**")
        st.progress(sdi.get("sdi", 0))
        st.caption(f"Score: {sdi.get('sdi', 0):.2f} — {sdi.get('interpretation', '')}")

        sku = cv_data.get("sku_diversity", {})
        st.markdown("**SKU Diversity Score**")
        st.progress(sku.get("score", 0))
        st.caption(f"Score: {sku.get('score', 0):.2f} — {sku.get('interpretation', '')}")

    with vc2:
        inv = cv_data.get("inventory", {})
        st.markdown("**Inventory Value Estimate**")
        st.metric("Total Inventory", inv.get("total_value_fmt", "—"),
                  f"Fast-moving: {inv.get('fast_moving','—')}")

        ref = cv_data.get("refill_signal", {})
        st.markdown("**Refill Signal**")
        signal_color = {"ACTIVE_DEMAND": "🟢", "OVERSTOCKED": "🔴",
                       "UNDERSTOCKED": "🟡", "NORMAL": "🔵"}.get(ref.get("signal"), "⚪")
        st.info(f"{signal_color} {ref.get('signal','—')} — {ref.get('interpretation','')}")

    # ── Geo Signals ─────────────────────────────────────────────────────────────
    st.markdown("### 📍 Geo-Spatial Signals")
    gc1, gc2, gc3 = st.columns(3)

    with gc1:
        pop = geo_data.get("catchment", {}).get("population_estimate", 0)
        st.metric("Catchment Population", f"{pop:,}",
                  geo_data.get("catchment", {}).get("density_label", ""))

    with gc2:
        poi = geo_data.get("pois", {})
        st.metric("Footfall Index", f"{poi.get('footfall_score', 0):.2f}",
                  poi.get("footfall_label", ""))

    with gc3:
        comp = geo_data.get("competition", {})
        st.metric("Nearby Competitors", str(comp.get("count", "—")),
                  comp.get("label", ""))

    # POI breakdown
    poi_breakdown = geo_data.get("pois", {}).get("breakdown", {})
    if poi_breakdown:
        cols = st.columns(len(poi_breakdown))
        for i, (k, v) in enumerate(poi_breakdown.items()):
            with cols[i]:
                st.metric(k, v)

    # ── Fraud Flags ─────────────────────────────────────────────────────────────
    st.markdown("### 🛡️ Fraud Detection")
    fc1, fc2 = st.columns([1, 2])
    with fc1:
        risk = fraud["fraud_risk"]
        color = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}.get(risk, "gray")
        st.markdown(f"**Fraud Risk: :{color}[{risk}]**")
        st.metric("Fraud Score", f"{fraud['fraud_score']:.2f}")

    with fc2:
        if fraud["flags"]:
            for f in fraud["flags"]:
                sev = f["severity"]
                icon = "🔴" if sev == "HIGH" else "🟡"
                st.markdown(f"""
<div style='background:#1a1a2e;border-left:3px solid {"#EF4444" if sev=="HIGH" else "#F59E0B"};
padding:8px 12px;border-radius:4px;margin-bottom:6px;font-size:0.85rem'>
{icon} <b>{f["code"]}</b><br>
<span style='color:#94A3B8'>{f["description"]}</span>
</div>""", unsafe_allow_html=True)
        else:
            st.success("✅ No fraud flags detected")

    # ── JSON Output ─────────────────────────────────────────────────────────────
    st.markdown("### 📋 Raw JSON Output")
    output_json = {
        "daily_sales_range": cf["daily_sales_range"],
        "monthly_revenue_range": cf["monthly_revenue_range"],
        "monthly_income_range": cf["monthly_income_range"],
        "confidence_score": cf["confidence_score"],
        "recommended_loan": loan["recommended_loan"],
        "monthly_emi": loan["monthly_emi"],
        "risk_flags": result["risk_flags"],
        "fraud_risk": fraud["fraud_risk"],
        "recommendation": result["recommendation"],
    }
    st.code(json.dumps(output_json, indent=2), language="json")

    # Download button
    st.download_button(
        "⬇️ Download Full Report (JSON)",
        data=json.dumps(result, indent=2, default=str),
        file_name="kiranalens_report.json",
        mime="application/json",
    )
