"""pages/about.py — About KiranaLens"""
import streamlit as st


def render():
    st.markdown("## ℹ️ About KiranaLens")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
### What is KiranaLens?

KiranaLens is an AI-powered remote cash flow underwriting engine for kirana stores.
It estimates a store's daily sales, monthly revenue, and net income using only:
- 3–5 store photographs (interior, counter, exterior, street view)
- GPS coordinates

**No transaction records. No surveys. No field visits.**

---

### The Problem

India has **13 million kirana stores** — the backbone of retail.
Most operate without formal accounts, making credit assessment nearly impossible.

Today, NBFCs rely on:
- Field officer visits (slow, costly, subjective)
- Manual surveys (easy to fake)
- Informal heuristics (inaccurate)

This leaves millions of creditworthy stores without access to formal credit.

---

### Our Solution — 3 Layers

**Layer 1 — Visual Intelligence (Computer Vision)**
YOLOv8 analyses store images to extract:
- Shelf Density Index (SDI): % shelf space occupied
- SKU Diversity Score: product category breadth
- Inventory Value: detected products × price bands
- Refill Signal: demand activity patterns

**Layer 2 — Geo-Spatial Intelligence**
OpenStreetMap + Overpass API extracts:
- Catchment population density (500m radius)
- Footfall Proxy Index (POIs, road type)
- Competition density (nearby similar stores)
- Area mix (residential vs commercial)

**Layer 3 — Multimodal Fusion**
XGBoost quantile regression combines all signals:
- Outputs daily/monthly revenue ranges (not point estimates)
- Calibrated confidence score
- Fraud detection via cross-signal validation
- Loan sizing recommendation

---

### Unique Differentiators

1. **Peer Benchmarking** — compare against similar stores, not just absolute income
2. **Loan Sizing Output** — recommends loan amount + EMI directly
3. **Fraud Resilience** — cross-signal validation catches staged inventory
4. **Honest Uncertainty** — ranges + confidence, not false precision
""")

    with col2:
        st.markdown("### 🏆 TenzorX 2026")
        st.info("Problem Statement 4C\nPoonawalla Fincorp Challenge\nNational Level Hackathon")

        st.markdown("### 📦 Tech Stack")
        st.code("""
YOLOv8 (Computer Vision)
XGBoost (ML Model)
OpenStreetMap (Geo)
Overpass API (POI)
Streamlit (UI)
Python 3.11+
        """, language="text")

        st.markdown("### 📊 Evaluation Criteria")
        criteria = {
            "Feature depth": "✅ CV + Geo + Fusion",
            "Economic logic": "✅ Calibrated ranges",
            "Uncertainty modeling": "✅ Quantile regression",
            "Fraud resilience": "✅ Cross-signal validation",
            "Practicality": "✅ Works today",
        }
        for k, v in criteria.items():
            st.markdown(f"**{k}:** {v}")

        st.markdown("### 🔗 Links")
        st.markdown("- [GitHub Repository](#)")
        st.markdown("- [Live Demo](#)")
        st.markdown("- [Problem Statement (PDF)](#)")
