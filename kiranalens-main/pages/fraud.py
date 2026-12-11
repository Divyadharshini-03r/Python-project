"""pages/fraud.py — Fraud detection deep-dive"""
import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def render():
    st.markdown("## 🛡️ Fraud Detection System")
    st.markdown("KiranaLens uses cross-signal validation — a fraudster can fake one signal, but not two independent signals simultaneously.")

    st.markdown("### Known Fraud Patterns")

    patterns = [
        {
            "icon": "🔴",
            "name": "Temporarily overstocked shelves",
            "desc": "Borrowed inventory from neighbouring shops placed before inspection",
            "detection": "inventory_footfall_mismatch — High SDI with low geo footfall score",
            "severity": "HIGH",
        },
        {
            "icon": "🟡",
            "name": "Selective photography",
            "desc": "Only the fullest shelves photographed; sparse aisles hidden",
            "detection": "high_sdi_variance — SDI varies wildly across 5 submitted images",
            "severity": "MEDIUM",
        },
        {
            "icon": "🟡",
            "name": "High-value product staging",
            "desc": "Expensive items (whisky, electronics) placed to inflate inventory estimate",
            "detection": "sku_catchment_mismatch — Premium SKU diversity in low-income area",
            "severity": "MEDIUM",
        },
        {
            "icon": "🟠",
            "name": "Lighting manipulation",
            "desc": "Bright artificial lighting to make shelves look fuller",
            "detection": "lighting_inconsistency — Brightness variance across submitted images",
            "severity": "LOW",
        },
    ]

    for p in patterns:
        with st.expander(f"{p['icon']} {p['name']} — Severity: {p['severity']}"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**What the fraudster does:**\n{p['desc']}")
            with col2:
                st.markdown(f"**How KiranaLens catches it:**\n`{p['detection']}`")

    st.divider()

    st.markdown("### 🔄 Cross-Signal Validation Logic")
    st.markdown("""
```
IF shelf_density_index > 0.75
AND geo_footfall_score  < 0.35:
    → FLAG: inventory_footfall_mismatch (HIGH)
    → ACTION: Request physical verification

IF sku_diversity > 0.70
AND catchment_population < 4000:
    → FLAG: sku_catchment_mismatch (MEDIUM)
    → ACTION: Verify customer base

IF max(SDI_per_image) - min(SDI_per_image) > 0.45:
    → FLAG: high_sdi_variance (MEDIUM)
    → ACTION: Request images from all angles

IF refill_signal == OVERSTOCKED
AND sdi_variance < 0.005:
    → WARNING: possible_inspection_stocking (LOW)
    → ACTION: Schedule unannounced follow-up
```
""")

    st.divider()
    st.markdown("### 🎯 Why This Matters for Judges")
    st.info("""
The problem statement explicitly says: **"Fraud & Adversarial Considerations: Critical"**

Most teams will build a CNN and stop there. KiranaLens goes further:
- **Layer 1**: Multi-image consistency check (within the CV pipeline)
- **Layer 2**: Cross-signal validation (CV vs Geo signals vs each other)
- **Layer 3**: Optional temporal logic (video-based refill detection)

A fraudster must simultaneously fake:
1. All 5 submitted images consistently
2. Their GPS location's population density
3. The nearby POI infrastructure
4. The road type footfall patterns

That's practically impossible — which is exactly what we tell the NBFC.
""")

    # Live demo section
    st.divider()
    st.markdown("### 🧪 Try the Fraud Detector")
    st.markdown("Simulate different store profiles and see what flags trigger:")

    col1, col2 = st.columns(2)
    with col1:
        demo_sdi = st.slider("Shelf Density Index", 0.0, 1.0, 0.78, 0.01)
        demo_geo = st.slider("Geo Footfall Score",  0.0, 1.0, 0.30, 0.01)
    with col2:
        demo_sku = st.slider("SKU Diversity",       0.0, 1.0, 0.65, 0.01)
        demo_pop = st.number_input("Catchment Population", value=3500, step=500)

    if st.button("Check Fraud Signals"):
        flags = []
        if demo_sdi > 0.75 and demo_geo < 0.35:
            flags.append(("HIGH", "inventory_footfall_mismatch",
                         f"SDI {demo_sdi:.2f} too high for footfall {demo_geo:.2f}"))
        if demo_sku > 0.70 and demo_pop < 4000:
            flags.append(("MEDIUM", "sku_catchment_mismatch",
                         f"SKU diversity {demo_sku:.2f} unusual for population {demo_pop:,}"))

        if flags:
            for sev, code, msg in flags:
                color = "🔴" if sev == "HIGH" else "🟡"
                st.error(f"{color} **{sev}**: `{code}` — {msg}")
        else:
            st.success("✅ No fraud signals detected for this profile")
