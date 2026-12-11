"""pages/benchmark.py — Peer benchmarking against similar stores"""
import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.fusion_model import peer_benchmark


def render():
    st.markdown("## 📈 Peer Benchmarking")
    st.markdown("Compare this store against a synthetic peer group of similar kirana stores in the same geo tier.")

    result = st.session_state.get("last_result")
    cv_data = st.session_state.get("last_cv")
    geo_data = st.session_state.get("last_geo")

    if not result:
        st.info("💡 Run an analysis first from the **Analyse a Store** page to see peer benchmarking results.")

        st.markdown("### What is Peer Benchmarking?")
        st.markdown("""
Peer benchmarking compares the submitted kirana store against **10 synthetic peers** —
stores with similar:
- Road type (same tier ± 1)
- Catchment population density
- Area mix (residential vs commercial)

This tells the NBFC not just *what* a store earns, but *how it ranks* among comparable stores.

**Why this matters:**
- A store earning ₹7,000/day in a low-footfall area may be a top performer
- The same store in a prime location may be underperforming
- Relative performance predicts **loan repayment reliability** better than absolute income

**This is KiranaLens's unique differentiator** — no other team in TenzorX 2026 will have this.
""")
        return

    benchmark = result["benchmark"]
    peers     = benchmark["peers"]
    our_daily = benchmark["our_daily_mid"]
    pct       = benchmark["percentile"]

    # ── Headline ────────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Our Store (daily)", f"₹{our_daily:,}")
    with col2:
        st.metric("Peer Average", f"₹{benchmark['peer_avg_daily']:,}",
                  f"{benchmark['vs_avg_pct']:+.1f}% vs avg")
    with col3:
        st.metric("Percentile Rank", f"{pct:.0f}th",
                  benchmark["interpretation"])

    # Percentile bar
    st.markdown("**Peer Percentile Ranking**")
    st.progress(pct / 100)
    st.caption(benchmark["interpretation"])

    # ── Peer Table ───────────────────────────────────────────────────────────────
    st.markdown("### 📋 Peer Group Comparison")

    rows = []
    for p in peers:
        vs = f"{((our_daily - p['daily_mid']) / max(p['daily_mid'],1) * 100):+.0f}%"
        rows.append({
            "Store": p["id"],
            "SDI": f"{p['sdi']:.2f}",
            "SKU": f"{p['sku']:.2f}",
            "Geo": f"{p['geo']:.2f}",
            "Daily Sales (mid)": f"₹{p['daily_mid']:,}",
            "Monthly Income": f"₹{p['monthly_income']:,}",
            "vs Our Store": vs,
        })

    # Add our store row
    our_row = {
        "Store": "⭐ OUR STORE",
        "SDI": f"{cv_data.get('shelf_density',{}).get('sdi',0):.2f}",
        "SKU": f"{cv_data.get('sku_diversity',{}).get('score',0):.2f}",
        "Geo": f"{geo_data.get('pois',{}).get('footfall_score',0):.2f}",
        "Daily Sales (mid)": f"₹{our_daily:,}",
        "Monthly Income": f"₹{int(our_daily*26*0.22):,}",
        "vs Our Store": "—",
    }
    rows.insert(0, our_row)

    st.dataframe(rows, use_container_width=True)

    st.divider()
    st.markdown("### 💡 What This Means for the Lender")
    if pct >= 75:
        st.success(f"**Top Performer ({pct:.0f}th percentile)** — This store outperforms {pct:.0f}% of comparable stores. Strong loan repayment probability. Consider offering a higher loan amount.")
    elif pct >= 50:
        st.info(f"**Above Average ({pct:.0f}th percentile)** — Store performs better than the peer median. Standard underwriting applies. Monitor quarterly.")
    elif pct >= 25:
        st.warning(f"**Below Average ({pct:.0f}th percentile)** — Store underperforms peer group. Consider a smaller initial loan with a performance milestone for top-up.")
    else:
        st.error(f"**Bottom Quartile ({pct:.0f}th percentile)** — Significantly below peer benchmarks. High-risk profile. Recommend field visit before approval.")
