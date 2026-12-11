"""
KiranaLens — AI-Powered Remote Cash Flow Underwriting
TenzorX 2026 | Problem Statement 4C | Poonawalla Fincorp
"""

import streamlit as st

st.set_page_config(
    page_title="KiranaLens — AI Underwriting",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main theme */
    :root { --teal: #0D9488; --amber: #F59E0B; --navy: #0A1628; }

    .main-header {
        background: linear-gradient(135deg, #0A1628 0%, #112240 100%);
        padding: 2rem 2.5rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        border: 1px solid #1E3A5F;
    }
    .main-header h1 { color: #5EEAD4; font-size: 2.4rem; margin: 0; font-weight: 800; }
    .main-header p  { color: #94A3B8; margin: 0.4rem 0 0; font-size: 1rem; }
    .main-header .badge {
        background: #F59E0B; color: #0A1628;
        font-size: 0.7rem; font-weight: 700; padding: 3px 10px;
        border-radius: 20px; letter-spacing: 1px; display: inline-block; margin-top: 0.6rem;
    }

    .metric-card {
        background: #111827; border: 1px solid #1E3A5F;
        border-radius: 10px; padding: 1.2rem 1.5rem; text-align: center;
    }
    .metric-card .val { font-size: 2rem; font-weight: 800; color: #5EEAD4; }
    .metric-card .lbl { font-size: 0.75rem; color: #64748B; margin-top: 4px; letter-spacing: 1px; }

    .verdict-approve {
        background: #0D2B1F; border: 2px solid #10B981;
        border-radius: 12px; padding: 1.5rem; text-align: center;
    }
    .verdict-verify {
        background: #2B1F0D; border: 2px solid #F59E0B;
        border-radius: 12px; padding: 1.5rem; text-align: center;
    }
    .verdict-decline {
        background: #2B0D0D; border: 2px solid #EF4444;
        border-radius: 12px; padding: 1.5rem; text-align: center;
    }

    .flag-chip {
        display: inline-block; font-size: 0.72rem; padding: 3px 10px;
        border-radius: 20px; margin: 3px; font-weight: 600;
    }
    .flag-warn { background: #2B1A0A; color: #FCD34D; border: 1px solid #F59E0B; }
    .flag-ok   { background: #0D2B1F; color: #6EE7B7; border: 1px solid #10B981; }
    .flag-err  { background: #2B0D0D; color: #FCA5A5; border: 1px solid #EF4444; }

    .step-box {
        background: #1E293B; border-radius: 8px; padding: 0.8rem 1rem;
        border-left: 3px solid #0D9488; margin-bottom: 0.5rem;
    }

    .sidebar-section { font-size: 0.75rem; color: #64748B; letter-spacing: 1px;
        text-transform: uppercase; margin: 1rem 0 0.5rem; font-weight: 600; }

    div[data-testid="stProgress"] > div { background-color: #0D9488 !important; }
    .stButton > button {
        background: #0D9488; color: white; border: none;
        font-weight: 700; border-radius: 8px; padding: 0.6rem 2rem;
    }
    .stButton > button:hover { background: #0F6E56; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🏪 KiranaLens")
    st.markdown("*AI Cash Flow Underwriting*")
    st.divider()

    st.markdown('<div class="sidebar-section">Navigation</div>', unsafe_allow_html=True)
    page = st.radio("", [
        "🔍  Analyse a Store",
        "📊  Model Insights",
        "🛡️  Fraud Detection",
        "📈  Peer Benchmarking",
        "ℹ️  About"
    ], label_visibility="collapsed")

    st.divider()
    st.markdown('<div class="sidebar-section">About</div>', unsafe_allow_html=True)
    st.caption("TenzorX 2026 — Problem 4C")
    st.caption("Poonawalla Fincorp Challenge")
    st.caption("Built with ❤️ using Streamlit")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🏪 KiranaLens</h1>
  <p>AI-Powered Remote Cash Flow Underwriting for Kirana Stores using Vision & Geo Intelligence</p>
  <span class="badge">TENZORX 2026 — PROBLEM 4C</span>
</div>
""", unsafe_allow_html=True)

# ── Page Routing ───────────────────────────────────────────────────────────────
if "🔍" in page:
    from pages.analyse import render
    render()
elif "📊" in page:
    from pages.insights import render
    render()
elif "🛡️" in page:
    from pages.fraud import render
    render()
elif "📈" in page:
    from pages.benchmark import render
    render()
else:
    from pages.about import render
    render()
