# 🏪 KiranaLens
### AI-Powered Remote Cash Flow Underwriting for Kirana Stores
**TenzorX 2026 | Problem Statement 4C | Poonawalla Fincorp Challenge**

---

## 🎯 Problem Statement

India has **13 million kirana stores** operating with zero formal bookkeeping.
NBFCs cannot underwrite these stores because they cannot estimate their cash flow.
Current methods (field visits, manual surveys) are slow, expensive, and easy to game.

**Core Question: What is the true, steady-state cash flow of this kirana store?**

---

## 💡 Our Solution

KiranaLens estimates a kirana store's cash flow using **only images and GPS coordinates** — no transaction data, no surveys, no field visits.

```json
{
  "daily_sales_range":     [6500, 9200],
  "monthly_revenue_range": [169000, 239200],
  "monthly_income_range":  [37180, 52624],
  "confidence_score":      0.72,
  "recommended_loan":      125000,
  "monthly_emi":           6250,
  "risk_flags":            ["inventory_footfall_mismatch"],
  "recommendation":        "needs_verification"
}
```

---

## 🏗️ Architecture

```
3–5 Store Images + GPS
        │
        ├──► Layer 1: Computer Vision (YOLOv8)
        │         Shelf Density Index (SDI)
        │         SKU Diversity Score
        │         Inventory Value Approximation
        │         Refill Signal Detection
        │
        ├──► Layer 2: Geo-Spatial Intelligence (OpenStreetMap)
        │         Catchment Population (500m radius)
        │         Footfall Proxy Index (POIs, road type)
        │         Competition Density
        │         Area Mix (residential vs commercial)
        │
        └──► Layer 3: Multimodal Fusion (XGBoost)
                  Quantile Regression → Revenue Range
                  Fraud Detection → Cross-signal validation
                  Loan Sizing → Recommended amount + EMI
                  Peer Benchmarking → Percentile rank
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/ponraj056/kiranalens.git
cd kiranalens
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

### 4. Open your browser
```
http://localhost:8501
```

---

## 📱 How to Use

1. **Navigate** to "Analyse a Store" in the sidebar
2. **Upload** 3–5 photos of the kirana store (interior, counter, exterior, street view)
3. **Enter** the store's GPS coordinates (or use the default Karur location)
4. **Click** "Run KiranaLens Analysis"
5. **View** the complete underwriting report including:
   - Cash flow estimate with confidence range
   - Loan sizing recommendation
   - Fraud risk assessment
   - Peer benchmarking percentile

---

## 🛡️ Fraud Detection

KiranaLens catches common manipulation attempts via **cross-signal validation**:

| Fraud Pattern | Detection Method |
|---|---|
| Borrowed inventory before inspection | `inventory_footfall_mismatch` — High SDI vs low geo footfall |
| Selective photography (best shelves only) | `high_sdi_variance` — SDI varies wildly across 5 images |
| Premium product staging | `sku_catchment_mismatch` — High SKU diversity in low-pop area |
| Lighting manipulation | `lighting_inconsistency` — Brightness variance across images |

---

## 📊 Model Details

| Component | Technology |
|---|---|
| Computer Vision | YOLOv8n (ultralytics) |
| Geo Intelligence | OpenStreetMap + Overpass API |
| Cash Flow Model | XGBoost Quantile Regression (10th, 50th, 90th percentile) |
| Training Data | 2,000 synthetic kirana profiles (MSME India distributions) |
| Fallback | Economic formula (works offline) |

---

## 📈 Unique Differentiators

1. **Peer Benchmarking** — compares store against 10 synthetic similar stores
2. **Loan Sizing** — outputs recommended loan amount + EMI (not just income estimate)
3. **Honest Uncertainty** — range outputs, not false point predictions
4. **Fraud-resilient** — two-layer cross-signal validation
5. **Works offline** — demo/economic fallback when APIs unavailable

---

## 🗂️ Project Structure

```
kiranalens/
├── app.py                  # Main Streamlit entry point
├── requirements.txt        # Python dependencies
├── pages/
│   ├── analyse.py          # Main analysis workflow
│   ├── insights.py         # Model insights + feature importance
│   ├── fraud.py            # Fraud detection explainer
│   ├── benchmark.py        # Peer benchmarking
│   └── about.py            # About + documentation
└── utils/
    ├── cv_engine.py        # Computer Vision pipeline (YOLOv8 + heuristics)
    ├── geo_engine.py       # Geo-spatial intelligence (OSM + Overpass)
    └── fusion_model.py     # XGBoost model + fraud + loan sizing
```

---

## 🏆 Evaluation Criteria Coverage

| Criterion | Our Approach | Score |
|---|---|---|
| Feature depth | CV + Geo + Fusion — 10 engineered features | ✅ |
| Economic logic | Quantile regression with MSME-calibrated distributions | ✅ |
| Uncertainty modeling | Ranges with confidence score (0–1) | ✅ |
| Fraud resilience | Cross-signal + multi-image consistency checks | ✅ |
| Practicality | Deployable today, works offline, free APIs | ✅ |

---

## 📋 Sample Output

```json
{
  "daily_sales_range":     [6500, 9200],
  "monthly_revenue_range": [169000, 239200],
  "monthly_income_range":  [37180, 52624],
  "confidence_score":      0.72,
  "recommended_loan":      125000,
  "monthly_emi":           6250,
  "tenor_months":          24,
  "interest_rate_pa":      "18.0%",
  "risk_flags":            ["inventory_footfall_mismatch"],
  "fraud_risk":            "MEDIUM",
  "recommendation":        "needs_verification",
  "peer_percentile":       68.0,
  "peer_interpretation":   "Above average — performing better than most peers"
}
```

---

## 👥 Team

V.S.B Engineering College (Code: 2622), Karur, Tamil Nadu
Department of Information Technology
TenzorX 2026 — National Level Hackathon

---

## 📄 License

MIT License — Free to use, modify, and distribute.

---

*"Not just another computer vision demo. A credit bureau for the physical world — where images replace financial statements."*
