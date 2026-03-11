# FinSight AI — LSTM Financial Ratio Predictor
## Web Application (Flask + HTML)

---

## 📁 Project Structure

```
lstm_webapp/
├── app.py                  ← Flask backend (LSTM logic here)
├── requirements.txt        ← Python dependencies
├── README.md
└── templates/
    └── index.html          ← Frontend UI
└── static/
    └── uploads/            ← Uploaded CSVs saved here (auto-created)
```

---

## ⚙️ Setup (First Time Only)

### 1. Install Python dependencies
```bash
cd lstm_webapp
pip install -r requirements.txt
```

### 2. Run the server
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

---

## 📋 CSV Format Required

**Annual Format (ratio-first):**
```
Ratio         | Mar '10 | Mar '11 | ...
ROE (%)       | 17.80%  | 22.10%  | ...
ROA (%)       | 10.20%  | 13.10%  | ...
```

**OR Year-first format:**
```
Year    | ROE (%) | ROA (%) | ...
Mar '10 | 17.80%  | 22.10%  | ...
```
Both formats are detected automatically.

---

## 🚀 Features

- Upload one or multiple company CSVs
- Auto-detects CSV orientation
- LSTM with Monte Carlo Dropout (confidence intervals)
- Actual vs Predicted charts
- Forecast chart with CI shading
- Multi-company comparison view
- Download predictions as CSV
- World city lights animated background

---

## ⚙️ Model Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| Look Back | 3 | Years of history per LSTM step |
| Epochs | 300 | Max training epochs |
| Predict Period | Mar '25 | Label for forecast year |
| Confidence Interval | 90% | Width of uncertainty band |

---

## 📊 MAPE Accuracy Guide

| MAPE | Rating |
|------|--------|
| < 15% | ✅ Excellent |
| 15–30% | 🟡 Acceptable |
| > 30% | 🔴 Needs more data |

**Tip:** Use 10+ years or quarterly data for better accuracy.
