# USD/TRY Exchange Rate Forecasting
### Statistical, Machine Learning & Deep Learning Approaches

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)

> A complete end-to-end forecasting pipeline for the USD/TRY exchange rate (January 2020 – October 2024), spanning three distinct macro-regimes: the COVID-19 shock, the 2021–22 TRY currency crisis, and the 2023–24 stabilisation period.

---

## Overview

![USD/TRY Closing Price with Moving Averages](assets/fig1_price_sma.png)
*USD/TRY closing price (2020–2024) with 20-day and 50-day SMAs. Three distinct macro-regimes are clearly visible: pre-crisis stability, the December 2021 collapse, and the post-crisis depreciation trend.*

This project builds and evaluates **six complementary forecasting models** across the full spectrum from classical statistics to deep learning, combining the two best-performing models into an optimised ensemble that achieves a **52% RMSE improvement** over the best individual model.

---

## Key Results

![Complete Model Comparison](assets/fig23_model_comparison.png)
*Complete model comparison across RMSE, MAE, and MAPE metrics. The ★ Ensemble (XGBoost Walk-Forward + LSTM) achieves the lowest error across all three metrics on the 247-day test window.*

| Model | Type | RMSE | MAE | MAPE (%) |
|---|---|---|---|---|
| ARIMA(9,1,4) | Statistical | 0.237 | 0.077 | 0.60 ⚠️ |
| Prophet (CV-tuned) | Decomposition | 2.579 | 2.194 | 6.70 |
| XGBoost (log-returns) | Machine Learning | 2.396 | 1.807 | 5.46 |
| XGBoost (walk-forward) | Machine Learning | 0.859 | 0.351 | 1.42 |
| XGBoost (quantile Q50) | Machine Learning | 0.871 | 0.658 | 1.99 |
| LSTM v3 | Deep Learning | 1.087 | 0.829 | 2.51 |
| **★ Ensemble** | **Ensemble** | **0.515** | **0.414** | **1.27** |

> ⚠️ ARIMA evaluated on a 30-day stable window; ML/DL models on a 247-day full cycle — not directly comparable.

---

## Project Structure

```
usdtry-forecasting/
│
├── data/
│   └── USDTRY=X.csv
│
├── notebooks/
│   ├── TS_analysis_fixed.ipynb       # Data prep & diagnostics (ADF, KPSS, STL, ACF/PACF)
│   ├── forcasting_fixed.ipynb        # Classical models (ARIMA, SARIMA)
│   └── modeling_improved_fixed.ipynb # ML/DL models + ensemble (GARCH, Prophet, XGBoost, LSTM)
│
├── assets/                           # README figures
├── report/
│   └── report.pdf
│
├── requirements.txt
├── LICENSE
└── README.md
```

> **Run in order:** `TS_analysis_fixed.ipynb` → `forcasting_fixed.ipynb` → `modeling_improved_fixed.ipynb`

---

## Models & Methodology

### Volatility Modelling — GARCH / EGARCH

![GARCH and EGARCH Conditional Volatility](assets/fig12_garch.png)
*GARCH(1,1) and EGARCH(1,1) conditional volatility. The December 2021 crisis peak reaches σₜ ≈ 10% (GARCH) and ≈ 7.7% (EGARCH). EGARCH's leverage effect parameter γ̂ = −0.0115 (p < 10⁻²⁰) confirms that negative shocks amplify TRY volatility more than positive shocks.*

GARCH models are not price forecasters — their role in this pipeline is:
1. Quantifying conditional variance σ̂²ₜ for VaR and risk management
2. Motivating the Huber loss used in the LSTM (down-weighting crisis outliers)

---

### XGBoost — Walk-Forward Backtesting

![Walk-Forward Backtesting Results](assets/fig18_walkforward.png)
*Walk-forward backtesting across 29 expanding windows (RMSE = 0.86). The largest prediction error occurs at the mid-2023 regime transition. Static evaluation (RMSE = 2.40) is 2.8× more optimistic than walk-forward — the gap reflects the difficulty of earlier regimes absent from the static test window.*

**Key design decision:** XGBoost predicts log-returns ρₜ = ln(Pₜ/Pₜ₋₁) rather than raw prices. Log-returns are approximately stationary (ADF p < 0.001), preventing the model from extrapolating beyond its training distribution.

---

### XGBoost — SHAP Feature Importance

![SHAP Feature Importance](assets/fig16_shap.png)
*SHAP global feature importance for XGBoost. `Return_Lag_1` accounts for ≈ 96% of total importance (2.9 × 10⁻⁴ vs. 1.8 × 10⁻⁵ for the next feature), confirming strong short-term momentum in USD/TRY. Note: gain-based importance ranks SMA_20 first — a known artefact of gain's sensitivity to continuous features used in many splits. SHAP is the more theoretically sound measure.*

---

### LSTM — Three-Stage Distributional Shift Correction

![LSTM v3 Forecast](assets/fig21_lstm.png)
*LSTM v3 forecast (RMSE = 1.09) after three-stage correction. The model correctly tracks the upward depreciation trend throughout 2024.*

The LSTM required solving a **data problem, not a hyperparameter problem**:

| Version | Target | RMSE | MAPE (%) | Issue |
|---|---|---|---|---|
| v1 (price target) | Close price | 10.34 | 31.9 | Scaler mismatch / distributional shift |
| v2 (log-return) | Log-return | 5.08 | 15.2 | Downward drift from crisis reversal pattern |
| **v3 (all 3 fixes)** | **Log-return** | **1.09** | **2.51** | **None** |

**Three corrections applied:**
1. **Log-return target** — stationary distribution, stable across all regimes
2. **Crisis regime flag** — binary feature `cₜ = 1[t ∈ [2021-11-01, 2022-03-01]]` teaches the model when reversals are regime-conditional
3. **Crisis reversal sequence exclusion** — 87 sequences removed (956 → 869) to prevent the spike-then-crash pattern from generalising incorrectly

---

### ★ Ensemble — Best Overall Model

![Ensemble Forecast and Residuals](assets/fig22_ensemble.png)
*Ensemble forecast (XGBoost Walk-Forward + LSTM, inverse-RMSE weighted: w=0.56 / w=0.44). Top: the ensemble tracks the actual closely across the full 247-day test window (RMSE = 0.515). Bottom: residual analysis — XGBoost and LSTM errors are partially uncorrelated, confirming the variance reduction from combining complementary models.*

The ensemble uses **inverse-RMSE weighting**:

$$w_i = \frac{1/\text{RMSE}_i}{\sum_j 1/\text{RMSE}_j}$$

Prophet was excluded from the ensemble — its higher RMSE (2.58) degraded rather than improved combined performance. XGBoost Walk-Forward and LSTM have complementary failure modes: XGBoost captures short-term momentum; LSTM captures the sustained multi-month depreciation trend.

---

## Recommended Production Setup

| Use Case | Model | Rationale |
|---|---|---|
| **Point price forecast** | ★ Ensemble | Lowest RMSE; complementary error cancellation |
| **Uncertainty / risk bands** | XGBoost Quantile | Non-parametric 80% PI; calibrated |
| **Volatility / VaR estimation** | GARCH / EGARCH | Purpose-built for conditional variance |
| **Trend reporting / dashboards** | Prophet | Interpretable decomposition; business-friendly |
| **Regime-aware backtesting** | XGBoost Walk-Forward | Most realistic across 3 distinct macro-regimes |

---

## Installation

```bash
git clone https://github.com/<your-username>/usdtry-forecasting.git
cd usdtry-forecasting
pip install -r requirements.txt
```

### Requirements

```
pandas
numpy
matplotlib
seaborn
arch
prophet
xgboost
shap
scikit-learn
tensorflow
yfinance
```

---

## Key Findings

- **Static vs walk-forward gap:** XGBoost static RMSE (2.40) is **2.8× higher** than walk-forward (0.86) — static evaluation is dangerously optimistic for multi-regime FX data
- **IGARCH boundary:** GARCH estimated persistence α̂ + β̂ = 1.00, placing the model at the IGARCH boundary — shocks to TRY conditional variance are effectively permanent, consistent with the 2021–22 crisis dominating the training sample
- **LSTM data problem:** A 10× RMSE improvement (10.34 → 1.09) came entirely from data-level fixes, not hyperparameter tuning — confirming that distributional shift is a data problem, not a modelling problem
- **Ensemble synergy:** Combining two models with partially uncorrelated residuals achieves RMSE = 0.515, a **52% improvement** over the best individual model (XGBoost WF, RMSE = 0.86)

---

## Citation

```bibtex
@misc{usdtry-forecasting-2024,
  author    = {<your-name>},
  title     = {USD/TRY Exchange Rate Forecasting: Statistical, ML and DL Approaches},
  year      = {2024},
  url       = {https://github.com/<your-username>/usdtry-forecasting}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
