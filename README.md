# Quantitative Risk Simulator & Vectorized Strategy Backtester

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://quant-sim-demo.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)

Interactive Python web application for **Geometric Brownian Motion (GBM) Monte Carlo price simulations** and **look-ahead-bias-free vectorized strategy backtesting**, built with Streamlit, NumPy, Pandas, yfinance, and Matplotlib. Includes exportable CSV logs—no local Python setup required.

**Live App:** [https://quant-sim-demo.streamlit.app](https://quant-sim-demo.streamlit.app)

---

## Features

### Monte Carlo Risk & Target Simulator
* **Vectorized GBM Engine:** Simulates thousands of forward price paths calibrated from historical daily log returns, drift, and realized volatility.
* **Probability-of-Target Modeling:** Estimates the probability of hitting a custom target price over a chosen trading-day horizon.
* **Distribution Visuals:** Renders multi-path fan charts, percentile outcome bands, and terminal price distributions.

### Look-Ahead-Bias-Free Vectorized Backtester
* **Strict Signal Alignment:** Evaluates historical entry/exit rules using vectorized NumPy and Pandas operations engineered to prevent look-ahead bias.
* **Benchmark & Risk Metrics:** Compares strategy equity curves against Buy-and-Hold alongside total return, volatility, Sharpe ratio, and maximum drawdown charts.
* **Exportable CSV Logs:** Download complete trade/return simulation outputs directly from the browser for external auditing in Excel or Python.

---

## Tech Stack

| Layer | Tools |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Quantitative Engine** | NumPy, Pandas |
| **Market Data** | yfinance |
| **Charts** | Matplotlib |
| **Web App & Hosting** | Streamlit, Streamlit Community Cloud |

---

## Run Locally

```bash
git clone [https://github.com/mad37c/quant-sim-demo.git](https://github.com/mad37c/quant-sim-demo.git)
cd quant-sim-demo

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
