import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

st.set_page_config(page_title="Quant Strategy & Monte Carlo Suite", layout="centered")
st.title("Quantitative Backtest & Monte Carlo Suite")
st.caption("Interactive statistical modeling & historical simulation — no local Python setup required.")

tab1, tab2 = st.tabs(["Monte Carlo Target Simulator", "Vectorized Strategy Backtester"])

# ==============================================================================
# TAB 1: MONTE CARLO RISK & TARGET SIMULATOR
# ==============================================================================
with tab1:
    c1, c2, c3 = st.columns(3)
    mc_ticker = c1.text_input("Ticker Symbol", value="SPY", key="mc_tick").upper().strip()
    target_price = c2.number_input("Target Exit Price ($)", min_value=1.0, value=620.0, step=1.0)
    days = c3.number_input("Horizon (Trading Days)", min_value=5, max_value=365, value=30)
    n_sims = st.slider("Simulated Price Paths", min_value=1000, max_value=25000, value=10000, step=1000)

    if st.button("Run Monte Carlo Simulation", type="primary"):
        df = yf.Ticker(mc_ticker).history(period="1y")
        if df.empty or "Close" not in df.columns:
            st.error(f"Could not pull historical data for '{mc_ticker}'. Verify the symbol.")
        else:
            prices = df["Close"].dropna()
            log_ret = np.log(prices / prices.shift(1)).dropna()
            mu = float(log_ret.mean())
            sigma = float(log_ret.std())
            last_price = float(prices.iloc[-1])

            rng = np.random.default_rng(seed=42)
            shocks = rng.normal(mu, sigma, size=(int(days), int(n_sims)))
            paths = last_price * np.exp(np.cumsum(shocks, axis=0))

            hit_prob = float(np.any(paths >= target_price, axis=0).mean() * 100.0)
            p10, p50, p90 = np.percentile(paths[-1], [10, 50, 90])

            m1, m2, m3 = st.columns(3)
            m1.metric("Current Price", f"${last_price:.2f}")
            m2.metric("Target Hit Probability", f"{hit_prob:.1f}%")
            m3.metric("Median Terminal Price", f"${p50:.2f}")

            plt.style.use("dark_background")
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.plot(paths[:, :150], color="#38bdf8", alpha=0.12, linewidth=0.9)
            ax.plot(np.median(paths, axis=1), color="#facc15", linewidth=2.0, label="Median Path (50th Pct)")
            ax.axhline(last_price, color="#94a3b8", linestyle="--", linewidth=1.1, label=f"Start: ${last_price:.2f}")
            ax.axhline(target_price, color="#22c55e", linewidth=1.8, label=f"Target: ${target_price:.2f} ({hit_prob:.1f}% Hit)")
            ax.set_title(f"{mc_ticker} — {days}-Day GBM Monte Carlo | 10th–90th End Range: ${p10:.2f}–${p90:.2f}", fontsize=10)
            ax.set_xlabel("Trading Days Forward")
            ax.set_ylabel("Simulated Price ($)")
            ax.legend(loc="upper left")
            ax.grid(alpha=0.15)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            summary_df = pd.DataFrame({
                "Simulation_ID": np.arange(1, int(n_sims) + 1),
                "Terminal_Price": np.round(paths[-1], 2),
                "Max_Path_Price": np.round(paths.max(axis=0), 2),
                "Hit_Target": np.any(paths >= target_price, axis=0)
            })
            st.download_button(
                label="Download Simulation Results (CSV)",
                data=summary_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{mc_ticker}_monte_carlo_{days}d.csv",
                mime="text/csv"
            )

# ==============================================================================
# TAB 2: VECTORIZED STRATEGY BACKTESTER (ZERO LOOK-AHEAD BIAS)
# ==============================================================================
with tab2:
    b1, b2, b3 = st.columns(3)
    bt_ticker = b1.text_input("Ticker Symbol", value="QQQ", key="bt_tick").upper().strip()
    fast_win = b2.number_input("Fast MA Window", min_value=2, max_value=100, value=10)
    slow_win = b3.number_input("Slow MA Window", min_value=5, max_value=250, value=30)

    if st.button("Run Historical Backtest", type="primary"):
        if fast_win >= slow_win:
            st.error("Fast MA Window must be smaller than Slow MA Window.")
        else:
            df = yf.Ticker(bt_ticker).history(period="2y").copy()
            if df.empty or "Close" not in df.columns:
                st.error(f"Could not pull historical data for '{bt_ticker}'.")
            else:
                df["Return"] = df["Close"].pct_change().fillna(0.0)
                df["Fast_MA"] = df["Close"].rolling(int(fast_win)).mean()
                df["Slow_MA"] = df["Close"].rolling(int(slow_win)).mean()

                # Shift position by 1 bar to prevent look-ahead bias
                df["Signal"] = np.where(df["Fast_MA"] > df["Slow_MA"], 1.0, 0.0)
                df["Position"] = df["Signal"].shift(1).fillna(0.0)
                df["Strategy_Return"] = df["Position"] * df["Return"]

                df["Strategy_Equity"] = (1.0 + df["Strategy_Return"]).cumprod()
                df["BuyHold_Equity"] = (1.0 + df["Return"]).cumprod()

                std_ret = float(df["Strategy_Return"].std())
                sharpe = float((df["Strategy_Return"].mean() / std_ret) * np.sqrt(252)) if std_ret > 0 else 0.0
                rolling_max = df["Strategy_Equity"].cummax()
                max_dd = float(((df["Strategy_Equity"] - rolling_max) / rolling_max).min() * 100.0)
                tot_ret = float((df["Strategy_Equity"].iloc[-1] - 1.0) * 100.0)

                k1, k2, k3 = st.columns(3)
                k1.metric("Strategy Return (2Y)", f"{tot_ret:+.1f}%")
                k2.metric("Annualized Sharpe", f"{sharpe:.2f}")
                k3.metric("Max Drawdown", f"{max_dd:.1f}%")

                plt.style.use("dark_background")
                fig2, ax2 = plt.subplots(figsize=(9, 4.5))
                ax2.plot(df.index, df["Strategy_Equity"], color="#22c55e", linewidth=1.8, label="Strategy Equity ($1 Start)")
                ax2.plot(df.index, df["BuyHold_Equity"], color="#64748b", linestyle="--", linewidth=1.2, label="Buy & Hold Benchmark")
                ax2.set_title(f"{bt_ticker} — {fast_win}/{slow_win} Crossover Backtest (Zero Look-Ahead Bias)", fontsize=10)
                ax2.set_ylabel("Growth of $1.00")
                ax2.legend(loc="upper left")
                ax2.grid(alpha=0.15)
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close(fig2)

                export_cols = ["Close", "Fast_MA", "Slow_MA", "Position", "Strategy_Return", "Strategy_Equity"]
                st.download_button(
                    label="Download Backtest Trade Log (CSV)",
                    data=df[export_cols].dropna().to_csv().encode("utf-8"),
                    file_name=f"{bt_ticker}_backtest_log.csv",
                    mime="text/csv"
                )
                
st.sidebar.divider()
st.sidebar.caption(
    "**Disclaimer:** For historical research and statistical simulation only. "
    "Not financial advice, trade signals, or live brokerage execution. "
    "Simulated results do not guarantee future performance."
)
