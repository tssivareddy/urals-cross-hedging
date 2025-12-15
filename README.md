# Cross-Hedging INR-Denominated Urals Crude Exposure with Brent and WTI Futures

**Author:** Samba Siva Reddy T  
**Course:** Time Series Analysis and Forecasting  
**Institution:** IISER Bhopal  
**Date:** November 2025

---

## Project Description

This project evaluates the effectiveness of Brent and WTI futures as cross-hedging instruments for INR-denominated Urals crude oil exposure. Since Urals crude does not have a liquid INR-denominated futures market, a synthetic Urals price series is constructed using a Brent–WTI basket adjusted by a regime-based discount.

The analysis applies standard time-series and econometric methods to estimate hedge ratios, measure hedge effectiveness, and study robustness across different market conditions.

---

## Data

Daily data are obtained from Yahoo Finance using the `yfinance` Python library:

- **Brent Futures:** `BZ=F`
- **WTI Futures:** `CL=F`
- **USD/INR Exchange Rate:** `USDINR=X`

**Sample period:** January 2015 – December 2024.

*Note: No raw data are stored in the repository; all data are downloaded programmatically.*

---

## Methodology

The project uses the following methods:

- **Synthetic Price Construction:** Creating a Urals price series using a dynamically discounted Brent–WTI basket.
- **Data Preparation:** Log-return computation and an 80/20 train–test split.
- **Static Hedging:** Hedge ratio estimation using OLS.
- **Dynamic Hedging:** Rolling-window OLS hedge ratios for out-of-sample evaluation.
- **Robustness Check:** GARCH(1,1)-based hedge ratio approximation.
- **Event Studies:** Analysis around major oil market shocks and geopolitical events.
- **Sensitivity Analysis:** Testing robustness against Urals discount assumptions and basket weights.
- **Transaction Costs:** Threshold-based rebalancing analysis.
- **Simulation:** Monte Carlo simulation to evaluate forward-looking hedge performance.

**Metric:** Hedge effectiveness is measured as the percentage reduction in return variance of the hedged position relative to the unhedged position.

---

## Repository Structure

```text
urals-cross-hedging/
│
├── code/                # Python script for analysis
├── report/              # Final project report (PDF)
├── results/             # Output tables (CSV)
├── figures/             # Generated figures
├── data/                # Data notes (no raw data)
├── abstract/            # Project abstract
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

---

## How to Run

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Execute Analysis**
   ```bash
   python code/urals_cross_hedging.py
   ```

Running the script reproduces all tables and figures used in the project.