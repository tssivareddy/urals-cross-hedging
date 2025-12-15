# Cross-Hedging INR-Denominated Urals Crude with Brent and WTI Futures

**Author:** Samba Siva Reddy T  
**Course:** Time Series Analysis and Forecasting  
**Date:** November 2025  

## 📌 Overview
This project constructs a synthetic INR-denominated Urals crude oil price series
and evaluates the effectiveness of Brent and WTI futures as cross-hedging instruments.

Due to the absence of liquid INR-denominated Urals futures, the study uses
a dynamically discounted Brent–WTI basket and applies modern econometric
techniques to assess hedge performance.

## 📊 Key Features
- Dynamic regime-based Urals discount (pre-war, shock, sanctions)
- Static and rolling-window OLS hedge ratios
- GARCH(1,1) robustness checks
- Event-study around major geopolitical shocks
- Sensitivity to discount assumptions and basket weights
- Threshold rebalancing with transaction costs
- Monte Carlo simulations (10,000 paths)
- Full out-of-sample evaluation

## 🧪 Methodology
- **Primary method:** Rolling-window OLS hedge effectiveness
- **Robustness:** GARCH approximation, event studies, Monte Carlo simulation
- **Evaluation metric:** Variance reduction (Hedge Effectiveness, HE)

## 📁 Repository Structure