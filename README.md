# Tail-Risk Forecasting for a 60:40 Stock–Bond Portfolio

**Question:** does a regime-aware Gaussian hidden Markov model (HMM) improve one-day-ahead Value-at-Risk and Expected Shortfall forecasts for a 60:40 SPY–IEF portfolio?

## Method
- 5,407 daily returns (February 2005 to August 2026), source: Stooq
- Chronological split: 1,250 warm-up, 1,250 validation, 2,907 test days
- Seven models: rolling covariance, EWMA, Ledoit–Wolf, DCC-GARCH, HMM, historical simulation, static Normal
- Configurations chosen on validation data only, with walk-forward forecasts and leakage tests

## Main test results
| Model | 95% breach rate | 99% breach rate | 95% quantile loss |
|---|---|---|---|
| DCC-GARCH | 5.54% | 2.17% | 0.00071 |
| HMM (3 states) | 4.82% | 2.00% | 0.00078 |

The HMM did not beat DCC-GARCH on quantile loss or the joint VaR–ES score. All models had more than the expected 1% of breaches at 99%, and Expected Shortfall calibration was rejected.

## Run it
```
pip install -r requirements.txt
jupyter notebook tail_risk_forecasting.ipynb
```

## Limitations
- Dividend adjustment of the price data was not recorded
- Primary comparison assumes Normal tails
- One test period
- The notebook does not produce every table in the written report

## Author
Ann Mariya, M.Sc. Data Science, MAHE
