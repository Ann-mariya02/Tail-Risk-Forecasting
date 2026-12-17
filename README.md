# Tail-Risk Forecasting for a 60:40 Stock–Bond Portfolio

**Question:** Does a regime-aware Gaussian hidden Markov model (HMM) improve one-day-ahead Value-at-Risk (VaR) and Expected Shortfall (ES) forecasts for a 60:40 SPY–IEF portfolio?

## Method
- 5,407 daily returns (February 2005 to August 2026), source: Stooq
- Chronological split: 1,250 warm-up, 1,250 validation, and 2,907 test days
- Seven model families: rolling covariance, EWMA, Ledoit–Wolf, DCC-GARCH, HMM, historical simulation, and static Normal
- Model configurations selected on validation data only, using causal walk-forward forecasting and look-ahead leakage unit tests

## Main test results
| Model | 95% breach rate | 99% breach rate | 95% quantile loss |
|---|---|---|---|
| DCC-GARCH | 5.54% | 2.17% | 0.00071 |
| HMM (3 states) | 4.82% | 2.00% | 0.00078 |

The HMM did not outperform DCC-GARCH on quantile loss or the joint VaR–ES score. Across models, 99% breach rates exceeded the nominal 1% level, and Expected Shortfall calibration was rejected.

## Run it
```bash
pip install -r requirements.txt
python regime_tail_risk_forecasting.py
```

## Limitations
- Dividend adjustment status of the return series is not explicitly recorded in the pipeline
- Primary model comparison assumes Normal tails (with Student-t and mixture checks included as extensions)
- Evaluated over a single chronological test split

## Author
Ann Mariya, M.Sc. Data Science, MAHE
