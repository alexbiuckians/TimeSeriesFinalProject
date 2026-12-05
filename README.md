# Forecasting the U.S. 10-Year Treasury Yield

Final term project for DATS 6313: Time Series Analysis and Modeling (The George Washington University, Fall 2026).

**Author:** Alex Biuckians

The project analyzes the daily U.S. Treasury par yield curve from 1990 to 2023 and compares thirteen models for forecasting the 10-year yield, from simple base models to ARIMA, SARIMA and a Box-Jenkins model with an exogenous input.

![10-year Treasury yield, 1990-2023](figures/fig1_target_vs_time.png)

## Repository layout

| Path | Contents |
|---|---|
| `DATS_6313_Time_Series_Analysis_Final_Project_December_9_2026.py` | Main analysis script (report sections 6 to 19) |
| `data/` | Dataset: U.S. Treasury daily par yield curve rates, 1990-2023 |
| `figures/` | The 24 figures used in the report, written by the main script |
| `dashboard/` | Interactive Dash app, its deployment files, and the three result files it reads |
| `readme.txt` | Run instructions required for the course submission |

## What the script covers

1. Data cleaning, business-day resampling and exploratory analysis
2. Stationarity testing (ADF, KPSS) and differencing
3. STL decomposition, with strength of trend and seasonality
4. Holt-Winters and base models (average, naive, drift, simple exponential smoothing)
5. Feature selection (SVD, condition number, PCA, VIF, backward stepwise regression)
6. Multiple linear regression with time-series cross-validation
7. ARMA, ARIMA and SARIMA order selection with the GPAC table
8. Parameter estimation with a from-scratch Levenberg-Marquardt implementation
9. Box-Jenkins model using the 7-year yield as input
10. Residual diagnostics, model comparison and an h-step forecast of the test set

## Key results

| Model | Test RMSE |
|---|---|
| ARIMA(2,1,2), Levenberg-Marquardt estimates (final model) | 1.0635 |
| SARIMA(1,1,1)(1,0,0)5 | 1.0643 |
| Box-Jenkins (7-year input) | 1.0643 |
| Naive (base model) | 1.0646 |
| Holt-Winters | 1.0658 |
| Drift | 1.2852 |
| Average | 2.5651 |

The final model improves on the naive forecast by only 0.1%. Over a multi-year horizon the 10-year yield behaves very nearly as a random walk, so no model based on the past of the series alone beats "tomorrow equals today" by a meaningful margin.

![h-step forecast of the final model against the test set](figures/fig23_hstep_forecast.png)

## How to run

Requires Python 3.10 or newer.

```bash
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn scipy openpyxl
python DATS_6313_Time_Series_Analysis_Final_Project_December_9_2026.py
```

The script takes about a minute. It prints every result to the console, saves the figures to `figures/`, and writes three CSV files to `dashboard/`.

## Dashboard

```bash
pip install -r dashboard/requirements.txt
python dashboard/app.py
```

Then open http://127.0.0.1:8050. The dashboard has five tabs: data explorer, correlation heatmap, rolling statistics, model comparison and forecasts. It reads the result files written by the main script, so it shows the same numbers as the report.
