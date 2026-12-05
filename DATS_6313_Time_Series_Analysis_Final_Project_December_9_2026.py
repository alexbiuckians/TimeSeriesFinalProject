"""
DATS 6313 - Time Series Analysis and Modeling - Final Term Project
Forecasting the U.S. 10-Year Treasury Yield
Author: Alex Biuckians

Dataset : U.S. Treasury daily par yield curve rates, 1990-2023
          (data/par-yield-curve-rates-1990-2023.csv)
Target  : "10 yr" yield (dependent variable)
Inputs  : 3 mo, 6 mo, 1 yr, 2 yr, 3 yr, 5 yr, 7 yr yields (independent variables)

Covers (numbering follows the FTP guide):
 6  Description of the dataset ....................................... fig1-fig3
    (a) Missing-data cleaning: report missing % per maturity; drop 1 mo, 2 mo,
        4 mo (mostly empty) and 20 yr, 30 yr (multi-year gaps); linear
        interpolation of short holiday gaps only (limit = 5 days)
    (b) One-hot encoding: not needed - every feature is numeric
    (c) Resampling: regular business-day grid (asfreq "B"), daily resolution kept
    (d) Plot of the 10yr yield vs time
    (e) ACF / PACF of the 10yr yield
    (f) Pearson correlation matrix (seaborn heatmap) - collinearity check
    (g) 80/20 chronological train/test split (no shuffling)
 7  Stationarity: ADF + KPSS tests, rolling mean/variance and ACF/PACF for the
    raw and first-differenced series; d = 1 makes the series stationary .. fig4-fig7
 8  STL decomposition (period 252): trend, seasonal, residual; detrended and
    seasonally adjusted series; strength of trend Ft and seasonality Fs;
    additive vs multiplicative comparison by reconstruction RMSE ...... fig8-fig9
 9  Holt-Winters (additive damped trend, no seasonal term): train fit and
    test-set forecast .................................................. fig10
 10 Feature selection / dimensionality reduction: SVD singular values and
    condition number, PCA explained variance, VIF table, iterative VIF
    elimination (VIF <= 10) and backward stepwise regression (alpha = 0.05),
    with the eliminated features printed and explained ................ fig11
 11 Base models: average, naive, drift, simple exponential smoothing;
    h-step forecasts over the full test set, MSE/RMSE table ........... fig12
 12 Multiple linear regression on the selected features:
    (a) full OLS summary + one-step-ahead prediction on the test set
    (b) F-test and t-tests     (c) 5-fold time-series cross validation
    (d) MSE, AIC, BIC, RMSE, R-squared, adjusted R-squared
    (e) ACF of residuals       (f) Ljung-Box Q-value
    (g) residual mean and variance
    (h) train / test / predicted values in one plot .................. fig13-fig14
 13 ARMA / ARIMA / SARIMA order determination:
    (a) GPAC table of the differenced series; two candidate orders picked
    (b) ACF/PACF plots and discussion of the ACF and GPAC
    (c) GPAC heatmap with the estimated order highlighted;
        candidate ARMA, ARIMA and SARIMA models fitted and compared ..... fig15-fig16
 14 Levenberg-Marquardt algorithm (own implementation, Lecture 8 Steps 0-3):
    parameter estimates, standard deviations, confidence intervals, error
    variance and covariance matrix for ARIMA(1,1,0), (0,1,1) and (2,1,2);
    cross-checked against statsmodels
 15 Box-Jenkins model y = B/F u + C/D e with the 7 yr yield as input:
    input pre-whitening, impulse response g(k), G-GPAC (orders of B, F),
    H-GPAC (orders of C, D), LM estimation of all parameters with std and
    confidence intervals, LM convergence plot, S statistic (residuals vs
    input) and Q statistic (residual whiteness) with chi-square tests .. fig17-fig21
 16 Residual analysis for ARIMA(2,1,2)-LM and Box-Jenkins-LM:
    (a) whiteness chi-square test
    (b) estimated error variance and parameter covariance matrix
    (c) bias check (mean of residuals)
    (d) residual variance vs forecast-error variance
    (e) zeros/poles, zero-pole cancellation check, model simplification and
        final coefficient confidence intervals
 17 Forecast comparison of every model (MSE, RMSE, MAE) and the forecast
    function of the best model and of the Box-Jenkins model ........... fig22
 18 Final model selection with % improvement over the naive base model
 19 h-step-ahead prediction over the whole test set vs the true values,
    with observations ................................................. fig23-fig24
 20 Dashboard (bonus): see dashboard/app.py - run it after this script

Run:      python DATS_6313_Time_Series_Analysis_Final_Project_December_9_2026.py     (about 1 min; keep the dataset in the
          data/ folder, or next to this script, as par-yield-curve-rates-1990-2023.csv
          or the original .csv.xlsx)
Outputs:  results printed to the console
          figures/    fig1-fig24 PNG files
          dashboard/  treasury_clean.csv, model_forecasts.csv and model_metrics.csv
                      (the three CSVs are read by dashboard/app.py)
Requires: pandas, numpy, matplotlib, seaborn, statsmodels, scikit-learn, scipy,
          openpyxl (only to read the .xlsx version of the dataset)
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")   # silence KPSS p-value lookup warnings

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
# The Treasury file is distributed as an Excel workbook named "...csv.xlsx".
# Accept whichever version is in the folder so the script never crashes on load.
DATA_NAMES = ["par-yield-curve-rates-1990-2023.csv",
              "par-yield-curve-rates-1990-2023.csv.xlsx",
              "par-yield-curve-rates-1990-2023.xlsx"]
# Look in the data/ folder first, then next to this script.
DATA_CANDIDATES = [os.path.join(d, n) for d in ("data", ".") for n in DATA_NAMES]
CSV_PATH = next((p for p in DATA_CANDIDATES if os.path.exists(p)), None)
if CSV_PATH is None:
    raise FileNotFoundError("Put par-yield-curve-rates-1990-2023 (.csv or .xlsx) "
                            "in the data/ folder or next to this script")
FIG_DIR = "figures"      # all fig1-fig24 PNG files are saved here
OUT_DIR = "dashboard"    # the three CSV files read by dashboard/app.py are saved here
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
TARGET = "10 yr"                                    # dependent variable
plt.style.use("seaborn-v0_8-whitegrid")

# ----------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------
with open(CSV_PATH, "rb") as _f:                    # check the real file type:
    _is_excel = _f.read(2) == b"PK"                 # Excel files start with "PK"
df = pd.read_excel(CSV_PATH) if _is_excel else pd.read_csv(CSV_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").set_index("date")
print(f"Raw shape: {df.shape}  |  {df.index.min().date()} -> {df.index.max().date()}")
 
# ----------------------------------------------------------------------
# (a) Pre-processing / cleaning for missing observations
# ----------------------------------------------------------------------
# Report missingness so the drop decisions are justified in the report.
miss = (df.isna().mean() * 100).round(1)
print("\n[a] Missing % per column:\n", miss)
 
# Drop maturities that are mostly empty or have multi-year gaps:
#   4 mo (~96%), 2 mo (~85%), 1 mo (~34%) were not issued for most of the history.
#   20 yr (~11%) has no data before Oct 1993, and 30 yr (~12%) was not issued
#   Feb 2002 - Feb 2006. Interpolating/back-filling these would fabricate years
#   of values, so they are removed rather than filled.
drop_cols = ["1 mo", "2 mo", "4 mo", "20 yr", "30 yr"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])
 
# Regular business-day grid + linear interpolation of short internal gaps
#   (market holidays only - limit=5 days). This qualifies the data as an
#   evenly spaced series.
clean = df.asfreq("B").interpolate(method="linear", limit=5)
clean = clean.dropna(subset=[TARGET])   # drop any leading NaNs before first obs
print(f"\n[a] Cleaned shape: {clean.shape}  "
      f"({'OK >=5000' if len(clean) >= 5000 else 'WARNING <5000'})")
 
# ----------------------------------------------------------------------
# (b) One-hot encoding
# ----------------------------------------------------------------------
# Not required: every feature is already numeric (a yield in %). No categoricals.
print("\n[b] One-hot encoding: not required (all features numeric).")
 
# ----------------------------------------------------------------------
# (c) Down / up sampling
# ----------------------------------------------------------------------
# The asfreq('B') step above is a mild up-sampling to a regular business-day
# grid. Daily resolution is retained (no down-sampling) to preserve information.
print("[c] Resampled to business-day frequency (up-sampled to regular grid).")
 
# Dependent vs independent variables
y = clean[TARGET]
X_cols = [c for c in clean.columns if c != TARGET]
print(f"\nDependent variable : {TARGET}")
print(f"Independent vars    : {X_cols}")
 
# ----------------------------------------------------------------------
# (d) Plot dependent variable vs time
# ----------------------------------------------------------------------
# (d) Plot dependent variable vs time
plt.figure(figsize=(12, 5))
plt.plot(y, color="#1f4e79", linewidth=0.8, label="10-Year Treasury Yield")
plt.title("Figure 1: 10-Year U.S. Treasury Yield (1990-2023)")
plt.xlabel("Date"); plt.ylabel("Yield (%)")
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig1_target_vs_time.png"), dpi=200); plt.close()
print(f"\n[d] 10yr: first={y.iloc[0]:.2f}  last={y.iloc[-1]:.2f}  "
      f"min={y.min():.2f}  max={y.max():.2f}")
# ----------------------------------------------------------------------
# (e) ACF / PACF of dependent variable
# ----------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
plot_acf(y, lags=50, ax=ax[0]);  ax[0].set_title("Figure 2a: ACF - 10yr Yield")
plot_pacf(y, lags=50, ax=ax[1], method="ywm"); ax[1].set_title("Figure 2b: PACF - 10yr Yield")
ax[0].set_xlabel("Lag"); ax[0].set_ylabel("ACF"); ax[1].set_xlabel("Lag"); ax[1].set_ylabel("PACF")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig2_acf_pacf.png"), dpi=200);  plt.close()
 
# ----------------------------------------------------------------------
# (f) Correlation matrix (Pearson) with seaborn heatmap
# ----------------------------------------------------------------------
plt.figure(figsize=(9, 7))
sns.heatmap(clean.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-1, vmax=1, square=True)
plt.title("Figure 3: Pearson Correlation of Treasury Maturities")
plt.xlabel("Maturity"); plt.ylabel("Maturity")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig3_corr_heatmap.png"), dpi=200)
plt.close()
corr_t = clean.corr()[TARGET].drop(TARGET).sort_values()
print("\n[f] Correlation with 10yr (low -> high):\n", corr_t.round(3))
 
# ----------------------------------------------------------------------
# (g) 80 / 20 chronological train-test split (NO shuffle)
# ----------------------------------------------------------------------
n = len(clean)
split = int(n * 0.8)
train, test = clean.iloc[:split], clean.iloc[split:]
print(f"\n[g] Total={n}  Train={len(train)}  Test={len(test)}")
print(f"    Train: {train.index[0].date()} -> {train.index[-1].date()}")
print(f"    Test : {test.index[0].date()} -> {test.index[-1].date()}")
 
clean.to_csv(os.path.join(OUT_DIR, "treasury_clean.csv"))
print("\nSaved cleaned dataset -> dashboard/treasury_clean.csv")
print("Saved figures -> figures/fig1_target_vs_time.png, fig2_acf_pacf.png, fig3_corr_heatmap.png")

# ======================================================================
# SECTION 7 - STATIONARITY
# ======================================================================

print("\n", "#" * 60, "\n# SECTION 7 - STATIONARITY\n", "#" * 60)
 
 
def adf_test(series, name):
    r = adfuller(series, autolag="AIC")
    verdict = "Stationary" if r[1] <= 0.05 else "Non-Stationary"
    print(f"[ADF]  {name:22} stat={r[0]:8.4f}  p={r[1]:.4f}  -> {verdict}")
 
 
def kpss_test(series, name):
    stat, p, lags, crit = kpss(series, regression="c", nlags="auto")
    verdict = "Non-Stationary" if p <= 0.05 else "Stationary"
    print(f"[KPSS] {name:22} stat={stat:8.4f}  p={p:.4f}  -> {verdict}")
 
 
def plot_rolling(series, name, fname, window=252):
    rm, rv = series.rolling(window).mean(), series.rolling(window).var()
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax[0].plot(series, color="#1f4e79", lw=0.7, alpha=.7, label=name)
    ax[0].plot(rm, color="red", lw=1.5, label="Rolling Mean (252d)")
    ax[0].legend(); ax[0].set_ylabel("Value"); ax[0].set_title(f"Rolling Mean - {name}")
    ax[1].plot(rv, color="green", lw=1.5, label="Rolling Variance (252d)")
    ax[1].legend(); ax[1].set_ylabel("Variance"); ax[1].set_xlabel("Date")
    ax[1].set_title(f"Rolling Variance - {name}")
    plt.tight_layout(); plt.savefig(fname, dpi=200); plt.close()
 
 
def plot_acf_pacf(series, name, fname, lags=50):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    plot_acf(series, lags=lags, ax=ax[0]);  ax[0].set_title(f"ACF - {name}")
    plot_pacf(series, lags=lags, ax=ax[1], method="ywm"); ax[1].set_title(f"PACF - {name}")
    ax[0].set_xlabel("Lag"); ax[0].set_ylabel("ACF"); ax[1].set_xlabel("Lag"); ax[1].set_ylabel("PACF")
    plt.tight_layout(); plt.savefig(fname, dpi=200); plt.close()
 
 
# ---- Raw series
print("\n-- RAW series --")
adf_test(y, "Raw 10yr"); kpss_test(y, "Raw 10yr")
plot_rolling(y, "Raw 10yr Yield", os.path.join(FIG_DIR, "fig4_rolling_raw.png"))
plot_acf_pacf(y, "Raw 10yr Yield", os.path.join(FIG_DIR, "fig5_acf_pacf_raw.png"))
 
# ---- First-order difference
y_diff = y.diff().dropna()
print("\n-- FIRST-ORDER DIFFERENCED series --")
adf_test(y_diff, "Differenced 10yr"); kpss_test(y_diff, "Differenced 10yr")
plot_rolling(y_diff, "Differenced 10yr Yield", os.path.join(FIG_DIR, "fig6_rolling_diff.png"))
plot_acf_pacf(y_diff, "Differenced 10yr Yield", os.path.join(FIG_DIR, "fig7_acf_pacf_diff.png"))
 
print("\nConclusion: raw series non-stationary; d=1 differencing achieves stationarity.")
print("\nSection 6-7 complete. Figures saved: fig1..fig7.")

# ======================================================================
# SECTION 8 - TIME SERIES DECOMPOSITION (STL)
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 8 - DECOMPOSITION\n", "#" * 60)

from statsmodels.tsa.seasonal import STL, seasonal_decompose

PERIOD = 252   # ~ annual business-day cycle

# ---- STL decomposition (robust) --------------------------------------
stl = STL(y, period=PERIOD, robust=True).fit()
T, S, R = stl.trend, stl.seasonal, stl.resid

# Original vs components
fig = stl.plot(); fig.set_size_inches(12, 9)
for a in fig.axes: a.set_xlabel("Date")
fig.suptitle("Figure 8: STL Decomposition - 10yr Yield", y=1.01)
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig8_stl.png"), dpi=200, bbox_inches="tight"); plt.close()

# ---- Detrended & seasonally-adjusted series --------------------------
detrended = y - T
seasonally_adj = y - S
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
ax[0].plot(detrended, color="purple", lw=0.7, label="Detrended (y - Trend)")
ax[0].legend(); ax[0].set_title("Detrended Series"); ax[0].set_ylabel("Yield (%)")
ax[1].plot(seasonally_adj, color="teal", lw=0.7, label="Seasonally Adjusted (y - Seasonal)")
ax[1].legend(); ax[1].set_title("Seasonally Adjusted Series")
ax[1].set_ylabel("Yield (%)"); ax[1].set_xlabel("Date")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig9_detrend_seasadj.png"), dpi=200); plt.close()

# ---- Strength of trend and seasonality -------------------------------
Ft = max(0, 1 - R.var() / (T + R).var())
Fs = max(0, 1 - R.var() / (S + R).var())
print(f"[STL] Strength of Trend     Ft = {Ft:.4f}")
print(f"[STL] Strength of Seasonal  Fs = {Fs:.4f}")

# ---- Additive vs Multiplicative (compared on the SAME yield scale) ----
add = seasonal_decompose(y, model="additive", period=PERIOD)
mul = seasonal_decompose(y, model="multiplicative", period=PERIOD)
m = add.trend.notna()                       # common valid window
add_res = (y - (add.trend + add.seasonal))[m]      # additive reconstruction
mul_res = (y - (mul.trend * mul.seasonal))[m]      # multiplicative reconstruction
add_rmse = np.sqrt((add_res ** 2).mean())
mul_rmse = np.sqrt((mul_res ** 2).mean())
print(f"[Decomp] Additive       RMSE = {add_rmse:.4f}")
print(f"[Decomp] Multiplicative RMSE = {mul_rmse:.4f}")
better = "ADDITIVE" if add_rmse < mul_rmse else "MULTIPLICATIVE"
print(f"[Decomp] Selected: {better} "
      f"(seasonal swings are small and roughly constant in size, not proportional "
      f"to the level; multiplicative is unstable when yields approach zero in 2020).")

print("\nSection 8 complete. Figures saved: fig8, fig9.")

# ======================================================================
# SECTION 9 - HOLT-WINTERS
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 9 - HOLT-WINTERS\n", "#" * 60)
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Dependent-variable train/test series (derived from the Section 6 split)
y_train, y_test = train[TARGET], test[TARGET]
h = len(y_test)                      # forecast horizon = length of test set

# Seasonality is negligible (see Fs above), so additive trend, no seasonal term
# (= Holt's linear trend, a Holt-Winters special case). Damped for stability.
hw = ExponentialSmoothing(y_train, trend="add", seasonal=None,
                          damped_trend=True).fit()
hw_fc = hw.forecast(h); hw_fc.index = y_test.index

mse = np.mean((y_test.values - hw_fc.values) ** 2); rmse = np.sqrt(mse)
print(f"[HW] alpha={hw.params['smoothing_level']:.4f}  "
      f"beta={hw.params['smoothing_trend']:.4f}  "
      f"phi={hw.params.get('damping_trend', float('nan')):.4f}")
print(f"[HW] Test MSE={mse:.4f}  RMSE={rmse:.4f}")

plt.figure(figsize=(12, 5))
plt.plot(y_train.index, y_train, color="#1f4e79", lw=0.6, label="Train")
plt.plot(y_test.index, y_test, color="black", lw=0.8, label="Test (actual)")
plt.plot(hw_fc.index, hw_fc, color="red", lw=1.5, label="Holt-Winters Forecast")
plt.title("Figure 10: Holt-Winters Forecast vs Test")
plt.xlabel("Date"); plt.ylabel("Yield (%)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig10_holt_winters.png"), dpi=200); plt.close()
print("\nSection 9 complete. Figure saved: fig10.")

# ======================================================================
# SECTION 10 - FEATURE SELECTION / DIMENSIONALITY REDUCTION
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 10 - FEATURE SELECTION / DIM. REDUCTION\n", "#" * 60)
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Build X (independent maturities) and target y, on the TRAIN set
Xtr = train[X_cols].copy()
ytr = train[TARGET].copy()

# ---- Standardize features (needed for PCA / condition number) --------
Xs = StandardScaler().fit_transform(Xtr)

# ---- (1) Condition number via SVD -----------------------------------
U, sv, Vt = np.linalg.svd(Xs, full_matrices=False)
cond_number = sv.max() / sv.min()
print("[SVD] Singular values:", np.round(sv, 3))
print(f"[SVD] Condition number = {cond_number:.1f}  "
      f"(>1000 indicates severe multicollinearity)")

# ---- (2) PCA ---------------------------------------------------------
pca = PCA().fit(Xs)
evr = pca.explained_variance_ratio_
print("[PCA] Explained variance ratio:", np.round(evr, 4))
print(f"[PCA] First component explains {evr[0]*100:.2f}% of variance; "
      f"{np.argmax(np.cumsum(evr) >= 0.95)+1} components reach 95%.")
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(evr)+1), np.cumsum(evr), "o-", color="#1f4e79")
plt.axhline(0.95, color="red", ls="--", label="95% threshold")
plt.title("Figure 11: PCA Cumulative Explained Variance")
plt.xlabel("Number of Components"); plt.ylabel("Cumulative Explained Variance")
plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig11_pca.png"), dpi=200); plt.close()

# ---- (3) VIF ---------------------------------------------------------
Xc = sm.add_constant(Xtr)                     # VIF needs an intercept column
vif = pd.DataFrame({
    "feature": X_cols,
    "VIF": [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])]
})
print("\n[VIF] Variance Inflation Factors:\n", vif.to_string(index=False))

# ---- (4) Backward stepwise regression (by p-value) -------------------
def backward_elimination(X, y, thresh=0.05):
    feats = list(X.columns)
    while feats:
        model = sm.OLS(y, sm.add_constant(X[feats])).fit()
        pvals = model.pvalues.drop("const")
        worst_p = pvals.max()
        if worst_p > thresh:
            drop = pvals.idxmax(); feats.remove(drop)
            print(f"[Backward] drop '{drop}' (p={worst_p:.3f})")
        else:
            break
    return feats

# ---- (5) VIF elimination: drop the most collinear feature until VIF <= 10
def vif_elimination(X, thresh=10.0):
    feats = list(X.columns)
    while len(feats) > 1:
        Xc_ = sm.add_constant(X[feats])
        v = [variance_inflation_factor(Xc_.values, i) for i in range(1, Xc_.shape[1])]
        if max(v) <= thresh:
            break
        drop = feats[int(np.argmax(v))]
        print(f"[VIF-elim] drop '{drop}' (VIF={max(v):.1f})")
        feats.remove(drop)
    return feats

print("\n[VIF-elim] Iterative VIF elimination (threshold = 10):")
vif_kept = vif_elimination(Xtr)
print("[VIF-elim] Features kept:", vif_kept)

print("\n[Backward] Backward stepwise elimination on VIF-kept features (alpha=0.05):")
selected = backward_elimination(Xtr[vif_kept], ytr)
print("[Backward] Final selected features:", selected)

print("\nSection 10 complete. Figure saved: fig11.")

# ======================================================================
# SECTION 11 - BASE MODELS
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 11 - BASE MODELS\n", "#" * 60)
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

y_train, y_test = train[TARGET], test[TARGET]
h = len(y_test)
idx = y_test.index

def metrics(actual, pred):
    err = actual.values - np.asarray(pred)
    mse = np.mean(err**2)
    return mse, np.sqrt(mse)

base_results = {}

# ---- 1. Average method: forecast = mean of training data -------------
avg_pred = np.full(h, y_train.mean())
base_results["Average"] = metrics(y_test, avg_pred)

# ---- 2. Naive method: forecast = last training value -----------------
naive_pred = np.full(h, y_train.iloc[-1])
base_results["Naive"] = metrics(y_test, naive_pred)

# ---- 3. Drift method: last value + average slope * step --------------
slope = (y_train.iloc[-1] - y_train.iloc[0]) / (len(y_train) - 1)
drift_pred = y_train.iloc[-1] + slope * np.arange(1, h + 1)
base_results["Drift"] = metrics(y_test, drift_pred)

# ---- 4. Simple Exponential Smoothing (SES) ---------------------------
ses = SimpleExpSmoothing(y_train, initialization_method="estimated").fit()
ses_pred = ses.forecast(h).values
base_results["SES"] = metrics(y_test, ses_pred)

# ---- Results table ---------------------------------------------------
print(f"{'Model':<10}{'MSE':>12}{'RMSE':>12}")
for m, (mse, rmse) in base_results.items():
    print(f"{m:<10}{mse:>12.4f}{rmse:>12.4f}")

# ---- Plot all base-model forecasts -----------------------------------
plt.figure(figsize=(12, 6))
plt.plot(y_train.index[-500:], y_train.iloc[-500:], color="#1f4e79", lw=0.7, label="Train (last 500)")
plt.plot(idx, y_test, color="black", lw=0.9, label="Test (actual)")
plt.plot(idx, avg_pred,   "--", label="Average")
plt.plot(idx, naive_pred, "--", label="Naive")
plt.plot(idx, drift_pred, "--", label="Drift")
plt.plot(idx, ses_pred,   "--", label="SES")
plt.title("Figure 12: Base-Model Forecasts vs Test")
plt.xlabel("Date"); plt.ylabel("Yield (%)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig12_base_models.png"), dpi=200); plt.close()
print("\nSection 11 complete. Figure saved: fig12.")

# ======================================================================
# SECTION 12 - MULTIPLE LINEAR REGRESSION
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 12 - MULTIPLE LINEAR REGRESSION\n", "#" * 60)
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf as _acf_plot
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.stats.diagnostic import acorr_ljungbox

# Features kept by backward stepwise elimination (Section 10)
reg_features = selected

Xtr = sm.add_constant(train[reg_features])
Xte = sm.add_constant(test[reg_features])
ytr, yte = train[TARGET], test[TARGET]

# ---- Fit OLS ---------------------------------------------------------
ols = sm.OLS(ytr, Xtr).fit()
print(ols.summary())

# ---- (a) One-step-ahead prediction on test ---------------------------
pred = ols.predict(Xte)
resid = yte.values - pred.values

# ---- (d) Metrics -----------------------------------------------------
mse = np.mean(resid**2); rmse = np.sqrt(mse)
ss_res = np.sum(resid**2); ss_tot = np.sum((yte - yte.mean())**2)
r2 = 1 - ss_res/ss_tot
n, k = len(yte), len(reg_features)
adj_r2 = 1 - (1-r2)*(n-1)/(n-k-1)
print(f"\n[MLR] Train R2={ols.rsquared:.4f}  Adj R2={ols.rsquared_adj:.4f}")
print(f"[MLR] Train AIC={ols.aic:.2f}  BIC={ols.bic:.2f}")
print(f"[MLR] Test  MSE={mse:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}  AdjR2={adj_r2:.4f}")

# ---- (b) Hypothesis tests --------------------------------------------
print(f"\n[MLR] F-test: F={ols.fvalue:.2f}  p={ols.f_pvalue:.3e} (overall significance)")
print("[MLR] t-tests (coef / p-value):")
for name in ols.params.index:
    print(f"       {name:<8} coef={ols.params[name]:+.4f}  p={ols.pvalues[name]:.3e}")

# ---- (c) Time-series cross validation --------------------------------
tscv = TimeSeriesSplit(n_splits=5)
cv_rmse = []
Xfull = sm.add_constant(clean[reg_features]); yfull = clean[TARGET]
for tr_i, te_i in tscv.split(Xfull):
    m = sm.OLS(yfull.iloc[tr_i], Xfull.iloc[tr_i]).fit()
    p = m.predict(Xfull.iloc[te_i])
    cv_rmse.append(np.sqrt(np.mean((yfull.iloc[te_i].values - p.values)**2)))
print(f"\n[MLR] 5-fold TimeSeries CV RMSE: {np.round(cv_rmse,4)}  mean={np.mean(cv_rmse):.4f}")
# ---- (e) ACF of residuals (plot) ----
fig, ax = plt.subplots(figsize=(10, 4))
_acf_plot(resid, lags=40, ax=ax); ax.set_title("Figure 13: ACF of MLR Residuals")
ax.set_xlabel("Lag"); ax.set_ylabel("ACF")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig13_mlr_resid_acf.png"), dpi=200); plt.close()

# ---- (f) Q-value (Ljung-Box test on residuals) ----
lb = acorr_ljungbox(resid, lags=[20], return_df=True)
Q = lb["lb_stat"].iloc[0]
print(f"[MLR] (f) Ljung-Box Q(20) = {Q:.2f}  p={lb['lb_pvalue'].iloc[0]:.3e}")
# ---- (g) Residual mean & variance ------------------------------------
print(f"[MLR] (g) Residual mean={resid.mean():.4f}  variance={resid.var():.4f}")

# ---- (h) Train/test/prediction plot ----------------------------------
plt.figure(figsize=(12, 6))
plt.plot(ytr.index[-500:], ytr.iloc[-500:], color="#1f4e79", lw=0.7, label="Train (last 500)")
plt.plot(yte.index, yte, color="black", lw=0.9, label="Test (actual)")
plt.plot(yte.index, pred, color="red", lw=1.0, label="MLR Prediction")
plt.title("Figure 14: MLR - Train, Test, and Predicted")
plt.xlabel("Date"); plt.ylabel("Yield (%)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig14_mlr_prediction.png"), dpi=200); plt.close()
print("\nSection 12 complete. Figures saved: fig13, fig14.")
# ======================================================================
# SECTION 13 - ARMA / ARIMA / SARIMA : PRELIMINARY ORDER DETERMINATION
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 13 - ARMA/ARIMA/SARIMA ORDER DETERMINATION\n", "#" * 60)
from statsmodels.tsa.stattools import acf as _acf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Stationary (first-differenced) training series
yd = train[TARGET].diff().dropna()
y_train, y_test = train[TARGET], test[TARGET]
h = len(y_test)

# ----------------------------------------------------------------------
# (a) Preliminary model development - ARMA order determination.
#     Pick at least two orders using the GPAC table.
# ----------------------------------------------------------------------
print("\n--- (a) Preliminary ARMA order determination ---")

def gpac_table(ry, J=7, K=7):
    """GPAC table phi_kk(j), j = 0..J-1 (rows), k = 1..K (columns).
    Denominator D[i][l] = R(j + i - l); numerator = D with last column
    replaced by R(j+1) ... R(j+k).  ry = ACF at lags 0, 1, 2, ..."""
    def R(lag): return ry[abs(lag)]
    tbl = np.full((J, K), np.nan)
    for j in range(J):
        for k in range(1, K + 1):
            den = np.array([[R(j + i - l) for l in range(k)] for i in range(k)])
            num = den.copy()
            num[:, -1] = [R(j + i + 1) for i in range(k)]
            dd = np.linalg.det(den)
            tbl[j, k - 1] = np.linalg.det(num) / dd if abs(dd) > 1e-12 else np.nan
    return pd.DataFrame(tbl, columns=[f"k={k}" for k in range(1, K + 1)],
                        index=[f"j={j}" for j in range(J)])

ry = _acf(yd, nlags=20, fft=True)
gpac = gpac_table(ry, J=7, K=7)
print(f"ACF of differenced series, lags 1-5: {np.round(ry[1:6], 3)}  "
      f"(95% band = +/-{2/np.sqrt(len(yd)):.3f})")
print("Row j=0 of the GPAC is close to zero for every k and only the lag-1 ACF")
print("is (weakly) significant -> the differenced series is nearly white noise with")
print("a small order-1 component. Candidate orders: ARMA(1,0) and ARMA(0,1) on the")
print("differenced series, i.e. ARIMA(1,1,0) and ARIMA(0,1,1).")
NA, NB = 1, 0      # highlighted order in the GPAC table

# ----------------------------------------------------------------------
# (b) Discussion of the ACF and the GPAC.
#     Include a plot of the ACF and the GPAC table.
# ----------------------------------------------------------------------
print("\n--- (b) ACF and GPAC plots ---")
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
plot_acf(yd, lags=40, ax=ax[0]);  ax[0].set_title("Figure 15a: ACF - Differenced 10yr")
plot_pacf(yd, lags=40, ax=ax[1], method="ywm"); ax[1].set_title("Figure 15b: PACF - Differenced 10yr")
ax[0].set_xlabel("Lag"); ax[0].set_ylabel("ACF"); ax[1].set_xlabel("Lag"); ax[1].set_ylabel("PACF")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig15_acf_pacf_diff.png"), dpi=200); plt.close()
print("Saved ACF/PACF of the stationary series -> fig15.")

# ----------------------------------------------------------------------
# (c) Include the GPAC table and highlight the estimated order.
# ----------------------------------------------------------------------
print("\n--- (c) GPAC table ---")
print(gpac.round(3).to_string())
plt.figure(figsize=(9, 6))
from matplotlib.patches import Rectangle
sns.heatmap(gpac, annot=True, fmt=".2f", cmap="BrBG", center=0, vmin=-1, vmax=1)
plt.gca().add_patch(Rectangle((NA - 1, NB), 1, gpac.shape[0] - NB, fill=False,
                              edgecolor="black", lw=3, label=f"ARMA({NA},{NB})"))
plt.legend(loc="upper right")
plt.title(f"Figure 16: GPAC Table - Differenced 10yr (highlighted: ARMA({NA},{NB}))")
plt.xlabel("k (AR order)"); plt.ylabel("j (MA order)")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig16_gpac.png"), dpi=200); plt.close()
print(f"Saved GPAC table heatmap -> fig16.  Highlighted order: ARMA({NA},{NB}).")

# ----------------------------------------------------------------------
# Fit the candidate ARMA/ARIMA/SARIMA models (train -> forecast test)
# ----------------------------------------------------------------------
print("\n--- Candidate model fits ---")
candidates = {
    "ARIMA(1,1,0)": (1, 1, 0),
    "ARIMA(0,1,1)": (0, 1, 1),
    "ARIMA(1,1,1)": (1, 1, 1),
    "ARIMA(2,1,2)": (2, 1, 2),
}
arima_results = {}
for name, order in candidates.items():
    res = ARIMA(y_train, order=order).fit()
    fc = res.forecast(h)
    rmse = np.sqrt(np.mean((y_test.values - fc.values) ** 2))
    arima_results[name] = (order, res.aic, res.bic, rmse)

# Pure ARMA(1,0) on the stationary (differenced) series; forecasts of the
# differences are summed back onto the last training level.
arma = ARIMA(yd, order=(NA, 0, NB)).fit()
arma_fc = y_train.iloc[-1] + np.cumsum(arma.forecast(h).values)
arma_rmse = np.sqrt(np.mean((y_test.values - arma_fc) ** 2))
arima_results[f"ARMA({NA},{NB}) on diff"] = ((NA, 0, NB), arma.aic, arma.bic, arma_rmse)

sar = SARIMAX(y_train, order=(1, 1, 1), seasonal_order=(1, 0, 0, 5),
              enforce_stationarity=False, enforce_invertibility=False).fit(disp=0)
sar_fc = sar.forecast(h)
sar_rmse = np.sqrt(np.mean((y_test.values - sar_fc.values) ** 2))
arima_results["SARIMA(1,1,1)(1,0,0,5)"] = ((1,1,1), sar.aic, sar.bic, sar_rmse)

print(f"{'Model':<24}{'AIC':>11}{'BIC':>11}{'TestRMSE':>11}")
for name, (order, aic, bic, rmse) in arima_results.items():
    print(f"{name:<24}{aic:>11.1f}{bic:>11.1f}{rmse:>11.4f}")
print("\nSection 13 complete. Figures saved: fig15, fig16.")

# ======================================================================
# SECTION 14 - ARMA PARAMETER ESTIMATION (LEVENBERG-MARQUARDT)
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 14 - LM PARAMETER ESTIMATION\n", "#" * 60)
# Levenberg-Marquardt algorithm (Lecture 8, Steps 0-3), class sign convention:
#   y(t) + a1 y(t-1) + ... = e(t) + b1 e(t-1) + ...
from scipy import signal

def lm_errors(y, theta, na, nb):
    """e(theta): y(t) -> [den/num] -> e(t)."""
    n = max(na, nb)
    den = np.r_[1, theta[:na], np.zeros(n - na)]
    num = np.r_[1, theta[na:], np.zeros(n - nb)]
    _, e = signal.dlsim((den, num, 1), y)
    return e.ravel()

def lm_fit(y, na, nb, delta=1e-6, eps=1e-3, mu=0.01, mu_max=1e10, max_iter=100):
    n = na + nb
    theta = np.zeros(n)                                    # Step 0
    e = lm_errors(y, theta, na, nb); sse = e @ e
    sse_hist = [sse]
    for it in range(max_iter):
        X = np.zeros((len(y), n))                          # Step 1: Jacobian
        for i in range(n):
            td = theta.copy(); td[i] += delta
            X[:, i] = (e - lm_errors(y, td, na, nb)) / delta
        A, g = X.T @ X, X.T @ e
        while True:                                        # Step 2
            d = np.linalg.solve(A + mu * np.eye(n), g)
            e_new = lm_errors(y, theta + d, na, nb); sse_new = e_new @ e_new
            if sse_new < sse or mu > mu_max: break
            mu *= 10
        if mu > mu_max:
            print("   LM stopped: mu > mu_max"); break
        theta, e, sse, mu = theta + d, e_new, sse_new, mu / 10   # Step 3
        sse_hist.append(sse)
        if np.linalg.norm(d) < eps: break
    var_e = sse / (len(y) - n)
    return theta, var_e, var_e * np.linalg.inv(A), sse_hist

yd_lm = (yd - yd.mean()).values
lm_results = {}
for na, nb in [(1, 0), (0, 1), (2, 2)]:    # GPAC candidates + best ARIMA by RMSE
    theta, var_e, cov, hist = lm_fit(yd_lm, na, nb)
    lm_results[(na, nb)] = (theta, var_e, cov)
    names = [f"a{i}" for i in range(1, na + 1)] + [f"b{i}" for i in range(1, nb + 1)]
    print(f"\nARIMA({na},1,{nb}) - LM estimates ({len(hist)-1} iterations, class sign convention):")
    for i, nm in enumerate(names):
        sd = np.sqrt(cov[i, i])
        print(f"   {nm} = {theta[i]:+.5f}  std = {sd:.5f}  "
              f"CI = [{theta[i] - 2*sd:+.5f}, {theta[i] + 2*sd:+.5f}]")
    print(f"   Estimated error variance sigma_e^2 = {var_e:.6f}")
    print("   Covariance matrix of the estimates:\n", np.array2string(cov, formatter={"float_kind": lambda v: f"{v:.3e}"}))

# Cross-check with statsmodels (sign: a1 = -ar.L1, b1 = ma.L1)
chk = ARIMA(yd_lm, order=(1, 0, 0), trend="n").fit()
print(f"\nCross-check statsmodels ARIMA(1,1,0): ar.L1 = {chk.params[0]:+.5f}  "
      f"(-> a1 = {-chk.params[0]:+.5f})")
print("\nSection 14 complete.")


# ======================================================================
# SECTION 15 - BOX-JENKINS MODEL (transfer function with exogenous input)
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 15 - BOX-JENKINS (with input)\n", "#" * 60)
from scipy.signal import lfilter
from scipy.stats import chi2

#   y(t) = [B(q)/F(q)] u(t) + [C(q)/D(q)] e(t)
#   B = b0 + b1 q^-1 + ... ,  F = 1 + f1 q^-1 + ...   (input / transfer part)
#   C = 1 + c1 q^-1 + ... ,   D = 1 + d1 q^-1 + ...   (noise part)
# Both series are first-differenced (Section 7) so they are stationary.
INPUT = "7 yr"     # exogenous numerical input (highest correlation with 10yr)
y_train, y_test = train[TARGET], test[TARGET]
x_train, x_test = train[INPUT], test[INPUT]
h = len(y_test)
yb = y_train.diff().dropna().values          # differenced output
ub = x_train.diff().dropna().values          # differenced input
Nb = len(yb)
K_LAGS = 20

def xcorr(a, b, K):
    """R_ab(k) = (1/N) sum a(t) b(t+k),  k = 0..K"""
    n = len(a)
    return np.array([np.sum(a[:n - k] * b[k:]) / n for k in range(K + 1)])

# ---- (1) Pre-whiten the input with an AR(1) and estimate the impulse response
r_u = _acf(ub, nlags=1)[1]
alpha = lfilter([1, -r_u], [1], ub)                  # alpha(t): pre-whitened input
beta  = lfilter([1, -r_u], [1], yb)                  # same filter applied to output
g_hat = xcorr(alpha, beta, K_LAGS) / np.var(alpha)   # g(k) = R_alpha,beta(k) / var(alpha)
print(f"Input pre-whitening: AR(1) coefficient = {r_u:.4f}")
print("Estimated impulse response g(k), k = 0..10:", np.round(g_hat[:11], 4))

fig, ax = plt.subplots(figsize=(10, 4))
ax.stem(range(K_LAGS + 1), g_hat, label="g(k)")
ax.axhline(0, color="black", lw=0.6)
ax.set_title("Figure 17: Estimated Impulse Response g(k) - 7yr -> 10yr (differenced)")
ax.set_xlabel("Lag k"); ax.set_ylabel("g(k)"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig17_impulse_response.png"), dpi=200); plt.close()

# ---- (2) G-GPAC: GPAC built from g(k) (causal: g(k) = 0 for k < 0) -> orders of B, F
def gpac_from(seq, J=7, K=7, causal=False):
    def R(lag):
        if causal and lag < 0:
            return 0.0
        return seq[abs(lag)]
    tbl = np.full((J, K), np.nan)
    for j in range(J):
        for k in range(1, K + 1):
            den = np.array([[R(j + i - l) for l in range(k)] for i in range(k)])
            num = den.copy()
            num[:, -1] = [R(j + i + 1) for i in range(k)]
            dd = np.linalg.det(den)
            tbl[j, k - 1] = np.linalg.det(num) / dd if abs(dd) > 1e-12 else np.nan
    return pd.DataFrame(tbl, columns=[f"k={k}" for k in range(1, K + 1)],
                        index=[f"j={j}" for j in range(J)])

def plot_gpac(tbl, title, fname, k_hi=None, j_hi=None, lab=None):
    plt.figure(figsize=(9, 6))
    sns.heatmap(tbl.clip(-3, 3), annot=tbl.round(2), fmt="", cmap="BrBG", center=0, vmin=-1, vmax=1)
    if k_hi is not None:
        plt.gca().add_patch(Rectangle((k_hi, j_hi), tbl.shape[1] - k_hi, 1, fill=False,
                                      edgecolor="black", lw=3, label=lab))
        plt.legend(loc="upper right")
    plt.title(title); plt.xlabel("k"); plt.ylabel("j")
    plt.tight_layout(); plt.savefig(fname, dpi=200); plt.close()

g_gpac = gpac_from(g_hat, causal=True)
print("\nG-GPAC (from impulse response):\n", g_gpac.round(3).to_string())
print(f"Reading: g(0) = {g_hat[0]:.3f} dominates (same-day pass-through from 7yr to 10yr);")
print(f"all other |g(k)| <= {np.abs(g_hat[1:]).max():.3f}, i.e. the response dies out immediately,")
print("so no denominator (F) is needed: rows j >= 1 of the G-GPAC show no constant")
print("column. A one-lag numerator is kept to allow a small delayed effect:")
print("B = b0 + b1 q^-1 (nb = 1), F = 1 (nf = 0). LM tests whether b1 is needed.")
NB_, NF_ = 1, 0
plot_gpac(g_gpac, f"Figure 18: G-GPAC Table (selected nb={NB_}, nf={NF_})",
          os.path.join(FIG_DIR, "fig18_g_gpac.png"), k_hi=1, j_hi=NB_, lab=f"nb={NB_}, nf={NF_}")

# ---- (3) H-GPAC: GPAC of v(t) = y(t) - G(q) u(t)  -> orders of C, D
v_hat = yb - np.convolve(ub, g_hat)[:Nb]
r_v = _acf(v_hat, nlags=20, fft=True)
h_gpac = gpac_from(r_v)
print("\nACF of v(t), lags 1-6:", np.round(r_v[1:7], 3), f"(95% band = +/-{2/np.sqrt(Nb):.3f})")
print("H-GPAC (from ACF of v):\n", h_gpac.round(3).to_string())
print(f"Reading: the lag-1 ACF of v ({r_v[1]:+.3f}) is the largest by far; the remaining")
print(f"lags are small (|r| <= {np.abs(r_v[2:]).max():.3f}). Row j = 1 of the H-GPAC has no clear")
print("constant column, so a low-order noise model is chosen: MA(1),")
print("C = 1 + c1 q^-1 (nc = 1), D = 1 (nd = 0).")
NC_, ND_ = 1, 0
plot_gpac(h_gpac, f"Figure 19: H-GPAC Table (selected nc={NC_}, nd={ND_})",
          os.path.join(FIG_DIR, "fig19_h_gpac.png"), k_hi=1, j_hi=NC_, lab=f"nc={NC_}, nd={ND_}")

# ---- (4) LM estimation of all Box-Jenkins parameters
def bj_split(theta, nb, nf, nc, nd):
    i = 0
    B = theta[i:i + nb + 1]; i += nb + 1
    F = np.r_[1, theta[i:i + nf]]; i += nf
    C = np.r_[1, theta[i:i + nc]]; i += nc
    D = np.r_[1, theta[i:i + nd]]
    return B, F, C, D

def bj_errors(theta, y_, u_, orders):
    B, F, C, D = bj_split(theta, *orders)
    v = y_ - lfilter(B, F, u_)        # remove the input contribution
    return lfilter(D, C, v)           # e(t) = D/C * v(t)

def lm_general(err_fn, theta0, delta=1e-6, eps=1e-6, mu=0.01, mu_max=1e10, max_iter=100):
    theta = np.array(theta0, dtype=float); n = len(theta)
    e = err_fn(theta); sse = e @ e; hist = [sse]
    for it in range(max_iter):
        X = np.zeros((len(e), n))
        for i in range(n):
            td = theta.copy(); td[i] += delta
            X[:, i] = (e - err_fn(td)) / delta
        A, gvec = X.T @ X, X.T @ e
        while True:
            d = np.linalg.solve(A + mu * np.eye(n), gvec)
            e_new = err_fn(theta + d); sse_new = e_new @ e_new
            if sse_new < sse or mu > mu_max: break
            mu *= 10
        if mu > mu_max:
            print("   LM stopped: mu > mu_max"); break
        theta, e, sse, mu = theta + d, e_new, sse_new, mu / 10
        hist.append(sse)
        if np.linalg.norm(d) < eps: break
    var_e = sse / (len(e) - n)
    return theta, var_e, var_e * np.linalg.inv(A), hist

bj_orders = (NB_, NF_, NC_, ND_)
bj_names = ([f"b{i}" for i in range(NB_ + 1)] + [f"f{i}" for i in range(1, NF_ + 1)] +
            [f"c{i}" for i in range(1, NC_ + 1)] + [f"d{i}" for i in range(1, ND_ + 1)])
theta0 = np.zeros(len(bj_names)); theta0[0] = g_hat[0]        # start b0 at g(0)
bj_theta, bj_var, bj_cov, bj_hist = lm_general(
    lambda th: bj_errors(th, yb, ub, bj_orders), theta0)
print(f"\nBox-Jenkins LM estimates ({len(bj_hist)-1} iterations):")
for i, nm in enumerate(bj_names):
    sd = np.sqrt(bj_cov[i, i])
    print(f"   {nm} = {bj_theta[i]:+.5f}  std = {sd:.5f}  "
          f"CI = [{bj_theta[i]-2*sd:+.5f}, {bj_theta[i]+2*sd:+.5f}]")
print(f"   Estimated error variance sigma_e^2 = {bj_var:.6f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(len(bj_hist)), bj_hist, "o-", label="SSE")
ax.set_title("Figure 20: LM Convergence - Box-Jenkins Model")
ax.set_xlabel("Iteration"); ax.set_ylabel("SSE"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig20_bj_lm_sse.png"), dpi=200); plt.close()

# ---- (5) S and Q statistics
bj_e = bj_errors(bj_theta, yb, ub, bj_orders)
r_e = _acf(bj_e, nlags=K_LAGS, fft=True)
Q_bj = Nb * np.sum(r_e[1:] ** 2)
dof_Q = K_LAGS - (NC_ + ND_)
r_ae = xcorr(alpha, bj_e, K_LAGS) / (np.std(alpha) * np.std(bj_e))
S_bj = Nb * np.sum(r_ae ** 2)
dof_S = K_LAGS - (NB_ + NF_)
crit_Q, crit_S = chi2.ppf(0.95, dof_Q), chi2.ppf(0.95, dof_S)
print(f"\nQ = {Q_bj:.2f}  (dof {dof_Q}, chi2 crit {crit_Q:.2f}) -> residuals "
      f"{'WHITE' if Q_bj < crit_Q else 'NOT white'}")
print(f"S = {S_bj:.2f}  (dof {dof_S}, chi2 crit {crit_S:.2f}) -> residuals and input "
      f"{'UNCORRELATED' if S_bj < crit_S else 'CORRELATED'}")

# ---- (5b) Can a higher-order noise model make the residuals white?
# The MA(1) noise model fails the Q test, so larger C/D orders are tried with the
# same LM routine. A candidate is only acceptable if (i) Q and S pass, (ii) every
# parameter is significant and (iii) C and D share no (near-)common root.
print("\nNoise-order search (B = b0 + b1 q^-1, F = 1 fixed):")
print(f"{'nc':>3}{'nd':>4}{'Q':>9}{'Q crit':>9}{'S':>8}{'S crit':>9}"
      f"{'#insig.':>9}{'min |zero-pole|':>17}  verdict")
noise_search = []
for nc_, nd_ in [(1, 0), (2, 0), (3, 0), (1, 1), (2, 2), (3, 3)]:
    o_ = (NB_, NF_, nc_, nd_)
    t0_ = np.zeros(NB_ + 1 + NF_ + nc_ + nd_); t0_[0] = g_hat[0]
    th_, v_, cv_, _ = lm_general(lambda th: bj_errors(th, yb, ub, o_), t0_)
    e_ = bj_errors(th_, yb, ub, o_)
    r_ = _acf(e_, nlags=K_LAGS, fft=True)
    Q_ = Nb * np.sum(r_[1:] ** 2); cQ_ = chi2.ppf(0.95, K_LAGS - nc_ - nd_)
    ra_ = xcorr(alpha, e_, K_LAGS) / (np.std(alpha) * np.std(e_))
    S_ = Nb * np.sum(ra_ ** 2); cS_ = chi2.ppf(0.95, K_LAGS - NB_ - NF_)
    sd_ = np.sqrt(np.diag(cv_))
    n_ins = int(np.sum((th_ - 2 * sd_ < 0) & (0 < th_ + 2 * sd_)))
    _, _, C__, D__ = bj_split(th_, *o_)
    zc, pc = np.roots(C__), (np.roots(D__) if nd_ else np.array([]))
    gap = min((abs(z - p) for z in zc for p in pc), default=np.nan)
    ok = Q_ < cQ_ and S_ < cS_ and n_ins == 0 and not (gap < 0.1)
    why = ("acceptable" if ok else
           "Q fails" if Q_ >= cQ_ else
           "insignificant params" if n_ins else "near zero/pole cancellation")
    noise_search.append((nc_, nd_, Q_, cQ_, why, zc, pc))
    print(f"{nc_:>3}{nd_:>4}{Q_:>9.2f}{cQ_:>9.2f}{S_:>8.2f}{cS_:>9.2f}{n_ins:>9}"
          f"{gap:>17.3f}  {why}")
for nc_, nd_, Q_, cQ_, why, zc, pc in noise_search:
    if (nc_, nd_) == (3, 3):
        print(f"\nC roots (nc=nd=3): {np.round(zc, 3)}")
        print(f"D roots (nc=nd=3): {np.round(pc, 3)}")
print("Reading: only nc = nd = 3 passes the Q test, and it does so with a complex pair of")
print("zeros (C) sitting almost on top of a complex pair of poles (D). Those roots cancel,")
print("which reduces the noise model back to ARMA(1,1), and that fails Q again. No")
print("parsimonious noise model whitens the residuals, so the MA(1) noise model is kept;")
print("the leftover autocorrelation is tiny (|r| < 0.07) but significant because N ~ 7,000.")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
plot_acf(bj_e, lags=40, ax=ax[0]); ax[0].set_title("Figure 21a: ACF of Box-Jenkins Residuals")
ax[0].set_xlabel("Lag"); ax[0].set_ylabel("ACF")
ax[1].stem(range(K_LAGS + 1), r_ae, label="r_alpha,e(k)")
band = 2 / np.sqrt(Nb)
ax[1].axhline(band, color="red", ls="--", label="95% band"); ax[1].axhline(-band, color="red", ls="--")
ax[1].set_title("Figure 21b: Cross-correlation of Residuals and Pre-whitened Input")
ax[1].set_xlabel("Lag"); ax[1].set_ylabel("Correlation"); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig21_bj_residuals.png"), dpi=200); plt.close()

# ---- (6) h-step forecast (future input unknown -> naive: future change in 7yr = 0)
def bj_forecast(theta, y_, u_, orders, h_):
    B, F, C, D = bj_split(theta, *orders)
    e_ = bj_errors(theta, y_, u_, orders)
    u_ext = np.r_[u_, np.zeros(h_)]                 # future input changes = 0
    e_ext = np.r_[e_, np.zeros(h_)]                 # future errors = 0
    dy = lfilter(B, F, u_ext) + lfilter(C, D, e_ext)
    return dy[len(y_):]

bj_dfc = bj_forecast(bj_theta, yb, ub, bj_orders, h)
bj_fc = y_train.iloc[-1] + np.cumsum(bj_dfc)
bj_rmse = np.sqrt(np.mean((y_test.values - bj_fc) ** 2))
print(f"\n[BJ] Test RMSE (h-step, naive input forecast) = {bj_rmse:.4f}")
print("\nSection 15 complete. Figures saved: fig17-fig21.")

# ======================================================================
# SECTION 16 - RESIDUAL ANALYSIS AND DIAGNOSTIC TESTS
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 16 - RESIDUAL DIAGNOSTICS\n", "#" * 60)

# LM fit of ARIMA(2,1,2) (best ARIMA-family model by test RMSE in Section 13)
ar_theta, ar_var, ar_cov = lm_results[(2, 2)]
ar_e = lm_errors(yd_lm, ar_theta, 2, 2)
num22, den22 = np.r_[1, ar_theta[2:]], np.r_[1, ar_theta[:2]]
ar_dfc = lfilter(num22, den22, np.r_[ar_e, np.zeros(h)])[len(ar_e):]
arima_lm_fc = y_train.iloc[-1] + np.cumsum(ar_dfc)

def diagnostics(name, e_, theta, cov, var_e, fc, names, n_par, ar_poly, ma_poly):
    """n_par = number of ARMA (noise-model) parameters used for the Q-test dof."""
    print(f"\n=========== {name} ===========")
    r = _acf(e_, nlags=K_LAGS, fft=True)
    Q = len(e_) * np.sum(r[1:] ** 2); dof = K_LAGS - n_par; crit = chi2.ppf(0.95, dof)
    print(f"(a) Whiteness chi-square: Q = {Q:.2f}, dof = {dof}, chi2 crit = {crit:.2f} -> "
          f"{'WHITE' if Q < crit else 'NOT white'}")
    print(f"(b) Estimated error variance = {var_e:.6f}")
    print("    Covariance matrix of the estimated parameters:")
    print(pd.DataFrame(cov, index=names, columns=names).to_string(float_format=lambda v: f"{v:.3e}"))
    print(f"(c) Mean of residuals = {e_.mean():+.6f} -> "
          f"{'UNBIASED (mean ~ 0)' if abs(e_.mean()) < 0.01 else 'BIASED'}")
    fe = y_test.values - fc
    print(f"(d) Var(residuals) = {np.var(e_):.6f}   Var(forecast errors) = {np.var(fe):.6f}   "
          f"ratio = {np.var(fe)/np.var(e_):.1f}")
    print("    Forecast-error variance grows with the horizon (h-step errors accumulate),")
    print("    so it is much larger than the one-step residual variance.")
    zeros = np.roots(ma_poly) if len(ma_poly) > 1 else np.array([])
    poles = np.roots(ar_poly) if len(ar_poly) > 1 else np.array([])
    print(f"(e) Zeros: {np.round(zeros, 4)}   Poles: {np.round(poles, 4)}")
    canc = [(round(float(np.real(z)), 3), round(float(np.real(p)), 3))
            for z in zeros for p in poles if abs(z - p) < 0.1]
    print("    Zero/pole cancellation:", canc if canc else "none")
    print("    Final coefficient confidence intervals (theta +/- 2 std):")
    for i, nm in enumerate(names):
        sd = np.sqrt(cov[i, i])
        print(f"       {theta[i]-2*sd:+.5f} < {nm} < {theta[i]+2*sd:+.5f}"
              f"{'   <- contains 0: not significant' if theta[i]-2*sd < 0 < theta[i]+2*sd else ''}")
    if Q >= crit:
        print("    Note: with N ~ 7,000 even tiny autocorrelations (|r| ~ 0.03-0.05) are")
        print("    statistically significant; the remaining structure is very weak.")
    return canc

canc_ar = diagnostics("ARIMA(2,1,2) - LM", ar_e, ar_theta, ar_cov, ar_var, arima_lm_fc,
                      ["a1", "a2", "b1", "b2"], 4, den22, num22)
# ---- (e) continued: model simplification, done explicitly with the LM routine
print("\n    Model simplification (step 1): a2 and b2 are not significant -> drop them")
print("    and refit ARIMA(1,1,1) with LM.")
th11, v11, cv11, _ = lm_fit(yd_lm, 1, 1)
sd11 = np.sqrt(np.diag(cv11))
for nm, t_, s_ in zip(["a1", "b1"], th11, sd11):
    flag = "   <- contains 0: not significant" if t_ - 2*s_ < 0 < t_ + 2*s_ else ""
    print(f"       {t_ - 2*s_:+.5f} < {nm} < {t_ + 2*s_:+.5f}{flag}")
pole11, zero11 = -th11[0], -th11[1]
print(f"    ARIMA(1,1,1): pole = {pole11:+.4f}, zero = {zero11:+.4f}, "
      f"|zero - pole| = {abs(zero11 - pole11):.4f}")
print("    Step 2: the pole and zero are almost equal (their difference is far inside one")
print("    standard error) and neither coefficient is significant, so they cancel:")
print("    (1 + a1 q^-1) / (1 + b1 q^-1) ~ 1, which would leave a pure random walk ARIMA(0,1,0).")
print("    Section 14 showed that a single order-1 term IS significant on its own, so the")
print("    simplified model is ARIMA(0,1,1) (equivalently ARIMA(1,1,0)).")
th01, v01, cv01 = lm_results[(0, 1)]
sd01 = np.sqrt(cv01[0, 0])
print(f"    Final simplified model ARIMA(0,1,1): b1 = {th01[0]:+.5f}, "
      f"CI = [{th01[0] - 2*sd01:+.5f}, {th01[0] + 2*sd01:+.5f}] (significant)")
print(f"    Error variance: ARIMA(2,1,2) {ar_var:.6f} vs ARIMA(0,1,1) {v01:.6f} -> "
      "the 3 extra parameters buy almost nothing.")
B_, F_, C_, D_ = bj_split(bj_theta, *bj_orders)
diagnostics("Box-Jenkins - LM", bj_e, bj_theta, bj_cov, bj_var, bj_fc,
            bj_names, NC_ + ND_, D_, C_)
print("\nSection 16 complete.")
# ======================================================================
# SECTION 17 - FORECAST FUNCTION & MODEL PERFORMANCE COMPARISON
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 17 - FORECAST FUNCTION & COMPARISON\n", "#" * 60)
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

y_train, y_test = train[TARGET], test[TARGET]
h = len(y_test)

# ---- Full metric helper (MSE, RMSE, MAE) -----------------------------
def all_metrics(actual, pred):
    err = np.asarray(actual) - np.asarray(pred)
    mse = float(np.mean(err**2))
    return mse, float(np.sqrt(mse)), float(np.mean(np.abs(err)))

# ---- Recompute EVERY model's h-step forecast on the test set ----------
fc = {}
fc["Average"]  = np.full(h, y_train.mean())
fc["Naive"]    = np.full(h, y_train.iloc[-1])
slope = (y_train.iloc[-1] - y_train.iloc[0]) / (len(y_train) - 1)
fc["Drift"]    = y_train.iloc[-1] + slope * np.arange(1, h + 1)
fc["SES"]      = SimpleExpSmoothing(y_train, initialization_method="estimated").fit().forecast(h).values
fc["Holt-Winters"] = ExponentialSmoothing(y_train, trend="add", seasonal=None,
                                           damped_trend=True).fit().forecast(h).values
import statsmodels.api as sm
Xte_mlr = sm.add_constant(test[reg_features])
fc["MLR"] = ols.predict(Xte_mlr).values
fc[f"ARMA({NA},{NB}) on diff"] = arma_fc
fc["ARIMA(1,1,0)"] = ARIMA(y_train, order=(1,1,0)).fit().forecast(h).values
fc["ARIMA(0,1,1)"] = ARIMA(y_train, order=(0,1,1)).fit().forecast(h).values
fc["ARIMA(2,1,2)"] = ARIMA(y_train, order=(2,1,2)).fit().forecast(h).values
fc["SARIMA(1,1,1)(1,0,0,5)"] = sar.forecast(h).values
fc["ARIMA(2,1,2)-LM"] = arima_lm_fc
fc["Box-Jenkins(7yr)-LM"] = bj_fc

# ---- Comparison table: MSE, RMSE, MAE for every model ----------------
print(f"{'Model':<26}{'MSE':>12}{'RMSE':>12}{'MAE':>12}")
perf = {}
for name, pred in fc.items():
    mse, rmse, mae = all_metrics(y_test.values, pred)
    perf[name] = (mse, rmse, mae)
    print(f"{name:<26}{mse:>12.4f}{rmse:>12.4f}{mae:>12.4f}")

# ---- Bar chart of RMSE across all models -----------------------------
plt.figure(figsize=(12, 6))
names = list(perf.keys()); rmses = [perf[n][1] for n in names]
colors = ["#c0392b" if n.startswith("Box") else "#1f4e79" for n in names]
plt.bar(names, rmses, color=colors)
plt.xticks(rotation=45, ha="right"); plt.xlabel("Model"); plt.ylabel("Test RMSE")
plt.title("Figure 22: Test RMSE Across All Models")
from matplotlib.patches import Patch
plt.legend(handles=[Patch(color="#c0392b", label="Box-Jenkins"),
                    Patch(color="#1f4e79", label="Other models")])
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "fig22_model_rmse_compare.png"), dpi=200); plt.close()

# ---- Forecast function of the best time-series model --------------------
best_name = min((k for k in perf if k != "MLR"), key=lambda n: perf[n][1])
# LM estimates (class convention y + a1 y(t-1) + a2 y(t-2) = e + b1 e(t-1) + b2 e(t-2))
# converted to phi = -a, theta = b
p1, p2 = -ar_theta[0], -ar_theta[1]
t1, t2 = ar_theta[2], ar_theta[3]
print(f"\n--- Forecast function of the best model ({best_name}) ---")
print("ARIMA(2,1,2):  (1 - phi1*B - phi2*B^2)(1 - B) y_t = (1 + theta1*B + theta2*B^2) e_t")
print(f"Estimated: phi1 = {p1:+.5f}, phi2 = {p2:+.5f}, theta1 = {t1:+.5f}, theta2 = {t2:+.5f}")
print("One-step forecast:")
print(f"   y_hat_t = {1+p1:.5f}*y_(t-1) {-(p1-p2):+.5f}*y_(t-2) {-p2:+.5f}*y_(t-3) "
      f"{t1:+.5f}*e_(t-1) {t2:+.5f}*e_(t-2)")
print("h-step: replace unknown future y with their forecasts and future e with 0.")

# ---- Forecast function of the Box-Jenkins model --------------------------
b0, b1 = bj_theta[0], bj_theta[1]; c1 = bj_theta[2]
print("\n--- Forecast function of the Box-Jenkins model (input = 7yr) ---")
print("Model on differences (dy = change in 10yr, du = change in 7yr):")
print("   dy(t) = (b0 + b1 q^-1) du(t) + (1 + c1 q^-1) e(t)")
print(f"Estimated: b0 = {b0:.5f}, b1 = {b1:+.5f}, c1 = {c1:+.5f}")
print("One-step forecast of the 10yr level:")
print(f"   y_hat(t) = y(t-1) + {b0:.5f}*du(t) {b1:+.5f}*du(t-1) {c1:+.5f}*e(t-1)")
print("h-step: future du = 0 (naive 7yr forecast) and future e = 0, so after step 1")
print("the forecast stays at a constant level.")
print("\nSection 17 complete. Figure saved: fig22_model_rmse_compare.")

# ======================================================================
# SECTION 18 - FINAL MODEL SELECTION & PERCENTAGE IMPROVEMENT
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 18 - FINAL MODEL SELECTION\n", "#" * 60)

base_rmse = perf["Naive"][1]
# MLR attains the lowest error but uses CONTEMPORANEOUS maturities, so it is a
# concurrent regression, not a true forecaster. The final *forecasting* model is
# selected among the time-series models (base, ARMA, ARIMA, SARIMA, Box-Jenkins).
ts_models = {k: v for k, v in perf.items() if k != "MLR"}
final_name = min(ts_models, key=lambda n: ts_models[n][1])
final_rmse = perf[final_name][1]

print("Why the final model was selected (compared against ALL model families):")
print(f"{'Model':<26}{'RMSE':>10}{'% improvement vs Naive base':>30}")
for name, (mse, rmse, mae) in sorted(perf.items(), key=lambda kv: kv[1][1]):
    imp = (base_rmse - rmse) / base_rmse * 100
    print(f"{name:<26}{rmse:>10.4f}{imp:>29.1f}%")

improve = (base_rmse - final_rmse) / base_rmse * 100
print(f"\nBase model (Naive, Section 11) RMSE = {base_rmse:.4f}")
print(f"FINAL selected model                = {final_name}")
print(f"FINAL model RMSE                     = {final_rmse:.4f}")
print(f"Performance improvement over base   = {improve:.1f}%")
print("\nJustification:")
print(f" - {final_name} has the lowest test RMSE among the true forecasting models.")
print("   MLR is excluded: it uses same-day maturities that are not known in advance,")
print("   so it is a concurrent regression, not a forecaster.")
ts_sorted = sorted(ts_models.items(), key=lambda kv: kv[1][1])
spread = ts_sorted[-1][1][1] - ts_sorted[0][1][1]
close = [n for n, v in ts_sorted if (v[1] - final_rmse) / final_rmse < 0.05]
print(f" - Models within 5% of the best RMSE: {close}")
print(" - The small gaps between ARIMA-type models and the naive forecast show the")
print("   10yr level behaves close to a random walk over a multi-year horizon.")
print("\nSection 18 complete.")

# ======================================================================
# SECTION 19 - h-STEP AHEAD PREDICTIONS
# ======================================================================
print("\n", "#" * 60, "\n# SECTION 19 - h-STEP AHEAD PREDICTIONS\n", "#" * 60)

final_fc = pd.Series(fc[final_name], index=y_test.index)
fc_err = y_test.values - final_fc.values
mse_f, rmse_f, mae_f = all_metrics(y_test.values, final_fc.values)
print(f"h-step-ahead forecast over the full test set (h = {h} business days)")
print(f"   MSE={mse_f:.4f}  RMSE={rmse_f:.4f}  MAE={mae_f:.4f}")
print(f"   Forecast-error mean={fc_err.mean():.4f}  variance={fc_err.var():.4f}")

# ---- Main plot: predicted vs true (test set) -------------------------
plt.figure(figsize=(12, 6))
plt.plot(y_train.index[-300:], y_train.iloc[-300:], color="#1f4e79", lw=0.7, label="Train (last 300)")
plt.plot(y_test.index, y_test, color="black", lw=1.0, label="Test (actual)")
plt.plot(final_fc.index, final_fc, color="red", lw=1.0, label=f"{final_name} h-step forecast")
plt.title("Figure 23: h-Step Ahead Forecast vs True Test Values (Final Model)")
plt.xlabel("Date"); plt.ylabel("Yield (%)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig23_hstep_forecast.png"), dpi=200); plt.close()

# ---- Zoomed plot: test window only -----------------------------------
plt.figure(figsize=(12, 6))
plt.plot(y_test.index, y_test, color="black", lw=1.0, label="Test (actual)")
plt.plot(final_fc.index, final_fc, color="red", lw=1.0, alpha=.8, label="Forecast")
plt.title("Figure 24: h-Step Forecast vs Test (Test Window, Zoomed)")
plt.xlabel("Date"); plt.ylabel("Yield (%)"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig24_hstep_zoom.png"), dpi=200); plt.close()

print(f"Observations: the {final_name} forecast is nearly flat over the {h}-day horizon,")
print(f"while the actual 10yr moved from {y_test.iloc[0]:.2f}% to {y_test.iloc[-1]:.2f}% "
      f"(range {y_test.min():.2f}-{y_test.max():.2f}%).")
print("Long-horizon forecasts of a near-random-walk series converge to the last level,")
print("so the large rate moves in the test window are not predictable from the past series.")
# ---- Export for the dashboard (dashboard/app.py) so it shows exactly the report's results
out = pd.DataFrame(fc, index=y_test.index)
out.insert(0, "Actual", y_test.values)
out.index.name = "date"
out.to_csv(os.path.join(OUT_DIR, "model_forecasts.csv"))
pd.DataFrame({"model": list(perf), "MSE": [perf[k][0] for k in perf],
              "RMSE": [perf[k][1] for k in perf], "MAE": [perf[k][2] for k in perf],
              "final": [k == final_name for k in perf]}).to_csv(
                 os.path.join(OUT_DIR, "model_metrics.csv"), index=False)
print("Saved dashboard/model_forecasts.csv and model_metrics.csv (read by dashboard/app.py).")
print("\nSection 19 complete. Figures saved: fig23_hstep_forecast, fig24_hstep_zoom.")