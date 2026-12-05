DATS 6313 - Time Series Analysis and Modeling - Final Term Project
Forecasting the U.S. 10-Year Treasury Yield
Author: Alex Biuckians
======================================================================

FOLDER LAYOUT
  DATS_6313_Time_Series_Analysis_Final_Project_December_9_2026.py
                        Main project script (Sections 6-19)
  readme.txt            This file
  data/
    par-yield-curve-rates-1990-2023.csv
                        Dataset: U.S. Treasury daily par yield curve rates,
                        1990-2023 (the script also accepts the original
                        .xlsx version with the same name)
  figures/              fig1 ... fig24 PNG figures used in the report
                        (written by the main script)
  dashboard/
    app.py              Interactive dashboard (Section 20, bonus)
    requirements.txt    Packages needed by the dashboard
    app.yaml, .gcloudignore
                        Google Cloud (App Engine) deployment files
    treasury_clean.csv, model_forecasts.csv, model_metrics.csv
                        Results written by the main script and read by app.py

REQUIREMENTS
  Python 3.10 or newer
  pip install pandas numpy matplotlib seaborn statsmodels scikit-learn scipy openpyxl
  pip install -r dashboard/requirements.txt   (dash, plotly, gunicorn for the dashboard)

HOW TO RUN (in this order, from this top folder)
  1. Keep the folder layout above. The dataset must be in the data/ folder
     (the script also finds it if it is placed next to the script).

  2. Run the main script (in PyCharm: right-click the script > Run, or from
     a terminal):
         python DATS_6313_Time_Series_Analysis_Final_Project_December_9_2026.py
     It takes about 30-60 seconds. All results print to the console
     (Sections 6-19), and the script writes:
       - figures/fig1 ... fig24      PNG figures used in the report
       - dashboard/treasury_clean.csv    cleaned dataset
       - dashboard/model_forecasts.csv   h-step forecasts of every model on the test set
       - dashboard/model_metrics.csv     MSE / RMSE / MAE of every model and the final model
     The figures/ and dashboard/ folders are created if they do not exist.

  3. Run the dashboard (it reads the three CSV files from step 2, so it shows
     exactly the same results as the report):
         python dashboard/app.py
     Open http://127.0.0.1:8050 in a browser. Tabs: data explorer, correlation
     heatmap, rolling mean/variance (adjustable window, raw or differenced),
     model comparison table and chart, and forecasts of any model vs the test set.

PUBLIC DASHBOARD (GCP)
  Deployed URL: <paste your App Engine URL here, e.g. https://PROJECT-ID.uc.r.appspot.com>
  To redeploy (Google Cloud SDK installed, project with App Engine enabled):
         cd dashboard
         gcloud app deploy
  Only app.py, requirements.txt, app.yaml and the three CSV files in the
  dashboard/ folder are uploaded (see dashboard/.gcloudignore), so run the
  main script before deploying.
