"""
DATS 6313 - Final Term Project - Section 20
Interactive Dashboard (Dash + Flask) for the U.S. Treasury 10-Year Yield project.

Reads treasury_clean.csv (produced by Final_Project.py) and serves an
interactive web app with tabs for the data, stationarity, decomposition,
model comparison, and the final forecast.

LOCAL RUN (VS Code):
    pip install dash plotly pandas numpy statsmodels
    python Final_Project.py      (run first - creates treasury_clean.csv)
    python app.py
    open http://127.0.0.1:8050  in your browser
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, dcc, html, Input, Output

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

# Run from this script's folder so treasury_clean.csv is always found
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# ----------------------------------------------------------------------
# Load the cleaned data (produced by the main project script)
# ----------------------------------------------------------------------
CLEAN_CSV = "treasury_clean.csv"
TARGET = "10 yr"

df = pd.read_csv(CLEAN_CSV, index_col=0, parse_dates=True)
y = df[TARGET]
maturities = list(df.columns)

# 80/20 split (same as the report)
split = int(len(df) * 0.8)
train, test = df.iloc[:split], df.iloc[split:]
y_train, y_test = train[TARGET], test[TARGET]
h = len(y_test)

# ----------------------------------------------------------------------
# Precompute model forecasts once at startup (so the app is fast)
# ----------------------------------------------------------------------
def rmse(a, p): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(p)) ** 2)))

results = {}
results["Average"] = (np.full(h, y_train.mean()), None)
results["Naive"]   = (np.full(h, y_train.iloc[-1]), None)
slope = (y_train.iloc[-1] - y_train.iloc[0]) / (len(y_train) - 1)
results["Drift"]   = (y_train.iloc[-1] + slope * np.arange(1, h + 1), None)
results["SES"]     = (SimpleExpSmoothing(y_train, initialization_method="estimated").fit().forecast(h).values, None)

# Box-Jenkins: ARIMAX with 7yr input
x_train = train["7 yr"].bfill().ffill()
bj = SARIMAX(y_train, exog=x_train, order=(1, 1, 1),
             enforce_stationarity=False, enforce_invertibility=False).fit(disp=0)
x_test_fc = np.full(h, x_train.iloc[-1])   # 7yr not known in advance -> naive forecast
bj_fc = bj.forecast(h, exog=x_test_fc).values
results["Box-Jenkins (7yr)"] = (bj_fc, None)

rmse_table = {name: rmse(y_test.values, pred) for name, (pred, _) in results.items()}

# ----------------------------------------------------------------------
# Dash app
# ----------------------------------------------------------------------
app = Dash(__name__)
server = app.server          # <-- Flask server (needed for GCP later)
app.title = "Treasury 10Y Forecasting Dashboard"

app.layout = html.Div(style={"fontFamily": "Arial", "margin": "20px"}, children=[
    html.H1("U.S. Treasury 10-Year Yield - Time Series Dashboard"),
    html.P("DATS 6313 Final Term Project | Alex Biuckians"),
    dcc.Tabs(id="tabs", value="tab-data", children=[
        dcc.Tab(label="1. Data Explorer", value="tab-data"),
        dcc.Tab(label="2. Correlation", value="tab-corr"),
        dcc.Tab(label="3. Rolling Stats", value="tab-roll"),
        dcc.Tab(label="4. Model Comparison", value="tab-models"),
        dcc.Tab(label="5. Final Forecast", value="tab-forecast"),
    ]),
    html.Div(id="tab-content", style={"marginTop": "20px"}),
])


@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render_tab(tab):
    if tab == "tab-data":
        return html.Div([
            html.H3("Yield curve over time"),
            html.Label("Select maturities to plot:"),
            dcc.Dropdown(id="mat-dropdown", options=[{"label": m, "value": m} for m in maturities],
                         value=[TARGET], multi=True),
            dcc.Graph(id="ts-graph"),
        ])
    if tab == "tab-corr":
        fig = px.imshow(df.corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Pearson Correlation of Maturities")
        return dcc.Graph(figure=fig)
    if tab == "tab-roll":
        rm = y.rolling(252).mean(); rv = y.rolling(252).var()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y.index, y=y, name="10yr Yield", line=dict(width=1)))
        fig.add_trace(go.Scatter(x=rm.index, y=rm, name="Rolling Mean (252d)", line=dict(color="red")))
        fig.update_layout(title="Rolling Mean of 10yr Yield", xaxis_title="Date", yaxis_title="Yield (%)")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=rv.index, y=rv, name="Rolling Variance (252d)", line=dict(color="green")))
        fig2.update_layout(title="Rolling Variance of 10yr Yield", xaxis_title="Date", yaxis_title="Variance")
        return html.Div([dcc.Graph(figure=fig), dcc.Graph(figure=fig2)])
    if tab == "tab-models":
        names = list(rmse_table.keys()); vals = [rmse_table[n] for n in names]
        best = min(rmse_table, key=rmse_table.get)       # picks the winner automatically
        fig = px.bar(x=names, y=vals, labels={"x": "Model", "y": "Test RMSE"},
                     title="Test RMSE by Model (lower is better)")
        return html.Div([
            dcc.Graph(figure=fig),
            html.H4(f"Lowest test RMSE: {best} - RMSE = {rmse_table[best]:.4f}"),
        ])
    if tab == "tab-forecast":
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y_train.index[-300:], y=y_train.iloc[-300:],
                                 name="Train", line=dict(color="#1f4e79", width=1)))
        fig.add_trace(go.Scatter(x=y_test.index, y=y_test, name="Test (actual)",
                                 line=dict(color="black", width=1)))
        fig.add_trace(go.Scatter(x=y_test.index, y=bj_fc, name="Box-Jenkins forecast",
                                 line=dict(color="red", width=1)))
        fig.update_layout(title="Final Model h-Step Forecast vs Test",
                          xaxis_title="Date", yaxis_title="Yield (%)")
        return dcc.Graph(figure=fig)
    return html.Div("Select a tab.")


@app.callback(Output("ts-graph", "figure"), Input("mat-dropdown", "value"))
def update_ts(selected):
    selected = selected or [TARGET]
    fig = go.Figure()
    for m in selected:
        fig.add_trace(go.Scatter(x=df.index, y=df[m], name=m, line=dict(width=1)))
    fig.update_layout(title="Treasury Yields Over Time", xaxis_title="Date",
                      yaxis_title="Yield (%)", hovermode="x unified")
    return fig


if __name__ == "__main__":
    app.run(debug=True)