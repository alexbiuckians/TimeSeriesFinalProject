"""
DATS 6313 - Final Term Project - Section 20 (bonus)
Interactive Dashboard (Dash + Flask) for the U.S. Treasury 10-Year Yield project.
Author: Alex Biuckians

The dashboard shows the SAME results as the report: it reads the three CSV files
written into this folder by the main script (DATS_6313_Time_Series_Analysis_Final_Project_December_9_2026.py)
instead of re-fitting its own models.
    treasury_clean.csv    cleaned business-day dataset (Section 6)
    model_forecasts.csv   h-step test-set forecasts of every model (Section 17)
    model_metrics.csv     MSE / RMSE / MAE of every model + the final model flag (Section 18)

LOCAL RUN (from the project's top folder):
    pip install -r dashboard/requirements.txt
    python DATS_6313_Time_Series_Analysis_Final_Project_December_9_2026.py      (run first - creates the three CSV files)
    python dashboard/app.py
    open http://127.0.0.1:8050 in your browser

GCP (App Engine): see readme.txt -> cd dashboard, then gcloud app deploy
"""

import os
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, dcc, html, Input, Output

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = "10 yr"

# ----------------------------------------------------------------------
# Load the outputs of the main script (saved next to this file)
# ----------------------------------------------------------------------
df = pd.read_csv(os.path.join(HERE, "treasury_clean.csv"), index_col=0, parse_dates=True)
fcs = pd.read_csv(os.path.join(HERE, "model_forecasts.csv"), index_col=0, parse_dates=True)
metrics = pd.read_csv(os.path.join(HERE, "model_metrics.csv"))

y = df[TARGET]
maturities = list(df.columns)
split = int(len(df) * 0.8)                      # same 80/20 split as the report
y_train = y.iloc[:split]
y_test = fcs["Actual"]
model_names = [c for c in fcs.columns if c != "Actual"]
FINAL = metrics.loc[metrics["final"], "model"].iloc[0]
BASE_RMSE = float(metrics.loc[metrics["model"] == "Naive", "RMSE"].iloc[0])

# ----------------------------------------------------------------------
# Dash app
# ----------------------------------------------------------------------
app = Dash(__name__, suppress_callback_exceptions=True)   # tab content is created dynamically
server = app.server            # Flask server - gunicorn serves this on GCP
app.title = "Treasury 10Y Forecasting Dashboard"

app.layout = html.Div(style={"fontFamily": "Arial", "margin": "20px"}, children=[
    html.H1("U.S. Treasury 10-Year Yield - Time Series Dashboard"),
    html.P("DATS 6313 Final Term Project | Alex Biuckians"),
    dcc.Tabs(id="tabs", value="tab-data", children=[
        dcc.Tab(label="1. Data Explorer", value="tab-data"),
        dcc.Tab(label="2. Correlation", value="tab-corr"),
        dcc.Tab(label="3. Rolling Stats", value="tab-roll"),
        dcc.Tab(label="4. Model Comparison", value="tab-models"),
        dcc.Tab(label="5. Forecasts", value="tab-forecast"),
    ]),
    html.Div(id="tab-content", style={"marginTop": "20px"}),
])


@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render_tab(tab):
    if tab == "tab-data":
        return html.Div([
            html.H3("Yield curve over time"),
            html.Label("Select maturities to plot:"),
            dcc.Dropdown(id="mat-dropdown",
                         options=[{"label": m, "value": m} for m in maturities],
                         value=[TARGET], multi=True),
            dcc.Graph(id="ts-graph"),
        ])

    if tab == "tab-corr":
        fig = px.imshow(df.corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Pearson Correlation of Maturities")
        return dcc.Graph(figure=fig)

    if tab == "tab-roll":
        return html.Div([
            html.Label("Rolling window (business days):"),
            dcc.Slider(id="win-slider", min=21, max=504, step=21, value=252,
                       marks={21: "1m", 63: "3m", 126: "6m", 252: "1y", 504: "2y"}),
            dcc.Checklist(id="diff-check", options=[{"label": " First-differenced series",
                                                     "value": "diff"}], value=[]),
            dcc.Graph(id="roll-mean"), dcc.Graph(id="roll-var"),
        ])

    if tab == "tab-models":
        m = metrics.sort_values("RMSE")
        colors = ["#c0392b" if f else ("#999999" if n == "MLR" else "#1f4e79")
                  for n, f in zip(m["model"], m["final"])]
        fig = go.Figure(go.Bar(x=m["model"], y=m["RMSE"], marker_color=colors))
        fig.update_layout(title="Test RMSE by Model (lower is better; red = final model, "
                                "grey = MLR, a concurrent regression, not a forecaster)",
                          xaxis_title="Model", yaxis_title="Test RMSE")
        fr = float(metrics.loc[metrics["final"], "RMSE"].iloc[0])
        return html.Div([
            dcc.Graph(figure=fig),
            html.H4(f"Final model: {FINAL} - RMSE = {fr:.4f} "
                    f"({(BASE_RMSE - fr) / BASE_RMSE * 100:.1f}% better than the naive base model)"),
            html.Table([html.Tr([html.Th(c, style={"padding": "4px 12px"})
                                 for c in ["Model", "MSE", "RMSE", "MAE"]])] +
                       [html.Tr([html.Td(r.model, style={"padding": "4px 12px"})] +
                                [html.Td(f"{getattr(r, c):.4f}", style={"padding": "4px 12px"})
                                 for c in ["MSE", "RMSE", "MAE"]])
                        for r in m.itertuples()]),
        ])

    if tab == "tab-forecast":
        return html.Div([
            html.Label("Models to overlay on the test set:"),
            dcc.Dropdown(id="model-dropdown",
                         options=[{"label": n, "value": n} for n in model_names],
                         value=[FINAL], multi=True),
            dcc.Graph(id="fc-graph"),
        ])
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


@app.callback(Output("roll-mean", "figure"), Output("roll-var", "figure"),
              Input("win-slider", "value"), Input("diff-check", "value"))
def update_roll(win, diff):
    s = y.diff().dropna() if "diff" in (diff or []) else y
    label = "Differenced 10yr" if "diff" in (diff or []) else "10yr Yield"
    f1 = go.Figure([go.Scatter(x=s.index, y=s, name=label, line=dict(width=1)),
                    go.Scatter(x=s.index, y=s.rolling(win).mean(), name=f"Rolling mean ({win}d)",
                               line=dict(color="red"))])
    f1.update_layout(title=f"Rolling Mean - {label}", xaxis_title="Date", yaxis_title="Value")
    f2 = go.Figure([go.Scatter(x=s.index, y=s.rolling(win).var(), name=f"Rolling variance ({win}d)",
                               line=dict(color="green"))])
    f2.update_layout(title=f"Rolling Variance - {label}", xaxis_title="Date", yaxis_title="Variance")
    return f1, f2


@app.callback(Output("fc-graph", "figure"), Input("model-dropdown", "value"))
def update_fc(selected):
    selected = selected or [FINAL]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_train.index[-300:], y=y_train.iloc[-300:], name="Train (last 300)",
                             line=dict(color="#1f4e79", width=1)))
    fig.add_trace(go.Scatter(x=y_test.index, y=y_test, name="Test (actual)",
                             line=dict(color="black", width=1)))
    for n in selected:
        fig.add_trace(go.Scatter(x=fcs.index, y=fcs[n], name=f"{n} forecast",
                                 line=dict(width=1.5)))
    fig.update_layout(title="h-Step Forecasts vs Test Set", xaxis_title="Date",
                      yaxis_title="Yield (%)", hovermode="x unified")
    return fig


if __name__ == "__main__":
    # Locally: http://127.0.0.1:8050 . On GCP the PORT variable is set by the platform.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8050)), debug=False)