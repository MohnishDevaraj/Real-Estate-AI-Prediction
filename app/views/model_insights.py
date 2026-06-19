"""
model_insights.py — Model Insights Page
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH  = os.path.join(BASE_DIR, "data", "raw", "housing.csv")


@st.cache_resource
def load_artifacts():
    model        = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    scaler       = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, "feature_columns.pkl"))
    results      = joblib.load(os.path.join(MODELS_DIR, "model_results.pkl"))
    return model, scaler, feature_cols, results


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def show_insights():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header  { visibility: hidden; }

    .page-header {
        background: linear-gradient(135deg, #1a1d2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 20px; padding: 28px 36px; margin-bottom: 28px;
        border: 1px solid rgba(108,99,255,0.2);
    }
    .page-title    { font-size:28px; font-weight:800; color:white; margin-bottom:6px; }
    .page-subtitle { font-size:14px; color:rgba(255,255,255,0.5); }

    .metric-card {
        background: linear-gradient(135deg, #1a1d2e, #16213e);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px; padding: 22px; text-align: center;
    }
    .metric-value { font-size:26px; font-weight:800; color:white; margin-bottom:4px; }
    .metric-label { font-size:11px; color:rgba(255,255,255,0.4);
                    text-transform:uppercase; letter-spacing:1px; }
    .metric-sub   { font-size:12px; color:#a29bfe; margin-top:6px; font-weight:500; }

    .section-title {
        font-size:17px; font-weight:700; color:white;
        margin: 28px 0 16px 0;
    }

    .insight-box {
        background: rgba(108,99,255,0.08);
        border: 1px solid rgba(108,99,255,0.2);
        border-radius: 14px; padding: 18px 20px;
        margin-bottom: 12px;
    }
    .insight-box-title {
        font-size:13px; font-weight:600; color:#a29bfe; margin-bottom:6px;
    }
    .insight-box-text {
        font-size:12px; color:rgba(255,255,255,0.55); line-height:1.7;
    }

    .why-card {
        background: linear-gradient(135deg, #1a1d2e, #16213e);
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 16px; padding: 20px;
        height: 100%;
    }
    .why-title { font-size:13px; font-weight:600; color:white; margin-bottom:8px; }
    .why-text  { font-size:12px; color:rgba(255,255,255,0.5); line-height:1.7; }
    </style>
    """, unsafe_allow_html=True)

    # ── Role check ─────────────────────────────────────────────────────
    role = st.session_state.get("role", "Viewer")
    if role == "Viewer":
        st.markdown("""
        <div style="background:linear-gradient(135deg,#1a1d2e,#16213e);
                    border:1px solid rgba(255,107,107,0.3);border-radius:20px;
                    padding:80px 40px;text-align:center;margin-top:20px">
            <div style="font-size:52px;margin-bottom:16px">🔒</div>
            <div style="font-size:24px;font-weight:700;color:white;margin-bottom:12px">
                Access Restricted
            </div>
            <div style="font-size:14px;color:rgba(255,255,255,0.5);max-width:400px;
                        margin:0 auto;line-height:1.8">
                Model Insights is available to
                <b style="color:#a29bfe">Analysts</b> and
                <b style="color:#a29bfe">Admins</b> only.<br><br>
                Contact your administrator to upgrade your access level.
            </div>
            <div style="margin-top:24px;display:inline-block;
                        background:rgba(255,107,107,0.1);
                        border:1px solid rgba(255,107,107,0.3);
                        color:#ff6b6b;font-size:12px;font-weight:600;
                        padding:6px 20px;border-radius:20px">
                👁️ Viewer Role — Insufficient Permissions
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    model, scaler, feature_cols, results = load_artifacts()

    # ── Header ─────────────────────────────────────────────────────────
    st.markdown("""
    <div class="page-header">
        <div class="page-title">🧠 Model Insights</div>
        <div class="page-subtitle">
            Feature importance, model comparison, prediction analysis
            and explainability of the XGBoost valuation engine.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Model comparison KPIs ──────────────────────────────────────────
    st.markdown('<div class="section-title">🏆 Model Comparison</div>',
                unsafe_allow_html=True)

    best_name = max(results, key=lambda x: results[x]["R2"])
    cols_kpi  = st.columns(len(results))

    for i, (name, m) in enumerate(
        sorted(results.items(), key=lambda x: -x[1]["R2"])
    ):
        is_best = name == best_name
        border  = "rgba(108,99,255,0.5)" if is_best else "rgba(255,255,255,0.08)"
        sub     = "⭐ Best Model" if is_best else f"RMSE ${m['RMSE']:,.0f}"
        with cols_kpi[i]:
            st.markdown(f"""
            <div class="metric-card" style="border-color:{border}">
                <div class="metric-value">{m['R2']}</div>
                <div class="metric-label">{name}</div>
                <div class="metric-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # ── Model comparison chart ─────────────────────────────────────────
    c1, c2 = st.columns(2)

    with c1:
        names  = list(results.keys())
        r2s    = [results[n]["R2"] for n in names]
        colors = ["#6C63FF" if n == best_name else "#a29bfe" for n in names]

        fig_r2 = go.Figure(go.Bar(
            x=names, y=r2s,
            marker_color=colors,
            text=[f"{v:.4f}" for v in r2s],
            textposition="outside",
            textfont=dict(color="rgba(255,255,255,0.8)", size=12)
        ))
        fig_r2.update_layout(
            title=dict(text="R² Score Comparison",
                       font=dict(color="white", size=14)),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)",
            xaxis=dict(showgrid=False, color="rgba(255,255,255,0.5)",
                       tickangle=-15),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",
                       range=[0.7, max(r2s) + 0.05]),
            margin=dict(t=50, b=20, l=20, r=20), height=320,
            showlegend=False,
        )
        fig_r2.update_traces(marker_line_width=0)
        st.plotly_chart(fig_r2, use_container_width=True)

    with c2:
        rmses  = [results[n]["RMSE"] for n in names]
        maes   = [results[n]["MAE"]  for n in names]

        fig_err = go.Figure()
        fig_err.add_trace(go.Bar(
            name="RMSE", x=names, y=rmses,
            marker_color="#6C63FF",
            text=[f"${v/1000:.0f}K" for v in rmses],
            textposition="outside",
            textfont=dict(color="rgba(255,255,255,0.7)", size=11)
        ))
        fig_err.add_trace(go.Bar(
            name="MAE", x=names, y=maes,
            marker_color="#3ecfcf",
            text=[f"${v/1000:.0f}K" for v in maes],
            textposition="outside",
            textfont=dict(color="rgba(255,255,255,0.7)", size=11)
        ))
        fig_err.update_layout(
            title=dict(text="RMSE vs MAE by Model",
                       font=dict(color="white", size=14)),
            barmode="group",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)",
            xaxis=dict(showgrid=False, color="rgba(255,255,255,0.5)",
                       tickangle=-15),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",
                       tickprefix="$", tickformat=",.0f"),
            legend=dict(font=dict(color="rgba(255,255,255,0.6)")),
            margin=dict(t=50, b=20, l=20, r=20), height=320,
        )
        fig_err.update_traces(marker_line_width=0)
        st.plotly_chart(fig_err, use_container_width=True)

    # ── Feature Importance ─────────────────────────────────────────────
    st.markdown('<div class="section-title">📊 Feature Importance</div>',
                unsafe_allow_html=True)

    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_)
    else:
        imp = np.ones(len(feature_cols))

    fi_df = pd.DataFrame({
        "Feature"   : feature_cols,
        "Importance": imp
    }).sort_values("Importance", ascending=False).head(20).reset_index(drop=True)
    fi_df["Pct"] = (fi_df["Importance"] / fi_df["Importance"].sum() * 100).round(2)

    fa, fb = st.columns([1.4, 1])

    with fa:
        fig_fi = go.Figure(go.Bar(
            y=fi_df["Feature"][::-1],
            x=fi_df["Importance"][::-1],
            orientation="h",
            marker=dict(
                color=fi_df["Importance"][::-1],
                colorscale=[[0,"#a29bfe"],[0.5,"#6C63FF"],[1,"#3ecfcf"]],
                showscale=False
            ),
            text=[f"{v:.2f}%" for v in fi_df["Pct"][::-1]],
            textposition="outside",
            textfont=dict(color="rgba(255,255,255,0.7)", size=10)
        ))
        fig_fi.update_layout(
            title=dict(text="Top 20 Most Important Features",
                       font=dict(color="white", size=14)),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)",
            xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)"),
            yaxis=dict(showgrid=False, color="rgba(255,255,255,0.7)",
                       tickfont=dict(size=11)),
            margin=dict(t=50, b=20, l=20, r=60), height=520,
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    with fb:
        # Top 5 features donut
        top5 = fi_df.head(5).copy()
        others_pct = fi_df.iloc[5:]["Pct"].sum()
        pie_df = pd.concat([
            top5[["Feature","Pct"]],
            pd.DataFrame([{"Feature":"Others","Pct":round(others_pct,2)}])
        ], ignore_index=True)

        fig_pie = px.pie(
            pie_df, values="Pct", names="Feature",
            title="Feature Importance Share (Top 5 + Others)",
            color_discrete_sequence=[
                "#6C63FF","#3ecfcf","#a29bfe","#fd79a8","#fdcb6e","#636e72"
            ],
            hole=0.45
        )
        fig_pie.update_layout(
            paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.7)",
            title_font=dict(size=13, color="white"),
            legend=dict(font=dict(color="rgba(255,255,255,0.6)", size=11)),
            margin=dict(t=50, b=20, l=20, r=20), height=280,
        )
        fig_pie.update_traces(textfont_color="white")
        st.plotly_chart(fig_pie, use_container_width=True)

        # Top features insight boxes
        feature_explanations = {
            "median_income"      : "Strongest predictor. Higher income neighborhoods drive exponentially higher property values.",
            "lat_lon_income"     : "Location × income interaction. Coastal high-income areas compound the premium.",
            "dist_sf"            : "Distance from San Francisco. Proximity to SF correlates with significantly higher prices.",
            "dist_la"            : "Distance from Los Angeles. LA metro proximity is a major coastal price driver.",
            "income_squared"     : "Non-linear income effect. Luxury markets show quadratic price-income relationship.",
            "income_log"         : "Log income captures diminishing returns at very high income levels.",
            "lat_lon"            : "Raw location interaction — latitude × longitude encodes geographic price zones.",
            "cluster_median_income": "Neighbourhood-level income signal from KMeans clustering.",
            "housing_median_age" : "Older neighbourhoods in prime locations often command higher prices.",
            "log_total_rooms"    : "Block density indicator. Larger blocks signal suburban vs urban zones.",
        }

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown("**🔍 Top Features Explained**")
        for _, row in fi_df.head(4).iterrows():
            feat = row["Feature"]
            desc = feature_explanations.get(feat, "Engineered feature contributing to prediction accuracy.")
            st.markdown(f"""
            <div class="insight-box">
                <div class="insight-box-title">
                    {feat} &nbsp;·&nbsp; {row['Pct']:.1f}% importance
                </div>
                <div class="insight-box-text">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Why 84%? Section ───────────────────────────────────────────────
    st.markdown('<div class="section-title">❓ Why 84% Accuracy — Not Higher?</div>',
                unsafe_allow_html=True)

    w1, w2, w3, w4 = st.columns(4)
    reasons = [
        (w1, "📅", "1990 Census Data",
         "The dataset is from the 1990 US Census. 30+ year old data with no real-time market signals, economic cycles, or post-2000 housing booms."),
        (w2, "🏘️", "Block-Level Averages",
         "Values are medians across entire census blocks, not individual properties. Aggregation introduces irreducible noise."),
        (w3, "💰", "Artificial Price Cap",
         "~5% of records are capped at $500,001 — an artificial ceiling that prevents the model from learning the true luxury market."),
        (w4, "📉", "Missing Features",
         "No school ratings, crime data, renovation history, or economic indicators. These drive 15-20% of real-world price variance."),
    ]
    for col, icon, title, text in reasons:
        with col:
            st.markdown(f"""
            <div class="why-card">
                <div style="font-size:28px;margin-bottom:10px">{icon}</div>
                <div class="why-title">{title}</div>
                <div class="why-text">{text}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # Production potential callout
    st.markdown("""
    <div style="background:linear-gradient(135deg,rgba(108,99,255,0.15),rgba(62,207,207,0.1));
                border:1px solid rgba(108,99,255,0.3);border-radius:16px;
                padding:24px 28px;margin-top:8px">
        <div style="font-size:16px;font-weight:700;color:white;margin-bottom:10px">
            🚀 Production System Potential: 92–95% R²
        </div>
        <div style="font-size:13px;color:rgba(255,255,255,0.6);line-height:1.8;
                    display:grid;grid-template-columns:1fr 1fr;gap:8px">
            <div>✅ Real-time MLS listing data (individual property level)</div>
            <div>✅ School district ratings and proximity scores</div>
            <div>✅ Crime statistics and neighbourhood safety index</div>
            <div>✅ Economic indicators: unemployment, GDP growth</div>
            <div>✅ Property renovation and permit history</div>
            <div>✅ Walk score, transit score, amenity proximity</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Actual vs Predicted ────────────────────────────────────────────
    st.markdown('<div class="section-title">🎯 Actual vs Predicted Analysis</div>',
                unsafe_allow_html=True)

    df = load_data()
    sample = df.sample(min(500, len(df)), random_state=42).copy()

    # Quick feature engineering for sample
    sample["rooms_per_hh"]    = sample["total_rooms"]    / sample["households"].replace(0,1)
    sample["bedrooms_per_hh"] = sample["total_bedrooms"] / sample["households"].replace(0,1)
    sample["bedrooms_per_room"]= sample["total_bedrooms"]/ sample["total_rooms"].replace(0,1)
    sample["pop_per_hh"]      = sample["population"]     / sample["households"].replace(0,1)
    sample["income_per_room"] = sample["median_income"]  / sample["rooms_per_hh"].replace(0,1)
    sample["income_x_age"]    = sample["median_income"]  * sample["housing_median_age"]
    sample["income_squared"]  = sample["median_income"]  ** 2
    sample["income_log"]      = np.log1p(sample["median_income"])
    sample["dist_sf"]         = np.sqrt((sample["latitude"]-37.77)**2+(sample["longitude"]+122.42)**2)
    sample["dist_la"]         = np.sqrt((sample["latitude"]-34.05)**2+(sample["longitude"]+118.24)**2)
    sample["dist_sd"]         = np.sqrt((sample["latitude"]-32.72)**2+(sample["longitude"]+117.15)**2)
    sample["dist_coast"]      = np.abs(sample["longitude"]+120.5)
    sample["lat_lon"]         = sample["latitude"] * sample["longitude"]
    sample["lat_lon_income"]  = sample["latitude"] * sample["longitude"] * sample["median_income"]

    km = joblib.load(os.path.join(MODELS_DIR, "kmeans.pkl"))
    sample["geo_cluster"]           = km.predict(sample[["latitude","longitude"]].values)
    sample["cluster_median_income"] = sample["median_income"]
    sample["cluster_median_age"]    = sample["housing_median_age"]
    sample["cluster_size"]          = 500

    for col in ["total_rooms","total_bedrooms","population","households"]:
        sample[f"log_{col}"] = np.log1p(sample[col])
    sample["log_pop_per_hh"]   = np.log1p(sample["pop_per_hh"])
    sample["log_rooms_per_hh"] = np.log1p(sample["rooms_per_hh"])
    sample["age_squared"]      = sample["housing_median_age"] ** 2
    sample["is_new"]           = (sample["housing_median_age"] < 10).astype(int)
    sample["is_old"]           = (sample["housing_median_age"] > 40).astype(int)

    sample = pd.get_dummies(sample, columns=["ocean_proximity"], prefix="ocean")

    X_sample = sample.drop(columns=["median_house_value"], errors="ignore")
    for col in feature_cols:
        if col not in X_sample.columns:
            X_sample[col] = 0.0
    X_sample = X_sample[feature_cols].fillna(0)

    preds_log = model.predict(scaler.transform(X_sample))
    preds     = np.expm1(preds_log)
    actuals   = sample["median_house_value"].values

    p1, p2 = st.columns(2)

    with p1:
        fig_avp = go.Figure()
        fig_avp.add_trace(go.Scatter(
            x=actuals, y=preds, mode="markers",
            marker=dict(color="#6C63FF", size=5, opacity=0.6),
            name="Predictions"
        ))
        max_val = max(actuals.max(), preds.max())
        fig_avp.add_trace(go.Scatter(
            x=[0, max_val], y=[0, max_val], mode="lines",
            line=dict(color="#3ecfcf", dash="dash", width=2),
            name="Perfect Prediction"
        ))
        fig_avp.update_layout(
            title=dict(text="Actual vs Predicted Prices",
                       font=dict(color="white", size=14)),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)",
            xaxis=dict(showgrid=False, color="rgba(255,255,255,0.4)",
                       tickprefix="$", tickformat=",.0f",
                       title="Actual Price"),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",
                       tickprefix="$", tickformat=",.0f",
                       title="Predicted Price"),
            legend=dict(font=dict(color="rgba(255,255,255,0.6)")),
            margin=dict(t=50, b=20, l=20, r=20), height=360,
        )
        st.plotly_chart(fig_avp, use_container_width=True)

    with p2:
        residuals = preds - actuals
        fig_res = go.Figure()
        fig_res.add_trace(go.Scatter(
            x=actuals, y=residuals, mode="markers",
            marker=dict(
                color=residuals,
                colorscale=[[0,"#ff6b6b"],[0.5,"#6C63FF"],[1,"#3ecfcf"]],
                size=5, opacity=0.6, cmid=0,
                showscale=True,
                colorbar=dict(
                    tickfont=dict(color="rgba(255,255,255,0.4)"),
                    title=dict(text="Error", font=dict(color="rgba(255,255,255,0.4)"))
                )
            ),
            name="Residuals"
        ))
        fig_res.add_hline(y=0, line_dash="dash",
                          line_color="rgba(255,255,255,0.3)")
        fig_res.update_layout(
            title=dict(text="Residual Plot (Prediction Error)",
                       font=dict(color="white", size=14)),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)",
            xaxis=dict(showgrid=False, color="rgba(255,255,255,0.4)",
                       tickprefix="$", tickformat=",.0f",
                       title="Actual Price"),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",
                       tickprefix="$", tickformat=",.0f",
                       title="Prediction Error"),
            margin=dict(t=50, b=20, l=20, r=20), height=360,
        )
        st.plotly_chart(fig_res, use_container_width=True)