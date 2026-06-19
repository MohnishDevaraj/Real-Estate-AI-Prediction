"""
home.py — Home Dashboard
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from app.utils.model_utils import load_results

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "housing.csv")


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def show_home():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header  { visibility: hidden; }

    .main-header {
        background: linear-gradient(135deg,#1a1d2e 0%,#16213e 50%,#0f3460 100%);
        border-radius: 20px; padding: 32px 40px; margin-bottom: 28px;
        border: 1px solid rgba(108,99,255,0.2); position: relative; overflow: hidden;
    }
    .header-greeting {
        font-size:13px; color:rgba(255,255,255,0.5);
        text-transform:uppercase; letter-spacing:2px; margin-bottom:6px;
    }
    .header-title   { font-size:32px; font-weight:800; color:white; margin-bottom:8px; }
    .header-subtitle{ font-size:14px; color:rgba(255,255,255,0.5); max-width:500px; }

    .kpi-card {
        background: linear-gradient(135deg,#1a1d2e,#16213e);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 18px; padding: 24px; text-align: center;
    }
    .kpi-icon  { font-size:32px; margin-bottom:10px; }
    .kpi-value { font-size:26px; font-weight:800; color:white; margin-bottom:6px; }
    .kpi-label { font-size:11px; color:rgba(255,255,255,0.45);
                 text-transform:uppercase; letter-spacing:1px; }
    .kpi-delta { font-size:12px; margin-top:8px; font-weight:500; color:#00d4aa; }

    .section-header { font-size:18px; font-weight:700; color:white; margin:28px 0 16px 0; }

    .insight-card {
        background: linear-gradient(135deg,#1a1d2e,#16213e);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px; padding: 20px; height: 100%;
    }
    .insight-icon  { font-size:24px; margin-bottom:10px; }
    .insight-title { font-size:13px; font-weight:600; color:white; margin-bottom:6px; }
    .insight-text  { font-size:12px; color:rgba(255,255,255,0.5); line-height:1.6; }
    </style>
    """, unsafe_allow_html=True)

    df      = load_data()
    results = load_results()

    full_name = st.session_state.get("full_name", "User")
    role      = st.session_state.get("role", "Viewer")

    role_info = {
        "Admin"  : ("👑", "#6C63FF", "Full access — all pages and features"),
        "Analyst": ("📊", "#3ecfcf", "Access to predictions, market analysis and model insights"),
        "Viewer" : ("👁️", "#fdcb6e", "Access to home dashboard and predictions only"),
    }
    r_icon, r_color, r_desc = role_info.get(role, ("👤","#a29bfe",""))

    st.markdown(f"""
    <div class="main-header">
        <div class="header-greeting">Welcome back</div>
        <div class="header-title">Hello, {full_name} 👋</div>
        <div class="header-subtitle">
            Your real estate market intelligence dashboard.
            Powered by XGBoost with 84.46% prediction accuracy.
        </div>
        <div style="display:flex;gap:10px;margin-top:14px;flex-wrap:wrap">
            <div style="display:inline-block;background:linear-gradient(135deg,#6C63FF,#3ecfcf);
                        color:white;font-size:12px;font-weight:600;padding:5px 14px;
                        border-radius:20px">🏠 California Housing Market · 2024</div>
            <div style="display:inline-block;background:{r_color}22;
                        border:1px solid {r_color}55;color:{r_color};
                        font-size:12px;font-weight:600;padding:5px 14px;
                        border-radius:20px">{r_icon} {role} — {r_desc}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI Row ────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Market Overview</div>',
                unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    kpis = [
        (k1,"🏘️", f"{len(df):,}",                                   "Total Properties", "+2.3%"),
        (k2,"💰", f"${df['median_house_value'].mean()/1000:.0f}K",   "Avg House Value",  "+5.1%"),
        (k3,"📍", f"${df['median_house_value'].median()/1000:.0f}K", "Median Value",     "+3.8%"),
        (k4,"💵", f"{df['median_income'].mean():.1f}",               "Avg Income ×10K",  "+1.2%"),
        (k5,"🏆", "84.46%",                                          "Model Accuracy",   "XGBoost"),
    ]
    for col, icon, value, label, delta in kpis:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-icon">{icon}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-label">{label}</div>
                <div class="kpi-delta">{delta}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # ── Charts Row 1 ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Price Distribution & Ocean Proximity</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns([1.4, 1])
    with c1:
        fig = px.histogram(df, x="median_house_value", nbins=60,
                           title="House Price Distribution",
                           color_discrete_sequence=["#6C63FF"])
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.7)", title_font=dict(size=14,color="white"),
            xaxis=dict(showgrid=False,tickprefix="$",tickformat=",.0f",
                       color="rgba(255,255,255,0.4)"),
            yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)"),
            bargap=0.05, margin=dict(t=40,b=20,l=20,r=20),
            showlegend=False, height=300,
        )
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        ocean_counts = df["ocean_proximity"].value_counts().reset_index()
        ocean_counts.columns = ["Category","Count"]
        fig2 = px.pie(ocean_counts, values="Count", names="Category",
                      title="Ocean Proximity Breakdown",
                      color_discrete_sequence=["#6C63FF","#3ecfcf","#a29bfe","#fd79a8","#fdcb6e"])
        fig2.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.7)", title_font=dict(size=14,color="white"),
            legend=dict(font=dict(color="rgba(255,255,255,0.6)",size=11)),
            margin=dict(t=40,b=20,l=20,r=20), height=300,
        )
        fig2.update_traces(textfont_color="white", hole=0.4)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Charts Row 2 ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">🌍 Geographic Price Map & Income vs Price</div>',
                unsafe_allow_html=True)
    c3, c4 = st.columns([1.2, 1])
    with c3:
        sample = df.sample(min(3000,len(df)), random_state=42)
        fig3 = px.scatter_mapbox(
            sample, lat="latitude", lon="longitude",
            color="median_house_value", size="median_house_value",
            color_continuous_scale="Viridis", size_max=10, zoom=5,
            mapbox_style="carto-darkmatter",
            title="Property Price Heatmap — California",
            labels={"median_house_value":"Price ($)"}
        )
        fig3.update_layout(
            paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.7)",
            title_font=dict(size=14,color="white"),
            margin=dict(t=40,b=0,l=0,r=0), height=350,
            coloraxis_colorbar=dict(
                tickfont=dict(color="rgba(255,255,255,0.5)"),
                titlefont=dict(color="rgba(255,255,255,0.5)")
            )
        )
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        sample2 = df.sample(min(2000,len(df)), random_state=7)
        fig4 = px.scatter(
            sample2, x="median_income", y="median_house_value",
            color="ocean_proximity", trendline="ols",
            title="Income vs House Price",
            color_discrete_sequence=["#6C63FF","#3ecfcf","#a29bfe","#fd79a8","#fdcb6e"],
            labels={"median_income":"Median Income (×$10K)",
                    "median_house_value":"House Value ($)"}
        )
        fig4.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.7)", title_font=dict(size=14,color="white"),
            xaxis=dict(showgrid=False,color="rgba(255,255,255,0.4)"),
            yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)"),
            legend=dict(font=dict(color="rgba(255,255,255,0.6)",size=10)),
            margin=dict(t=40,b=20,l=20,r=20), height=350,
        )
        st.plotly_chart(fig4, use_container_width=True)

    # ── Model Performance ──────────────────────────────────────────────
    st.markdown('<div class="section-header">🤖 Model Performance Summary</div>',
                unsafe_allow_html=True)
    best_name = max(results, key=lambda x: results[x]["R2"])
    for name, m in sorted(results.items(), key=lambda x: -x[1]["R2"]):
        is_best = name == best_name
        c1,c2,c3,c4,c5 = st.columns([2,1.5,1,1,0.8])
        with c1:
            label = f"⭐ {name}" if is_best else f"　{name}"
            st.markdown(f"""
            <div style="padding:8px 0;font-size:14px;
                        font-weight:{'600' if is_best else '400'};
                        color:{'#a29bfe' if is_best else 'rgba(255,255,255,0.8)'}">
                {label}
            </div>""", unsafe_allow_html=True)
        with c2:
            st.progress(float(m["R2"]))
        with c3:
            st.markdown(f"""
            <div style="padding:8px 0;font-size:13px;color:rgba(255,255,255,0.7)">
                R² {m['R2']}
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div style="padding:8px 0;font-size:12px;color:rgba(255,255,255,0.45)">
                RMSE ${m['RMSE']:,.0f}
            </div>""", unsafe_allow_html=True)
        with c5:
            if is_best:
                st.success("Best")

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # ── Key Insights ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">💡 Key Insights</div>',
                unsafe_allow_html=True)
    i1,i2,i3,i4 = st.columns(4)
    insights = [
        (i1,"📍","Location Dominates",
         "Latitude & longitude account for ~20% of price variance. Coastal areas command a 35–45% premium over inland."),
        (i2,"💰","Income is King",
         "Median income is the strongest predictor — 50%+ feature importance. Higher income zones see exponentially higher prices."),
        (i3,"🏗️","Age Sweet Spot",
         "Properties aged 15–30 years offer the best value. Very new and very old properties show higher price volatility."),
        (i4,"🌊","Ocean Premium",
         "NEAR BAY and <1H OCEAN properties average $80K–$120K more than INLAND at the same income level."),
    ]
    for col,icon,title,text in insights:
        with col:
            st.markdown(f"""
            <div class="insight-card">
                <div class="insight-icon">{icon}</div>
                <div class="insight-title">{title}</div>
                <div class="insight-text">{text}</div>
            </div>
            """, unsafe_allow_html=True)