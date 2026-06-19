"""
prediction.py — Price Prediction Page
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(BASE_DIR, "models")


@st.cache_resource
def load_artifacts():
    model        = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    scaler       = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, "feature_columns.pkl"))
    return model, scaler, feature_cols


def predict(user_input: dict, model, scaler, feature_cols) -> dict:
    inp  = user_input.copy()
    hh   = max(inp["households"],    1)
    room = max(inp["total_rooms"],   1)
    bed  = max(inp["total_bedrooms"],1)
    inc  = inp["median_income"]
    age  = inp["housing_median_age"]
    lat  = inp["latitude"]
    lon  = inp["longitude"]
    pop  = inp["population"]

    inp["rooms_per_hh"]          = room / hh
    inp["bedrooms_per_hh"]       = bed  / hh
    inp["bedrooms_per_room"]     = bed  / room
    inp["pop_per_hh"]            = pop  / hh
    inp["income_per_room"]       = inc  / (room / hh)
    inp["income_x_age"]          = inc  * age
    inp["income_squared"]        = inc  ** 2
    inp["income_log"]            = np.log1p(inc)

    inp["dist_sf"]               = np.sqrt((lat - 37.77)**2 + (lon + 122.42)**2)
    inp["dist_la"]               = np.sqrt((lat - 34.05)**2 + (lon + 118.24)**2)
    inp["dist_sd"]               = np.sqrt((lat - 32.72)**2 + (lon + 117.15)**2)
    inp["dist_coast"]            = np.abs(lon + 120.5)
    inp["lat_lon"]               = lat * lon
    inp["lat_lon_income"]        = lat * lon * inc

    kmeans     = joblib.load(os.path.join(MODELS_DIR, "kmeans.pkl"))
    cluster_id = int(kmeans.predict([[lat, lon]])[0])
    inp["geo_cluster"]           = cluster_id
    inp["cluster_median_income"] = inc
    inp["cluster_median_age"]    = age
    inp["cluster_size"]          = 500

    inp["log_total_rooms"]    = np.log1p(room)
    inp["log_total_bedrooms"] = np.log1p(bed)
    inp["log_population"]     = np.log1p(pop)
    inp["log_households"]     = np.log1p(hh)
    inp["log_pop_per_hh"]     = np.log1p(pop / hh)
    inp["log_rooms_per_hh"]   = np.log1p(room / hh)

    inp["age_squared"] = age ** 2
    inp["is_new"]      = 1 if age < 10 else 0
    inp["is_old"]      = 1 if age > 40 else 0

    for cat in ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]:
        inp[f"ocean_{cat}"] = 1.0 if inp.get("ocean_proximity") == cat else 0.0
    inp.pop("ocean_proximity", None)

    row = pd.DataFrame([inp])
    for col in feature_cols:
        if col not in row.columns:
            row[col] = 0.0
    row  = row[feature_cols].fillna(0)
    pred_raw = float(model.predict(scaler.transform(row))[0])
    pred     = float(np.expm1(pred_raw))   # ← reverse log transform
    pred     = max(pred, 50000)

    return {
        "price": round(pred, 2),
        "low"  : round(pred * 0.92, 2),
        "high" : round(pred * 1.08, 2)
    }


def show_prediction():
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
    .form-card {
        background: linear-gradient(135deg, #1a1d2e, #16213e);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 20px; padding: 28px;
    }
    .form-section-title {
        font-size: 12px; font-weight: 600; color: #a29bfe;
        text-transform: uppercase; letter-spacing: 1.5px;
        margin: 20px 0 14px 0; padding-bottom: 8px;
        border-bottom: 1px solid rgba(255,255,255,0.06);
    }
    .stSlider label, .stSelectbox label {
        color: rgba(255,255,255,0.7) !important;
        font-size: 13px !important; font-weight: 500 !important;
    }
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.06) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        border-radius: 10px !important; color: white !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="page-header">
        <div class="page-title">🎯 Property Price Prediction</div>
        <div class="page-subtitle">
            Fill in the property details. The model predicts market value in real time.
        </div>
    </div>
    """, unsafe_allow_html=True)

    model, scaler, feature_cols = load_artifacts()

    form_col, result_col = st.columns([1.6, 1], gap="large")

    with form_col:
        st.markdown('<div class="form-card">', unsafe_allow_html=True)

        st.markdown('<div class="form-section-title">📍 Location</div>',
            unsafe_allow_html=True)

        # City presets with real coordinates
        city_presets = {
            "San Francisco, CA"   : (37.77, -122.42, "<1H OCEAN"),
            "Los Angeles, CA"     : (34.05, -118.24, "<1H OCEAN"),
            "San Diego, CA"       : (32.72, -117.15, "<1H OCEAN"),
            "San Jose, CA"        : (37.33, -121.89, "<1H OCEAN"),
            "Sacramento, CA"      : (38.58, -121.49, "INLAND"),
            "Fresno, CA"          : (36.74, -119.77, "INLAND"),
            "Oakland, CA"         : (37.80, -122.27, "NEAR BAY"),
            "Berkeley, CA"        : (37.87, -122.27, "NEAR BAY"),
            "Santa Barbara, CA"   : (34.42, -119.70, "NEAR OCEAN"),
            "Monterey, CA"        : (36.60, -121.89, "NEAR OCEAN"),
            "Bakersfield, CA"     : (35.37, -119.02, "INLAND"),
            "Riverside, CA"       : (33.98, -117.37, "INLAND"),
            "Custom Location"     : (37.50, -122.00, "<1H OCEAN"),
        }

        selected_city = st.selectbox(
            "Select City / Area",
            list(city_presets.keys()),
            index=0,
            help="Select a California city — coordinates are auto-filled"
        )

        default_lat, default_lon, default_ocean = city_presets[selected_city]

        if selected_city == "Custom Location":
            lc1, lc2 = st.columns(2)
            with lc1:
                latitude  = st.slider("Latitude",  32.5, 42.0, default_lat, 0.01)
            with lc2:
                longitude = st.slider("Longitude", -124.5, -114.0, default_lon, 0.01)
            ocean_proximity = st.selectbox(
                "Ocean Proximity",
                ["<1H OCEAN", "INLAND", "NEAR BAY", "NEAR OCEAN", "ISLAND"],
                index=["<1H OCEAN","INLAND","NEAR BAY","NEAR OCEAN","ISLAND"].index(default_ocean)
            )
        else:
            latitude        = default_lat
            longitude       = default_lon
            ocean_proximity = default_ocean
            st.markdown(f"""
            <div style="background:rgba(108,99,255,0.08);border:1px solid rgba(108,99,255,0.2);
                        border-radius:10px;padding:12px 16px;font-size:13px;
                        color:rgba(255,255,255,0.6);margin-bottom:8px">
                📍 <b style="color:white">{selected_city}</b> &nbsp;·&nbsp;
                Lat: {latitude:.2f} &nbsp;·&nbsp;
                Lon: {longitude:.2f} &nbsp;·&nbsp;
                <span style="color:#a29bfe">{ocean_proximity}</span>
            </div>
    """, unsafe_allow_html=True)

        st.markdown('<div class="form-section-title">🏠 Property Details</div>',
                    unsafe_allow_html=True)
        pc1, pc2 = st.columns(2)
        with pc1:
            housing_median_age = st.slider(
                "Housing Median Age (years)", 1, 52, 20,
                help="Median age of houses in the block"
            )
            total_rooms = st.slider(
                "Total Rooms in Block", 50, 8000, 1200, step=50,
                help="All rooms across all houses in the census block"
            )
        with pc2:
            total_bedrooms = st.slider(
                "Total Bedrooms in Block", 10, 2000, 250, step=10,
                help="All bedrooms across all houses in the block"
            )
            households = st.slider(
                "Number of Households", 10, 2000, 400, step=10,
                help="Number of households in the block"
            )

        st.markdown('<div class="form-section-title">👥 Demographics</div>',
                    unsafe_allow_html=True)
        dc1, dc2 = st.columns(2)
        with dc1:
            median_income = st.slider(
                "Median Income (×$10K)", 0.5, 15.0, 4.0, 0.1,
                help="4.0 = $40,000/yr household income"
            )
        with dc2:
            population = st.slider(
                "Block Population", 50, 6000, 1200, step=50,
                help="Total people in the census block"
            )

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("""
        <div style="margin-top:16px;background:rgba(255,255,255,0.03);
                    border:1px solid rgba(255,255,255,0.06);border-radius:14px;
                    padding:16px 20px;">
            <div style="font-size:11px;color:#a29bfe;font-weight:600;
                        text-transform:uppercase;letter-spacing:1px;margin-bottom:10px">
                📘 Field Reference Guide
            </div>
            <div style="font-size:12px;color:rgba(255,255,255,0.45);line-height:1.9">
                🏘️ <b style="color:rgba(255,255,255,0.65)">Total Rooms</b>
                — all rooms across the entire census block, not one house<br>
                🛏️ <b style="color:rgba(255,255,255,0.65)">Total Bedrooms</b>
                — all bedrooms across all houses in the block<br>
                👨‍👩‍👧 <b style="color:rgba(255,255,255,0.65)">Households</b>
                — number of families living in the block<br>
                💵 <b style="color:rgba(255,255,255,0.65)">Income ×$10K</b>
                — 4.0 means ~$40,000/year median household income
            </div>
        </div>
        """, unsafe_allow_html=True)

    with result_col:
        user_input = {
            "longitude"          : float(longitude),
            "latitude"           : float(latitude),
            "housing_median_age" : float(housing_median_age),
            "total_rooms"        : float(total_rooms),
            "total_bedrooms"     : float(total_bedrooms),
            "population"         : float(population),
            "households"         : float(households),
            "median_income"      : float(median_income),
            "ocean_proximity"    : ocean_proximity,
        }

        result = predict(user_input, model, scaler, feature_cols)
        price  = result["price"]
        low    = result["low"]
        high   = result["high"]

        rph        = total_rooms / max(households, 1)
        confidence = "High Confidence" if 80000 < price < 500000 else "Medium Confidence"
        conf_color = "#00d4aa" if "High" in confidence else "#fdcb6e"

        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#1a1d2e,#16213e);
                    border:1px solid rgba(108,99,255,0.35);border-radius:20px;
                    padding:28px 24px;text-align:center">
            <div style="font-size:11px;color:rgba(255,255,255,0.4);
                        text-transform:uppercase;letter-spacing:1.5px;
                        margin-bottom:10px">Estimated Market Value</div>
            <div style="font-size:44px;font-weight:800;
                        background:linear-gradient(135deg,#6C63FF,#3ecfcf);
                        -webkit-background-clip:text;
                        -webkit-text-fill-color:transparent;
                        line-height:1;margin-bottom:8px">${price:,.0f}</div>
            <div style="font-size:13px;color:rgba(255,255,255,0.4);
                        margin-bottom:16px">Range: ${low:,.0f} — ${high:,.0f}</div>
            <div style="display:inline-block;background:{conf_color}22;
                        border:1px solid {conf_color}55;color:{conf_color};
                        font-size:12px;font-weight:600;padding:4px 16px;
                        border-radius:20px">{confidence}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        st.divider()
        st.markdown("**📋 Input Summary**")

        m1, m2 = st.columns(2)
        with m1:
            st.metric("🌊 Ocean",        ocean_proximity)
            st.metric("🏠 Rooms/HH",     f"{rph:.1f}")
            st.metric("👥 Population",   f"{population:,}")
        with m2:
            st.metric("💵 Income",       f"${median_income*10:.0f}K/yr")
            st.metric("🏡 Housing Age",  f"{housing_median_age} yrs")
            st.metric("🏘️ Households",  f"{households:,}")

        st.divider()
        st.info("💡 Coastal properties (<1H OCEAN / NEAR BAY) typically command $60K–$120K premium over INLAND at the same income level.")

    # ── Charts ─────────────────────────────────────────────────────────
    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    st.markdown("### 📊 Price Analysis")

    g1, g2, g3 = st.columns(3)

    with g1:
        fig_gauge = go.Figure(go.Indicator(
            mode  = "gauge+number+delta",
            value = price,
            delta = {"reference": 207000, "valueformat": "$,.0f"},
            title = {"text": "Predicted vs Market Avg",
                     "font": {"color": "white", "size": 13}},
            number= {"prefix": "$", "valueformat": ",.0f",
                     "font": {"color": "white", "size": 22}},
            gauge = {
                "axis"     : {"range": [0, 600000],
                              "tickcolor": "rgba(255,255,255,0.3)",
                              "tickformat": "$,.0f"},
                "bar"      : {"color": "#6C63FF"},
                "steps"    : [
                    {"range": [0,      150000], "color": "rgba(255,107,107,0.2)"},
                    {"range": [150000, 300000], "color": "rgba(253,203,110,0.2)"},
                    {"range": [300000, 600000], "color": "rgba(0,212,170,0.2)"},
                ],
                "threshold": {"line": {"color": "#3ecfcf", "width": 3},
                              "thickness": 0.75, "value": 207000},
                "bgcolor"  : "rgba(0,0,0,0)", "borderwidth": 0,
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.6)",
            margin=dict(t=60, b=20, l=30, r=30), height=280,
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with g2:
        categories = ["<1H OCEAN", "INLAND", "NEAR BAY", "NEAR OCEAN", "ISLAND"]
        avg_prices = [280000, 150000, 320000, 290000, 380000]
        colors     = ["#6C63FF" if c == ocean_proximity else "#a29bfe"
                      for c in categories]
        fig_bar = go.Figure(go.Bar(
            x=categories, y=avg_prices,
            marker_color=colors,
            text=[f"${p/1000:.0f}K" for p in avg_prices],
            textposition="outside",
            textfont=dict(color="rgba(255,255,255,0.7)", size=11)
        ))
        fig_bar.add_hline(
            y=price, line_dash="dot", line_color="#3ecfcf",
            annotation_text=f"Your est: ${price/1000:.0f}K",
            annotation_font_color="#3ecfcf", annotation_font_size=11
        )
        fig_bar.update_layout(
            title=dict(text="Avg Price by Ocean Proximity",
                       font=dict(color="white", size=13)),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)",
            xaxis=dict(showgrid=False, color="rgba(255,255,255,0.4)"),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",
                       tickprefix="$", tickformat=",.0f"),
            margin=dict(t=50, b=20, l=20, r=20), height=280, showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with g3:
        income_range = np.linspace(0.5, 15, 60)
        ocean_bonus  = {"<1H OCEAN": 45000, "NEAR BAY": 40000,
                        "NEAR OCEAN": 30000, "INLAND": 0, "ISLAND": 80000}
        price_curve  = 80000 + income_range * 32000 + ocean_bonus.get(ocean_proximity, 0)

        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=income_range, y=price_curve, mode="lines",
            line=dict(color="#6C63FF", width=2),
            fill="tozeroy", fillcolor="rgba(108,99,255,0.1)",
            name="Price Trend"
        ))
        fig_line.add_trace(go.Scatter(
            x=[median_income], y=[price], mode="markers",
            marker=dict(color="#3ecfcf", size=14, symbol="diamond",
                        line=dict(color="white", width=2)),
            name="Your Property"
        ))
        fig_line.update_layout(
            title=dict(text="Income vs Estimated Price",
                       font=dict(color="white", size=13)),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)",
            xaxis=dict(showgrid=False, color="rgba(255,255,255,0.4)",
                       title="Median Income (×$10K)"),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",
                       tickprefix="$", tickformat=",.0f"),
            legend=dict(font=dict(color="rgba(255,255,255,0.6)", size=11)),
            margin=dict(t=50, b=20, l=20, r=20), height=280,
        )
        st.plotly_chart(fig_line, use_container_width=True)