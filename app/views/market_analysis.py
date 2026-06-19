"""
market_analysis.py — Market Analysis Page
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "housing.csv")


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def show_market():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header  { visibility: hidden; }
    .page-header {
        background: linear-gradient(135deg,#1a1d2e 0%,#16213e 50%,#0f3460 100%);
        border-radius:20px; padding:28px 36px; margin-bottom:28px;
        border:1px solid rgba(108,99,255,0.2);
    }
    .page-title    { font-size:28px; font-weight:800; color:white; margin-bottom:6px; }
    .page-subtitle { font-size:14px; color:rgba(255,255,255,0.5); }
    .stat-card {
        background: linear-gradient(135deg,#1a1d2e,#16213e);
        border:1px solid rgba(255,255,255,0.08);
        border-radius:16px; padding:20px; text-align:center;
    }
    .stat-value { font-size:24px; font-weight:800; color:white; margin-bottom:4px; }
    .stat-label { font-size:11px; color:rgba(255,255,255,0.4);
                  text-transform:uppercase; letter-spacing:1px; }
    .stat-sub   { font-size:12px; color:#00d4aa; margin-top:6px; font-weight:500; }
    .section-title { font-size:17px; font-weight:700; color:white; margin:28px 0 16px 0; }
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
                Market Analysis is available to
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

    df = load_data()

    st.markdown("""
    <div class="page-header">
        <div class="page-title">📈 Market Analysis</div>
        <div class="page-subtitle">
            Deep-dive into California housing market trends,
            geographic patterns, and price drivers.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 🔍 Filter Data")
    f1, f2, f3 = st.columns(3)
    with f1:
        ocean_filter = st.multiselect(
            "Ocean Proximity",
            options=df["ocean_proximity"].unique().tolist(),
            default=df["ocean_proximity"].unique().tolist()
        )
    with f2:
        income_range = st.slider(
            "Median Income Range (×$10K)",
            float(df["median_income"].min()),
            float(df["median_income"].max()),
            (1.0, 10.0), 0.1
        )
    with f3:
        age_range = st.slider(
            "Housing Age Range (years)",
            int(df["housing_median_age"].min()),
            int(df["housing_median_age"].max()),
            (5, 45)
        )

    mask = (
        df["ocean_proximity"].isin(ocean_filter) &
        df["median_income"].between(*income_range) &
        df["housing_median_age"].between(*age_range)
    )
    dff = df[mask].copy()

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    k1,k2,k3,k4,k5 = st.columns(5)
    stats = [
        (k1, f"{len(dff):,}",
         "Filtered Properties", f"{len(dff)/len(df)*100:.1f}% of total"),
        (k2, f"${dff['median_house_value'].mean()/1000:.0f}K",
         "Avg Price", f"Median ${dff['median_house_value'].median()/1000:.0f}K"),
        (k3, f"${dff['median_house_value'].max()/1000:.0f}K",
         "Max Price", f"Min ${dff['median_house_value'].min()/1000:.0f}K"),
        (k4, f"{dff['median_income'].mean():.2f}",
         "Avg Income ×$10K", f"Max {dff['median_income'].max():.1f}"),
        (k5, f"{dff['housing_median_age'].mean():.0f} yrs",
         "Avg Housing Age", f"Range {age_range[0]}–{age_range[1]} yrs"),
    ]
    for col,val,label,sub in stats:
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{val}</div>
                <div class="stat-label">{label}</div>
                <div class="stat-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">🌍 Geographic Distribution</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns([1.4, 1])
    with c1:
        sample = dff.sample(min(4000,len(dff)), random_state=42)
        fig_map = px.scatter_mapbox(
            sample, lat="latitude", lon="longitude",
            color="median_house_value", size="median_house_value",
            color_continuous_scale="Plasma", size_max=12, zoom=5,
            mapbox_style="carto-darkmatter",
            title="Property Prices Across California",
            labels={"median_house_value":"Price ($)"},
            hover_data={"latitude":False,"longitude":False,
                        "median_income":True,"housing_median_age":True,
                        "ocean_proximity":True}
        )
        fig_map.update_layout(
            paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.7)",
            title_font=dict(size=14,color="white"),
            margin=dict(t=40,b=0,l=0,r=0), height=420,
            coloraxis_colorbar=dict(
                tickfont=dict(color="rgba(255,255,255,0.5)"),
                titlefont=dict(color="rgba(255,255,255,0.5)"),title="Price"
            )
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with c2:
        ocean_stats = dff.groupby("ocean_proximity").agg(
            avg_price=("median_house_value","mean"),
            count=("median_house_value","count"),
        ).reset_index().sort_values("avg_price", ascending=True)

        fig_ocean = go.Figure(go.Bar(
            y=ocean_stats["ocean_proximity"], x=ocean_stats["avg_price"],
            orientation="h",
            marker=dict(color=ocean_stats["avg_price"],
                        colorscale=[[0,"#a29bfe"],[0.5,"#6C63FF"],[1,"#3ecfcf"]],
                        showscale=False),
            text=[f"${v/1000:.0f}K" for v in ocean_stats["avg_price"]],
            textposition="outside",
            textfont=dict(color="rgba(255,255,255,0.8)",size=12)
        ))
        fig_ocean.update_layout(
            title=dict(text="Avg Price by Ocean Proximity",
                       font=dict(color="white",size=14)),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)",
            xaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",
                       tickprefix="$",tickformat=",.0f"),
            yaxis=dict(showgrid=False,color="rgba(255,255,255,0.7)"),
            margin=dict(t=50,b=20,l=20,r=60), height=420,
        )
        st.plotly_chart(fig_ocean, use_container_width=True)

    st.markdown('<div class="section-title">📊 Price Drivers</div>',
                unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        dff2 = dff.copy()
        dff2["income_bin"] = pd.cut(
            dff2["median_income"],
            bins=[0,2,4,6,8,10,100],
            labels=["<$20K","$20-40K","$40-60K","$60-80K","$80-100K",">$100K"]
        )
        income_agg = dff2.groupby("income_bin",observed=True)["median_house_value"].mean().reset_index()
        fig_inc = px.bar(income_agg, x="income_bin", y="median_house_value",
                         title="Avg House Price by Income Bracket",
                         color="median_house_value",
                         color_continuous_scale=["#a29bfe","#6C63FF","#3ecfcf"],
                         labels={"income_bin":"Income Bracket","median_house_value":"Avg Price ($)"})
        fig_inc.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)", title_font=dict(color="white",size=14),
            xaxis=dict(showgrid=False,color="rgba(255,255,255,0.5)"),
            yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",tickprefix="$",tickformat=",.0f"),
            coloraxis_showscale=False,
            margin=dict(t=50,b=20,l=20,r=20), height=320,
        )
        fig_inc.update_traces(marker_line_width=0)
        st.plotly_chart(fig_inc, use_container_width=True)

    with c4:
        dff3 = dff.copy()
        dff3["age_bin"] = pd.cut(
            dff3["housing_median_age"],
            bins=[0,10,20,30,40,60],
            labels=["<10 yrs","10-20","20-30","30-40","40+ yrs"]
        )
        age_agg = dff3.groupby("age_bin",observed=True)["median_house_value"].mean().reset_index()
        fig_age = px.bar(age_agg, x="age_bin", y="median_house_value",
                         title="Avg House Price by Housing Age",
                         color="median_house_value",
                         color_continuous_scale=["#a29bfe","#6C63FF","#3ecfcf"],
                         labels={"age_bin":"Housing Age","median_house_value":"Avg Price ($)"})
        fig_age.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)", title_font=dict(color="white",size=14),
            xaxis=dict(showgrid=False,color="rgba(255,255,255,0.5)"),
            yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",tickprefix="$",tickformat=",.0f"),
            coloraxis_showscale=False,
            margin=dict(t=50,b=20,l=20,r=20), height=320,
        )
        fig_age.update_traces(marker_line_width=0)
        st.plotly_chart(fig_age, use_container_width=True)

    st.markdown('<div class="section-title">🔬 Deep Analysis</div>',
                unsafe_allow_html=True)
    c5, c6 = st.columns(2)
    with c5:
        fig_box = px.box(dff, x="ocean_proximity", y="median_house_value",
                         title="Price Distribution by Ocean Proximity",
                         color="ocean_proximity",
                         color_discrete_sequence=["#6C63FF","#3ecfcf","#a29bfe","#fd79a8","#fdcb6e"],
                         labels={"ocean_proximity":"","median_house_value":"Price ($)"})
        fig_box.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)", title_font=dict(color="white",size=14),
            xaxis=dict(showgrid=False,color="rgba(255,255,255,0.5)"),
            yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",tickprefix="$",tickformat=",.0f"),
            showlegend=False, margin=dict(t=50,b=20,l=20,r=20), height=340,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with c6:
        num_cols = ["median_house_value","median_income","housing_median_age",
                    "total_rooms","total_bedrooms","population","households"]
        corr   = dff[num_cols].corr().round(2)
        labels = ["Price","Income","Age","Rooms","Bedrooms","Population","Households"]
        fig_corr = go.Figure(go.Heatmap(
            z=corr.values, x=labels, y=labels,
            colorscale=[[0,"#ff6b6b"],[0.5,"#1a1d2e"],[1,"#3ecfcf"]],
            zmid=0,
            text=corr.values.round(2), texttemplate="%{text}",
            textfont=dict(size=11,color="white"),
        ))
        fig_corr.update_layout(
            title=dict(text="Feature Correlation Matrix",
                       font=dict(color="white",size=14)),
            paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.6)",
            margin=dict(t=50,b=20,l=20,r=20), height=340,
            xaxis=dict(tickfont=dict(color="rgba(255,255,255,0.6)",size=11)),
            yaxis=dict(tickfont=dict(color="rgba(255,255,255,0.6)",size=11)),
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown('<div class="section-title">🏘️ Density & Occupancy Analysis</div>',
                unsafe_allow_html=True)
    c7, c8 = st.columns(2)
    with c7:
        dff4 = dff.copy()
        dff4["rooms_per_hh"] = (dff4["total_rooms"]/dff4["households"]).clip(0,15)
        sample3 = dff4.sample(min(3000,len(dff4)), random_state=10)
        fig_rooms = px.scatter(
            sample3, x="rooms_per_hh", y="median_house_value",
            color="ocean_proximity",
            title="Rooms per Household vs Price",
            color_discrete_sequence=["#6C63FF","#3ecfcf","#a29bfe","#fd79a8","#fdcb6e"],
            opacity=0.6,
            labels={"rooms_per_hh":"Rooms / Household","median_house_value":"Price ($)"}
        )
        fig_rooms.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)", title_font=dict(color="white",size=14),
            xaxis=dict(showgrid=False,color="rgba(255,255,255,0.4)"),
            yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",tickprefix="$",tickformat=",.0f"),
            legend=dict(font=dict(color="rgba(255,255,255,0.6)",size=10)),
            margin=dict(t=50,b=20,l=20,r=20), height=320,
        )
        st.plotly_chart(fig_rooms, use_container_width=True)

    with c8:
        dff5 = dff.copy()
        dff5["pop_per_hh"] = (dff5["population"]/dff5["households"]).clip(0,10)
        dff5["pop_bin"] = pd.cut(dff5["pop_per_hh"],
                                  bins=[0,1.5,2.5,3.5,5,10],
                                  labels=["<1.5","1.5–2.5","2.5–3.5","3.5–5","5+"])
        pop_agg = dff5.groupby("pop_bin",observed=True)["median_house_value"].mean().reset_index()
        fig_pop = px.bar(pop_agg, x="pop_bin", y="median_house_value",
                         title="Avg Price by Occupancy Density",
                         color="median_house_value",
                         color_continuous_scale=["#a29bfe","#6C63FF","#3ecfcf"],
                         labels={"pop_bin":"People per Household","median_house_value":"Avg Price ($)"})
        fig_pop.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(26,29,46,1)",
            font_color="rgba(255,255,255,0.5)", title_font=dict(color="white",size=14),
            xaxis=dict(showgrid=False,color="rgba(255,255,255,0.5)"),
            yaxis=dict(showgrid=True,gridcolor="rgba(255,255,255,0.05)",
                       color="rgba(255,255,255,0.4)",tickprefix="$",tickformat=",.0f"),
            coloraxis_showscale=False,
            margin=dict(t=50,b=20,l=20,r=20), height=320,
        )
        fig_pop.update_traces(marker_line_width=0)
        st.plotly_chart(fig_pop, use_container_width=True)