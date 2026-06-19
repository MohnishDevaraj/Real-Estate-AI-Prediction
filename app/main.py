"""
main.py - Entry point with top navbar navigation
"""

import streamlit as st
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

st.set_page_config(
    page_title="RealEstate AI",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
[data-testid="stSidebar"]        { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }
#MainMenu, footer                { visibility: hidden !important; }
[data-testid="stHeader"]         { display: none !important; height: 0 !important; }
[data-testid="stDecoration"]     { display: none !important; }
[data-testid="stToolbar"]        { display: none !important; }
header[data-testid="stHeader"]   { display: none !important; }
.stApp > header                  { display: none !important; }
.stApp {
    background: #0F1117 !important;
}
.block-container {
    padding-top: 0px !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
}
[data-testid="stAppViewContainer"] {
    padding-top: 0 !important;
    background: #0F1117 !important;
}
section[data-testid="stAppViewContainer"] > div:first-child {
    padding-top: 0 !important;
}
</style>
""", unsafe_allow_html=True)

if "logged_in"    not in st.session_state: st.session_state["logged_in"]    = False
if "current_page" not in st.session_state: st.session_state["current_page"] = "home"


def show_navbar():
    logged_in = st.session_state.get("logged_in", False)
    full_name = st.session_state.get("full_name", "")
    role      = st.session_state.get("role", "")
    cur_page  = st.session_state.get("current_page", "home")
    role_emoji = {"Admin": "👑", "Analyst": "📊", "Viewer": "👁️"}.get(role, "👤")

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    .stButton > button {
        border-radius: 10px !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 500 !important;
        font-size: 13px !important;
        transition: all 0.2s ease !important;
    }
    </style>
    """, unsafe_allow_html=True)

    if logged_in:
        col_brand, col_nav, col_user = st.columns([1.5, 4, 2])
    else:
        col_brand, col_nav, col_user = st.columns([1.5, 5, 1.5])

    with col_brand:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;padding:12px 0">
            <span style="font-size:24px">🏠</span>
            <span style="font-size:18px;font-weight:700;color:white;
                         font-family:'Inter',sans-serif">
                RealEstate<span style="color:#6C63FF">AI</span>
            </span>
        </div>
        """, unsafe_allow_html=True)

    with col_nav:
        if logged_in:
            role = st.session_state.get("role", "Viewer")
            if role == "Viewer":
                nav_items = {
                    "🏠 Home"       : "home",
                    "🎯 Prediction" : "prediction",
                }
            else:
                nav_items = {
                    "🏠 Home"            : "home",
                    "🎯 Prediction"      : "prediction",
                    "📈 Market Analysis" : "market",
                    "🧠 Model Insights"  : "insights",
                }
            cols = st.columns(len(nav_items))
            for i, (label, key) in enumerate(nav_items.items()):
                with cols[i]:
                    is_active = cur_page == key
                    if st.button(label, key=f"nav_{key}",
                                 use_container_width=True,
                                 type="primary" if is_active else "secondary"):
                        st.session_state["current_page"] = key
                        st.rerun()
        else:
            st.markdown("""
            <div style="color:rgba(255,255,255,0.3);font-size:13px;
                        padding:18px 0;font-family:'Inter',sans-serif">
                Intelligent Property Valuation · Powered by XGBoost
            </div>
            """, unsafe_allow_html=True)

    with col_user:
        if logged_in:
            ucol1, ucol2 = st.columns([1.5, 1])
            with ucol1:
                st.markdown(f"""
                <div style="text-align:right;padding:12px 0">
                    <div style="font-size:13px;font-weight:600;
                                color:white;font-family:'Inter',sans-serif">
                        {role_emoji} {full_name}
                    </div>
                    <div style="font-size:11px;color:#a29bfe;
                                font-family:'Inter',sans-serif">{role}</div>
                </div>
                """, unsafe_allow_html=True)
            with ucol2:
                if st.button("Logout", key="nav_logout", type="secondary"):
                    for k in list(st.session_state.keys()):
                        del st.session_state[k]
                    st.rerun()
        else:
            bcol1, bcol2 = st.columns(2)
            with bcol1:
                if st.button("Login", key="nav_login", use_container_width=True):
                    st.session_state["current_page"] = "login"
                    st.rerun()
            with bcol2:
                if st.button("Sign Up", key="nav_signup",
                             use_container_width=True, type="primary"):
                    st.session_state["current_page"] = "signup"
                    st.rerun()

    st.markdown("""
    <hr style="border:none;border-top:1px solid rgba(108,99,255,0.2);
               margin:0 0 24px 0">
    """, unsafe_allow_html=True)


show_navbar()

page = st.session_state.get("current_page", "home")

if not st.session_state.get("logged_in", False):
    from app.auth.login import show_login_page
    show_login_page()
    st.stop()
else:
    if page == "home":
        from app.views.home import show_home
        show_home()
    elif page == "prediction":
        from app.views.prediction import show_prediction
        show_prediction()
    elif page == "market":
        from app.views.market_analysis import show_market
        show_market()
    elif page == "insights":
        from app.views.model_insights import show_insights
        show_insights()