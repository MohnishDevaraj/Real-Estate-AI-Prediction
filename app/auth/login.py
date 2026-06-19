"""
login.py - Login and Signup with Excel credential storage
"""

import os, hashlib
import pandas as pd
from datetime import datetime
import streamlit as st

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
USERS_PATH = os.path.join(BASE_DIR, "data", "users.xlsx")


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def load_users() -> pd.DataFrame:
    if not os.path.exists(USERS_PATH):
        _create_default_users()
    return pd.read_excel(USERS_PATH)


def save_users(df: pd.DataFrame):
    os.makedirs(os.path.dirname(USERS_PATH), exist_ok=True)
    df.to_excel(USERS_PATH, index=False)


def _create_default_users():
    save_users(pd.DataFrame([
        {"username":"admin",   "password_hash":hash_password("admin123"),
         "role":"Admin",   "full_name":"Admin User",
         "email":"admin@realestate.ai",
         "created_at":datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
        {"username":"analyst", "password_hash":hash_password("analyst123"),
         "role":"Analyst", "full_name":"Data Analyst",
         "email":"analyst@realestate.ai",
         "created_at":datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
        {"username":"viewer",  "password_hash":hash_password("viewer123"),
         "role":"Viewer",  "full_name":"Guest Viewer",
         "email":"viewer@realestate.ai",
         "created_at":datetime.now().strftime("%Y-%m-%d %H:%M:%S")},
    ]))


def verify_user(username: str, password: str):
    df     = load_users()
    hashed = hash_password(password)
    match  = df[(df["username"]==username) & (df["password_hash"]==hashed)]
    return match.iloc[0].to_dict() if not match.empty else None


def register_user(full_name, username, email, password, role):
    df = load_users()
    if username in df["username"].values:
        return False, "Username already exists."
    if email in df["email"].values:
        return False, "Email already registered."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    new_row = pd.DataFrame([{
        "username": username, "password_hash": hash_password(password),
        "role": role, "full_name": full_name, "email": email,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }])
    save_users(pd.concat([df, new_row], ignore_index=True))
    return True, "Account created! Please sign in."


def show_login_page():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header  { visibility: hidden; }

    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255,255,255,0.05);
        border-radius: 12px; padding: 4px; gap: 4px; border: none;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px; color: rgba(255,255,255,0.6) !important;
        font-weight: 500; font-size: 14px; border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg,#6C63FF,#3ecfcf) !important;
        color: white !important;
    }
    input[type="text"], input[type="password"] {
        background: rgba(255,255,255,0.95) !important;
        border: 1px solid rgba(255,255,255,0.15) !important;
        border-radius: 12px !important;
        color: #111111 !important;
        font-size: 14px !important;
        caret-color: #6C63FF !important;
    }
    input[type="text"]::placeholder, input[type="password"]::placeholder {
        color: rgba(0,0,0,0.35) !important;
    }
    .stTextInput > div > div {
        background: rgba(255,255,255,0.95) !important;
        border-radius: 12px !important;
    }
    button[kind="secondary"],
    [data-testid="textInputRootElement"] button,
    [data-baseweb="input"] button {
        background: white !important;
        border: none !important;
        border-radius: 0 12px 12px 0 !important;
    }
    [data-testid="textInputRootElement"] button svg,
    [data-baseweb="input"] button svg {
        fill: #444444 !important; stroke: #444444 !important;
    }
    [data-testid="textInputRootElement"] > div,
    [data-baseweb="input"] {
        background: white !important; border-radius: 12px !important;
    }
    .stSelectbox > div > div {
        background: rgba(255,255,255,0.92) !important;
        border-radius: 12px !important; color: #111111 !important;
    }
    .stSelectbox label {
        color: rgba(255,255,255,0.7) !important; font-size: 13px !important;
    }
    .stButton > button {
        background: linear-gradient(135deg,#6C63FF,#3ecfcf) !important;
        color: white !important; border: none !important;
        border-radius: 12px !important; font-size: 15px !important;
        font-weight: 600 !important; width: 100% !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(108,99,255,0.4) !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.4, 1])
    with col2:
        st.markdown("""
        <div style="text-align:center;margin-bottom:20px">
            <div style="font-size:52px;margin-bottom:6px">🏠</div>
            <div style="font-size:26px;font-weight:700;color:white">RealEstate AI</div>
            <div style="font-size:13px;color:rgba(255,255,255,0.5);margin-top:4px">
                Intelligent Property Valuation Platform
            </div>
        </div>
        <div style="display:flex;justify-content:center;gap:12px;margin-bottom:20px">
            <span style="background:rgba(255,255,255,0.07);border:1px solid rgba(255,255,255,0.1);
                         border-radius:20px;padding:5px 14px;font-size:11px;
                         color:rgba(255,255,255,0.6)">🤖 ML Powered</span>
            <span style="background:rgba(255,255,255,0.07);border:1px solid rgba(255,255,255,0.1);
                         border-radius:20px;padding:5px 14px;font-size:11px;
                         color:rgba(255,255,255,0.6)">📊 84% Accuracy</span>
            <span style="background:rgba(255,255,255,0.07);border:1px solid rgba(255,255,255,0.1);
                         border-radius:20px;padding:5px 14px;font-size:11px;
                         color:rgba(255,255,255,0.6)">🔒 Secure</span>
        </div>
        """, unsafe_allow_html=True)

        tab_login, tab_signup = st.tabs(["🔐  Sign In", "✨  Create Account"])

        with tab_login:
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            username = st.text_input("Username", placeholder="Enter your username",
                                     key="login_username")
            password = st.text_input("Password", type="password",
                                     placeholder="Enter your password",
                                     key="login_password")
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            if st.button("Sign In →", key="login_btn"):
                if not username or not password:
                    st.error("Please fill in all fields.")
                else:
                    user = verify_user(username.strip(), password)
                    if user:
                        st.session_state["logged_in"] = True
                        st.session_state["username"]  = user["username"]
                        st.session_state["full_name"] = user["full_name"]
                        st.session_state["role"]      = user["role"]
                        st.session_state["email"]     = user.get("email","")
                        st.session_state["current_page"] = "home"
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

            st.markdown("""
            <div style="background:rgba(108,99,255,0.1);border:1px solid rgba(108,99,255,0.3);
                        border-radius:12px;padding:14px 16px;margin-top:16px">
                <div style="color:#a29bfe;font-size:12px;font-weight:600;
                            text-transform:uppercase;letter-spacing:1px;margin-bottom:8px">
                    🎯 Demo Credentials
                </div>
                <div style="color:rgba(255,255,255,0.7);font-size:12px;
                            font-family:'Courier New',monospace;line-height:1.9">
                    admin &nbsp;&nbsp;&nbsp;/ admin123 &nbsp;&nbsp;(Admin — full access)<br>
                    analyst &nbsp;/ analyst123 &nbsp;(Analyst — no admin panel)<br>
                    viewer &nbsp;&nbsp;/ viewer123 &nbsp;(Viewer — home &amp; prediction only)
                </div>
            </div>
            """, unsafe_allow_html=True)

        with tab_signup:
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            full_name    = st.text_input("Full Name", placeholder="e.g. Mohnish Devaraj",
                                         key="signup_fullname")
            new_email    = st.text_input("Email Address", placeholder="you@example.com",
                                         key="signup_email")
            new_username = st.text_input("Username", placeholder="Choose a username",
                                         key="signup_username")
            new_password = st.text_input("Password", type="password",
                                         placeholder="Minimum 6 characters",
                                         key="signup_password")
            confirm_pass = st.text_input("Confirm Password", type="password",
                                         placeholder="Repeat your password",
                                         key="signup_confirm")
            role = st.selectbox(
                "Role",
                ["Viewer", "Analyst"],
                key="signup_role",
                help="Admin accounts are managed by existing administrators only."
            )
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            if st.button("Create Account →", key="signup_btn"):
                if not all([full_name, new_email, new_username, new_password, confirm_pass]):
                    st.error("Please fill in all fields.")
                elif new_password != confirm_pass:
                    st.error("Passwords do not match.")
                else:
                    success, message = register_user(
                        full_name.strip(), new_username.strip(),
                        new_email.strip(), new_password, role
                    )
                    if success:
                        st.success(message)
                        st.info("Switch to Sign In tab to log in.")
                    else:
                        st.error(message)

            st.markdown("""
            <div style="background:rgba(0,212,170,0.08);border:1px solid rgba(0,212,170,0.2);
                        border-radius:12px;padding:12px 16px;margin-top:16px;
                        font-size:12px;color:rgba(255,255,255,0.5);line-height:1.6">
                <b style="color:#00d4aa">ℹ️ Note:</b> New accounts are created as
                Viewer or Analyst. Admin access is granted only by existing administrators.
                Passwords are stored as SHA-256 hashes — never plain text.
            </div>
            """, unsafe_allow_html=True)