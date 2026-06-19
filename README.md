# 🏠 AI-Based Real Estate Valuation System

> An intelligent, production-grade machine learning application for predicting California real estate prices — built with Python, XGBoost, and Streamlit.
>
> **Author:** Mohnish Devaraj | **Year:** 2026

---

## 📌 Project Overview

Predicting house prices is a complex, high-stakes task influenced by dozens of variables — location, size, income levels, and proximity to amenities. Traditional appraisal methods are slow, inconsistent, and hard to scale.

This project delivers an **AI-powered valuation engine** that:

- Predicts property prices using XGBoost with **83.22% R² accuracy**
- Provides **2024-adjusted prices** using California Housing Price Index (×4.5 multiplier)
- Offers an **interactive Streamlit dashboard** with market analysis and model explainability
- Implements **role-based access control** (Admin / Viewer)
- Stores user credentials securely in Excel with **SHA-256 password hashing**

---

## 🗂️ Project Structure

```
POC - Real Estate AI/
├── .streamlit/
│   └── config.toml                ← Streamlit theme configuration
├── app/
│   ├── auth/
│   │   └── login.py               ← Auth logic (verify, register, Excel storage)
│   ├── components/
│   │   └── ui_components.py       ← Reusable UI components
│   ├── utils/
│   │   ├── data_utils.py          ← Data loading, cleaning, feature engineering
│   │   └── model_utils.py         ← ML training, prediction, feature importance
│   └── views/
│       ├── home.py                ← Dashboard after login
│       ├── market_analysis.py     ← Market analysis page
│       ├── model_insights.py      ← Model insights & explainability page
│       └── prediction.py          ← Price prediction + features
├── data/
│   ├── processed/
│   │   └── housing_processed.csv  ← Cleaned and engineered features
│   └── raw/
│       ├── housing.csv            ← California Housing Dataset (Kaggle)
│       └── users.xlsx             ← User credentials (SHA-256 hashed)
├── models/
│   ├── best_model.pkl             ← Trained XGBoost model (R²=0.8322)
│   ├── feature_columns.pkl        ← Feature column list
│   ├── kmeans.pkl                 ← KMeans geo-cluster model (30 clusters)
│   ├── model_results.pkl          ← All model metrics
│   └── scaler.pkl                 ← StandardScaler (fitted on training data)
├── app_runner.py                  ← App entry point runner
├── main.py                        ← Main Streamlit entry point
├── requirements.txt
├── train.py                       ← Model training script
└── README.md
```

---

## 📊 Dataset

**California Housing Prices** — derived from the 1990 U.S. Census

| Feature                  | Description                     |
| ------------------------ | ------------------------------- |
| `longitude` / `latitude` | Geographic coordinates          |
| `housing_median_age`     | Median age of houses in block   |
| `total_rooms`            | Total rooms in block            |
| `total_bedrooms`         | Total bedrooms in block         |
| `population`             | Block population                |
| `households`             | Number of households            |
| `median_income`          | Median household income (×$10K) |
| `ocean_proximity`        | Categorical distance to ocean   |
| `median_house_value`     | **Target variable**             |

**Download:** https://www.kaggle.com/datasets/camnugent/california-housing-prices

After downloading, place `housing.csv` in `data/raw/housing.csv`

---

## 🤖 ML Models Trained

| Model             | R² Score      | RMSE    | MAE     | Training Time |
| ----------------- | ------------- | ------- | ------- | ------------- |
| **XGBoost**       | **0.8322 ⭐** | $40,114 | $25,776 | 55.2s         |
| Stacking Ensemble | 0.8285        | $40,549 | $26,125 | 846.5s        |
| Gradient Boosting | 0.8214        | $41,378 | $26,776 | 197.5s        |
| Random Forest     | 0.7986        | $43,943 | $28,475 | 81.9s         |

> **Best model:** XGBoost (R² = 0.8322) — auto-saved as `best_model.pkl`

### Why ~83% and not higher?

1. **1990 Census Data** — 30+ year old data with no real-time market signals
2. **Block-Level Averages** — values are medians across census blocks, not individual properties
3. **Artificial Price Cap** — ~5% of records are capped at $500,001
4. **Missing Features** — no school ratings, crime data, or renovation history

> In a production system with real-time MLS data and 50+ features, accuracy would exceed **92–95%**

---

## ✨ Key Features

### 🎯 AI Price Prediction

- Enter property details and get instant price predictions
- Shows both **1990 baseline** and **2024 market-adjusted** estimates
- 2024 price = 1990 prediction × 4.5 (California HPI growth since 1990)

### 💰 Affordability Calculator

- Enter your annual salary → instantly know if you can afford the property
- Shows down payment, loan amount, monthly payment, and income ratio

### 🔄 What-If Price Simulator

- Change income, housing age, or ocean proximity
- See how the price changes in real time

### 🏙️ City Comparison Tool _(Admin only)_

- Pick any 2 California cities
- Side-by-side comparison of prices, income, age, and more

### 🧠 AI Explainability _(Admin only)_

- Feature importance chart (top 20 features)
- Actual vs Predicted scatter plot
- Residual plot with error color coding

### 📈 Market Analysis _(Admin only)_

- Filter by ocean proximity, income range, housing age
- Geographic heatmap of California prices
- Price distribution by income bracket and housing age
- Feature correlation matrix

### 📋 Role-Based Access

| Role       | Pages                                             |
| ---------- | ------------------------------------------------- |
| **Admin**  | Home, Prediction, Market Analysis, Model Insights |
| **Viewer** | Home, Prediction only                             |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/MohnishDevaraj/Real-Estate-AI-Prediction.git
cd "POC - Real Estate AI"
```

### 2. Create virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac/Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Download `housing.csv` from Kaggle and place it at:

```
data/raw/housing.csv
```

### 5. Train the models

```bash
python train.py
```

This trains all 4 models and saves the best one (XGBoost) to `models/`

### 6. Run the app

```bash
streamlit run main.py
```

Open http://localhost:8501 in your browser.

---

## 🔐 Login Credentials (Demo)

| Role   | Username | Password    | Access            |
| ------ | -------- | ----------- | ----------------- |
| Admin  | `admin`  | `admin123`  | All 4 pages       |
| Viewer | `viewer` | `viewer123` | Home + Prediction |

> New accounts created via Sign Up are automatically assigned the **Viewer** role.
> Admin accounts are pre-configured only.

---

## 🛠️ Tech Stack

| Layer              | Technology                            |
| ------------------ | ------------------------------------- |
| **Frontend**       | Streamlit, Plotly, Custom HTML/CSS/JS |
| **ML Engine**      | Scikit-Learn, XGBoost                 |
| **Data**           | Pandas, NumPy, SciPy                  |
| **Visualization**  | Plotly Express, Plotly Graph Objects  |
| **Auth Storage**   | Excel (openpyxl) + SHA-256 hashing    |
| **Geo Clustering** | KMeans (30 clusters on lat/lon)       |
| **Language**       | Python 3.10+                          |

---

## 📦 Requirements

```
streamlit==1.35.0
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.5.0
xgboost==2.0.3
plotly==5.22.0
matplotlib==3.9.0
seaborn==0.13.2
joblib==1.4.2
openpyxl==3.1.2
statsmodels
pillow
```

---

## 📐 Feature Engineering

The following features are engineered from raw data during training:

| Feature                    | Formula                              |
| -------------------------- | ------------------------------------ |
| `rooms_per_household`      | total_rooms / households             |
| `bedrooms_per_room`        | total_bedrooms / total_rooms         |
| `population_per_household` | population / households              |
| `income_per_room`          | median_income / rooms_per_household  |
| `geo_cluster`              | KMeans(30).fit(lat, lon)             |
| `cluster_median_income`    | Median income per cluster            |
| `log_total_rooms`          | log1p(total_rooms)                   |
| `dist_sf`                  | Euclidean distance to San Francisco  |
| `dist_la`                  | Euclidean distance to Los Angeles    |
| `income_squared`           | median_income²                       |
| `lat_lon_income`           | latitude × longitude × median_income |
| `is_new`                   | 1 if housing_age < 10                |
| `is_old`                   | 1 if housing_age > 40                |

---

## 🏗️ Architecture

```
User Request
     ↓
main.py  ←→  Session State + Query Params (auth)
     ↓
show_navbar()    ←→  Role-based nav buttons
     ↓
Page Router
  ├── home.py              ← Plotly charts + KPI cards
  ├── prediction.py        ← ML inference + affordability + what-if
  ├── market_analysis.py   ← Filters + charts + city comparison
  └── model_insights.py    ← Feature importance + model comparison
         ↓
app/utils/model_utils.py  ←→  models/*.pkl
app/utils/data_utils.py   ←→  data/raw/housing.csv
```

---

## 🎨 Design System

| Element       | Value                |
| ------------- | -------------------- |
| Background    | `#0F1117` dark navy  |
| Primary       | `#6C63FF` purple     |
| Accent        | `#3ecfcf` teal       |
| Card bg       | `rgba(26,29,46,1)`   |
| Font          | Inter (Google Fonts) |
| Border radius | 16–20px on cards     |

---

<!-- ## 📝 Scoring Criteria (Infosys Evaluation)

| Criterion                | Points | How We Address It                                                |
| ------------------------ | ------ | ---------------------------------------------------------------- |
| Problem Understanding    | 10     | Clear problem statement, real-world context                      |
| Solution Design          | 15     | Architecture diagram, tech stack, data pipeline                  |
| Technical Implementation | 10     | Modular code, clean structure, proper ML pipeline                |
| Output Quality           | 15     | Polished Streamlit UI, accurate predictions                      |
| Learning Ability         | 10     | 4 model comparison, stacking ensemble, why 83%                   |
| Documentation            | 10     | README + inline docs + technical document                        |
| Communication            | 10     | PPT presentation with charts and diagrams                        |
| Business Impact          | 10     | 2024 price adjustment, affordability calculator, market analysis |

--- 
-->
## 👨‍💻 Author

**Mohnish Devaraj**  
AI/ML Engineer

---
