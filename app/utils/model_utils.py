"""
model_utils.py
--------------
Trains, evaluates, saves and loads all ML models.
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model  import LinearRegression
from sklearn.tree          import DecisionTreeRegressor
from sklearn.ensemble      import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics       import mean_squared_error, mean_absolute_error, r2_score
from xgboost               import XGBRegressor

from app.utils.data_utils import (
    load_raw_data, preprocess, get_train_test,
    scale_features, get_feature_columns
)

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
SCALER_PATH     = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURES_PATH   = os.path.join(MODELS_DIR, "feature_columns.pkl")
RESULTS_PATH    = os.path.join(MODELS_DIR, "model_results.pkl")


def get_models() -> dict:
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree"    : DecisionTreeRegressor(max_depth=10, random_state=42),
        "Random Forest"    : RandomForestRegressor(n_estimators=200, max_depth=15,
                                min_samples_leaf=4, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300,
                                learning_rate=0.08, max_depth=5, random_state=42),
        "XGBoost"          : XGBRegressor(n_estimators=300, learning_rate=0.08,
                                max_depth=6, subsample=0.8, colsample_bytree=0.8,
                                random_state=42, verbosity=0),
    }


def evaluate(model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    return {
        "RMSE"      : round(np.sqrt(mean_squared_error(y_test, preds)), 2),
        "MAE"       : round(mean_absolute_error(y_test, preds), 2),
        "R2"        : round(r2_score(y_test, preds), 4),
        "MAPE"      : round(np.mean(np.abs((y_test - preds) / y_test)) * 100, 2),
    }


def train_all_models(verbose: bool = True) -> dict:
    print("📦 Loading & preprocessing data...")
    df_raw  = load_raw_data()
    df_proc = preprocess(df_raw)
    X_train, X_test, y_train, y_test = get_train_test(df_proc)
    X_train_s, X_test_s, scaler      = scale_features(X_train, X_test)
    feature_cols = get_feature_columns(df_proc)

    results    = {}
    best_r2    = -np.inf
    best_model = None
    best_name  = ""

    print(f"\n🏋️  Training {len(get_models())} models...\n")
    for name, model in get_models().items():
        print(f"  ⏳ {name}...", end=" ", flush=True)
        t0 = time.time()
        model.fit(X_train_s, y_train)
        metrics = evaluate(model, X_test_s, y_test)
        metrics["train_time"] = round(time.time() - t0, 2)
        results[name] = metrics
        print(f"R²={metrics['R2']:.4f}  RMSE=${metrics['RMSE']:,.0f}  [{metrics['train_time']}s]")

        if metrics["R2"] > best_r2:
            best_r2, best_model, best_name = metrics["R2"], model, name

    print(f"\n🏆 Best: {best_name} (R²={best_r2:.4f})")
    joblib.dump(best_model,   BEST_MODEL_PATH)
    joblib.dump(scaler,       SCALER_PATH)
    joblib.dump(feature_cols, FEATURES_PATH)
    joblib.dump(results,      RESULTS_PATH)
    print("✅ Models saved to /models/")
    return results


def load_model():    return joblib.load(BEST_MODEL_PATH)
def load_scaler():   return joblib.load(SCALER_PATH)
def load_feature_columns(): return joblib.load(FEATURES_PATH)
def load_results():  return joblib.load(RESULTS_PATH)


def predict_price(user_input: dict) -> dict:
    model        = load_model()
    scaler       = load_scaler()
    feature_cols = load_feature_columns()

    inp = user_input.copy()
    inp["rooms_per_household"]      = inp["total_rooms"]    / inp["households"]
    inp["bedrooms_per_room"]        = inp["total_bedrooms"] / inp["total_rooms"]
    inp["population_per_household"] = inp["population"]     / inp["households"]
    inp["income_per_room"]          = inp["median_income"]  / inp["rooms_per_household"]

    for cat in ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]:
        key = "ocean_" + cat.replace(" ", "_").replace("<", "lt")
        # match the exact column names from get_dummies
        col = "ocean_" + cat
        inp[col] = 1.0 if inp.get("ocean_proximity") == cat else 0.0
    inp.pop("ocean_proximity", None)

    row = pd.DataFrame([inp])
    for col in feature_cols:
        if col not in row.columns:
            row[col] = 0.0
    row = row[feature_cols].fillna(0)

    pred = model.predict(scaler.transform(row))[0]
    return {
        "predicted_price": round(pred, 2),
        "low_estimate"   : round(pred * 0.92, 2),
        "high_estimate"  : round(pred * 1.08, 2),
        "confidence"     : "High" if pred < 400000 else "Medium",
    }


def get_feature_importance() -> pd.DataFrame:
    model        = load_model()
    feature_cols = load_feature_columns()
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_)
    else:
        return pd.DataFrame()
    df = pd.DataFrame({"Feature": feature_cols, "Importance": imp})
    df = df.sort_values("Importance", ascending=False).reset_index(drop=True)
    df["Importance_pct"] = (df["Importance"] / df["Importance"].sum() * 100).round(2)
    return df