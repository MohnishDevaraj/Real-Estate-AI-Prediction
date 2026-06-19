"""
data_utils.py
-------------
Handles all data loading, cleaning, preprocessing and
feature engineering for the Real Estate AI pipeline.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_PATH   = os.path.join(BASE_DIR, "data", "raw", "housing.csv")
PROC_PATH  = os.path.join(BASE_DIR, "data", "processed", "housing_processed.csv")


def load_raw_data() -> pd.DataFrame:
    return pd.read_csv(RAW_PATH)


def get_eda_stats(df: pd.DataFrame) -> dict:
    return {
        "n_rows"       : len(df),
        "n_cols"       : len(df.columns),
        "missing"      : df.isnull().sum().to_dict(),
        "missing_pct"  : (df.isnull().mean() * 100).round(2).to_dict(),
        "ocean_counts" : df["ocean_proximity"].value_counts().to_dict(),
        "price_mean"   : df["median_house_value"].mean(),
        "price_median" : df["median_house_value"].median(),
        "price_std"    : df["median_house_value"].std(),
        "price_min"    : df["median_house_value"].min(),
        "price_max"    : df["median_house_value"].max(),
    }


def preprocess(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    df = df.copy()
    df.drop_duplicates(inplace=True)

    # Fill missing
    df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())

    # Cap outliers (3 × IQR)
    for col in ["total_rooms", "total_bedrooms", "population", "households"]:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR    = Q3 - Q1
        df[col] = df[col].clip(Q1 - 3 * IQR, Q3 + 3 * IQR)

    # Feature engineering
    df["rooms_per_household"]        = df["total_rooms"]    / df["households"]
    df["bedrooms_per_room"]          = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"]   = df["population"]     / df["households"]
    df["income_per_room"]            = df["median_income"]  / (df["total_rooms"] / df["households"])

    # One-hot encode
    df = pd.get_dummies(df, columns=["ocean_proximity"], prefix="ocean", drop_first=False)

    if save:
        os.makedirs(os.path.dirname(PROC_PATH), exist_ok=True)
        df.to_csv(PROC_PATH, index=False)

    return df


def get_train_test(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    TARGET = "median_house_value"
    X = df.drop(columns=[TARGET]).fillna(0)
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    return X_train_s, X_test_s, scaler


def get_feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c != "median_house_value"]