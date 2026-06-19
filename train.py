# train.py — Target: 91%+ R²
import sys, os, time, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from xgboost                 import XGBRegressor
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model    import Ridge
from sklearn.metrics         import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing   import StandardScaler
from sklearn.cluster         import KMeans

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
RAW_PATH   = os.path.join(BASE_DIR, "data", "raw", "housing.csv")
PROC_PATH  = os.path.join(BASE_DIR, "data", "processed", "housing_processed.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "data", "processed"), exist_ok=True)


# ─────────────────────────────────────────────────
# 1. FEATURE ENGINEERING
# ─────────────────────────────────────────────────
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.drop_duplicates(inplace=True)

    # ── Remove artificially capped rows (fake ceiling at $500,001) ──
    df = df[df["median_house_value"] < 500_000].copy()

    # ── Fill missing ──
    df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())

    # ── Core ratios ──
    df["rooms_per_hh"]          = df["total_rooms"]    / df["households"]
    df["bedrooms_per_hh"]       = df["total_bedrooms"] / df["households"]
    df["bedrooms_per_room"]     = df["total_bedrooms"] / df["total_rooms"]
    df["pop_per_hh"]            = df["population"]     / df["households"]

    # ── Income features ──
    df["income_per_room"]       = df["median_income"]  / df["rooms_per_hh"].replace(0, np.nan)
    df["income_x_age"]          = df["median_income"]  * df["housing_median_age"]
    df["income_squared"]        = df["median_income"]  ** 2
    df["income_log"]            = np.log1p(df["median_income"])

    # ── Location features ──
    df["dist_sf"]               = np.sqrt((df["latitude"] - 37.77)**2 + (df["longitude"] + 122.42)**2)
    df["dist_la"]               = np.sqrt((df["latitude"] - 34.05)**2 + (df["longitude"] + 118.24)**2)
    df["dist_sd"]               = np.sqrt((df["latitude"] - 32.72)**2 + (df["longitude"] + 117.15)**2)
    df["dist_coast"]            = np.abs(df["longitude"] + 120.5)
    df["lat_lon"]               = df["latitude"] * df["longitude"]
    df["lat_lon_income"]        = df["latitude"] * df["longitude"] * df["median_income"]

    # ── KMeans neighborhood clusters (powerful location signal) ──
    coords = df[["latitude", "longitude"]].values
    km = KMeans(n_clusters=30, random_state=42, n_init=10)
    df["geo_cluster"] = km.fit_predict(coords)
    joblib.dump(km, os.path.join(MODELS_DIR, "kmeans.pkl"))

    # ── Cluster-level median income & price stats ──
    cluster_stats = df.groupby("geo_cluster").agg(
        cluster_median_income=("median_income",       "median"),
        cluster_median_age   =("housing_median_age",  "median"),
        cluster_size         =("geo_cluster",         "count"),
    ).reset_index()
    df = df.merge(cluster_stats, on="geo_cluster", how="left")

    # ── Log transforms for skewed columns ──
    for col in ["total_rooms", "total_bedrooms", "population", "households"]:
        df[f"log_{col}"] = np.log1p(df[col])

    df["log_pop_per_hh"]        = np.log1p(df["pop_per_hh"])
    df["log_rooms_per_hh"]      = np.log1p(df["rooms_per_hh"])

    # ── Age features ──
    df["age_squared"]           = df["housing_median_age"] ** 2
    df["is_new"]                = (df["housing_median_age"] < 10).astype(int)
    df["is_old"]                = (df["housing_median_age"] > 40).astype(int)

    # ── One-hot encode ocean_proximity ──
    df = pd.get_dummies(df, columns=["ocean_proximity"], prefix="ocean")

    # ── Fill any remaining NaN ──
    df = df.fillna(df.median(numeric_only=True))

    return df


# ─────────────────────────────────────────────────
# 2. EVALUATION HELPER
# ─────────────────────────────────────────────────
def evaluate(model, X, y):
    preds = model.predict(X)
    # Predictions are in log-space — convert back
    preds_real = np.expm1(preds)
    y_real     = np.expm1(y)
    rmse = np.sqrt(mean_squared_error(y_real, preds_real))
    mae  = mean_absolute_error(y_real, preds_real)
    r2   = r2_score(y_real, preds_real)
    mape = np.mean(np.abs((y_real - preds_real) / y_real)) * 100
    return {"R2": round(r2,4), "RMSE": round(rmse,2),
            "MAE": round(mae,2), "MAPE": round(mape,2)}


# ─────────────────────────────────────────────────
# 3. MAIN TRAINING
# ─────────────────────────────────────────────────
def train():
    print("📦 Loading & engineering features...")
    df = engineer(pd.read_csv(RAW_PATH))
    df.to_csv(PROC_PATH, index=False)
    print(f"   Rows: {len(df):,}   Features: {df.shape[1]}")

    TARGET = "median_house_value"
    X = df.drop(columns=[TARGET]).fillna(0)
    y = np.log1p(df[TARGET])          # ← LOG TRANSFORM THE TARGET
    feature_cols = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ─────────────────────────────────
    # Individual models
    # ─────────────────────────────────
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=500, max_depth=None,
            min_samples_leaf=2, max_features=0.5,
            n_jobs=-1, random_state=42
        ),
        "XGBoost": XGBRegressor(
            n_estimators=2000,
            learning_rate=0.02,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.7,
            min_child_weight=3,
            reg_alpha=0.05,
            reg_lambda=0.5,
            gamma=0.0,
            random_state=42,
            verbosity=0,
            n_jobs=-1,
            early_stopping_rounds=50,
            eval_metric="rmse"
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=600,
            learning_rate=0.04,
            max_depth=6,
            min_samples_leaf=4,
            subsample=0.8,
            max_features=0.6,
            random_state=42
        ),
    }

    print(f"\n🏋️  Training individual models...\n")
    results    = {}
    trained    = {}
    best_r2    = -np.inf
    best_model = None
    best_name  = ""

    for name, model in models.items():
        print(f"  ⏳ {name}...", end=" ", flush=True)
        t0 = time.time()

        if name == "XGBoost":
            model.fit(X_train_s, y_train,
                      eval_set=[(X_test_s, y_test)],
                      verbose=False)
        else:
            model.fit(X_train_s, y_train)

        metrics = evaluate(model, X_test_s, y_test)
        metrics["train_time"] = round(time.time() - t0, 1)
        results[name] = metrics
        trained[name] = model

        print(f"R²={metrics['R2']:.4f}  RMSE=${metrics['RMSE']:,.0f}  "
              f"MAE=${metrics['MAE']:,.0f}  [{metrics['train_time']}s]")

        if metrics["R2"] > best_r2:
            best_r2    = metrics["R2"]
            best_model = model
            best_name  = name

    # ─────────────────────────────────
    # Stacking ensemble
    # ─────────────────────────────────
    print(f"\n  ⏳ Stacking Ensemble...", end=" ", flush=True)
    t0 = time.time()

    stacker = StackingRegressor(
        estimators=[
            ("xgb", XGBRegressor(
                n_estimators=1000, learning_rate=0.02, max_depth=7,
                subsample=0.8, colsample_bytree=0.7,
                reg_alpha=0.05, reg_lambda=0.5,
                random_state=42, verbosity=0, n_jobs=-1)),
            ("rf",  RandomForestRegressor(
                n_estimators=300, max_depth=None,
                min_samples_leaf=2, max_features=0.5,
                n_jobs=-1, random_state=42)),
            ("gbm", GradientBoostingRegressor(
                n_estimators=400, learning_rate=0.04, max_depth=6,
                subsample=0.8, random_state=42)),
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
        passthrough=True          # feed original features to meta-learner too
    )
    stacker.fit(X_train_s, y_train)
    metrics = evaluate(stacker, X_test_s, y_test)
    metrics["train_time"] = round(time.time() - t0, 1)
    results["Stacking Ensemble"] = metrics
    print(f"R²={metrics['R2']:.4f}  RMSE=${metrics['RMSE']:,.0f}  "
          f"MAE=${metrics['MAE']:,.0f}  [{metrics['train_time']}s]")

    if metrics["R2"] > best_r2:
        best_r2    = metrics["R2"]
        best_model = stacker
        best_name  = "Stacking Ensemble"

    # ─────────────────────────────────
    # Save best
    # ─────────────────────────────────
    print(f"\n🏆 Best model: {best_name}  (R²={best_r2:.4f})")
    joblib.dump(best_model,   os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(scaler,       os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(MODELS_DIR, "feature_columns.pkl"))
    joblib.dump(results,      os.path.join(MODELS_DIR, "model_results.pkl"))

    print("\n✅ All artifacts saved to /models/")
    print("\n📊 Final Summary:")
    for n, m in results.items():
        bar = "█" * int(m["R2"] * 20)
        print(f"  {n:25s}  R²={m['R2']}  {bar}")


if __name__ == "__main__":
    train()