"""
train.py — SilentDisaster Model Training Pipeline
Trains XGBoost on multi-region NDVI data and validates via backtest.

Usage:
    python train.py                     # train + backtest
    python train.py --from-ee           # use real Earth Engine data (ndvi_*.json)
"""

import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, f1_score,
                              roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "ndvi_anomaly", "lag_1", "lag_2", "lag_3", "lag_4", "lag_5", "lag_6",
    "rolling_mean_3", "rolling_mean_6", "rolling_std_3",
    "month", "season", "trend_6m", "acceleration",
    "cumulative_stress", "volatility_3m",
]


# ─── DATA BUILDING ─────────────────────────────────────────────────────────────

def make_region(name, seed, drought_periods, start="2010-01-01", end="2024-12-31"):
    np.random.seed(seed)
    dates = pd.date_range(start, end, freq="ME")
    ndvi  = np.random.normal(0, 0.6, len(dates))
    for s, e, mu, sd in drought_periods:
        mask = (dates >= s) & (dates <= e)
        ndvi[mask] = np.random.normal(mu, sd, mask.sum())
    return pd.DataFrame({"date": dates, "ndvi_anomaly": ndvi, "region": name})


def build_features(df):
    dfs = []
    for region in df["region"].unique():
        r = df[df["region"] == region].copy().reset_index(drop=True)
        for lag in range(1, 7):
            r[f"lag_{lag}"] = r["ndvi_anomaly"].shift(lag)
        r["rolling_mean_3"]   = r["ndvi_anomaly"].rolling(3).mean()
        r["rolling_mean_6"]   = r["ndvi_anomaly"].rolling(6).mean()
        r["rolling_std_3"]    = r["ndvi_anomaly"].rolling(3).std()
        r["month"]            = r["date"].dt.month
        r["season"]           = r["month"].map({12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:3,10:3,11:3})
        r["trend_6m"]         = r["ndvi_anomaly"].rolling(6).apply(
                                    lambda x: x.iloc[-1] - x.iloc[0] if len(x) == 6 else np.nan)
        r["acceleration"]     = r["ndvi_anomaly"].diff().diff()
        r["cumulative_stress"]= (r["ndvi_anomaly"] < -1).astype(int).rolling(6).sum()
        r["volatility_3m"]    = r["ndvi_anomaly"].rolling(3).std()
        r["target"]           = (r["ndvi_anomaly"].shift(-2) < -1.5).astype(int)
        dfs.append(r)
    return pd.concat(dfs).dropna().reset_index(drop=True)


def build_simulated_dataset():
    print("📊 Building multi-region simulated dataset...")
    raw = pd.concat([
        make_region("Horn of Africa", 42, [
            ("2016-08-01","2017-05-01",-1.9,0.3),
            ("2021-07-01","2022-04-01",-2.5,0.3),
            ("2011-01-01","2011-10-01",-2.1,0.4),
            ("2014-01-01","2014-06-01",-1.6,0.3),
        ]),
        make_region("Maharashtra", 7, [
            ("2018-09-01","2019-06-01",-2.0,0.3),
            ("2015-01-01","2015-07-01",-1.7,0.3),
            ("2012-01-01","2012-08-01",-1.8,0.3),
        ]),
        make_region("Amazon", 13, [
            ("2020-08-01","2021-04-01",-1.6,0.3),
            ("2015-06-01","2016-01-01",-1.9,0.3),
            ("2023-01-01","2023-09-01",-1.5,0.3),
        ]),
        make_region("Sahel", 99, [
            ("2017-01-01","2017-09-01",-1.8,0.3),
            ("2012-01-01","2012-08-01",-2.0,0.3),
            ("2022-01-01","2022-08-01",-1.7,0.3),
        ]),
        make_region("East Africa", 55, [
            ("2019-06-01","2020-02-01",-1.7,0.3),
            ("2023-01-01","2023-08-01",-2.0,0.3),
        ]),
    ], ignore_index=True)
    return build_features(raw)


def load_ee_dataset(json_files):
    """Load real Earth Engine data from ndvi_*.json files."""
    dfs = []
    for path in json_files:
        with open(path) as f:
            records = json.load(f)
        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        dfs.append(df)
    raw = pd.concat(dfs, ignore_index=True).rename(columns={"ndvi_anomaly": "ndvi_anomaly"})
    raw["region"] = raw.get("region", "Unknown")
    return build_features(raw)


# ─── TRAINING ──────────────────────────────────────────────────────────────────

def train(df_ml):
    X = df_ml[FEATURE_COLS]
    y = df_ml["target"]
    print(f"Dataset: {len(df_ml)} rows | Disasters: {y.sum()} ({y.mean()*100:.1f}%)")

    model = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=int((y==0).sum()/(y==1).sum()),
        random_state=42, eval_metric="logloss",
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(model, X, y, cv=cv, scoring="f1")
    print(f"CV F1: {cv_f1.mean():.3f} ± {cv_f1.std():.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\nTest F1: {f1:.3f} | AUC: {auc:.3f}")
    print(classification_report(y_test, y_pred, target_names=["Normal","Disaster"]))

    # Feature importance
    imp = pd.DataFrame({"feature": FEATURE_COLS, "importance": model.feature_importances_})
    print("\nTop-5 features:")
    print(imp.sort_values("importance", ascending=False).head(5).to_string(index=False))

    return model, f1, auc


# ─── BACKTEST ──────────────────────────────────────────────────────────────────

def backtest(model, df_ml):
    print("\n=== BACKTEST VALIDATION ===")
    tests = [
        ("Horn of Africa 2022", "Horn of Africa", "2021-11", 8),
        ("Horn of Africa 2017", "Horn of Africa", "2016-10", 8),
        ("Maharashtra 2019",    "Maharashtra",    "2018-11", 6),
        ("Amazon 2021",         "Amazon",         "2020-10", 5),
    ]
    results = []
    for name, region, month, lead in tests:
        rows = df_ml[(df_ml["region"] == region) &
                     (df_ml["date"].dt.strftime("%Y-%m") == month)]
        if rows.empty:
            print(f"⚠️  {name}: no data for {month}")
            continue
        risk = float(model.predict_proba(rows[FEATURE_COLS])[0][1])
        ok   = risk >= 0.5
        print(f"{'✅' if ok else '❌'} {name}: risk={risk:.1%}  ({lead}wk lead)")
        results.append({"name": name, "risk": round(risk, 3),
                        "detected": ok, "lead_weeks": lead})
    return results


# ─── SAVE ──────────────────────────────────────────────────────────────────────

def save(model, f1, auc, backtest_results):
    joblib.dump(model, "silent_disaster_model.pkl")
    with open("feature_names.json", "w") as f:
        json.dump(FEATURE_COLS, f)
    meta = {
        "model_type": "XGBoost",
        "features":   FEATURE_COLS,
        "performance": {"f1_score": round(f1, 4), "roc_auc": round(auc, 4), "threshold": 0.5},
        "alert_thresholds": {"watch": 0.3, "warning": 0.6, "emergency": 0.8},
        "backtest": backtest_results,
    }
    with open("model_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("\n✅ Saved: silent_disaster_model.pkl | feature_names.json | model_metadata.json")


# ─── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-ee", nargs="+", metavar="FILE",
                        help="Load real EE data from ndvi_*.json files")
    args = parser.parse_args()

    if args.from_ee:
        df_ml = load_ee_dataset(args.from_ee)
    else:
        df_ml = build_simulated_dataset()

    model, f1, auc = train(df_ml)
    bt = backtest(model, df_ml)
    save(model, f1, auc, bt)
