"""
train.py  —  Full ML pipeline from the auction notebook.
Run once to produce: best_auction_model.pkl, auction_scaler.pkl, feature_columns.pkl, label_encoders.pkl
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

np.random.seed(42)

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv("auction.csv")
print(f"  Raw shape: {df.shape}")

# ── Feature Engineering (auction-level aggregation) ───────────────────────────
print("Engineering features...")
df_sorted = df.sort_values(["auctionid", "bidtime"])

agg = df_sorted.groupby("auctionid").agg(
    price            = ("price",       "first"),
    num_bids         = ("bid",         "count"),
    max_bid          = ("bid",         "max"),
    min_bid          = ("bid",         "min"),
    mean_bid         = ("bid",         "mean"),
    bid_std          = ("bid",         "std"),
    last_bid         = ("bid",         "last"),
    first_bid        = ("bid",         "first"),
    avg_bidderrate   = ("bidderrate",  "mean"),
    max_bidderrate   = ("bidderrate",  "max"),
    auction_duration = ("bidtime",     lambda x: x.max() - x.min()),
    openbid          = ("openbid",     "first"),
    item             = ("item",        "first"),
    auction_type     = ("auction_type","first"),
).reset_index(drop=True)

agg["bid_range"]        = agg["max_bid"] - agg["min_bid"]
agg["bid_acceleration"] = agg["last_bid"] - agg["first_bid"]
agg["bids_per_hour"]    = agg["num_bids"] / agg["auction_duration"].replace(0, np.nan)
agg["bid_std"]          = agg["bid_std"].fillna(0)

print(f"  Aggregated shape: {agg.shape}")

# ── Preprocessing ─────────────────────────────────────────────────────────────
print("Preprocessing...")

# Missing value imputation
agg = agg.assign(
    avg_bidderrate = agg["avg_bidderrate"].fillna(agg["avg_bidderrate"].median()),
    max_bidderrate = agg["max_bidderrate"].fillna(agg["max_bidderrate"].median()),
    bids_per_hour  = agg["bids_per_hour"].fillna(agg["bids_per_hour"].median()),
)

# IQR Winsorization
winsorize_cols = ["price", "max_bid", "mean_bid", "bid_std", "bids_per_hour", "bid_range"]
for col in winsorize_cols:
    q1, q3 = agg[col].quantile(0.25), agg[col].quantile(0.75)
    iqr    = q3 - q1
    agg[col] = agg[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

# Categorical encoding — save encoders so API can replicate
le_item  = LabelEncoder()
le_atype = LabelEncoder()
agg["item_enc"]         = le_item.fit_transform(agg["item"])
agg["auction_type_enc"] = le_atype.fit_transform(agg["auction_type"])
agg.drop(columns=["item", "auction_type"], inplace=True)

# Save known label values for the API to validate inputs
item_classes  = list(le_item.classes_)
atype_classes = list(le_atype.classes_)

# Log1p target
agg["log_price"] = np.log1p(agg["price"])

# Safety fillna
agg = agg.fillna(agg.median(numeric_only=True))

# Feature / target split
feature_columns = [c for c in agg.columns if c not in ["price", "log_price"]]
X = agg[feature_columns]
y = agg["log_price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Scaling
scaler     = StandardScaler()
X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_columns)
X_test_sc  = pd.DataFrame(scaler.transform(X_test),      columns=feature_columns)

# ── Model Training ────────────────────────────────────────────────────────────
def cv_baseline(model, X, y, name):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=kf, scoring="neg_root_mean_squared_error")
    print(f"  {name:<25} CV RMSE: {(-scores).mean():.4f} ± {(-scores).std():.4f}")
    return (-scores).mean()

print("Baseline CV...")
cv_baseline(GradientBoostingRegressor(n_estimators=100, max_depth=3, subsample=0.8, random_state=42), X_train_sc, y_train, "GradientBoosting")
cv_baseline(xgb.XGBRegressor(n_estimators=100, max_depth=3, subsample=0.8, random_state=42, verbosity=0), X_train_sc, y_train, "XGBoost")
cv_baseline(RandomForestRegressor(n_estimators=100, max_features="sqrt", random_state=42), X_train_sc, y_train, "RandomForest")

# ── Hyperparameter Tuning ─────────────────────────────────────────────────────
print("Tuning GradientBoosting...")
gb_search = RandomizedSearchCV(
    GradientBoostingRegressor(random_state=42),
    param_distributions={
        "n_estimators":    [100, 200, 300, 500],
        "learning_rate":   [0.01, 0.05, 0.1, 0.2],
        "max_depth":       [2, 3, 4, 5],
        "subsample":       [0.6, 0.7, 0.8, 1.0],
        "min_samples_split": [2, 5, 10],
        "max_features":    ["sqrt", "log2", None],
    },
    n_iter=30, cv=5, scoring="neg_root_mean_squared_error",
    random_state=42, n_jobs=-1, verbose=0,
)
gb_search.fit(X_train_sc, y_train)
best_gb = gb_search.best_estimator_
print(f"  Best CV RMSE: {-gb_search.best_score_:.4f}")

print("Tuning XGBoost...")
xgb_search = RandomizedSearchCV(
    xgb.XGBRegressor(random_state=42, verbosity=0, eval_metric="rmse"),
    param_distributions={
        "n_estimators":     [100, 200, 300, 500],
        "learning_rate":    [0.01, 0.05, 0.1, 0.2],
        "max_depth":        [2, 3, 4, 6],
        "subsample":        [0.6, 0.7, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
        "reg_alpha":        [0, 0.1, 0.5, 1.0],
        "reg_lambda":       [0.5, 1.0, 2.0, 5.0],
    },
    n_iter=30, cv=5, scoring="neg_root_mean_squared_error",
    random_state=42, n_jobs=-1, verbose=0,
)
xgb_search.fit(X_train_sc, y_train)
best_xgb = xgb_search.best_estimator_
print(f"  Best CV RMSE: {-xgb_search.best_score_:.4f}")

print("Tuning RandomForest...")
rf_search = RandomizedSearchCV(
    RandomForestRegressor(random_state=42),
    param_distributions={
        "n_estimators":      [100, 200, 300, 500],
        "max_depth":         [None, 5, 10, 15, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
        "max_features":      ["sqrt", "log2", 0.5, 0.8],
        "bootstrap":         [True, False],
    },
    n_iter=30, cv=5, scoring="neg_root_mean_squared_error",
    random_state=42, n_jobs=-1, verbose=0,
)
rf_search.fit(X_train_sc, y_train)
best_rf = rf_search.best_estimator_
print(f"  Best CV RMSE: {-rf_search.best_score_:.4f}")

# ── Evaluation & Pick Winner ──────────────────────────────────────────────────
def test_rmse(model, X_te, y_te):
    return np.sqrt(mean_squared_error(y_te, model.predict(X_te)))

scores = {
    "GradientBoosting": test_rmse(best_gb,  X_test_sc, y_test),
    "XGBoost":          test_rmse(best_xgb, X_test_sc, y_test),
    "RandomForest":     test_rmse(best_rf,  X_test_sc, y_test),
}
print("\nTest RMSE (log scale):")
for name, s in sorted(scores.items(), key=lambda x: x[1]):
    print(f"  {name:<25} {s:.4f}")

winner_name  = min(scores, key=scores.get)
model_map    = {"GradientBoosting": best_gb, "XGBoost": best_xgb, "RandomForest": best_rf}
best_model   = model_map[winner_name]
print(f"\n🏆 Winner: {winner_name}")

# ── Save Artifacts ────────────────────────────────────────────────────────────
joblib.dump(best_model,      "best_auction_model.pkl")
joblib.dump(scaler,          "auction_scaler.pkl")
joblib.dump(feature_columns, "feature_columns.pkl")
joblib.dump({
    "item":         {"classes": item_classes,  "encoder": le_item},
    "auction_type": {"classes": atype_classes, "encoder": le_atype},
}, "label_encoders.pkl")

print("\n✅ Artifacts saved:")
print("   best_auction_model.pkl")
print("   auction_scaler.pkl")
print("   feature_columns.pkl")
print("   label_encoders.pkl")
print(f"\nFeature columns: {feature_columns}")