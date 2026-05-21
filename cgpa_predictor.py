"""
CGPA Predictor — Optimized ML Model
-------------------------------------
Improvements over v1:
  1. Feature engineering  — trend, rolling means, momentum, std, weighted avg
  2. HistGradientBoosting + RandomForest ensemble (VotingRegressor)
  3. 5-fold cross-validation for reliable accuracy metrics
  4. Outlier-aware data cleaning

CSV format: Sem1_CGPA, Sem2_CGPA, ..., Sem8_CGPA
"""

import os, sys, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────
CSV_FILE = os.path.join(os.path.dirname(__file__), "student_cgpa_ml.csv")
MAX_SEMS = 8
COLS     = [f"Sem{i}_CGPA" for i in range(1, MAX_SEMS + 1)]
CGPA_MIN, CGPA_MAX = 0.0, 10.0
# ──────────────────────────────────────────────────────────────────────────────


# ─── Feature engineering ──────────────────────────────────────────────────────

def engineer_features(X: np.ndarray) -> np.ndarray:
    """
    Turn raw CGPA array (n_samples × n_sems) into a rich feature matrix.

    Added features per row
    ─────────────────────────────────────────────
    cumulative_mean      : avg of all sems so far          (student baseline)
    weighted_mean        : exponentially weighted (recent↑) (recent trend)
    rolling_mean_2       : avg of last 2 sems (if n≥2)
    rolling_mean_3       : avg of last 3 sems (if n≥3)
    trend_slope          : linear slope over sems (if n≥2) (improving/declining)
    last_delta           : sem_n − sem_{n-1}   (if n≥2)   (momentum)
    cgpa_std             : std dev of sems      (if n≥2)   (consistency)
    max_so_far           : max CGPA seen
    min_so_far           : min CGPA seen
    range                : max − min
    """
    n_sems = X.shape[1]
    parts  = [X]  # raw values always included

    # Cumulative mean
    parts.append(X.mean(axis=1, keepdims=True))

    # Exponentially weighted mean  (recent sems get higher weight)
    weights = np.exp(np.linspace(0, 1, n_sems))
    weights /= weights.sum()
    parts.append((X * weights).sum(axis=1, keepdims=True))

    # Max / min / range
    parts.append(X.max(axis=1, keepdims=True))
    parts.append(X.min(axis=1, keepdims=True))
    parts.append((X.max(axis=1) - X.min(axis=1)).reshape(-1, 1))

    if n_sems >= 2:
        # Rolling mean of last 2
        parts.append(X[:, -2:].mean(axis=1, keepdims=True))
        # Last delta (momentum)
        parts.append((X[:, -1] - X[:, -2]).reshape(-1, 1))
        # Std dev (consistency)
        parts.append(X.std(axis=1, keepdims=True))
        # Linear trend slope
        idx      = np.arange(n_sems, dtype=float)
        idx_c    = idx - idx.mean()
        denom    = (idx_c ** 2).sum()
        slopes   = ((X - X.mean(axis=1, keepdims=True)) * idx_c).sum(axis=1) / denom
        parts.append(slopes.reshape(-1, 1))

    if n_sems >= 3:
        # Rolling mean of last 3
        parts.append(X[:, -3:].mean(axis=1, keepdims=True))
        # Acceleration (2nd difference)
        accel = (X[:, -1] - 2 * X[:, -2] + X[:, -3]).reshape(-1, 1)
        parts.append(accel)

    return np.hstack(parts)


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_FILE)
    df.columns = df.columns.str.strip()
    df = df[COLS].apply(pd.to_numeric, errors="coerce")

    before = len(df)
    df.dropna(inplace=True)

    # Remove rows where 3+ semesters are exactly 10.0 (likely data artifacts)
    perfect_cols = (df == 10.0).sum(axis=1)
    df = df[perfect_cols < 3]

    dropped = before - len(df)
    if dropped:
        print(f"  [clean] Removed {dropped} rows (missing values or ≥3 perfect-10s).")
    return df.reset_index(drop=True)


# ─── Model builder ────────────────────────────────────────────────────────────

def build_ensemble() -> VotingRegressor:
    hgb = HistGradientBoostingRegressor(
        max_iter=500,
        max_depth=5,
        learning_rate=0.03,
        min_samples_leaf=10,
        l2_regularization=0.1,
        random_state=42,
    )
    rf = RandomForestRegressor(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=5,
        max_features=0.7,
        random_state=42,
        n_jobs=-1,
    )
    return VotingRegressor(estimators=[("hgb", hgb), ("rf", rf)])


def build_small_model():
    """Ridge + polynomial features — better for very small datasets."""
    return Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("ridge", Ridge(alpha=1.0)),
    ])


# ─── Training ─────────────────────────────────────────────────────────────────

def train_all_models(df: pd.DataFrame) -> dict:
    models = {}
    print(f"\n  {'Input sems':<14} {'Target':<14} {'Rows':>6}  "
          f"{'RMSE (CV)':>10}  {'R² (CV)':>9}  {'Model':>20}")
    print("  " + "─" * 78)

    for n in range(1, MAX_SEMS):
        features = COLS[:n]
        target   = COLS[n]

        X_raw = df[features].values
        y     = df[target].values

        if len(X_raw) < 6:
            continue

        X = engineer_features(X_raw)

        # Choose model based on dataset size
        if len(X_raw) < 30:
            model      = build_small_model()
            model_name = "Ridge+Poly"
        else:
            model      = build_ensemble()
            model_name = "HGB+RF Ensemble"

        # 5-fold cross-validation for reliable metrics
        cv_neg_mse = cross_val_score(model, X, y, cv=5,
                                     scoring="neg_mean_squared_error", n_jobs=-1)
        cv_r2      = cross_val_score(model, X, y, cv=5,
                                     scoring="r2", n_jobs=-1)

        rmse_cv = float(np.sqrt(-cv_neg_mse.mean()))
        r2_cv   = float(cv_r2.mean())

        # Fit final model on all data
        model.fit(X, y)

        # Also record hold-out metrics for display
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.15, random_state=42)
        preds    = model.predict(X_te)
        rmse_ho  = float(np.sqrt(mean_squared_error(y_te, preds)))
        r2_ho    = float(r2_score(y_te, preds)) if len(y_te) > 1 else float("nan")

        models[n] = dict(
            model=model,
            features=features,
            target=target,
            rmse_cv=rmse_cv,
            r2_cv=r2_cv,
            rmse_ho=rmse_ho,
            r2_ho=r2_ho,
            model_name=model_name,
        )

        feat_str = f"sem1–sem{n}" if n > 1 else "sem1"
        print(f"  {feat_str:<14}  {target:<14} {len(X_raw):>6}  "
              f"{rmse_cv:>10.4f}  {r2_cv:>9.4f}  {model_name:>20}")

    return models


# ─── Prediction ───────────────────────────────────────────────────────────────

def predict_next(models: dict, n: int, cgpa_list: list) -> float:
    X_raw = np.array(cgpa_list, dtype=float).reshape(1, -1)
    X     = engineer_features(X_raw)
    raw   = models[n]["model"].predict(X)[0]
    return float(np.clip(raw, CGPA_MIN, CGPA_MAX))


# ─── Input helpers ────────────────────────────────────────────────────────────

def read_float(prompt: str) -> float:
    while True:
        try:
            val = float(input(prompt))
            if CGPA_MIN <= val <= CGPA_MAX:
                return val
            print(f"    Must be {CGPA_MIN}–{CGPA_MAX}. Try again.")
        except ValueError:
            print("    Invalid — enter a numeric value.")


def read_int(prompt: str, lo: int, hi: int) -> int:
    while True:
        try:
            val = int(input(prompt))
            if lo <= val <= hi:
                return val
            print(f"    Must be {lo}–{hi}.")
        except ValueError:
            print("    Invalid — enter a whole number.")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("       CGPA PREDICTOR — Optimized ML Model v2")
    print("=" * 60)

    print(f"\nLoading data from  {CSV_FILE}")
    df = load_data()
    print(f"  {len(df)} student records ready for training.")

    print("\nTraining models with 5-fold cross-validation …")
    models = train_all_models(df)

    if not models:
        print("\nNo models trained. Check the CSV file.")
        sys.exit(1)

    available = sorted(models.keys())
    print(f"\nReady.  Enter {available[0]}–{available[-1]} semester CGPAs to predict the next.")

    while True:
        print("\n" + "─" * 60)
        n = read_int(
            f"How many semester CGPAs do you want to enter? "
            f"({available[0]}–{available[-1]}, 0 to quit): ",
            lo=0, hi=MAX_SEMS - 1,
        )
        if n == 0:
            print("Goodbye!")
            break

        if n not in models:
            print(f"  No model for {n} input(s). Available: {available}")
            continue

        cgpa_list = [
            read_float(f"  Semester {i} CGPA  ({CGPA_MIN}–{CGPA_MAX}): ")
            for i in range(1, n + 1)
        ]

        result = predict_next(models, n, cgpa_list)
        info   = models[n]

        print()
        print(f"  ╔══════════════════════════════════════════════════╗")
        print(f"  ║  Predicted  Semester {n + 1}  CGPA  :  {result:>5.2f}           ║")
        print(f"  ║  CV RMSE : {info['rmse_cv']:.4f}     CV R² : {info['r2_cv']:.4f}       ║")
        print(f"  ║  Model   : {info['model_name']:<38}║")
        print(f"  ╚══════════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
