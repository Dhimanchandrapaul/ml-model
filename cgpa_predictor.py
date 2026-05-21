"""
CGPA Predictor — trained on student_cgpa_ml.csv
Columns: Sem1_CGPA, Sem2_CGPA, ..., Sem8_CGPA

Usage:
    python cgpa_predictor.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import warnings

warnings.filterwarnings("ignore")

# ─── CONFIG ───────────────────────────────────────────────────────────────────
CSV_FILE = os.path.join(os.path.dirname(__file__), "student_cgpa_ml.csv")
MAX_SEMS = 8
COLS     = [f"Sem{i}_CGPA" for i in range(1, MAX_SEMS + 1)]
CGPA_MIN = 0.0
CGPA_MAX = 10.0
# ──────────────────────────────────────────────────────────────────────────────


def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_FILE)
    df.columns = df.columns.str.strip()

    # Accept both "Sem1_CGPA" and "sem1_cgpa" style headers
    rename = {c: f"Sem{i}_CGPA" for i, c in enumerate(df.columns, 1)
              if c.lower().replace(" ", "_") == f"sem{i}_cgpa".lower()}
    df.rename(columns=rename, inplace=True)

    for col in COLS:
        if col not in df.columns:
            raise ValueError(f"Expected column '{col}' not found in CSV.")

    df = df[COLS].apply(pd.to_numeric, errors="coerce")
    before = len(df)
    df.dropna(inplace=True)
    if len(df) < before:
        print(f"  [info] Dropped {before - len(df)} rows with missing values.")
    return df


def train_all_models(df: pd.DataFrame) -> dict:
    """
    One model per input size n  (n = 1 … 7):
        features: Sem1_CGPA … SemN_CGPA
        target  : Sem(N+1)_CGPA
    """
    models = {}
    print(f"\n  {'Input sems':<14} {'Target':<14} {'Rows':>6}  {'RMSE':>8}  {'R²':>8}")
    print("  " + "─" * 56)

    for n in range(1, MAX_SEMS):
        features = COLS[:n]
        target   = COLS[n]

        X = df[features].values
        y = df[target].values

        if len(X) < 6:
            print(f"  sem1–sem{n:<8}  {target:<14} {len(X):>6}  {'skipped (too few rows)':>18}")
            continue

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        if len(X) < 30:
            model = LinearRegression()
        else:
            model = GradientBoostingRegressor(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                min_samples_leaf=3,
                random_state=42,
            )

        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        rmse  = float(np.sqrt(mean_squared_error(y_te, preds)))
        r2    = float(r2_score(y_te, preds)) if len(y_te) > 1 else float("nan")

        models[n] = dict(model=model, features=features, target=target, rmse=rmse, r2=r2)

        feat_str = f"sem1–sem{n}" if n > 1 else "sem1"
        print(f"  {feat_str:<14}  {target:<14} {len(X):>6}  {rmse:>8.4f}  {r2:>8.4f}")

    return models


def predict_next(models: dict, n: int, cgpa_values: list) -> float:
    raw = models[n]["model"].predict(np.array(cgpa_values).reshape(1, -1))[0]
    return float(np.clip(raw, CGPA_MIN, CGPA_MAX))


# ─── Input helpers ────────────────────────────────────────────────────────────

def read_float(prompt: str) -> float:
    while True:
        try:
            val = float(input(prompt))
            if CGPA_MIN <= val <= CGPA_MAX:
                return val
            print(f"    CGPA must be {CGPA_MIN}–{CGPA_MAX}. Try again.")
        except ValueError:
            print("    Invalid — enter a numeric value.")


def read_int(prompt: str, lo: int, hi: int) -> int:
    while True:
        try:
            val = int(input(prompt))
            if lo <= val <= hi:
                return val
            print(f"    Enter a number between {lo} and {hi}.")
        except ValueError:
            print("    Invalid — enter a whole number.")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 58)
    print("         CGPA PREDICTOR  —  ML Model")
    print("=" * 58)

    print(f"\nLoading data from  {CSV_FILE}")
    df = load_data()
    print(f"  {len(df)} student records loaded.")

    print("\nTraining models …")
    models = train_all_models(df)

    if not models:
        print("\nNo models could be trained. Check the CSV file.")
        sys.exit(1)

    available = sorted(models.keys())
    print(f"\nReady.  Enter {available[0]}–{available[-1]} semester CGPA(s) to predict the next.")

    while True:
        print("\n" + "─" * 58)
        n = read_int(
            f"How many semester CGPAs do you want to enter? "
            f"({available[0]}–{available[-1]}, 0 to quit): ",
            lo=0, hi=MAX_SEMS - 1,
        )

        if n == 0:
            print("Goodbye!")
            break

        if n not in models:
            print(f"  No model available for {n} input semester(s).")
            print(f"  Available: {available}")
            continue

        cgpa_list = []
        for i in range(1, n + 1):
            val = read_float(f"  Semester {i} CGPA  ({CGPA_MIN}–{CGPA_MAX}): ")
            cgpa_list.append(val)

        result = predict_next(models, n, cgpa_list)
        info   = models[n]

        print()
        print(f"  ╔══════════════════════════════════════════════╗")
        print(f"  ║  Predicted  Semester {n + 1}  CGPA :  {result:>5.2f}         ║")
        print(f"  ║  RMSE : {info['rmse']:.4f}          R² : {info['r2']:.4f}      ║")
        print(f"  ╚══════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
