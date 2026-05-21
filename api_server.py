"""
Flask API server — Optimized CGPA ML Model v2
-----------------------------------------------
Start:
    pip install pandas numpy scikit-learn flask flask-cors
    python api_server.py

Endpoints:
    GET  /health    → server + model status
    GET  /models    → accuracy metrics per model
    POST /predict   → { "cgpa_values": [7.5, 7.8, ...] }
"""

import os, warnings
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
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
CSV_FILE  = os.path.join(os.path.dirname(__file__), "student_cgpa_ml.csv")
MAX_SEMS  = 8
COLS      = [f"Sem{i}_CGPA" for i in range(1, MAX_SEMS + 1)]
CGPA_MIN, CGPA_MAX = 0.0, 10.0
PORT      = 5000
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app)

TRAINED_MODELS: dict = {}


# ─── Feature engineering (mirrors cgpa_predictor.py) ─────────────────────────

def engineer_features(X: np.ndarray) -> np.ndarray:
    n_sems = X.shape[1]
    parts  = [X]

    parts.append(X.mean(axis=1, keepdims=True))

    weights = np.exp(np.linspace(0, 1, n_sems))
    weights /= weights.sum()
    parts.append((X * weights).sum(axis=1, keepdims=True))

    parts.append(X.max(axis=1, keepdims=True))
    parts.append(X.min(axis=1, keepdims=True))
    parts.append((X.max(axis=1) - X.min(axis=1)).reshape(-1, 1))

    if n_sems >= 2:
        parts.append(X[:, -2:].mean(axis=1, keepdims=True))
        parts.append((X[:, -1] - X[:, -2]).reshape(-1, 1))
        parts.append(X.std(axis=1, keepdims=True))
        idx   = np.arange(n_sems, dtype=float)
        idx_c = idx - idx.mean()
        denom = (idx_c ** 2).sum()
        slopes = ((X - X.mean(axis=1, keepdims=True)) * idx_c).sum(axis=1) / denom
        parts.append(slopes.reshape(-1, 1))

    if n_sems >= 3:
        parts.append(X[:, -3:].mean(axis=1, keepdims=True))
        accel = (X[:, -1] - 2 * X[:, -2] + X[:, -3]).reshape(-1, 1)
        parts.append(accel)

    return np.hstack(parts)


# ─── Model builders ───────────────────────────────────────────────────────────

def build_ensemble():
    hgb = HistGradientBoostingRegressor(
        max_iter=500, max_depth=5, learning_rate=0.03,
        min_samples_leaf=10, l2_regularization=0.1, random_state=42,
    )
    rf = RandomForestRegressor(
        n_estimators=400, max_depth=8, min_samples_leaf=5,
        max_features=0.7, random_state=42, n_jobs=-1,
    )
    return VotingRegressor(estimators=[("hgb", hgb), ("rf", rf)])


def build_small_model():
    return Pipeline([
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("ridge", Ridge(alpha=1.0)),
    ])


# ─── Training ─────────────────────────────────────────────────────────────────

def load_and_train() -> dict:
    df = pd.read_csv(CSV_FILE)
    df.columns = df.columns.str.strip()
    df = df[COLS].apply(pd.to_numeric, errors="coerce")
    df.dropna(inplace=True)
    df = df[(df == 10.0).sum(axis=1) < 3].reset_index(drop=True)
    print(f"[info] {len(df)} student records loaded and cleaned.")

    models = {}
    for n in range(1, MAX_SEMS):
        X_raw = df[COLS[:n]].values
        y     = df[COLS[n]].values

        if len(X_raw) < 6:
            continue

        X = engineer_features(X_raw)

        if len(X_raw) < 30:
            model      = build_small_model()
            model_name = "Ridge+Poly"
        else:
            model      = build_ensemble()
            model_name = "HGB+RF Ensemble"

        cv_neg_mse = cross_val_score(model, X, y, cv=5,
                                     scoring="neg_mean_squared_error", n_jobs=-1)
        cv_r2      = cross_val_score(model, X, y, cv=5, scoring="r2", n_jobs=-1)

        rmse_cv = float(np.sqrt(-cv_neg_mse.mean()))
        r2_cv   = float(cv_r2.mean())

        model.fit(X, y)

        models[n] = dict(
            model=model,
            features=COLS[:n],
            target=COLS[n],
            rmse_cv=rmse_cv,
            r2_cv=r2_cv,
            model_name=model_name,
        )
        print(f"  [model-{n}] sem1–sem{n} → {COLS[n]}  "
              f"CV-RMSE={rmse_cv:.4f}  CV-R²={r2_cv:.4f}")

    return models


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "models_loaded": len(TRAINED_MODELS),
        "available_input_sizes": sorted(TRAINED_MODELS.keys()),
    })


@app.route("/models", methods=["GET"])
def model_info():
    return jsonify({
        str(n): {
            "input_semesters": n,
            "predicts_semester": n + 1,
            "model": m["model_name"],
            "cv_rmse": round(m["rmse_cv"], 4),
            "cv_r2":   round(m["r2_cv"],   4),
        }
        for n, m in TRAINED_MODELS.items()
    })


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(silent=True)

    if not body or "cgpa_values" not in body:
        return jsonify({"error": "Request must include 'cgpa_values' array."}), 400

    cgpa_values = body["cgpa_values"]

    if not isinstance(cgpa_values, list) or len(cgpa_values) == 0:
        return jsonify({"error": "'cgpa_values' must be a non-empty array."}), 400

    n = len(cgpa_values)

    if n not in TRAINED_MODELS:
        return jsonify({
            "error": f"No model for {n} input semester(s).",
            "available_input_sizes": sorted(TRAINED_MODELS.keys()),
        }), 400

    for i, val in enumerate(cgpa_values):
        if not isinstance(val, (int, float)):
            return jsonify({"error": f"Value at index {i} is not a number."}), 400
        if not (CGPA_MIN <= val <= CGPA_MAX):
            return jsonify({
                "error": f"CGPA at index {i} ({val}) is out of range ({CGPA_MIN}–{CGPA_MAX})."
            }), 400

    X_raw = np.array(cgpa_values, dtype=float).reshape(1, -1)
    X     = engineer_features(X_raw)
    raw   = TRAINED_MODELS[n]["model"].predict(X)[0]
    predicted = float(np.clip(raw, CGPA_MIN, CGPA_MAX))

    info = TRAINED_MODELS[n]
    return jsonify({
        "predicted_cgpa":     round(predicted, 2),
        "predicted_semester": n + 1,
        "input_semesters":    n,
        "model":              info["model_name"],
        "cv_rmse":            round(info["rmse_cv"], 4),
        "cv_r2":              round(info["r2_cv"],   4),
    })


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 52)
    print("  CGPA Predictor — Optimized Flask API v2")
    print("=" * 52)
    print("\nTraining models …")
    TRAINED_MODELS = load_and_train()

    if not TRAINED_MODELS:
        print("[error] No models trained. Check student_cgpa_ml.csv.")
    else:
        print(f"\n{len(TRAINED_MODELS)} optimized models ready.")
        print(f"Server at  http://localhost:{PORT}\n")

    app.run(host="0.0.0.0", port=PORT, debug=False)
