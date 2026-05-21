"""
Flask API server — wraps the CGPA ML models for Next.js consumption.

Start:
    pip install pandas numpy scikit-learn flask flask-cors
    python api_server.py

Endpoints:
    GET  /health           → server + model status
    GET  /models           → available model info
    POST /predict          → predict next-semester CGPA
"""

import os
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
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
PORT     = 5000
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app)   # allow all origins — restrict in production

TRAINED_MODELS: dict = {}


# ─── Model training ───────────────────────────────────────────────────────────

def load_and_train() -> dict:
    df = pd.read_csv(CSV_FILE)
    df.columns = df.columns.str.strip()
    df = df[COLS].apply(pd.to_numeric, errors="coerce").dropna()
    print(f"[info] {len(df)} student records loaded from CSV.")

    models = {}
    for n in range(1, MAX_SEMS):
        features = COLS[:n]
        target   = COLS[n]
        X, y = df[features].values, df[target].values

        if len(X) < 6:
            continue

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        mdl = (
            LinearRegression() if len(X) < 30
            else GradientBoostingRegressor(
                n_estimators=300, max_depth=3,
                learning_rate=0.05, subsample=0.8,
                min_samples_leaf=3, random_state=42,
            )
        )
        mdl.fit(X_tr, y_tr)

        preds = mdl.predict(X_te)
        rmse  = float(np.sqrt(mean_squared_error(y_te, preds)))
        r2    = float(r2_score(y_te, preds)) if len(y_te) > 1 else None

        models[n] = dict(model=mdl, features=features, target=target, rmse=rmse, r2=r2)
        print(f"  [model-{n}] sem1–sem{n} → {target}  RMSE={rmse:.4f}  R²={r2:.4f}")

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
    info = {}
    for n, m in TRAINED_MODELS.items():
        info[str(n)] = {
            "input_semesters": n,
            "predicts_semester": n + 1,
            "features": m["features"],
            "target": m["target"],
            "rmse": round(m["rmse"], 4),
            "r2": round(m["r2"], 4) if m["r2"] is not None else None,
        }
    return jsonify(info)


@app.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(silent=True)

    # ── Validate request ──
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

    # ── Predict ──
    mdl_info = TRAINED_MODELS[n]
    raw = mdl_info["model"].predict(np.array(cgpa_values).reshape(1, -1))[0]
    predicted = float(np.clip(raw, CGPA_MIN, CGPA_MAX))

    return jsonify({
        "predicted_cgpa": round(predicted, 2),
        "predicted_semester": n + 1,
        "input_semesters": n,
        "rmse": round(mdl_info["rmse"], 4),
        "r2": round(mdl_info["r2"], 4) if mdl_info["r2"] is not None else None,
    })


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  CGPA Predictor — Flask API Server")
    print("=" * 50)
    print("\nTraining models on startup …")
    TRAINED_MODELS = load_and_train()

    if not TRAINED_MODELS:
        print("[error] No models trained. Check student_cgpa_ml.csv.")
    else:
        print(f"\n{len(TRAINED_MODELS)} models ready.")
        print(f"Server starting at http://localhost:{PORT}\n")

    app.run(host="0.0.0.0", port=PORT, debug=False)
