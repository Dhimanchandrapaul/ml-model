"use client"; // remove this line if using Pages Router

import { useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:5000";
const MAX_INPUT_SEMS = 7;

export default function CGPAPredictor() {
  const [numSems, setNumSems]     = useState("");
  const [cgpaList, setCgpaList]   = useState([]);
  const [result, setResult]       = useState(null);
  const [error, setError]         = useState("");
  const [loading, setLoading]     = useState(false);

  // ── Handlers ──────────────────────────────────────────────────────────────

  function handleNumSemsChange(e) {
    const val = parseInt(e.target.value, 10);
    setNumSems(val);
    setCgpaList(Array(val).fill(""));
    setResult(null);
    setError("");
  }

  function handleCgpaChange(index, value) {
    const updated = [...cgpaList];
    updated[index] = value;
    setCgpaList(updated);
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setResult(null);

    // Client-side validation
    const parsed = cgpaList.map((v) => parseFloat(v));
    for (let i = 0; i < parsed.length; i++) {
      if (isNaN(parsed[i]) || parsed[i] < 0 || parsed[i] > 10) {
        setError(`Semester ${i + 1} CGPA must be a number between 0 and 10.`);
        return;
      }
    }

    setLoading(true);
    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cgpa_values: parsed }),
      });

      const data = await res.json();

      if (!res.ok) {
        setError(data.error || "Prediction failed. Please try again.");
      } else {
        setResult(data);
      }
    } catch {
      setError(
        "Could not connect to the prediction server. Make sure api_server.py is running."
      );
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    setNumSems("");
    setCgpaList([]);
    setResult(null);
    setError("");
  }

  // ── Render ────────────────────────────────────────────────────────────────

  return (
    <div style={styles.page}>
      <div style={styles.card}>
        {/* Header */}
        <div style={styles.header}>
          <h1 style={styles.title}>CGPA Predictor</h1>
          <p style={styles.subtitle}>
            Enter your semester CGPAs and get a prediction for the next semester
          </p>
        </div>

        <form onSubmit={handleSubmit} style={styles.form}>
          {/* Semester count selector */}
          <div style={styles.field}>
            <label style={styles.label}>
              How many semesters of CGPA do you want to enter?
            </label>
            <select
              value={numSems}
              onChange={handleNumSemsChange}
              style={styles.select}
              required
            >
              <option value="">— Select —</option>
              {Array.from({ length: MAX_INPUT_SEMS }, (_, i) => i + 1).map((n) => (
                <option key={n} value={n}>
                  {n} semester{n > 1 ? "s" : ""} → predict Semester {n + 1}
                </option>
              ))}
            </select>
          </div>

          {/* Dynamic CGPA inputs */}
          {cgpaList.length > 0 && (
            <div style={styles.inputGrid}>
              {cgpaList.map((val, i) => (
                <div key={i} style={styles.field}>
                  <label style={styles.label}>Semester {i + 1} CGPA</label>
                  <input
                    type="number"
                    min="0"
                    max="10"
                    step="0.01"
                    placeholder="e.g. 7.85"
                    value={val}
                    onChange={(e) => handleCgpaChange(i, e.target.value)}
                    style={styles.input}
                    required
                  />
                </div>
              ))}
            </div>
          )}

          {/* Error */}
          {error && <p style={styles.error}>{error}</p>}

          {/* Buttons */}
          {cgpaList.length > 0 && (
            <div style={styles.buttonRow}>
              <button
                type="submit"
                disabled={loading}
                style={{ ...styles.btn, ...styles.btnPrimary }}
              >
                {loading ? "Predicting…" : `Predict Semester ${numSems + 1} CGPA`}
              </button>
              <button
                type="button"
                onClick={handleReset}
                style={{ ...styles.btn, ...styles.btnSecondary }}
              >
                Reset
              </button>
            </div>
          )}
        </form>

        {/* Result */}
        {result && (
          <div style={styles.resultBox}>
            <p style={styles.resultLabel}>
              Predicted Semester {result.predicted_semester} CGPA
            </p>
            <p style={styles.resultValue}>{result.predicted_cgpa.toFixed(2)}</p>
            <div style={styles.statsRow}>
              <span style={styles.stat}>CV RMSE: {result.cv_rmse ?? result.rmse}</span>
              <span style={styles.stat}>
                CV R²: {(result.cv_r2 ?? result.r2) !== null
                  ? (result.cv_r2 ?? result.r2)
                  : "N/A"}
              </span>
              {result.model && (
                <span style={{ ...styles.stat, background: "#ede9fe", borderColor: "#c4b5fd" }}>
                  {result.model}
                </span>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ─── Inline styles (no extra CSS file needed) ─────────────────────────────────

const styles = {
  page: {
    minHeight: "100vh",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    background: "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
    padding: "24px",
    fontFamily: "'Segoe UI', system-ui, sans-serif",
  },
  card: {
    background: "#ffffff",
    borderRadius: "16px",
    padding: "40px",
    width: "100%",
    maxWidth: "560px",
    boxShadow: "0 20px 60px rgba(0,0,0,0.2)",
  },
  header: {
    marginBottom: "32px",
    textAlign: "center",
  },
  title: {
    fontSize: "28px",
    fontWeight: "700",
    color: "#1a1a2e",
    margin: "0 0 8px",
  },
  subtitle: {
    fontSize: "14px",
    color: "#6b7280",
    margin: 0,
  },
  form: {
    display: "flex",
    flexDirection: "column",
    gap: "20px",
  },
  field: {
    display: "flex",
    flexDirection: "column",
    gap: "6px",
  },
  label: {
    fontSize: "14px",
    fontWeight: "600",
    color: "#374151",
  },
  select: {
    padding: "10px 14px",
    borderRadius: "8px",
    border: "1.5px solid #d1d5db",
    fontSize: "15px",
    color: "#111827",
    background: "#f9fafb",
    outline: "none",
    cursor: "pointer",
  },
  inputGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))",
    gap: "16px",
  },
  input: {
    padding: "10px 14px",
    borderRadius: "8px",
    border: "1.5px solid #d1d5db",
    fontSize: "15px",
    color: "#111827",
    background: "#f9fafb",
    outline: "none",
    width: "100%",
    boxSizing: "border-box",
  },
  error: {
    color: "#dc2626",
    fontSize: "13px",
    background: "#fef2f2",
    border: "1px solid #fecaca",
    borderRadius: "8px",
    padding: "10px 14px",
    margin: 0,
  },
  buttonRow: {
    display: "flex",
    gap: "12px",
    marginTop: "4px",
  },
  btn: {
    flex: 1,
    padding: "12px",
    borderRadius: "8px",
    fontSize: "15px",
    fontWeight: "600",
    border: "none",
    cursor: "pointer",
    transition: "opacity 0.2s",
  },
  btnPrimary: {
    background: "linear-gradient(135deg, #667eea, #764ba2)",
    color: "#ffffff",
  },
  btnSecondary: {
    background: "#f3f4f6",
    color: "#374151",
  },
  resultBox: {
    marginTop: "28px",
    textAlign: "center",
    background: "linear-gradient(135deg, #f0f4ff, #faf0ff)",
    border: "2px solid #c4b5fd",
    borderRadius: "12px",
    padding: "28px 20px",
  },
  resultLabel: {
    fontSize: "14px",
    fontWeight: "600",
    color: "#6b7280",
    margin: "0 0 8px",
    textTransform: "uppercase",
    letterSpacing: "0.05em",
  },
  resultValue: {
    fontSize: "56px",
    fontWeight: "800",
    color: "#4f46e5",
    margin: "0 0 16px",
    lineHeight: 1,
  },
  statsRow: {
    display: "flex",
    justifyContent: "center",
    gap: "20px",
  },
  stat: {
    fontSize: "12px",
    color: "#6b7280",
    background: "#ffffff",
    padding: "4px 10px",
    borderRadius: "20px",
    border: "1px solid #e5e7eb",
  },
};
