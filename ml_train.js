// ── CGPA ML Training ──────────────────────────────────────────────────────────
// Model 1 : Sem1–Sem5  →  predict Sem7
// Model 2 : Sem1–Sem7  →  predict Sem8
// Algorithm: Multiple Linear Regression via Normal Equation (closed-form)
// ─────────────────────────────────────────────────────────────────────────────
const fs = require('fs');

// ── CSV loader ────────────────────────────────────────────────────────────────
function readCSV(filepath) {
  const lines = fs.readFileSync(filepath, 'utf8').trim().split('\n');
  return {
    headers: lines[0].split(','),
    data: lines.slice(1).map(l => l.split(',').map(Number))
  };
}

// ── Matrix helpers ────────────────────────────────────────────────────────────
function transpose(A) {
  return A[0].map((_, j) => A.map(r => r[j]));
}

function matMul(A, B) {
  const R = A.length, C = B[0].length, K = B.length;
  const out = Array.from({ length: R }, () => new Float64Array(C));
  for (let i = 0; i < R; i++)
    for (let k = 0; k < K; k++)
      for (let j = 0; j < C; j++)
        out[i][j] += A[i][k] * B[k][j];
  return out;
}

function matInverse(A) {
  const n = A.length;
  const aug = A.map((row, i) =>
    [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]
  );
  for (let col = 0; col < n; col++) {
    let maxRow = col;
    for (let r = col + 1; r < n; r++)
      if (Math.abs(aug[r][col]) > Math.abs(aug[maxRow][col])) maxRow = r;
    [aug[col], aug[maxRow]] = [aug[maxRow], aug[col]];
    const piv = aug[col][col];
    if (Math.abs(piv) < 1e-12) throw new Error('Singular matrix');
    for (let j = 0; j < 2 * n; j++) aug[col][j] /= piv;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = aug[r][col];
      for (let j = 0; j < 2 * n; j++) aug[r][j] -= f * aug[col][j];
    }
  }
  return aug.map(r => r.slice(n));
}

// ── Normal Equation: θ = (XᵀX)⁻¹ Xᵀy ────────────────────────────────────────
function trainLinearRegression(X, y) {
  const Xb = X.map(r => [1, ...r]);          // add bias column
  const Xt  = transpose(Xb);
  const XtX = matMul(Xt, Xb);
  const inv  = matInverse(XtX.map(r => Array.from(r)));
  const Xty  = matMul(Xt, y.map(v => [v]));
  return matMul(inv, Xty.map(r => Array.from(r))).map(r => r[0]);
}

function predict(theta, x) {
  return theta[0] + x.reduce((s, xi, i) => s + theta[i + 1] * xi, 0);
}

// ── Metrics ───────────────────────────────────────────────────────────────────
function rmse(preds, actuals) {
  return Math.sqrt(preds.reduce((s, p, i) => s + (p - actuals[i]) ** 2, 0) / preds.length);
}

function r2(preds, actuals) {
  const mean = actuals.reduce((a, b) => a + b) / actuals.length;
  const ssTot = actuals.reduce((s, y) => s + (y - mean) ** 2, 0);
  const ssRes = preds.reduce((s, p, i) => s + (p - actuals[i]) ** 2, 0);
  return 1 - ssRes / ssTot;
}

function mae(preds, actuals) {
  return preds.reduce((s, p, i) => s + Math.abs(p - actuals[i]), 0) / preds.length;
}

// ── Main ──────────────────────────────────────────────────────────────────────
console.log('='.repeat(55));
console.log('  CGPA Prediction – ML Training');
console.log('='.repeat(55));

const { data } = readCSV('student_cgpa_ml.csv');

// Reproducible shuffle (seed-like: sort by hash)
const shuffled = data
  .map((row, i) => ({ row, key: Math.sin(i * 9301 + 49297) }))
  .sort((a, b) => a.key - b.key)
  .map(o => o.row);

const split = Math.floor(shuffled.length * 0.8);
const train = shuffled.slice(0, split);
const test  = shuffled.slice(split);

console.log(`\nDataset   : ${data.length} students`);
console.log(`Train set : ${train.length} | Test set: ${test.length}`);

// ── Model 1 : Sem1–Sem5 → Sem7 ───────────────────────────────────────────────
const X1tr = train.map(r => r.slice(0, 5));   // features: sem 1-5
const y1tr = train.map(r => r[6]);             // target:   sem 7
const X1te = test.map(r => r.slice(0, 5));
const y1te = test.map(r => r[6]);

console.log('\n[Training Model 1: Sem1-5 → Sem7]');
const t0 = Date.now();
const theta1 = trainLinearRegression(X1tr, y1tr);
const p1 = X1te.map(x => predict(theta1, x));
console.log(`  Trained in ${Date.now() - t0}ms`);
console.log(`  RMSE : ${rmse(p1, y1te).toFixed(4)}`);
console.log(`  MAE  : ${mae(p1, y1te).toFixed(4)}`);
console.log(`  R²   : ${r2(p1, y1te).toFixed(4)}`);

// ── Model 2 : Sem1–Sem7 → Sem8 ───────────────────────────────────────────────
const X2tr = train.map(r => r.slice(0, 7));   // features: sem 1-7
const y2tr = train.map(r => r[7]);             // target:   sem 8
const X2te = test.map(r => r.slice(0, 7));
const y2te = test.map(r => r[7]);

console.log('\n[Training Model 2: Sem1-7 → Sem8]');
const t1 = Date.now();
const theta2 = trainLinearRegression(X2tr, y2tr);
const p2 = X2te.map(x => predict(theta2, x));
console.log(`  Trained in ${Date.now() - t1}ms`);
console.log(`  RMSE : ${rmse(p2, y2te).toFixed(4)}`);
console.log(`  MAE  : ${mae(p2, y2te).toFixed(4)}`);
console.log(`  R²   : ${r2(p2, y2te).toFixed(4)}`);

// ── Save model weights ────────────────────────────────────────────────────────
const models = {
  model1: {
    description : 'Predict Sem7 CGPA using Sem1–Sem5',
    features    : ['Sem1','Sem2','Sem3','Sem4','Sem5'],
    target      : 'Sem7',
    theta       : theta1,
    trainSize   : train.length,
    metrics     : { rmse: +rmse(p1,y1te).toFixed(4), mae: +mae(p1,y1te).toFixed(4), r2: +r2(p1,y1te).toFixed(4) }
  },
  model2: {
    description : 'Predict Sem8 CGPA using Sem1–Sem7',
    features    : ['Sem1','Sem2','Sem3','Sem4','Sem5','Sem6','Sem7'],
    target      : 'Sem8',
    theta       : theta2,
    trainSize   : train.length,
    metrics     : { rmse: +rmse(p2,y2te).toFixed(4), mae: +mae(p2,y2te).toFixed(4), r2: +r2(p2,y2te).toFixed(4) }
  }
};

fs.writeFileSync('cgpa_models.json', JSON.stringify(models, null, 2));

console.log('\n' + '='.repeat(55));
console.log('  Models saved → cgpa_models.json');
console.log('  Run predictions: node predict.js');
console.log('='.repeat(55));
