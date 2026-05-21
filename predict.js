// ── CGPA Interactive Predictor ────────────────────────────────────────────────
// Run: node predict.js
// It asks how many semesters you have, takes each CGPA, then predicts next sem.
// ─────────────────────────────────────────────────────────────────────────────
const fs       = require('fs');
const readline = require('readline');

if (!fs.existsSync('cgpa_models.json')) {
  console.error('\n  ERROR: cgpa_models.json not found. Run "node ml_train.js" first.\n');
  process.exit(1);
}
const models = JSON.parse(fs.readFileSync('cgpa_models.json', 'utf8'));

// ── readline with a line-buffer so it works in both TTY and piped mode ────────
const rl = readline.createInterface({ input: process.stdin, output: process.stdout });

const lineBuffer = [];
let   lineWaiter = null;

rl.on('line', line => {
  if (lineWaiter) { const r = lineWaiter; lineWaiter = null; r(line.trim()); }
  else            { lineBuffer.push(line.trim()); }
});

rl.on('close', () => { if (lineWaiter) lineWaiter(''); });

function nextLine(prompt) {
  return new Promise(resolve => {
    process.stdout.write(prompt);
    if (lineBuffer.length > 0) {
      const line = lineBuffer.shift();
      process.stdout.write(line + '\n'); // echo when buffered (piped mode)
      resolve(line);
    } else {
      lineWaiter = resolve;
    }
  });
}

// ── helpers ───────────────────────────────────────────────────────────────────
function predictCGPA(theta, x) {
  const raw = theta[0] + x.reduce((s, xi, i) => s + theta[i + 1] * xi, 0);
  return Math.max(0, Math.min(10, raw));
}

function bar(value) {
  const filled = Math.round((value / 10) * 25);
  return '[' + '█'.repeat(filled) + '░'.repeat(25 - filled) + ']';
}

function grade(cgpa) {
  if (cgpa >= 9.0) return 'O  – Outstanding';
  if (cgpa >= 8.0) return 'A+ – Excellent';
  if (cgpa >= 7.0) return 'A  – Very Good';
  if (cgpa >= 6.0) return 'B+ – Good';
  if (cgpa >= 5.0) return 'B  – Average';
  return                   'C  – Below Average';
}

async function askCount() {
  while (true) {
    const raw = await nextLine('\n  How many semester CGPAs do you want to submit? (5 or 7) : ');
    const n   = parseInt(raw);
    if (n === 5 || n === 7) return n;
    console.log('  ⚠  Please enter 5  (to predict Sem 7)  or  7  (to predict Sem 8).');
  }
}

async function askCGPA(label) {
  while (true) {
    const raw = await nextLine(`  ${label} : `);
    const v   = parseFloat(raw);
    if (!isNaN(v) && v >= 0 && v <= 10) return v;
    console.log('  ⚠  Enter a number between 0.0 and 10.0');
  }
}

// ── main loop ─────────────────────────────────────────────────────────────────
async function main() {
  console.log('\n' + '═'.repeat(54));
  console.log('      CGPA Predictor  —  Interactive Mode');
  console.log('═'.repeat(54));
  console.log('  • Enter 5 sems  →  predicts your  Sem 7  CGPA');
  console.log('  • Enter 7 sems  →  predicts your  Sem 8  CGPA');
  console.log('  • CGPA scale    :  0.0 – 10.0');
  console.log('═'.repeat(54));

  let again = true;

  while (again) {
    // ── step 1 : how many sems ────────────────────────────────────────────────
    const count     = await askCount();
    const targetSem = count === 5 ? 7 : 8;
    const model     = count === 5 ? models.model1 : models.model2;

    console.log(`\n  OK! Please enter your Sem 1 – Sem ${count} CGPAs one by one:\n`);

    // ── step 2 : collect CGPAs ────────────────────────────────────────────────
    const cgpas = [];
    for (let i = 1; i <= count; i++) {
      const v = await askCGPA(`  Sem ${i} CGPA (0–10)`);
      cgpas.push(v);
    }

    // ── step 3 : predict ──────────────────────────────────────────────────────
    const pred = predictCGPA(model.theta, cgpas);

    // ── step 4 : show result ──────────────────────────────────────────────────
    console.log('\n' + '─'.repeat(54));
    console.log('  Your Semester CGPAs:');
    cgpas.forEach((v, i) =>
      console.log(`    Sem ${i + 1}  :  ${v.toFixed(2).padStart(5)}  ${bar(v)}`)
    );
    const avg = (cgpas.reduce((a, b) => a + b) / cgpas.length).toFixed(2);
    console.log(`\n  Average so far  :  ${avg}`);

    console.log('\n  ╔══════════════════════════════════════════════╗');
    console.log(`  ║                                              ║`);
    console.log(`  ║   Predicted  Sem ${targetSem}  CGPA  :  ${pred.toFixed(2).padStart(5)}           ║`);
    console.log(`  ║   Grade                  :  ${grade(pred).padEnd(17)} ║`);
    console.log(`  ║                                              ║`);
    console.log('  ╚══════════════════════════════════════════════╝');

    console.log(`\n  Model stats  →  RMSE : ${model.metrics.rmse}   R² : ${model.metrics.r2}`);
    console.log('─'.repeat(54));

    // ── step 5 : run again? ───────────────────────────────────────────────────
    const ans = await nextLine('\n  Predict another student? (y / n) : ');
    again = ans.toLowerCase() === 'y';
    console.log();
  }

  console.log('═'.repeat(54));
  console.log('  Thank you for using CGPA Predictor. Goodbye!');
  console.log('═'.repeat(54) + '\n');
  rl.close();
}

main().catch(err => { console.error(err); process.exit(1); });
