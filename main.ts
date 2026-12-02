// Nonogram solver: exact line DP + loopy belief propagation + decimation + DFS fallback.
// Written from scratch from the design in the competition study. Deterministic: fixed
// iteration counts and work-count budgets only; the program never reads the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2;

// ---------- line state machine ----------
// States: gap j (j = 0..k) at index j; block (j,p), p = 1..len_j, at (k+1)+pref[j]+p-1.
// From gap j: empty stays in gap j, filled starts block j. From block (j,p<len): filled
// advances; from block (j,len): empty moves to gap j+1. Start: gap 0. Accept: gap k,
// or the last block ending exactly at the line end.
function buildStates(clue) {
  const k = clue.length;
  const pref = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) pref[j + 1] = pref[j] + clue[j];
  const S = (k + 1) + pref[k];
  const nE = new Int32Array(S).fill(-1), nF = new Int32Array(S).fill(-1);
  const acc = new Uint8Array(S);
  for (let j = 0; j <= k; j++) { nE[j] = j; if (j < k) nF[j] = (k + 1) + pref[j]; }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let p = 1; p <= len; p++) {
      const s = (k + 1) + pref[j] + p - 1;
      if (p < len) nF[s] = (k + 1) + pref[j] + p;
      else nE[s] = j + 1;
    }
  }
  acc[k] = 1;
  if (k > 0) acc[(k + 1) + pref[k] - 1] = 1;
  return { S, nE, nF, acc };
}

// ---------- exact line solve ----------
// known: Int8Array of U/F/E. out: Int8Array; writes F/E where forced, U elsewhere.
// Returns false on contradiction. fwd/bwd are scratch buffers of (L+1)*S.
function exactLine(st, known, out, fwd, bwd) {
  const L = known.length, S = st.S, nE = st.nE, nF = st.nF;
  fwd.fill(0); bwd.fill(0);
  fwd[0] = 1;
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S, kn = known[i];
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (kn !== F) { const t = nE[s]; if (t >= 0) fwd[nb + t] = 1; }
      if (kn !== E) { const t = nF[s]; if (t >= 0) fwd[nb + t] = 1; }
    }
  }
  let ok = false;
  for (let s = 0; s < S; s++) if (fwd[L * S + s] && st.acc[s]) ok = true;
  if (!ok) return false;
  for (let s = 0; s < S; s++) bwd[L * S + s] = st.acc[s] ? 1 : 0;
  for (let i = L - 1; i >= 0; i--) {
    const base = i * S, nb = (i + 1) * S, kn = known[i];
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (kn !== F) { const t = nE[s]; if (t >= 0 && bwd[nb + t]) v = 1; }
      if (!v && kn !== E) { const t = nF[s]; if (t >= 0 && bwd[nb + t]) v = 1; }
      bwd[base + s] = v;
    }
  }
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S, kn = known[i];
    let ce = 0, cf = 0;
    if (kn !== F) for (let s = 0; s < S; s++) { const t = nE[s]; if (t >= 0 && fwd[base + s] && bwd[nb + t]) { ce = 1; break; } }
    if (kn !== E) for (let s = 0; s < S; s++) { const t = nF[s]; if (t >= 0 && fwd[base + s] && bwd[nb + t]) { cf = 1; break; } }
    if (!ce && !cf) return false;
    out[i] = cf && !ce ? F : ce && !cf ? E : U;
  }
  return true;
}

// ---------- weighted line marginals ----------
// msg: Float64Array of per-cell log-odds from the perpendicular direction (0 = none).
// out: Float64Array of P(cell filled). Rows of alpha/beta are normalized to sum 1, so the
// common scale cancels in the filled/empty ratio. Returns false on contradiction.
function margLine(st, known, msg, out, al, be) {
  const L = known.length, S = st.S, nE = st.nE, nF = st.nF;
  al.fill(0); be.fill(0);
  al[0] = 1;
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S, kn = known[i];
    let m = msg ? msg[i] : 0; if (m > 20) m = 20; else if (m < -20) m = -20;
    const wf = kn === E ? 0 : Math.exp(m / 2), we = kn === F ? 0 : Math.exp(-m / 2);
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const a = al[base + s]; if (a === 0) continue;
      if (we) { const t = nE[s]; if (t >= 0) al[nb + t] += a * we; }
      if (wf) { const t = nF[s]; if (t >= 0) al[nb + t] += a * wf; }
    }
    for (let s = 0; s < S; s++) sum += al[nb + s];
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) al[nb + s] *= inv;
  }
  let sum = 0;
  for (let s = 0; s < S; s++) { be[L * S + s] = st.acc[s] ? 1 : 0; sum += be[L * S + s]; }
  if (sum === 0) return false;
  { const inv = 1 / sum; for (let s = 0; s < S; s++) be[L * S + s] *= inv; }
  for (let i = L - 1; i >= 0; i--) {
    const base = i * S, nb = (i + 1) * S, kn = known[i];
    let m = msg ? msg[i] : 0; if (m > 20) m = 20; else if (m < -20) m = -20;
    const wf = kn === E ? 0 : Math.exp(m / 2), we = kn === F ? 0 : Math.exp(-m / 2);
    let s2 = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (we) { const t = nE[s]; if (t >= 0) v += we * be[nb + t]; }
      if (wf) { const t = nF[s]; if (t >= 0) v += wf * be[nb + t]; }
      be[base + s] = v; s2 += v;
    }
    if (s2 === 0) return false;
    const inv = 1 / s2;
    for (let s = 0; s < S; s++) be[base + s] *= inv;
  }
  for (let i = 0; i < L; i++) {
    const base = i * S, nb = (i + 1) * S, kn = known[i];
    let m = msg ? msg[i] : 0; if (m > 20) m = 20; else if (m < -20) m = -20;
    const wf = kn === E ? 0 : Math.exp(m / 2), we = kn === F ? 0 : Math.exp(-m / 2);
    let sf = 0, se = 0;
    for (let s = 0; s < S; s++) {
      const a = al[base + s]; if (a === 0) continue;
      if (wf) { const t = nF[s]; if (t >= 0) sf += a * wf * be[nb + t]; }
      if (we) { const t = nE[s]; if (t >= 0) se += a * we * be[nb + t]; }
    }
    if (sf + se === 0) return false;
    out[i] = sf / (sf + se);
  }
  return true;
}

// ---------- puzzle ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => l.trim() === '0' ? [] : l.trim().split(' ').map(Number);
  const rows = [], cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  const p = { W, H, rows, cols };
  p.rSt = rows.map(buildStates);
  p.cSt = cols.map(buildStates);
  const M = Math.max(W, H);
  p.s = {
    rKnown: new Int8Array(W), cKnown: new Int8Array(H),
    rOut: new Int8Array(W), cOut: new Int8Array(H),
    known: new Int8Array(M), msg: new Float64Array(M), mOut: new Float64Array(M),
    rFwd: p.rSt.map((st) => new Uint8Array((W + 1) * st.S)),
    rBwd: p.rSt.map((st) => new Uint8Array((W + 1) * st.S)),
    cFwd: p.cSt.map((st) => new Uint8Array((H + 1) * st.S)),
    cBwd: p.cSt.map((st) => new Uint8Array((H + 1) * st.S)),
    rAl: p.rSt.map((st) => new Float64Array((W + 1) * st.S)),
    rBe: p.rSt.map((st) => new Float64Array((W + 1) * st.S)),
    cAl: p.cSt.map((st) => new Float64Array((H + 1) * st.S)),
    cBe: p.cSt.map((st) => new Float64Array((H + 1) * st.S)),
  };
  return p;
}

function lineOk(cells, clue) {
  const got = []; let run = 0;
  for (const c of cells) { if (c === F) run++; else if (run > 0) { got.push(run); run = 0; } }
  if (run > 0) got.push(run);
  return got.length === clue.length && got.every((v, i) => v === clue[i]);
}

function verify(p, g) {
  const { W, H } = p;
  for (let y = 0; y < H; y++) if (!lineOk(g.subarray(y * W, (y + 1) * W), p.rows[y])) return false;
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = g[y * W + x];
    if (!lineOk(col, p.cols[x])) return false;
  }
  return true;
}

// Exact line solving to a fixed point. Returns 1 solved, 0 stuck, -1 contradiction.
// ctx counts line solves against ctx.budget (work, never the clock).
function propagate(p, g, ctx) {
  const { W, H, s } = p;
  for (let round = 0; round < 100; round++) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) { s.rKnown[x] = g[y * W + x]; if (g[y * W + x] === U) unk++; }
      if (!unk) continue;
      ctx.work++;
      if (ctx.work > ctx.budget) return 0;
      if (!exactLine(p.rSt[y], s.rKnown, s.rOut, s.rFwd[y], s.rBwd[y])) return -1;
      for (let x = 0; x < W; x++) if (s.rOut[x] !== U && g[y * W + x] === U) { g[y * W + x] = s.rOut[x]; changed = true; }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) { s.cKnown[y] = g[y * W + x]; if (g[y * W + x] === U) unk++; }
      if (!unk) continue;
      ctx.work++;
      if (ctx.work > ctx.budget) return 0;
      if (!exactLine(p.cSt[x], s.cKnown, s.cOut, s.cFwd[x], s.cBwd[x])) return -1;
      for (let y = 0; y < H; y++) if (s.cOut[y] !== U && g[y * W + x] === U) { g[y * W + x] = s.cOut[y]; changed = true; }
    }
    if (!changed) {
      for (let i = 0; i < g.length; i++) if (g[i] === U) return 0;
      return verify(p, g) ? 1 : -1;
    }
  }
  return 0;
}

// ---------- loopy belief propagation ----------
// Row and column factors exchange per-cell log-odds messages. Fixed iteration count with
// a deterministic value-based early stop (max message change). Returns Float64Array of
// P(filled) per cell, or null on budget exhaustion / contradiction.
function bp(p, g, ctx, iters) {
  const { W, H, s } = p;
  const rM = new Float64Array(W * H), cM = new Float64Array(W * H);
  const marg = new Float64Array(W * H);
  for (let it = 0; it < iters; it++) {
    let delta = 0;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) { s.known[x] = g[y * W + x]; s.msg[x] = g[y * W + x] === U ? cM[y * W + x] : 0; if (g[y * W + x] === U) unk++; }
      if (!unk) continue;
      ctx.work++;
      if (ctx.work > ctx.budget) return null;
      if (!margLine(p.rSt[y], s.known, s.msg, s.mOut, s.rAl[y], s.rBe[y])) return null;
      for (let x = 0; x < W; x++) {
        if (g[y * W + x] !== U) continue;
        let pr = s.mOut[x]; if (pr < 1e-9) pr = 1e-9; else if (pr > 1 - 1e-9) pr = 1 - 1e-9;
        let nm = Math.log(pr / (1 - pr)) - cM[y * W + x];
        if (nm > 25) nm = 25; else if (nm < -25) nm = -25;
        nm = 0.5 * rM[y * W + x] + 0.5 * nm;
        const d = Math.abs(nm - rM[y * W + x]); if (d > delta) delta = d;
        rM[y * W + x] = nm;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) { s.known[y] = g[y * W + x]; s.msg[y] = g[y * W + x] === U ? rM[y * W + x] : 0; if (g[y * W + x] === U) unk++; }
      if (!unk) continue;
      ctx.work++;
      if (ctx.work > ctx.budget) return null;
      if (!margLine(p.cSt[x], s.known, s.msg, s.mOut, s.cAl[x], s.cBe[x])) return null;
      for (let y = 0; y < H; y++) {
        if (g[y * W + x] !== U) continue;
        let pr = s.mOut[y]; if (pr < 1e-9) pr = 1e-9; else if (pr > 1 - 1e-9) pr = 1 - 1e-9;
        let nm = Math.log(pr / (1 - pr)) - rM[y * W + x];
        if (nm > 25) nm = 25; else if (nm < -25) nm = -25;
        nm = 0.5 * cM[y * W + x] + 0.5 * nm;
        const d = Math.abs(nm - cM[y * W + x]); if (d > delta) delta = d;
        cM[y * W + x] = nm;
      }
    }
    if (delta < 0.05) break;
  }
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) { s.known[x] = g[y * W + x]; s.msg[x] = g[y * W + x] === U ? cM[y * W + x] : 0; if (g[y * W + x] === U) unk++; }
    if (!unk) { for (let x = 0; x < W; x++) marg[y * W + x] = g[y * W + x] === F ? 1 : 0; continue; }
    ctx.work++;
    if (ctx.work > ctx.budget) return null;
    if (!margLine(p.rSt[y], s.known, s.msg, s.mOut, s.rAl[y], s.rBe[y])) return null;
    for (let x = 0; x < W; x++) marg[y * W + x] = g[y * W + x] === F ? 1 : g[y * W + x] === E ? 0 : s.mOut[x];
  }
  return marg;
}

// ---------- DFS fallback (budget-limited, no probing) ----------
function branchCell(p, g) {
  const { W, H } = p;
  let best = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

function dfs(p, start, ctx) {
  const stack = [start.slice()];
  let used = 0;
  while (stack.length) {
    const g = stack.pop();
    const before = ctx.work;
    const st = propagate(p, g, ctx);
    used += ctx.work - before;
    if (used > 200000 || ctx.work > ctx.budget) return null;
    if (st === 1) return g;
    if (st === -1) continue;
    const cell = branchCell(p, g);
    if (cell < 0) continue;
    const g2 = g.slice(); g2[cell] = E; stack.push(g2);
    const g1 = g.slice(); g1[cell] = F; stack.push(g1);
  }
  return null;
}

// ---------- per-puzzle driver ----------
function solvePuzzle(p, ctx) {
  const { W, H } = p;
  const g = new Int8Array(W * H);
  let st = propagate(p, g, ctx);
  if (st === 1) return g;
  if (st === -1) return null;
  for (let round = 0; round < 120; round++) {
    const marg = bp(p, g, ctx, 10);
    if (!marg) break;
    let best = -1, bestD = -1;
    const batch = [];
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== U) continue;
      const d = Math.abs(marg[i] - 0.5);
      if (d > bestD) { bestD = d; best = i; }
      if (marg[i] >= 0.98 || marg[i] <= 0.02) batch.push(i);
    }
    if (best < 0) return verify(p, g) ? g : null;
    if (bestD < 0.02) break;
    let fixed;
    if (batch.length > 0) {
      batch.sort((a, b) => Math.abs(marg[b] - 0.5) - Math.abs(marg[a] - 0.5) || a - b);
      fixed = batch.slice(0, 2000);
    } else fixed = [best];
    const saved = g.slice();
    for (const i of fixed) g[i] = marg[i] > 0.5 ? F : E;
    st = propagate(p, g, ctx);
    if (st === 1) return g;
    if (st === -1) {
      g.set(saved);
      const v = marg[best] > 0.5 ? F : E;
      g[best] = v;
      st = propagate(p, g, ctx);
      if (st === 1) return g;
      if (st === -1) {
        g.set(saved);
        g[best] = v === F ? E : F;
        st = propagate(p, g, ctx);
        if (st === 1) return g;
        if (st === -1) { g.set(saved); break; }
      }
    }
    if (st === 0) {
      let unk = false;
      for (let i = 0; i < g.length; i++) if (g[i] === U) { unk = true; break; }
      if (!unk) return verify(p, g) ? g : null;
    }
  }
  const solved = dfs(p, g, ctx);
  return solved;
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let globalWork = 0;
const GLOBAL_BUDGET = 350000;
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const ctx = { work: 0, budget: 60000 };
  let g = null;
  if (globalWork < GLOBAL_BUDGET) {
    g = solvePuzzle(p, ctx);
    globalWork += ctx.work;
  }
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += g && g[y * p.W + x] === F ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
