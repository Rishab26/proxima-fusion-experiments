// ---- Toy stellarator engine: boundary, coils, Biot-Savart, the four metrics ----
const TAU = Math.PI * 2;
const ALPHA = [0.10, 0.10, 0.10, 0.25];
const NP = 9; // numbers per coil in this toy model

function surf(b, th, ph, out) {
  const N = b.nfp, al = th - N * ph, c = Math.cos(ph), s = Math.sin(ph);
  const R = b.R0 + b.d * Math.cos(N * ph) + b.a * Math.cos(th) + b.e * Math.cos(al);
  const Z = b.d * Math.sin(N * ph) + b.a * Math.sin(th) - b.e * Math.sin(al);
  const Rt = -b.a * Math.sin(th) - b.e * Math.sin(al), Zt = b.a * Math.cos(th) - b.e * Math.cos(al);
  const Rp = -b.d * N * Math.sin(N * ph) + b.e * N * Math.sin(al), Zp = b.d * N * Math.cos(N * ph) + b.e * N * Math.cos(al);
  const tx = Rt * c, ty = Rt * s, tz = Zt, px = Rp * c - R * s, py = Rp * s + R * c, pz = Zp;
  let nx = ty * pz - tz * py, ny = tz * px - tx * pz, nz = tx * py - ty * px;
  const nn = Math.hypot(nx, ny, nz);
  out[0] = R * c; out[1] = R * s; out[2] = Z; out[3] = nx / nn; out[4] = ny / nn; out[5] = nz / nn;
  return out;
}
const minorRadius = b => Math.sqrt(Math.max(1e-6, b.a * b.a - b.e * b.e));

function surfaceGrid(b, nt, np, periods) { // periods = 1 (one field period) or nfp (full torus)
  const n = nt * np * periods, g = new Float64Array(n * 6), o = new Float64Array(6);
  let k = 0;
  for (let j = 0; j < np * periods; j++) for (let i = 0; i < nt; i++) {
    surf(b, TAU * (i + 0.5) / nt, TAU / b.nfp * j / np, o);
    for (let q = 0; q < 6; q++) g[k++] = o[q];
  }
  return g;
}

function initParams(NC, r) {
  const p = new Float64Array(NC * NP);
  for (let i = 0; i < NC; i++) p[i * NP] = r;
  return p;
}

// Unique coil i -> S points on the curve.
function coilPoints(b, NC, S, params, i, out) {
  const N = b.nfp, phi0 = (i + 0.5) * Math.PI / (N * NC), q = i * NP;
  const Rc = b.R0 + b.d * Math.cos(N * phi0), Zc = b.d * Math.sin(N * phi0);
  for (let j = 0; j < S; j++) {
    const s = TAU * j / S, c1 = Math.cos(s), s1 = Math.sin(s), c2 = Math.cos(2 * s), s2 = Math.sin(2 * s);
    const rho = params[q] + params[q + 1] * c1 + params[q + 2] * s1 + params[q + 3] * c2 + params[q + 4] * s2;
    const ph = phi0 + params[q + 5] * c1 + params[q + 6] * s1 + params[q + 7] * c2 + params[q + 8] * s2;
    const R = Rc + rho * c1;
    out[j * 3] = R * Math.cos(ph); out[j * 3 + 1] = R * Math.sin(ph); out[j * 3 + 2] = Zc + rho * s1;
  }
}

// Full coilset: unique coils, their stellarator-symmetric partners (opposite current), NFP rotations.
function buildCoils(b, NC, S, params) {
  const N = b.nfp, total = 2 * N * NC, pts = new Float64Array(total * S * 3), sign = new Float64Array(total);
  const tmp = new Float64Array(S * 3);
  let c = 0;
  for (let k = 0; k < N; k++) {
    const ca = Math.cos(TAU * k / N), sa = Math.sin(TAU * k / N);
    for (let m = 0; m < 2; m++) for (let i = 0; i < NC; i++) {
      if (k === 0 && m === 0) { coilPoints(b, NC, S, params, i, tmp); pts.set(tmp, i * S * 3); }
      const f = m ? -1 : 1, src = i * S * 3, dst = c * S * 3;
      if (!(k === 0 && m === 0)) for (let j = 0; j < S; j++) {
        const x = pts[src + j * 3], y = f * pts[src + j * 3 + 1], z = f * pts[src + j * 3 + 2];
        pts[dst + j * 3] = x * ca - y * sa; pts[dst + j * 3 + 1] = x * sa + y * ca; pts[dst + j * 3 + 2] = z;
      }
      sign[c++] = f;
    }
  }
  // segments: midpoint + I*dl
  const M = total * S, mid = new Float64Array(M * 3), dl = new Float64Array(M * 3);
  for (let cc = 0; cc < total; cc++) for (let j = 0; j < S; j++) {
    const a = (cc * S + j) * 3, bb = (cc * S + (j + 1) % S) * 3;
    for (let q = 0; q < 3; q++) { mid[a + q] = 0.5 * (pts[a + q] + pts[bb + q]); dl[a + q] = sign[cc] * (pts[bb + q] - pts[a + q]); }
  }
  return { pts, mid, dl, total, S, NC };
}

// |B.n|/|B| at every surface grid point.
function fieldError(grid, coils, err) {
  const n = grid.length / 6, M = coils.mid.length / 3, mid = coils.mid, dl = coils.dl;
  let mx = 0, sum = 0;
  for (let p = 0; p < n; p++) {
    const px = grid[p * 6], py = grid[p * 6 + 1], pz = grid[p * 6 + 2];
    let bx = 0, by = 0, bz = 0;
    for (let m = 0; m < M; m++) {
      const rx = px - mid[m * 3], ry = py - mid[m * 3 + 1], rz = pz - mid[m * 3 + 2];
      const r2 = rx * rx + ry * ry + rz * rz, w = 1 / (r2 * Math.sqrt(r2));
      const dx = dl[m * 3], dy = dl[m * 3 + 1], dz = dl[m * 3 + 2];
      bx += (dy * rz - dz * ry) * w; by += (dz * rx - dx * rz) * w; bz += (dx * ry - dy * rx) * w;
    }
    const e = Math.abs(bx * grid[p * 6 + 3] + by * grid[p * 6 + 4] + bz * grid[p * 6 + 5]) / Math.hypot(bx, by, bz);
    if (err) err[p] = e;
    if (e > mx) mx = e; sum += e;
  }
  return { max: mx, mean: sum / n };
}

function geometry(b, coils, torusGrid) {
  const S = coils.S, NC = coils.NC, pts = coils.pts, a = minorRadius(b);
  let cc = Infinity, cp = Infinity, kap = 0;
  for (let i = 0; i < NC; i++) {
    for (let j = 0; j < S; j++) {
      const o = (i * S + j) * 3, x = pts[o], y = pts[o + 1], z = pts[o + 2];
      for (let c = 0; c < coils.total; c++) { if (c === i) continue;
        for (let k = 0; k < S; k++) { const t = (c * S + k) * 3, d = (x - pts[t]) ** 2 + (y - pts[t + 1]) ** 2 + (z - pts[t + 2]) ** 2; if (d < cc) cc = d; } }
      for (let g = 0; g < torusGrid.length; g += 6) { const d = (x - torusGrid[g]) ** 2 + (y - torusGrid[g + 1]) ** 2 + (z - torusGrid[g + 2]) ** 2; if (d < cp) cp = d; }
      const p0 = (i * S + (j + S - 1) % S) * 3, p2 = (i * S + (j + 1) % S) * 3;
      const ux = x - pts[p0], uy = y - pts[p0 + 1], uz = z - pts[p0 + 2], vx = pts[p2] - x, vy = pts[p2 + 1] - y, vz = pts[p2 + 2] - z;
      const cr = Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
      const k = 2 * cr / (Math.hypot(ux, uy, uz) * Math.hypot(vx, vy, vz) * Math.hypot(ux + vx, uy + vy, uz + vz));
      if (k > kap) kap = k;
    }
  }
  return { cc: Math.sqrt(cc) / a, cp: Math.sqrt(cp) / a, kappa: kap * a };
}

function violations(m, t) { // m, t: [cc, cp, kappa, fe]
  return [Math.max(0, (t[0] - m[0]) / t[0]), Math.max(0, (t[1] - m[1]) / t[1]), Math.max(0, (m[2] - t[2]) / t[2]), Math.max(0, (m[3] - t[3]) / t[3])];
}
function scoreOf(v) { let s = 0; for (let i = 0; i < 4; i++) s += v[i] / ALPHA[i]; return Math.exp(-s / 4); }

// Everything for one design, for display. `g1` = field grid on one period, `gT` = coarse full torus.
function evaluate(b, NC, S, params, g1, gT, err) {
  const coils = buildCoils(b, NC, S, params), f = fieldError(g1, coils, err), g = geometry(b, coils, gT);
  return { coils, m: [g.cc, g.cp, g.kappa, f.max], mean: f.mean };
}
function lossOf(m, mean, targets) {
  const v = violations(m, targets); let l = 0;
  for (let i = 0; i < 4; i++) l += v[i] / ALPHA[i];
  return l + 0.5 * mean / targets[3];
}

// Incremental evaluator for the optimizer. A number of coil i only moves coil i and its
// 2*NFP-1 symmetric images, and the field is a sum over coils, so a trial change
// recomputes one family instead of the whole machine.
function Design(b, NC, S, g1, gT) {
  this.b = b; this.NC = NC; this.S = S; this.g1 = g1; this.gT = gT; this.n = g1.length / 6;
  this.F = 2 * b.nfp; this.a = minorRadius(b);
  this.fam = []; this.Bf = []; this.D = []; this.cp = new Float64Array(NC); this.kap = new Float64Array(NC);
  this.B = new Float64Array(this.n * 3);
}
Design.prototype.family = function (params, i) {
  const b = this.b, S = this.S, N = b.nfp, pts = new Float64Array(this.F * S * 3), sign = new Float64Array(this.F);
  coilPoints(b, this.NC, S, params, i, pts);
  let c = 0;
  for (let k = 0; k < N; k++) { const ca = Math.cos(TAU * k / N), sa = Math.sin(TAU * k / N);
    for (let m = 0; m < 2; m++) { const f = m ? -1 : 1;
      if (c) for (let j = 0; j < S; j++) { const x = pts[j * 3], y = f * pts[j * 3 + 1], z = f * pts[j * 3 + 2], o = (c * S + j) * 3;
        pts[o] = x * ca - y * sa; pts[o + 1] = x * sa + y * ca; pts[o + 2] = z; }
      sign[c++] = f; } }
  return { pts, sign };
};
Design.prototype.fieldOf = function (fam) {
  const S = this.S, n = this.n, g = this.g1, B = new Float64Array(n * 3), M = this.F * S, mid = new Float64Array(M * 3), dl = new Float64Array(M * 3);
  for (let c = 0; c < this.F; c++) for (let j = 0; j < S; j++) { const a = (c * S + j) * 3, bb = (c * S + (j + 1) % S) * 3;
    for (let q = 0; q < 3; q++) { mid[a + q] = 0.5 * (fam.pts[a + q] + fam.pts[bb + q]); dl[a + q] = fam.sign[c] * (fam.pts[bb + q] - fam.pts[a + q]); } }
  for (let p = 0; p < n; p++) { const px = g[p * 6], py = g[p * 6 + 1], pz = g[p * 6 + 2]; let bx = 0, by = 0, bz = 0;
    for (let m = 0; m < M; m++) { const rx = px - mid[m * 3], ry = py - mid[m * 3 + 1], rz = pz - mid[m * 3 + 2], r2 = rx * rx + ry * ry + rz * rz, w = 1 / (r2 * Math.sqrt(r2)), dx = dl[m * 3], dy = dl[m * 3 + 1], dz = dl[m * 3 + 2];
      bx += (dy * rz - dz * ry) * w; by += (dz * rx - dx * rz) * w; bz += (dx * ry - dy * rx) * w; }
    B[p * 3] = bx; B[p * 3 + 1] = by; B[p * 3 + 2] = bz; }
  return B;
};
Design.prototype.dist2 = function (A, Bp, skipFirst) { // unique coil of family A vs every coil of family Bp
  const S = this.S; let best = Infinity;
  for (let j = 0; j < S; j++) { const x = A.pts[j * 3], y = A.pts[j * 3 + 1], z = A.pts[j * 3 + 2];
    for (let k = skipFirst ? S : 0; k < this.F * S; k++) { const d = (x - Bp.pts[k * 3]) ** 2 + (y - Bp.pts[k * 3 + 1]) ** 2 + (z - Bp.pts[k * 3 + 2]) ** 2; if (d < best) best = d; } }
  return best;
};
Design.prototype.own = function (fam) { // coil-plasma distance^2 and max curvature of one unique coil
  const S = this.S, p = fam.pts, g = this.gT; let cp = Infinity, kap = 0;
  for (let j = 0; j < S; j++) { const x = p[j * 3], y = p[j * 3 + 1], z = p[j * 3 + 2];
    for (let q = 0; q < g.length; q += 6) { const d = (x - g[q]) ** 2 + (y - g[q + 1]) ** 2 + (z - g[q + 2]) ** 2; if (d < cp) cp = d; }
    const p0 = ((j + S - 1) % S) * 3, p2 = ((j + 1) % S) * 3, ux = x - p[p0], uy = y - p[p0 + 1], uz = z - p[p0 + 2], vx = p[p2] - x, vy = p[p2 + 1] - y, vz = p[p2 + 2] - z;
    const k = 2 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / (Math.hypot(ux, uy, uz) * Math.hypot(vx, vy, vz) * Math.hypot(ux + vx, uy + vy, uz + vz));
    if (k > kap) kap = k; }
  return [cp, kap];
};
Design.prototype.fe = function (B) {
  const g = this.g1; let mx = 0, sum = 0;
  for (let p = 0; p < this.n; p++) { const bx = B[p * 3], by = B[p * 3 + 1], bz = B[p * 3 + 2];
    const e = Math.abs(bx * g[p * 6 + 3] + by * g[p * 6 + 4] + bz * g[p * 6 + 5]) / Math.hypot(bx, by, bz); if (e > mx) mx = e; sum += e; }
  return [mx, sum / this.n];
};
Design.prototype.setAll = function (params) {
  const NC = this.NC; this.B.fill(0);
  for (let i = 0; i < NC; i++) { this.fam[i] = this.family(params, i); this.Bf[i] = this.fieldOf(this.fam[i]);
    for (let q = 0; q < this.B.length; q++) this.B[q] += this.Bf[i][q];
    const o = this.own(this.fam[i]); this.cp[i] = o[0]; this.kap[i] = o[1]; }
  for (let i = 0; i < NC; i++) { this.D[i] = new Float64Array(NC); for (let f = 0; f < NC; f++) this.D[i][f] = this.dist2(this.fam[i], this.fam[f], f === i); }
  let cc = Infinity, cp = Infinity, kap = 0;
  for (let i = 0; i < NC; i++) { for (let f = 0; f < NC; f++) cc = Math.min(cc, this.D[i][f]); cp = Math.min(cp, this.cp[i]); kap = Math.max(kap, this.kap[i]); }
  const e = this.fe(this.B);
  return { m: [Math.sqrt(cc) / this.a, Math.sqrt(cp) / this.a, kap * this.a, e[0]], mean: e[1] };
};
Design.prototype.trial = function (params, i) { // metrics if only coil i's numbers changed
  const NC = this.NC, fam = this.family(params, i), Bi = this.fieldOf(fam), B = new Float64Array(this.B.length);
  for (let q = 0; q < B.length; q++) B[q] = this.B[q] - this.Bf[i][q] + Bi[q];
  let cc = Infinity, cp = Infinity, kap = 0;
  for (let j = 0; j < NC; j++) { if (j === i) continue; cp = Math.min(cp, this.cp[j]); kap = Math.max(kap, this.kap[j]);
    for (let f = 0; f < NC; f++) if (f !== i) cc = Math.min(cc, this.D[j][f]); }
  for (let f = 0; f < NC; f++) cc = Math.min(cc, this.dist2(fam, f === i ? fam : this.fam[f], f === i));
  const o = this.own(fam); cp = Math.min(cp, o[0]); kap = Math.max(kap, o[1]);
  const e = this.fe(B);
  return { m: [Math.sqrt(cc) / this.a, Math.sqrt(cp) / this.a, kap * this.a, e[0]], mean: e[1] };
};

// One Adam step with finite-difference gradients (the page has no autograd).
function makeOptimizer(n) { return { m: new Float64Array(n), v: new Float64Array(n), t: 0 }; }
function optStep(opt, design, params, targets, lr) {
  const eps = 1e-4, base = design.setAll(params), l0 = lossOf(base.m, base.mean, targets), g = new Float64Array(params.length);
  for (let i = 0; i < params.length; i++) {
    params[i] += eps; const t = design.trial(params, Math.floor(i / NP)); g[i] = (lossOf(t.m, t.mean, targets) - l0) / eps; params[i] -= eps;
  }
  opt.t++;
  for (let i = 0; i < params.length; i++) {
    opt.m[i] = 0.9 * opt.m[i] + 0.1 * g[i]; opt.v[i] = 0.99 * opt.v[i] + 0.01 * g[i] * g[i];
    params[i] -= lr * (opt.m[i] / (1 - 0.9 ** opt.t)) / (Math.sqrt(opt.v[i] / (1 - 0.99 ** opt.t)) + 1e-9);
  }
  return base;
}
