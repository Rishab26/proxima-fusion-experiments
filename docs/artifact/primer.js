  // ================= PRIMER =================
  const vis = el => { const o = { v: false }; new IntersectionObserver(e => { o.v = e[0].isIntersecting; }).observe(el); return o; };
  const fontOf = () => getComputedStyle(document.body).fontFamily;
  const PD = {};
  function primerDirty() { PD.wave = PD.clock = PD.shape = PD.torus = PD.mode = PD.top = PD.real = PD.flux = true; }
  const mix = (a, b, t) => 'rgb(' + a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',') + ')';
  const div = v => mix(C.solidRGB, v > 0 ? C.s2RGB : C.s1RGB, Math.min(1, Math.abs(v)));
  function axisText(x, s, X, Y, align) { x.fillStyle = C.muted; x.font = '11px ' + fontOf(); x.textAlign = align || 'left'; x.fillText(s, X, Y); x.textAlign = 'left'; }

  // ---- Step 2: wave builder ----
  const W = { a: [0.6, 0, 0, 0], t: [0.6, 0, 0.3, 0], ti: 0, hover: null };
  const TARGETS = [[0.6, 0, 0.3, 0], [0, 0.7, 0, -0.25], [0.5, -0.35, 0, 0.2], [-0.3, 0.4, 0.4, 0], [0.8, 0, -0.15, 0.1], [0.2, 0, 0, 0.6]];
  const waveVal = (a, th) => a[0] * Math.cos(th) + a[1] * Math.cos(2 * th) + a[2] * Math.cos(3 * th) + a[3] * Math.cos(4 * th);
  const wv = $('pWave'), wVis = vis(wv);
  function wGeom(w, h) { const L = 34, B = 20; return { X: th => L + th / TAU * (w - L - 8), Y: v => 6 + (1 - (v + 1.7) / 3.4) * (h - 6 - B), L, B }; }
  function drawWave() {
    const [x, w, h] = fit(wv), g = wGeom(w, h), series = [C.s1, C.s2, C.s3, C.s4];
    x.clearRect(0, 0, w, h); x.lineWidth = 1;
    for (const v of [-1, 0, 1]) { x.strokeStyle = C.line; x.setLineDash(v ? [2, 4] : []); x.beginPath(); x.moveTo(g.L, g.Y(v)); x.lineTo(w - 8, g.Y(v)); x.stroke(); }
    x.setLineDash([]);
    [[1, '+1'], [0, '0'], [-1, '−1']].forEach(([v, s]) => axisText(x, s, g.L - 6, g.Y(v) + 4, 'right'));
    [0, 90, 180, 270, 360].forEach(d => axisText(x, d + '°', g.X(d / 360 * TAU), h - 4, d === 0 ? 'left' : d === 360 ? 'right' : 'center'));
    const line = (f, col, lw, dash) => { x.strokeStyle = col; x.lineWidth = lw; x.setLineDash(dash || []); x.beginPath();
      for (let i = 0; i <= 240; i++) { const th = TAU * i / 240; i ? x.lineTo(g.X(th), g.Y(f(th))) : x.moveTo(g.X(th), g.Y(f(th))); } x.stroke(); x.setLineDash([]); };
    for (let m = 0; m < 4; m++) if (W.a[m]) line(th => W.a[m] * Math.cos((m + 1) * th), series[m], 1.5);
    line(th => waveVal(W.t, th), C.muted, 2, [6, 5]);
    line(th => waveVal(W.a, th), C.fg, 2.5);
    if (W.hover != null) { const X = g.X(W.hover); x.strokeStyle = C.muted; x.lineWidth = 1; x.beginPath(); x.moveTo(X, 6); x.lineTo(X, h - g.B); x.stroke();
      x.fillStyle = C.fg; x.beginPath(); x.arc(X, g.Y(waveVal(W.a, W.hover)), 4, 0, TAU); x.fill(); }
    let se = 0, st = 0; for (let i = 0; i < 360; i++) { const th = TAU * i / 360, d = waveVal(W.a, th) - waveVal(W.t, th); se += d * d; st += waveVal(W.t, th) ** 2; }
    const match = Math.max(0, 1 - Math.sqrt(se / st)), ok = match >= 0.97;
    $('wMatch').textContent = Math.round(100 * match) + '%';
    const chip = $('wChip'); chip.className = 'chip ' + (ok ? 'ok' : 'no'); chip.textContent = ok ? '✓ matched' : 'keep adjusting';
    const term = (v, m) => '<span' + (v ? '' : ' class="muted"') + '>' + (v < 0 ? '− ' : '+ ') + Math.abs(v).toFixed(2) + ' cos ' + (m > 1 ? m : '') + 'θ</span>';
    $('wEq').innerHTML = 'f(θ) = ' + W.a.map((v, i) => term(v, i + 1)).join(' ').replace(/^(<span[^>]*>)\+ /, '$1');
  }
  for (let m = 1; m <= 4; m++) $('wa' + m).addEventListener('input', e => { W.a[m - 1] = +e.target.value; $('wa' + m + 'o').textContent = (+e.target.value).toFixed(2); PD.wave = true; });
  $('wNew').addEventListener('click', () => { W.ti = (W.ti + 1) % TARGETS.length; W.t = TARGETS[W.ti]; PD.wave = true; });
  $('wZero').addEventListener('click', () => { for (let m = 1; m <= 4; m++) { $('wa' + m).value = 0; $('wa' + m).dispatchEvent(new Event('input')); } });
  wv.addEventListener('pointermove', e => { const r = wv.getBoundingClientRect(), g = wGeom(r.width, r.height), th = (e.clientX - r.left - g.L) / (r.width - g.L - 8) * TAU;
    if (th < 0 || th > TAU) { W.hover = null; tip.hidden = true; PD.wave = true; return; }
    W.hover = th; PD.wave = true;
    showTip('θ = ' + Math.round(th / TAU * 360) + '°<br>' + W.a.map((v, i) => 'm = ' + (i + 1) + ': ' + (v * Math.cos((i + 1) * th)).toFixed(2)).join('<br>') + '<br><b>sum: ' + waveVal(W.a, th).toFixed(2) + '</b> (target ' + waveVal(W.t, th).toFixed(2) + ')', e); });
  wv.addEventListener('pointerleave', () => { W.hover = null; tip.hidden = true; PD.wave = true; });

  // ---- Step 3: clock hand ----
  const K = { t: 60 / 360 * TAU, play: !reduced }, kv = $('pClock'), kVis = vis(kv);
  function drawClock() {
    const [x, w, h] = fit(kv), s = Math.min(h, w * 0.42), cx = s / 2, cy = h / 2, r = s * 0.38, ct = Math.cos(K.t), st = Math.sin(K.t);
    x.clearRect(0, 0, w, h); x.lineWidth = 1; x.strokeStyle = C.line;
    x.beginPath(); x.moveTo(cx - r - 8, cy); x.lineTo(cx + r + 8, cy); x.moveTo(cx, cy - r - 8); x.lineTo(cx, cy + r + 8); x.stroke();
    x.beginPath(); x.arc(cx, cy, r, 0, TAU); x.stroke();
    const tx = cx + r * ct, ty = cy - r * st;
    x.setLineDash([3, 3]); x.strokeStyle = C.muted; x.beginPath(); x.moveTo(tx, ty); x.lineTo(tx, cy); x.moveTo(tx, ty); x.lineTo(cx, ty); x.stroke(); x.setLineDash([]);
    x.strokeStyle = C.fg; x.lineWidth = 2.5; x.beginPath(); x.moveTo(cx, cy); x.lineTo(tx, ty); x.stroke();
    x.lineWidth = 1.5; x.beginPath(); x.arc(cx, cy, r * 0.22, 0, -K.t, true); x.stroke();
    axisText(x, 'θ', cx + r * 0.3 * Math.cos(K.t / 2), cy - r * 0.3 * Math.sin(K.t / 2) + 4, 'center');
    const dot = (X, Y, col, rad) => { x.fillStyle = col; x.beginPath(); x.arc(X, Y, rad, 0, TAU); x.fill(); };
    dot(tx, cy, C.s1, 5); dot(cx, ty, C.s2, 5); dot(tx, ty, C.fg, 4);
    const x0 = s + 24, x1 = w - 6, amp = r, X = th => x0 + th / TAU * (x1 - x0);
    x.strokeStyle = C.line; x.lineWidth = 1; x.beginPath(); x.moveTo(x0, cy); x.lineTo(x1, cy); x.stroke();
    [0, 180, 360].forEach(d => axisText(x, d + '°', X(d / 360 * TAU), h - 3, d ? (d === 360 ? 'right' : 'center') : 'left'));
    const curve = (f, col) => { x.strokeStyle = col; x.lineWidth = 2; x.beginPath(); for (let i = 0; i <= 160; i++) { const th = TAU * i / 160; i ? x.lineTo(X(th), cy - amp * f(th)) : x.moveTo(X(th), cy - amp * f(th)); } x.stroke(); };
    curve(Math.cos, C.s1); curve(Math.sin, C.s2);
    const th = ((K.t % TAU) + TAU) % TAU;
    x.strokeStyle = C.muted; x.lineWidth = 1; x.beginPath(); x.moveTo(X(th), cy - amp - 6); x.lineTo(X(th), cy + amp + 6); x.stroke();
    dot(X(th), cy - amp * Math.cos(th), C.s1, 5); dot(X(th), cy - amp * Math.sin(th), C.s2, 5);
    const deg = Math.round(th / TAU * 360) % 360;
    $('kTo').textContent = deg + '°'; if (K.play) $('kT').value = deg;
    $('kVal').textContent = 'θ = ' + deg + '°: cos θ = ' + Math.cos(th).toFixed(2) + ', sin θ = ' + Math.sin(th).toFixed(2) + '.';
  }
  $('kT').addEventListener('input', e => { K.t = +e.target.value / 360 * TAU; K.play = false; $('kPlay').textContent = 'Play'; PD.clock = true; });
  $('kPlay').addEventListener('click', () => { K.play = !K.play; $('kPlay').textContent = K.play ? 'Pause' : 'Play'; });
  $('kPlay').textContent = K.play ? 'Pause' : 'Play';

  // ---- Step 4: slice shaper ----
  const SH = { r1: 0.2, z1: 0.2, r2: 0, z2: 0, r3: 0, z3: 0 }, KEYS = ['r1', 'z1', 'r2', 'z2', 'r3', 'z3'];
  const SH_PRESETS = { circle: { r1: 0.2, z1: 0.2 }, ellipse: { r1: 0.15, z1: 0.3 }, d: { r1: 0.2, z1: 0.3, r2: 0.04 }, bean: { r1: 0.17, z1: 0.3, r2: 0.08 },
    triangle: { r1: 0.2, z1: 0.2, r2: 0.05, z2: -0.05 }, square: { r1: 0.2, z1: 0.2, r3: 0.035, z3: -0.035 } };
  const shv = $('pShape'), shVis = vis(shv);
  const shRZ = th => [1 + SH.r1 * Math.cos(th) + SH.r2 * Math.cos(2 * th) + SH.r3 * Math.cos(3 * th), SH.z1 * Math.sin(th) + SH.z2 * Math.sin(2 * th) + SH.z3 * Math.sin(3 * th)];
  function drawShape() {
    const [x, w, h] = fit(shv), sc = Math.min(w / 0.95, h / 0.82), X = R => w / 2 + (R - 1) * sc, Y = Z => h / 2 - Z * sc;
    x.clearRect(0, 0, w, h); x.strokeStyle = C.line; x.lineWidth = 1;
    x.beginPath(); x.moveTo(0, Y(0)); x.lineTo(w, Y(0)); x.moveTo(X(1), 0); x.lineTo(X(1), h); x.stroke();
    axisText(x, 'R →', w - 6, Y(0) - 6, 'right'); axisText(x, 'Z ↑', X(1) + 6, 12); axisText(x, '← towards the central pole', 6, h - 6); axisText(x, 'R₀ = 1 m', X(1) + 6, Y(0) + 14);
    x.setLineDash([4, 4]); x.strokeStyle = C.muted; x.beginPath(); x.arc(X(1), Y(0), 0.2 * sc, 0, TAU); x.stroke(); x.setLineDash([]);
    x.beginPath(); for (let i = 0; i <= 200; i++) { const [R, Z] = shRZ(TAU * i / 200); i ? x.lineTo(X(R), Y(Z)) : x.moveTo(X(R), Y(Z)); }
    x.fillStyle = C.plasmaFill; x.fill(); x.strokeStyle = C.plasma; x.lineWidth = 2.5; x.stroke();
    [0, 90, 180, 270].forEach(d => { const [R, Z] = shRZ(d / 360 * TAU); x.fillStyle = C.fg; x.beginPath(); x.arc(X(R), Y(Z), 3, 0, TAU); x.fill();
      const dx = R - 1, dz = Z, n = Math.hypot(dx, dz) || 1; axisText(x, d + '°', X(R) + dx / n * 16, Y(Z) - dz / n * 16 + 4, 'center'); });
    const t = (v, f, m) => '<span' + (v ? '' : ' class="muted"') + '>' + (v < 0 ? '− ' : '+ ') + Math.abs(v).toFixed(3) + ' ' + f + ' ' + (m > 1 ? m : '') + 'θ</span>';
    $('shEq').innerHTML = 'R(θ) = 1 ' + t(SH.r1, 'cos', 1) + ' ' + t(SH.r2, 'cos', 2) + ' ' + t(SH.r3, 'cos', 3) +
      '<br>Z(θ) = ' + (t(SH.z1, 'sin', 1) + ' ' + t(SH.z2, 'sin', 2) + ' ' + t(SH.z3, 'sin', 3)).replace(/^(<span[^>]*>)\+ /, '$1');
  }
  function shSync() { KEYS.forEach(k => { $('sh_' + k).value = SH[k]; $('sh_' + k + 'o').textContent = SH[k].toFixed(3) + ' m'; }); PD.shape = true; }
  KEYS.forEach(k => $('sh_' + k).addEventListener('input', e => { SH[k] = +e.target.value; shSync(); }));
  $('shPresets').addEventListener('click', e => { const p = e.target.closest('button'); if (!p) return; KEYS.forEach(k => { SH[k] = 0; }); Object.assign(SH, SH_PRESETS[p.dataset.p]); shSync(); });

  // ---- Step 5: two angles on a donut ----
  const tor = new Scene($('pTorus')), TB = { nfp: 4, R0: 1, a: 0.34, e: 0, d: 0 };
  function setTorus() {
    const th = +$('tTh').value / 360 * TAU, ph = +$('tPh').value / 360 * TAU, S = 96, pts = new Float64Array(3 * S * 3), o = new Float64Array(6), lift = { nfp: 4, R0: 1, a: 0.352, e: 0, d: 0 };
    for (let j = 0; j < S; j++) {
      surf(lift, TAU * j / S, ph, o); pts.set([o[0], o[1], o[2]], j * 3);
      surf(lift, th, TAU * j / S, o); pts.set([o[0], o[1], o[2]], (S + j) * 3);
      surf(lift, th + 0.12 * Math.cos(TAU * j / S), ph + 0.04 * Math.sin(TAU * j / S), o); pts.set([o[0], o[1], o[2]], (2 * S + j) * 3);
    }
    tor.set((t, p, out) => surf(TB, t, p, out), 4, 22, 10, { pal: 'solid', overlay: { pts, S, style: c => c === 0 ? [C.s1, 3.5] : c === 1 ? [C.s2, 3.5] : [C.fg, 5] } });
    $('tTho').textContent = $('tTh').value + '°'; $('tPho').textContent = $('tPh').value + '°';
  }
  ['tTh', 'tPh'].forEach(id => $(id).addEventListener('input', setTorus));

  // ---- Step 6: one wave on the donut ----
  const mode = new Scene($('pMode')), MO = { m: 2, n: 1, A: 0.06, N: 3 }, mapV = $('pMap'), stripV = $('pStrip'), mapVis = vis(mapV);
  const moWave = (t, p) => Math.cos(MO.m * t - MO.n * MO.N * p);
  function setMode() {
    const nt = 28, np = 14, val = new Float32Array(nt * np * MO.N);
    for (let j = 0; j < np * MO.N; j++) for (let i = 0; i < nt; i++) val[j * nt + i] = MO.A ? moWave(TAU * (i + 0.5) / nt, TAU / MO.N * j / np) : 0;
    mode.set((t, p, o) => { const rho = 0.2 + MO.A * moWave(t, p), R = 1 + rho * Math.cos(t); o[0] = R * Math.cos(p); o[1] = R * Math.sin(p); o[2] = rho * Math.sin(t); }, MO.N, nt, np, { pal: 'div', val });
    $('moMo').textContent = MO.m; $('moNo').textContent = MO.n; $('moAo').textContent = Math.round(MO.A * 1000) + ' mm'; $('moFo').textContent = MO.N;
    const bumps = ['the whole tube swells or shrinks', 'the slice shifts to one side', 'the slice becomes an ellipse', 'the slice becomes a rounded triangle', 'the slice becomes a rounded square'][MO.m];
    let txt;
    if (!MO.A || (MO.m === 0 && MO.n === 0)) txt = 'No extra wave: a plain donut, the same all the way round.';
    else if (MO.n === 0) txt = 'm = ' + MO.m + ': ' + bumps + '. n = 0: it is the same in every slice, so the stripes on the map run straight across.';
    else {
      const turns = Math.abs(MO.n) === 1 ? 'once' : 'twice', dir = MO.n > 0 ? 'one way' : 'the other way';
      txt = MO.m === 0 ? 'm = 0, n = ' + MO.n + ': the tube swells and shrinks ' + (Math.abs(MO.n) * MO.N) + ' times on the way round the machine.'
        : MO.m === 1 ? 'm = 1, n = ' + MO.n + ': the slice shifts, and the shift circles round ' + turns + ' per section, so the tube’s centre line wobbles in a helix.'
        : 'm = ' + MO.m + ': ' + bumps + '. n = ' + MO.n + ': the shape turns ' + turns + ' per section (' + dir + '), so the stripes on the map tilt.' + (MO.m === 2 && Math.abs(MO.n) === 1 ? ' This rotating ellipse is the classic stellarator shape.' : '');
    }
    $('moDesc').textContent = txt; PD.mode = true;
  }
  function drawMap() {
    const [x, w, h] = fit(mapV), L = 30, B = 16, cw = (w - L - 4) / 120, ch = (h - B - 4) / 36;
    x.clearRect(0, 0, w, h);
    for (let j = 0; j < 120; j++) for (let i = 0; i < 36; i++) { x.fillStyle = MO.A ? div(moWave(TAU * (i + 0.5) / 36, TAU * (j + 0.5) / 120)) : C.solid;
      x.fillRect(L + j * cw, 4 + (35 - i) * ch, cw + 0.6, ch + 0.6); }
    x.strokeStyle = C.panel; x.lineWidth = 1.5; x.setLineDash([4, 3]);
    for (let k = 1; k < MO.N; k++) { const X = L + k / MO.N * (w - L - 4); x.beginPath(); x.moveTo(X, 4); x.lineTo(X, h - B); x.stroke(); }
    x.setLineDash([]);
    axisText(x, '360°', L - 4, 12, 'right'); axisText(x, '0°', L - 4, h - B, 'right'); axisText(x, 'θ', 6, (h - B) / 2 + 4);
    axisText(x, 'φ = 0°', L, h - 3); axisText(x, '360°', w - 4, h - 3, 'right'); axisText(x, MO.N + ' sections, split by dashed lines', (w + L) / 2, h - 3, 'center');
  }
  function drawStrip() {
    const [x, w, h] = fit(stripV), cell = w / 5, sc = Math.min(cell, h - 16) / 0.62;
    x.clearRect(0, 0, w, h);
    for (let k = 0; k < 5; k++) {
      const ph = k / 4 * TAU / MO.N, cx = cell * (k + 0.5), cy = (h - 14) / 2;
      x.setLineDash([3, 3]); x.strokeStyle = C.line; x.lineWidth = 1; x.beginPath(); x.arc(cx, cy, 0.2 * sc, 0, TAU); x.stroke(); x.setLineDash([]);
      x.beginPath(); for (let i = 0; i <= 120; i++) { const t = TAU * i / 120, rho = 0.2 + MO.A * moWave(t, ph); const X = cx + rho * Math.cos(t) * sc, Y = cy - rho * Math.sin(t) * sc; i ? x.lineTo(X, Y) : x.moveTo(X, Y); }
      x.strokeStyle = C.plasma; x.lineWidth = 2; x.stroke();
      if (MO.A && MO.m > 0) { const t = MO.n * MO.N * ph / MO.m, rho = 0.2 + MO.A; x.fillStyle = C.s2; x.beginPath(); x.arc(cx + rho * Math.cos(t) * sc, cy - rho * Math.sin(t) * sc, 4, 0, TAU); x.fill(); }
      axisText(x, ['start', '¼', '½', '¾', 'end'][k], cx, h - 2, 'center');
    }
  }
  [['moM', 'm'], ['moN', 'n'], ['moA', 'A'], ['moF', 'N']].forEach(([id, k]) => $(id).addEventListener('input', e => { MO[k] = +e.target.value; setMode(); }));
  $('moPresets').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; const [m, n, A] = b.dataset.p.split(',').map(Number);
    Object.assign(MO, { m, n, A }); $('moM').value = m; $('moN').value = n; $('moA').value = A; setMode(); });

  // ---- Step 7: sections, seen from above ----
  const topV = $('pTop'), topVis = vis(topV);
  function drawTop() {
    const N = +$('tpN').value, NC = +$('tpC').value, [x, w, h] = fit(topV), sc = Math.min(w, h) / 2 / 1.5, cx = w / 2, cy = h / 2, d = 0.09;
    const Rax = p => 1 + d * Math.cos(N * p), P = (r, p) => [cx + r * Math.cos(p) * sc, cy - r * Math.sin(p) * sc];
    x.clearRect(0, 0, w, h);
    x.beginPath(); x.moveTo(...P(0.55, 0)); for (let i = 0; i <= 30; i++) x.lineTo(...P(1.45, i / 30 * Math.PI / N)); x.lineTo(...P(0.55, Math.PI / N)); x.closePath(); x.fillStyle = C.panel2; x.fill();
    const band = s => { for (let i = 0; i <= 360; i++) { const p = TAU * i / 360, q = P(Rax(p) + s, p); i ? x.lineTo(...q) : x.moveTo(...q); } };
    x.beginPath(); band(0.2); band(-0.2); x.fillStyle = C.plasmaFill; x.fill('evenodd');
    x.beginPath(); band(0.2); x.strokeStyle = C.plasma; x.lineWidth = 1.5; x.stroke(); x.beginPath(); band(-0.2); x.stroke();
    x.lineWidth = 1; x.strokeStyle = C.muted;
    for (let k = 0; k < N; k++) { const p = TAU * k / N; x.setLineDash([5, 4]); x.beginPath(); x.moveTo(...P(0.3, p)); x.lineTo(...P(1.48, p)); x.stroke();
      x.setLineDash([1, 4]); x.beginPath(); x.moveTo(...P(0.5, p + Math.PI / N)); x.lineTo(...P(1.44, p + Math.PI / N)); x.stroke(); }
    x.setLineDash([]);
    const coils = [];
    for (let k = 0; k < N; k++) for (const s of [1, -1]) for (let i = 0; i < NC; i++) coils.push([TAU * k / N + s * (i + 0.5) * Math.PI / N / NC, k === 0 && s === 1]);
    coils.sort((a, b) => a[1] - b[1]).forEach(([p, main]) => { x.strokeStyle = main ? C.coil : C.coilDim; x.lineWidth = main ? 3.5 : 2; x.lineCap = 'round';
      x.beginPath(); x.moveTo(...P(Rax(p) - 0.32, p)); x.lineTo(...P(Rax(p) + 0.32, p)); x.stroke(); });
    axisText(x, 'central pole', cx, cy + 4, 'center');
    $('tpNo').textContent = N; $('tpCo').textContent = NC;
    $('tpRead').innerHTML = '<b>' + N + '</b> sections × 2 halves × <b>' + NC + '</b> coils = <b>' + 2 * N * NC + '</b> coils in total. You design ' + NC + '; the other ' + (2 * N * NC - NC) + ' are copies. Each section spans ' + (360 / N).toFixed(0) + '°.';
  }
  ['tpN', 'tpC'].forEach(id => $(id).addEventListener('input', () => { PD.top = true; }));

  // ---- Step 8: a real boundary, cell by cell ----
  const BOUND = /*BOUND*/null;
  const real = new Scene($('pReal')), realX = $('pRealX'), realXVis = vis(realX);
  const RB = { N: 3, on: null, order: [], timer: null };
  const alwaysZero = (t, m, k) => m === 0 && (k < 4 || (t === 1 && k === 4));
  function rbInit(N) {
    RB.N = N; const B = BOUND[N]; RB.on = [0, 1].map(t => B[t ? 'z' : 'r'].map((row, m) => row.map((v, k) => !alwaysZero(t, m, k))));
    RB.order = []; [0, 1].forEach(t => B[t ? 'z' : 'r'].forEach((row, m) => row.forEach((v, k) => { if (!alwaysZero(t, m, k)) RB.order.push([t, m, k, Math.abs(v)]); })));
    RB.order.sort((a, b) => b[3] - a[3]);
    document.querySelectorAll('#rbPick button').forEach(b => b.setAttribute('aria-pressed', +b.dataset.n === N));
    rbTables(); rbSet();
  }
  function rbRZ(on, t, p) {
    const B = BOUND[RB.N]; let R = 0, Z = 0;
    for (let m = 0; m < 5; m++) for (let k = 0; k < 9; k++) { const a = m * t - RB.N * (k - 4) * p;
      if (on[0][m][k]) R += B.r[m][k] * Math.cos(a); if (on[1][m][k]) Z += B.z[m][k] * Math.sin(a); }
    return [R, Z];
  }
  const ALL = () => [0, 1].map(t => [0, 1, 2, 3, 4].map(m => [0, 1, 2, 3, 4, 5, 6, 7, 8].map(k => !alwaysZero(t, m, k))));
  function rbSet() {
    real.set((t, p, o) => { const [R, Z] = rbRZ(RB.on, t, p); o[0] = R * Math.cos(p); o[1] = R * Math.sin(p); o[2] = Z; }, RB.N, 24, 16, { pal: 'plasma' });
    let n = 0; [0, 1].forEach(t => RB.on[t].forEach((row, m) => row.forEach((on, k) => { if (on && !alwaysZero(t, m, k)) n++; }))); $('rbCount').textContent = n + ' of 81'; PD.real = true;
  }
  const fmt = v => { const mm = v * 1000, a = Math.abs(mm); return (mm < 0 ? '−' : '') + (a >= 10 ? a.toFixed(0) : a >= 1 ? a.toFixed(1) : a.toFixed(2)); };
  function rbTables() {
    const B = BOUND[RB.N];
    [['rbR', 'r', 0], ['rbZ', 'z', 1]].forEach(([id, key, t]) => {
      let html = '<tr><th></th>' + [-4, -3, -2, -1, 0, 1, 2, 3, 4].map(n => '<th>n = ' + (n < 0 ? '−' + -n : n) + '</th>').join('') + '</tr>';
      for (let m = 0; m < 5; m++) { html += '<tr><th>m = ' + m + '</th>';
        for (let k = 0; k < 9; k++) { const v = B[key][m][k];
          if (alwaysZero(t, m, k)) { html += '<td class="na">–</td>'; continue; }
          const mag = Math.max(0.06, Math.min(1, (Math.log10(Math.abs(v) * 1000 + 1e-9) + 1) / 4)), pole = v >= 0 ? 'var(--s2)' : 'var(--s1)';
          html += '<td><button type="button" class="cell' + (RB.on[t][m][k] ? '' : ' off') + '" data-t="' + t + '" data-m="' + m + '" data-k="' + k + '" style="background: color-mix(in srgb, ' + pole + ' ' + Math.round(mag * 62) + '%, var(--panel))" aria-pressed="' + RB.on[t][m][k] + '" aria-label="' + key + ' at m ' + m + ', n ' + (k - 4) + ': ' + fmt(v) + ' millimetres">' + fmt(v) + '</button></td>'; }
        html += '</tr>'; }
      $(id).innerHTML = html;
    });
  }
  function rbStop() { if (RB.timer) { clearInterval(RB.timer); RB.timer = null; $('rbBuild').textContent = 'Build it up'; } }
  function cellNote(t, m, k) { const n = k - 4, v = BOUND[RB.N][t ? 'z' : 'r'][m][k];
    let s = '<b>' + (t ? 'z' : 'r') + ' at (m = ' + m + ', n = ' + n + '): ' + fmt(v) + ' mm</b><br>';
    if (!t && m === 0 && n === 0) return s + 'The major radius: the size of the whole donut.';
    if (m === 1 && n === 0) return s + 'The thickness of the tube.';
    s += (m === 0 ? 'Moves the whole slice ' + (t ? 'up and down' : 'in and out') : m + (m === 1 ? ' bump' : ' bumps') + ' around the tube');
    return s + (n === 0 ? ', the same in every slice.' : ', turning ' + (Math.abs(n) === 1 ? 'once' : Math.abs(n) + ' times') + ' per section' + (n < 0 ? ' (the other way)' : '') + '.'); }
  ['rbR', 'rbZ'].forEach(id => {
    $(id).addEventListener('click', e => { const b = e.target.closest('button.cell'); if (!b) return; rbStop(); const t = +b.dataset.t, m = +b.dataset.m, k = +b.dataset.k;
      RB.on[t][m][k] = !RB.on[t][m][k]; b.classList.toggle('off', !RB.on[t][m][k]); b.setAttribute('aria-pressed', RB.on[t][m][k]); rbSet(); });
    $(id).addEventListener('pointermove', e => { const b = e.target.closest('button.cell'); if (!b) { tip.hidden = true; return; } showTip(cellNote(+b.dataset.t, +b.dataset.m, +b.dataset.k), e); });
    $(id).addEventListener('pointerleave', () => { tip.hidden = true; });
  });
  function rbOnly(n) { RB.on = ALL().map(a => a.map(r => r.map(() => false))); RB.order.slice(0, n).forEach(([t, m, k]) => { RB.on[t][m][k] = true; });
    for (let m = 0; m < 5; m++) for (let k = 0; k < 9; k++) for (const t of [0, 1]) if (alwaysZero(t, m, k)) RB.on[t][m][k] = true; rbTables(); rbSet(); }
  $('rbAll').addEventListener('click', () => { rbStop(); RB.on = ALL(); rbTables(); rbSet(); });
  $('rbTop').addEventListener('click', () => { rbStop(); rbOnly(5); });
  $('rbBuild').addEventListener('click', () => {
    if (RB.timer) { rbStop(); return; }
    let n = 3; rbOnly(n); $('rbBuild').textContent = 'Stop';
    RB.timer = setInterval(() => { n++; rbOnly(n); if (n >= RB.order.length) rbStop(); }, reduced ? 120 : 260);
  });
  $('rbPick').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; rbStop(); rbInit(+b.dataset.n); });
  function drawRealX() {
    const [x, w, h] = fit(realX), all = ALL(), half = w / 2, phs = [0, Math.PI / RB.N];
    let ext = 0; for (const p of phs) for (let i = 0; i < 90; i++) { const [R, Z] = rbRZ(all, TAU * i / 90, p); ext = Math.max(ext, Math.abs(R - 1), Math.abs(Z)); }
    const sc = Math.min(half, h - 18) / 2 / (ext * 1.15);
    x.clearRect(0, 0, w, h);
    phs.forEach((p, q) => { const cx = half * (q + 0.5), cy = (h - 16) / 2;
      x.strokeStyle = C.line; x.lineWidth = 1; x.beginPath(); x.moveTo(cx - 4, cy); x.lineTo(cx + 4, cy); x.moveTo(cx, cy - 4); x.lineTo(cx, cy + 4); x.stroke();
      const draw = (on, col, lw, dash) => { x.beginPath(); for (let i = 0; i <= 140; i++) { const [R, Z] = rbRZ(on, TAU * i / 140, p); const X = cx + (R - 1) * sc, Y = cy - Z * sc; i ? x.lineTo(X, Y) : x.moveTo(X, Y); }
        x.strokeStyle = col; x.lineWidth = lw; x.setLineDash(dash || []); x.stroke(); x.setLineDash([]); };
      draw(all, C.muted, 1.5, [5, 4]); draw(RB.on, C.plasma, 2.5);
      axisText(x, q ? 'slice at half a section' : 'slice at φ = 0', cx, h - 2, 'center'); });
  }

  // ---- Step 9: field poking through ----
  const fxV = $('pFlux'), fxVis = vis(fxV);
  function drawFlux() {
    const s = +$('fxS').value, [x, w, h] = fit(fxV), sc = Math.min(w / 0.62, h / 0.82), cx = w / 2, cy = h / 2;
    const rz = t => [0.2 * Math.cos(t) + 0.04 * Math.cos(2 * t), 0.3 * Math.sin(t)], P = (a, b) => [cx + a * sc, cy - b * sc];
    x.clearRect(0, 0, w, h);
    x.beginPath(); for (let i = 0; i <= 160; i++) { const q = P(...rz(TAU * i / 160)); i ? x.lineTo(...q) : x.moveTo(...q); } x.fillStyle = C.plasmaFill; x.fill(); x.strokeStyle = C.plasma; x.lineWidth = 2; x.stroke();
    let worst = 0, wi = 0; const n = 26, arrows = [];
    for (let i = 0; i < n; i++) { const t = TAU * i / n, [a, b] = rz(t), [a2, b2] = rz(t + 1e-3), tl = Math.hypot(a2 - a, b2 - b), tx = (a2 - a) / tl, tz = (b2 - b) / tl, nx = tz, nz = -tx;
      const psi = s * 0.75 * Math.sin(3 * t + 0.7), bx = Math.cos(psi) * tx + Math.sin(psi) * nx, bz = Math.cos(psi) * tz + Math.sin(psi) * nz, e = Math.abs(Math.sin(psi));
      arrows.push([a, b, bx, bz, e, nx, nz]); if (e > worst) { worst = e; wi = i; } }
    const arrow = (a, b, dx, dz, len, col, lw, dash) => { const [X0, Y0] = P(a, b), X1 = X0 + dx * len, Y1 = Y0 - dz * len, ang = Math.atan2(Y1 - Y0, X1 - X0);
      x.strokeStyle = col; x.fillStyle = col; x.lineWidth = lw; x.setLineDash(dash || []); x.beginPath(); x.moveTo(X0, Y0); x.lineTo(X1, Y1); x.stroke(); x.setLineDash([]);
      x.beginPath(); x.moveTo(X1, Y1); x.lineTo(X1 - 7 * Math.cos(ang - 0.45), Y1 - 7 * Math.sin(ang - 0.45)); x.lineTo(X1 - 7 * Math.cos(ang + 0.45), Y1 - 7 * Math.sin(ang + 0.45)); x.closePath(); x.fill(); };
    const L = Math.min(w, h) * 0.085, A = arrows[wi];
    if (worst > 0.01) arrow(A[0], A[1], A[5], A[6], L * 1.1, C.muted, 1.5, [3, 3]);
    arrows.forEach(([a, b, bx, bz, e]) => arrow(a, b, bx, bz, L, heatColor(0.3 + 0.7 * Math.min(1, e / 0.6)), 2.2));
    $('fxSo').textContent = Math.round(100 * s) + '%'; $('fxMax').textContent = (100 * worst).toFixed(1) + '%';
  }
  $('fxS').addEventListener('input', () => { PD.flux = true; });

  // ---- primer frame ----
  function primerFrame(dt) {
    if (wVis.v && PD.wave) { drawWave(); PD.wave = false; }
    if (kVis.v && (K.play || PD.clock)) { if (K.play) K.t += dt * 0.7; drawClock(); PD.clock = false; }
    if (shVis.v && PD.shape) { drawShape(); PD.shape = false; }
    if (mapVis.v && PD.mode) { drawMap(); drawStrip(); PD.mode = false; }
    if (topVis.v && PD.top) { drawTop(); PD.top = false; }
    if (realXVis.v && PD.real) { drawRealX(); PD.real = false; }
    if (fxVis.v && PD.flux) { drawFlux(); PD.flux = false; }
    for (const s of [tor, mode, real]) if (s.visible) { if (!reduced && !s.drag) s.yaw += dt * 0.12; s.draw(); }
  }
  function primerInit() {
    for (let m = 1; m <= 4; m++) $('wa' + m + 'o').textContent = W.a[m - 1].toFixed(2);
    shSync(); setTorus(); setMode(); rbInit(3);
    $('fxBar').style.background = 'linear-gradient(90deg,' + [0.3, 0.55, 0.8, 1].map(t => heatColor(t)).join(',') + ')';
    primerDirty();
  }
