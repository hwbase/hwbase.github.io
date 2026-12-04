/* Heartbeat rhythm detection from a sound-energy envelope.
 * Shared by index.html (browser) and the offline calibration in sim/ (Node).
 *
 * Input: energy of the band-passed microphone signal in 5 ms bins (ENV_HZ = 200).
 * A beat-rate estimate is accepted only if it passes every test below, so random
 * noise, rubbing and bumps do not produce a number:
 *   1. Autocorrelation peak of the whole 8 s envelope is high enough.
 *   2. The same period shows up separately in the first and second 4 s halves.
 *   3. A second peak exists at twice the lag (a real rhythm repeats).
 *   4. Not too many loud transients (movement / rubbing) in the window.
 * Then the Tracker only shows a number after several consecutive accepted
 * estimates agree, and drops it after a short run of failures.
 */
(function (root) {
  "use strict";
  const ENV_HZ = 200, WIN_S = 8, MIN_BPM = 50, MAX_BPM = 210, SPLIT = 105;
  const P = {
    clip: 2.5,        // envelope clipped at this multiple of the reference level
    artMult: 5,       // bins above this multiple of the reference level count as artefact
    artMax: 0.03,     // max fraction of artefact bins in the window
    rMin: 0.20,       // full-window autocorrelation peak
    halfMin: 0.14,    // peak in each half-window near the same lag
    harmMin: 0.08,    // peak near twice the lag
    tol: 0.06,        // relative lag tolerance for "same period"
    lockN: 8, lockNeed: 6, lockSpread: 0.035, dropAfter: 6,
  };

  function prep(E) {
    const n = E.length, a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = Math.sqrt(Math.max(0, E[i]));
    const s = Float32Array.from(a).sort();
    const med = s[n >> 1] || 1e-12;
    // reference level: the loud end of normal sound (heart sounds fill ~15-20% of the time)
    const ref = Math.max(s[Math.floor(0.9 * (n - 1))], 2 * med) || 1e-12;
    let art = 0;
    for (let i = 0; i < n; i++) { const v = a[i] / ref; if (v > P.artMult) art++; a[i] = Math.min(v, P.clip); }
    // ~25 ms moving average
    const sm = new Float32Array(n);
    for (let i = 0; i < n; i++) { let t = 0, c = 0; for (let j = i - 2; j <= i + 2; j++) if (j >= 0 && j < n) { t += a[j]; c++; } sm[i] = t / c; }
    // remove the slow trend (1 s moving mean)
    const pre = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) pre[i + 1] = pre[i] + sm[i];
    const x = new Float32Array(n), W = ENV_HZ >> 1;
    for (let i = 0; i < n; i++) { const lo = Math.max(0, i - W), hi = Math.min(n, i + W); x[i] = sm[i] - (pre[hi] - pre[lo]) / (hi - lo); }
    return { x, artifact: art / n, med };
  }

  // biased, normalised autocorrelation r[0..kMax]
  function acf(x, kMax) {
    const n = x.length, r = new Float32Array(kMax + 1);
    let r0 = 0; for (let i = 0; i < n; i++) r0 += x[i] * x[i];
    if (r0 <= 0) return r;
    for (let k = 1; k <= kMax && k < n; k++) { let t = 0; for (let i = 0; i + k < n; i++) t += x[i] * x[i + k]; r[k] = t / r0; }
    r[0] = 1;
    return r;
  }

  // highest local maximum of r within lag k*(1±tol); 0 if none
  function near(r, k, tol) {
    const lo = Math.max(1, Math.floor(k * (1 - tol))), hi = Math.min(r.length - 2, Math.ceil(k * (1 + tol)));
    let best = 0;
    for (let j = lo; j <= hi; j++) if (r[j] >= r[j - 1] && r[j] >= r[j + 1] && r[j] > best) best = r[j];
    return best;
  }

  function analyse(E) {
    const n = E.length;
    if (n < ENV_HZ * 4) return null;
    const { x, artifact, med } = prep(E);
    const kMin = Math.floor(60 * ENV_HZ / MAX_BPM), kMax = Math.ceil(60 * ENV_HZ / MIN_BPM);
    const r = acf(x, Math.min(n - 2, 3 * kMax + 4));
    const h = n >> 1;
    const rA = acf(x.subarray(0, h), kMax + 4), rB = acf(x.subarray(h), kMax + 4);
    const cands = [];
    for (let k = kMin; k <= kMax; k++) {
      if (!(r[k] > r[k - 1] && r[k] >= r[k + 1] && r[k] > 0)) continue;
      const d = r[k - 1] - 2 * r[k] + r[k + 1];
      const kk = k + (d < 0 ? 0.5 * (r[k - 1] - r[k + 1]) / d : 0);
      const a = near(rA, kk, P.tol), b = near(rB, kk, P.tol);
      const h2 = 2 * kk < r.length - 2 ? near(r, 2 * kk, P.tol) : 0;
      const ok = r[k] >= P.rMin && Math.min(a, b) >= P.halfMin && h2 >= P.harmMin && artifact <= P.artMax;
      // one number for ranking: the weakest of the (scaled) tests
      const score = Math.min(r[k] / P.rMin, Math.min(a, b) / P.halfMin, h2 / P.harmMin);
      // evidence summed over the first three multiples of the lag: random bumps at one lag
      // cancel out, so this picks the true period rather than double or triple it
      const h3 = 3 * kk < r.length - 2 ? near(r, 3 * kk, P.tol) : h2;
      const fam = (r[k] + h2 + h3) / 3;
      cands.push({ k: kk, bpm: 60 * ENV_HZ / kk, r: r[k], half: Math.min(a, b), harm: h2, fam, score, ok });
    }
    const rank = (p, q) => (q.ok - p.ok) || (q.fam - p.fam);
    const pick = (lo, hi) => cands.filter(c => c.bpm >= lo && c.bpm < hi).sort(rank)[0] || null;
    let top = pick(0, 1e9);
    // A rhythm at the slower lag almost never peaks at 1/2 or 1/3 of it, while a real faster
    // rhythm always peaks at 2x and 3x its lag too. So a comparable peak at the shorter lag wins.
    if (top) for (const d of [2, 3]) {
      const sub = cands.filter(c => Math.abs(c.k - top.k / d) < P.tol * top.k / d && c.half >= 0.3 * top.half &&
          (c.r >= 0.7 * top.r || (c.bpm >= 110 && c.bpm <= 185 && c.r >= 0.55 * top.r)))
        .sort((p, q) => q.fam - p.fam)[0];
      if (sub) { top = Object.assign({}, sub, { ok: top.ok || sub.ok }); break; }
    }
    // flag a 2:1 pair of strong peaks: then the rate could be either one
    let alt = null;
    if (top && top.ok) alt = cands.find(c => c !== top && c.ok && [2, 0.5].some(m => Math.abs(c.k / top.k - m) < P.tol * m)) || null;
    if (top) top.alt = alt ? alt.bpm : null;
    return { r, kMin, kMax, top, mat: pick(0, SPLIT), fet: pick(SPLIT, 1e9), artifact, med, n };
  }

  // Fast "how strong is the rhythm right here" for finding a spot: short window, one rate range.
  // Returns the best autocorrelation peak in [lo, hi] bpm over the last QUICK_S seconds.
  const QUICK_S = 3;
  function strength(E, lo, hi) {
    const n = Math.min(E.length, ENV_HZ * QUICK_S);
    if (n < ENV_HZ * 2) return 0;
    const { x } = prep(E.subarray(E.length - n));
    const kMin = Math.floor(60 * ENV_HZ / hi), kMax = Math.ceil(60 * ENV_HZ / lo);
    const r = acf(x, Math.min(n - 2, 2 * kMax + 4));
    let best = 0;
    for (let k = kMin; k <= kMax; k++) {
      if (!(r[k] > r[k - 1] && r[k] >= r[k + 1])) continue;
      const h2 = 2 * k < r.length - 2 ? near(r, 2 * k, P.tol) : r[k];
      best = Math.max(best, Math.min(r[k], 1.5 * h2));   // a rhythm must also repeat at 2x the lag
    }
    return best;
  }

  class Tracker {
    constructor() { this.reset(); }
    reset() { this.hist = []; this.bpm = null; this.miss = 0; }
    update(res) {
      const c = res && res.top && res.top.ok ? res.top.bpm : null;
      this.hist.push(c); if (this.hist.length > P.lockN) this.hist.shift();
      const v = this.hist.filter(b => b !== null).sort((a, b) => a - b);
      let m = null, agree = false;
      if (v.length >= P.lockNeed) {
        m = v[v.length >> 1];
        agree = v.filter(b => Math.abs(b - m) <= P.lockSpread * m).length >= P.lockNeed;
      }
      if (this.bpm === null) {
        if (agree) { this.bpm = m; this.miss = 0; }
      } else if (c !== null && Math.abs(c - this.bpm) <= 0.1 * this.bpm) {
        this.bpm = 0.8 * this.bpm + 0.2 * c; this.miss = 0;      // follow slow changes
      } else if (agree) {
        this.bpm = m; this.miss = 0;                              // a different rhythm took over
      } else if (++this.miss >= P.dropAfter) {
        this.bpm = null; this.miss = 0;
      }
      return this.bpm;
    }
  }

  const HB = { QUICK_S, strength, ENV_HZ, WIN_S, MIN_BPM, MAX_BPM, SPLIT, P, prep, acf, analyse, Tracker };
  if (typeof module !== "undefined" && module.exports) module.exports = HB; else root.HB = HB;
})(this);
