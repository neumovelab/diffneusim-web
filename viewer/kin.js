// Kinematics and muscle geometry for the 3D viewer: the same arithmetic as the paper's renderer, in float64.
//   fk:           body world poses from joint coordinates (fixed, free, ball, hinge, slide joints; coupled joints).
//   muscleFrame:  per muscle, the via-point path, the belly and tendon split by fibre length, and the fusiform
//                 spindle (radius, colour, tangent, transported normal, radius slope) at 1 cm spacing, which the
//                 vertex shader sweeps into a tube.

const JOINT_NQ = [0, 7, 4, 1, 1];          // fixed, free, ball, hinge, slide

export function prepareModel(js) {
  const nb = js.bodies.length;
  const m = {
    nq: js.nq, nb,
    parent: new Int32Array(nb), jt: new Int8Array(nb), qa: new Int32Array(nb),
    pos: new Float64Array(nb * 3), quat: new Float64Array(nb * 4), axis: new Float64Array(nb * 3),
    ck: new Int8Array(nb),                 // 0 none, 1 coupled (render or physics)
    cpos: new Float64Array(nb * 3), cquat: new Float64Array(nb * 4), caxis: new Float64Array(nb * 3),
    cj: new Int8Array(nb), cqi: new Int32Array(nb), ccoef: new Array(nb).fill(null),
    quatSlots: [],
  };
  js.bodies.forEach((b, i) => {
    m.parent[i] = b.p; m.jt[i] = b.j; m.qa[i] = b.qa;
    m.pos.set(b.pos, i * 3); m.quat.set(b.quat, i * 4); m.axis.set(b.axis, i * 3);
    const c = b.rc || (b.cp && { pos: b.pos, quat: b.quat, axis: b.axis, j: b.j, coef: b.cp.coef, qi: b.cp.qi });
    if (c) {
      m.ck[i] = 1;
      m.cpos.set(c.pos, i * 3); m.cquat.set(c.quat, i * 4); m.caxis.set(c.axis, i * 3);
      m.cj[i] = c.j; m.cqi[i] = c.qi; m.ccoef[i] = Float64Array.from(c.coef);
    } else if (b.j === 1) m.quatSlots.push(b.qa + 3);
    else if (b.j === 2) m.quatSlots.push(b.qa);
  });
  let npt = 0;
  for (const mu of js.muscles) npt += mu.pts.length;
  const M = js.muscles.length;
  const mus = {
    M, start: new Int32Array(M + 1), radvol: new Float64Array(M),
    body: new Int32Array(npt), moving: new Uint8Array(npt), off: new Float64Array(npt * 3),
    qi: new Int32Array(npt), coef: new Array(npt).fill(null),
  };
  let k = 0;
  js.muscles.forEach((mu, i) => {
    mus.start[i] = k; mus.radvol[i] = mu.v;
    for (const p of mu.pts) {
      mus.body[k] = p.b;
      if (p.o) mus.off.set(p.o, k * 3);
      else { mus.moving[k] = 1; mus.qi[k] = p.qi; mus.coef[k] = Float64Array.from(p.c); }
      k++;
    }
  });
  mus.start[M] = k;
  m.mus = mus;
  m.maxPts = Math.max(...js.muscles.map((mu) => mu.pts.length));
  return m;
}

// ------------------------------------------------------------------------------------------------ quaternions
function qmul(a, ai, b, bi, o, oi) {
  const aw = a[ai], ax = a[ai + 1], ay = a[ai + 2], az = a[ai + 3];
  const bw = b[bi], bx = b[bi + 1], by = b[bi + 2], bz = b[bi + 3];
  o[oi] = aw * bw - ax * bx - ay * by - az * bz;
  o[oi + 1] = aw * bx + ax * bw + ay * bz - az * by;
  o[oi + 2] = aw * by - ax * bz + ay * bw + az * bx;
  o[oi + 3] = aw * bz + ax * by - ay * bx + az * bw;
}
function qnormalize(o, oi) {
  const n = Math.hypot(o[oi], o[oi + 1], o[oi + 2], o[oi + 3]);
  o[oi] /= n; o[oi + 1] /= n; o[oi + 2] /= n; o[oi + 3] /= n;
}
// v + 2w (u x v) + 2 u x (u x v)
function qrot(q, qi, vx, vy, vz, o, oi) {
  const w = q[qi], ux = q[qi + 1], uy = q[qi + 2], uz = q[qi + 3];
  const cx = uy * vz - uz * vy, cy = uz * vx - ux * vz, cz = ux * vy - uy * vx;
  const dx = uy * cz - uz * cy, dy = uz * cx - ux * cz, dz = ux * cy - uy * cx;
  o[oi] = vx + 2 * w * cx + 2 * dx; o[oi + 1] = vy + 2 * w * cy + 2 * dy; o[oi + 2] = vz + 2 * w * cz + 2 * dz;
}
const _t4a = new Float64Array(4), _t4b = new Float64Array(4), _t3 = new Float64Array(3);
function axisAngle(axis, ai, ang, o) {
  const n = Math.hypot(axis[ai], axis[ai + 1], axis[ai + 2]);
  const s = Math.sin(0.5 * ang);
  o[0] = Math.cos(0.5 * ang); o[1] = axis[ai] / n * s; o[2] = axis[ai + 1] / n * s; o[3] = axis[ai + 2] / n * s;
}
function poly(c, th) {
  let s = 0, p = 1;
  for (let k = 0; k < c.length; k++) { s += c[k] * p; p *= th; }
  return s;
}

// Body world poses: P (nb*3) and R (nb*4, w x y z).
export function fk(m, q, P, R) {
  const ID = [1, 0, 0, 0];
  for (let i = 0; i < m.nb; i++) {
    const p = m.parent[i];
    const PP = p >= 0 ? P : [0, 0, 0], ppi = p >= 0 ? p * 3 : 0;
    const PQ = p >= 0 ? R : ID, pqi = p >= 0 ? p * 4 : 0;
    const coupled = m.ck[i] === 1;
    const lp = coupled ? m.cpos : m.pos, lq = coupled ? m.cquat : m.quat, ax = coupled ? m.caxis : m.axis;
    // base = parent * local
    qrot(PQ, pqi, lp[i * 3], lp[i * 3 + 1], lp[i * 3 + 2], _t3, 0);
    const bx = PP[ppi] + _t3[0], by = PP[ppi + 1] + _t3[1], bz = PP[ppi + 2] + _t3[2];
    qmul(PQ, pqi, lq, i * 4, _t4a, 0); qnormalize(_t4a, 0);
    let j = m.jt[i], ang = 0;
    if (coupled) { j = m.cj[i]; ang = poly(m.ccoef[i], q[m.cqi[i]]); }
    const qa = m.qa[i], o3 = i * 3, o4 = i * 4;
    if (j === 0) {
      P[o3] = bx; P[o3 + 1] = by; P[o3 + 2] = bz; R.set(_t4a, o4);
    } else if (j === 1) {
      qrot(_t4a, 0, q[qa], q[qa + 1], q[qa + 2], _t3, 0);
      P[o3] = bx + _t3[0]; P[o3 + 1] = by + _t3[1]; P[o3 + 2] = bz + _t3[2];
      _t4b[0] = q[qa + 3]; _t4b[1] = q[qa + 4]; _t4b[2] = q[qa + 5]; _t4b[3] = q[qa + 6];
      qmul(_t4a, 0, _t4b, 0, R, o4); qnormalize(R, o4);
    } else if (j === 2) {
      P[o3] = bx; P[o3 + 1] = by; P[o3 + 2] = bz;
      _t4b[0] = q[qa]; _t4b[1] = q[qa + 1]; _t4b[2] = q[qa + 2]; _t4b[3] = q[qa + 3];
      qmul(_t4a, 0, _t4b, 0, R, o4); qnormalize(R, o4);
    } else if (j === 3) {
      if (!coupled) ang = q[qa];
      axisAngle(ax, i * 3, ang, _t4b);
      P[o3] = bx; P[o3 + 1] = by; P[o3 + 2] = bz;
      qmul(_t4a, 0, _t4b, 0, R, o4); qnormalize(R, o4);
    } else if (j === 4) {
      if (!coupled) ang = q[qa];
      qrot(_t4a, 0, ax[i * 3] * ang, ax[i * 3 + 1] * ang, ax[i * 3 + 2] * ang, _t3, 0);
      P[o3] = bx + _t3[0]; P[o3 + 1] = by + _t3[1]; P[o3 + 2] = bz + _t3[2]; R.set(_t4a, o4);
    } else throw new Error(`joint ${j}`);
  }
}

// One muscle's world via points into W (n*3); returns n.
export function viaPoints(m, mi, q, P, R, W) {
  const mus = m.mus;
  const a = mus.start[mi], e = mus.start[mi + 1];
  for (let k = a; k < e; k++) {
    let lx, ly, lz;
    if (mus.moving[k]) {
      const c = mus.coef[k], th = q[mus.qi[k]];
      lx = 0; ly = 0; lz = 0;
      let p = 1;
      for (let r = 0; r < c.length; r += 3) { lx += c[r] * p; ly += c[r + 1] * p; lz += c[r + 2] * p; p *= th; }
    } else { lx = mus.off[k * 3]; ly = mus.off[k * 3 + 1]; lz = mus.off[k * 3 + 2]; }
    const b = mus.body[k];
    qrot(R, b * 4, lx, ly, lz, W, (k - a) * 3);
    W[(k - a) * 3] += P[b * 3]; W[(k - a) * 3 + 1] += P[b * 3 + 1]; W[(k - a) * 3 + 2] += P[b * 3 + 2];
  }
  return e - a;
}

// ------------------------------------------------------------------------------------------------ muscle spindles
export const TENDON = [0.94, 0.94, 0.92];
const LOW = [1.0, 0.80, 0.82], HIGH = [0.60, 0.0, 0.02];
export function activationColor(a, o, oi) {
  const v = Math.min(Math.max(a, 0), 1);
  for (let c = 0; c < 3; c++) o[oi + c] = LOW[c] + v * (HIGH[c] - LOW[c]);
}
const smoother = (x) => { x = Math.min(Math.max(x, 0), 1); return x * x * x * (x * (x * 6 - 15) + 10); };
const sstep = (e0, e1, x) => { const t = Math.min(Math.max((x - e0) / Math.max(e1 - e0, 1e-9), 0), 1); return t * t * (3 - 2 * t); };
const frac = (x) => x - Math.floor(x);

// Growable float32 output: STRIDE floats per centreline point:
//   0-2 position, 3 radius, 4-6 colour, 7 dR/ds, 8-10 tangent, 11 1 if a segment to the next point follows,
//   12-14 transported normal, 15 cap sign (caps only).
export const STRIDE = 16;

export class MuscleBuffer {
  constructor() { this.pts = new Float32Array(STRIDE * 16384); this.caps = new Float32Array(STRIDE * 1024); this.n = 0; this.nc = 0; }
  _grow(which, need) {
    const a = this[which];
    if (a.length >= need) return;
    const b = new Float32Array(Math.max(need, a.length * 2)); b.set(a); this[which] = b;
  }
}

// Scratch for one muscle (float64).
const S = { W: new Float64Array(64 * 3), P: null, Q: null, Sa: null, R: null, C: null, T: null, N: null, sp: null, g: null, cap: 0 };
function ensure(n) {
  if (S.cap >= n) return;
  const c = Math.max(n, S.cap * 2, 256);
  S.P = new Float64Array(c * 3); S.Q = new Float64Array(c * 3); S.Sa = new Float64Array(c); S.R = new Float64Array(c);
  S.C = new Float64Array(c * 3); S.T = new Float64Array(c * 3); S.N = new Float64Array(c * 3); S.sp = new Float64Array(c); S.g = new Float64Array(c);
  S.cap = c;
}

// Fill buf with every muscle's spindle for one frame. A and ratio: per muscle activation and l_ce / l_mtu.
// tendonCol / bellyCol overrides are not used by the viewer (activation colours only).
export function muscleFrame(m, q, P, R, A, ratio, buf) {
  const mus = m.mus;
  buf.n = 0; buf.nc = 0;
  const bc = [0, 0, 0];
  for (let mi = 0; mi < mus.M; mi++) {
    const n = viaPoints(m, mi, q, P, R, S.W);
    if (n < 2) continue;
    const W = S.W;
    // path length; the recorded l_mtu is this drawn length
    let Lp = 0;
    for (let s = 0; s < n - 1; s++) Lp += Math.hypot(W[s * 3 + 3] - W[s * 3], W[s * 3 + 4] - W[s * 3 + 1], W[s * 3 + 5] - W[s * 3 + 2]);
    if (Lp < 1e-6) continue;
    const lmtu = Lp, lce = ratio[mi] * Lp, a = A[mi];
    const sScale = Lp / lmtu;
    const lse = Math.max(lmtu - lce, 0);
    const lo = 0.5 * lse * sScale, hi = lo + Math.min(lce, lmtu) * sScale;
    activationColor(a, bc, 0);
    // radii (volume-conserving belly, tendon from the slowly varying l_mtu)
    const rv = mus.radvol[mi];
    let br = Math.sqrt(rv / lce) * (1 + 0.12 * a);
    let tr = 0.4 * Math.sqrt(rv / lmtu);
    br = Math.min(Math.max(br, 0.002), 0.11);
    tr = Math.min(Math.max(tr, 0.0015), 0.4 * br);
    br = Math.min(br, 0.25 * Math.max(hi - lo, 1e-6));
    const skew = 0.36 + 0.28 * frac(Math.sin(mi * 12.9898) * 43758.5453);
    // resample at 1 cm, arc length of the original polyline
    let cnt = 0;
    for (let s = 0; s < n - 1; s++) {
      const ln = Math.hypot(W[s * 3 + 3] - W[s * 3], W[s * 3 + 4] - W[s * 3 + 1], W[s * 3 + 5] - W[s * 3 + 2]);
      cnt += Math.max(1, Math.ceil(ln / 0.010));
    }
    cnt += 1;
    ensure(cnt);
    let k = 0, acc = 0;
    for (let s = 0; s < n - 1; s++) {
      const ax = W[s * 3], ay = W[s * 3 + 1], az = W[s * 3 + 2];
      const dx = W[s * 3 + 3] - ax, dy = W[s * 3 + 4] - ay, dz = W[s * 3 + 5] - az;
      const ln = Math.hypot(dx, dy, dz);
      const kk = Math.max(1, Math.ceil(ln / 0.010));
      for (let t = 0; t < kk; t++) {
        const f = t / kk;
        S.P[k * 3] = ax + dx * f; S.P[k * 3 + 1] = ay + dy * f; S.P[k * 3 + 2] = az + dz * f;
        S.Sa[k] = acc + ln * f; k++;
      }
      acc += ln;
    }
    S.P[k * 3] = W[(n - 1) * 3]; S.P[k * 3 + 1] = W[(n - 1) * 3 + 1]; S.P[k * 3 + 2] = W[(n - 1) * 3 + 2];
    S.Sa[k] = acc; k++;
    const N = k;
    // 12 Jacobi smoothing passes, ends fixed
    let Pa = S.P, Pb = S.Q;
    for (let it = 0; it < 12; it++) {
      Pb[0] = Pa[0]; Pb[1] = Pa[1]; Pb[2] = Pa[2];
      for (let i = 1; i < N - 1; i++)
        for (let c = 0; c < 3; c++) Pb[i * 3 + c] = 0.5 * Pa[i * 3 + c] + 0.25 * Pa[(i - 1) * 3 + c] + 0.25 * Pa[(i + 1) * 3 + c];
      Pb[(N - 1) * 3] = Pa[(N - 1) * 3]; Pb[(N - 1) * 3 + 1] = Pa[(N - 1) * 3 + 1]; Pb[(N - 1) * 3 + 2] = Pa[(N - 1) * 3 + 2];
      const t = Pa; Pa = Pb; Pb = t;
    }
    const Pc = Pa;
    // fusiform spindle radius and the fibre / tendon colour band (both on the original arc length)
    const L = S.Sa[N - 1];
    const band = Math.max(hi - lo, 1e-6);
    const sk = Math.min(Math.max(skew, 0.15), 0.85);
    const cpk = lo + sk * band;
    const tw = Math.min(Math.max(0.04 * band, 0.003), 0.010);
    for (let i = 0; i < N; i++) {
      const s = S.Sa[i];
      const prox = cpk > 1e-9 ? smoother(s / cpk) : 1;
      const dist = (L - cpk) > 1e-9 ? smoother((L - s) / (L - cpk)) : 1;
      S.R[i] = tr + (br - tr) * (prox * dist);
      const w = sstep(lo - tw, lo + tw, s) * (1 - sstep(hi - tw, hi + tw, s));
      for (let c = 0; c < 3; c++) S.C[i * 3 + c] = TENDON[c] + (bc[c] - TENDON[c]) * w;
    }
    // tangents (central differences) and the parallel-transported normal
    for (let i = 0; i < N; i++) {
      const i0 = i === 0 ? 0 : (i === N - 1 ? N - 2 : i - 1);
      const i1 = i === 0 ? 1 : (i === N - 1 ? N - 1 : i + 1);
      const tx = Pc[i1 * 3] - Pc[i0 * 3], ty = Pc[i1 * 3 + 1] - Pc[i0 * 3 + 1], tz = Pc[i1 * 3 + 2] - Pc[i0 * 3 + 2];
      const l = Math.hypot(tx, ty, tz) + 1e-12;
      S.T[i * 3] = tx / l; S.T[i * 3 + 1] = ty / l; S.T[i * 3 + 2] = tz / l;
    }
    {
      const T0x = S.T[0], T0y = S.T[1], T0z = S.T[2];
      const ref = Math.abs(T0z) < 0.9 ? [0, 0, 1] : [1, 0, 0];
      const d = ref[0] * T0x + ref[1] * T0y + ref[2] * T0z;
      let nx = ref[0] - T0x * d, ny = ref[1] - T0y * d, nz = ref[2] - T0z * d;
      const l = Math.hypot(nx, ny, nz) + 1e-12;
      let px = nx / l, py = ny / l, pz = nz / l;
      S.N[0] = px; S.N[1] = py; S.N[2] = pz;
      for (let i = 1; i < N; i++) {
        const ax = S.T[i * 3 - 3], ay = S.T[i * 3 - 2], az = S.T[i * 3 - 1];
        const bx = S.T[i * 3], by = S.T[i * 3 + 1], bz = S.T[i * 3 + 2];
        let vx = ay * bz - az * by, vy = az * bx - ax * bz, vz = ax * by - ay * bx;
        const s = Math.sqrt(vx * vx + vy * vy + vz * vz);
        const c = ax * bx + ay * by + az * bz;
        let qx, qy, qz;
        if (s < 1e-9) { qx = px; qy = py; qz = pz; } else {
          vx /= s; vy /= s; vz /= s;
          const kx = vy * pz - vz * py, ky = vz * px - vx * pz, kz = vx * py - vy * px;
          const vdp = (vx * px + vy * py + vz * pz) * (1 - c);
          qx = px * c + kx * s + vx * vdp; qy = py * c + ky * s + vy * vdp; qz = pz * c + kz * s + vz * vdp;
        }
        const dd = qx * bx + qy * by + qz * bz;
        qx -= bx * dd; qy -= by * dd; qz -= bz * dd;
        const inv = 1 / (Math.sqrt(qx * qx + qy * qy + qz * qz) + 1e-12);
        px = qx * inv; py = qy * inv; pz = qz * inv;
        S.N[i * 3] = px; S.N[i * 3 + 1] = py; S.N[i * 3 + 2] = pz;
      }
    }
    // radius slope along the smoothed centreline (numpy.gradient, second order inside, first order at the ends)
    S.sp[0] = 1e-9;
    for (let i = 1; i < N; i++)
      S.sp[i] = S.sp[i - 1] + Math.hypot(Pc[i * 3] - Pc[i * 3 - 3], Pc[i * 3 + 1] - Pc[i * 3 - 2], Pc[i * 3 + 2] - Pc[i * 3 - 1]);
    gradient(S.R, S.sp, N, S.g);
    // write
    buf._grow("pts", (buf.n + N) * STRIDE);
    const o = buf.pts;
    for (let i = 0; i < N; i++) {
      const b = (buf.n + i) * STRIDE;
      o[b] = Pc[i * 3]; o[b + 1] = Pc[i * 3 + 1]; o[b + 2] = Pc[i * 3 + 2]; o[b + 3] = S.R[i];
      o[b + 4] = S.C[i * 3]; o[b + 5] = S.C[i * 3 + 1]; o[b + 6] = S.C[i * 3 + 2]; o[b + 7] = S.g[i];
      o[b + 8] = S.T[i * 3]; o[b + 9] = S.T[i * 3 + 1]; o[b + 10] = S.T[i * 3 + 2]; o[b + 11] = i < N - 1 ? 1 : 0;
      o[b + 12] = S.N[i * 3]; o[b + 13] = S.N[i * 3 + 1]; o[b + 14] = S.N[i * 3 + 2]; o[b + 15] = 0;
    }
    buf._grow("caps", (buf.nc + 2) * STRIDE);
    for (const [i, sg] of [[0, -1], [N - 1, 1]]) {
      const src = (buf.n + i) * STRIDE, dst = buf.nc * STRIDE;
      buf.caps.set(o.subarray(src, src + STRIDE), dst);
      buf.caps[dst + 15] = sg;
      buf.nc++;
    }
    buf.n += N;
  }
}

export function gradient(f, x, n, g) {
  if (n === 1) { g[0] = 0; return; }
  g[0] = (f[1] - f[0]) / (x[1] - x[0]);
  g[n - 1] = (f[n - 1] - f[n - 2]) / (x[n - 1] - x[n - 2]);
  for (let i = 1; i < n - 1; i++) {
    const hd = x[i] - x[i - 1], hs = x[i + 1] - x[i];
    g[i] = -hs / (hd * (hd + hs)) * f[i - 1] + (hs - hd) / (hd * hs) * f[i] + hd / (hs * (hd + hs)) * f[i + 1];
  }
}

// ------------------------------------------------------------------------------------------------ clip frames
// A layer file: "DNSV", version, F, nq, M; q float32 (F*nq); activation uint8 (F*M); pad to 2; l_ce / l_mtu uint16 (F*M).
export function parseLayer(buf) {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "DNSV" || dv.getUint32(4, true) !== 1) throw new Error("not a viewer clip file");
  const F = dv.getUint32(8, true), nq = dv.getUint32(12, true), M = dv.getUint32(16, true);
  let off = 20;
  const q = new Float32Array(buf, off, F * nq); off += F * nq * 4;
  const A = new Uint8Array(buf, off, F * M); off += F * M; off += off % 2;
  const ratio = new Uint16Array(buf, off, F * M); off += F * M * 2;
  if (off !== buf.byteLength) throw new Error("clip file size");
  return { F, nq, M, q, A, ratio };
}

// Frame state at fractional frame f: joints linear, the free and ball joints' quaternions slerped, activation and
// fibre share linear (as the paper video's slow-motion resampling).
export function sampleLayer(L, m, f, q, A, ratio, offset) {
  const F = L.F, nq = L.nq, M = L.M;
  const fc = Math.min(Math.max(f, 0), F - 1);
  const i0 = Math.min(Math.floor(fc), F - 2), w = fc - i0;
  const qa = i0 * nq, qb = qa + nq;
  for (let k = 0; k < nq; k++) q[k] = L.q[qa + k] * (1 - w) + L.q[qb + k] * w;
  for (const s of m.quatSlots) slerp(L.q, qa + s, L.q, qb + s, w, q, s);
  if (offset) { q[0] += offset[0]; q[1] += offset[1]; }
  const ma = i0 * M, mb = ma + M;
  for (let k = 0; k < M; k++) {
    A[k] = (L.A[ma + k] * (1 - w) + L.A[mb + k] * w) / 255;
    ratio[k] = (L.ratio[ma + k] * (1 - w) + L.ratio[mb + k] * w) / 65535;
  }
}

function slerp(a, ai, b, bi, w, o, oi) {
  let d = a[ai] * b[bi] + a[ai + 1] * b[bi + 1] + a[ai + 2] * b[bi + 2] + a[ai + 3] * b[bi + 3];
  let sg = 1;
  if (d < 0) { d = -d; sg = -1; }
  let ka, kb;
  if (d > 0.9995) { ka = 1 - w; kb = w * sg; } else {
    const th = Math.acos(Math.min(d, 1)), s = Math.sin(th);
    ka = Math.sin((1 - w) * th) / s; kb = Math.sin(w * th) / s * sg;
  }
  let n = 0;
  for (let c = 0; c < 4; c++) { o[oi + c] = ka * a[ai + c] + kb * b[bi + c]; n += o[oi + c] * o[oi + c]; }
  n = Math.sqrt(n);
  for (let c = 0; c < 4; c++) o[oi + c] /= n;
}
