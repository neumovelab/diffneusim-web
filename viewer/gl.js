// WebGL2 port of the paper renderer's look, as the film renders it: a fixed world key light, a shadow map with 3x3
// PCF, bones lit with a view fill and darkened edges, muscles as fusiform swept tubes on the muscle shader, the paper
// floor with its grid and fade, and the depth crease and vignette after the frame.
import { STRIDE } from "./kin.js";

export const BG = [0.985, 0.985, 0.985];
export const KEY = norm3([-0.45, -0.55, 0.80]);              // direction to the key light, fixed in the world
const BONE = [0.85, 0.79, 0.68];
const GROUND = [3, 3, 3];
const SHADOW = 2048;
const SEG = 14;

export function norm3(v) { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; }

// ------------------------------------------------------------------------------------------------ matrices (row-major, as numpy)
export function mul4(a, b) {
  const o = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    let s = 0; for (let k = 0; k < 4; k++) s += a[r * 4 + k] * b[k * 4 + c]; o[r * 4 + c] = s;
  }
  return o;
}
export function perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy * Math.PI / 360), m = new Float64Array(16);
  m[0] = f / aspect; m[5] = f; m[10] = (far + near) / (near - far); m[11] = 2 * far * near / (near - far); m[14] = -1;
  return m;
}
export function ortho(l, r, b, t, n, f) {
  const m = new Float64Array(16);
  m[0] = 2 / (r - l); m[5] = 2 / (t - b); m[10] = -2 / (f - n);
  m[3] = -(r + l) / (r - l); m[7] = -(t + b) / (t - b); m[11] = -(f + n) / (f - n); m[15] = 1;
  return m;
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export function lookAt(eye, tgt, up) {
  let f = [tgt[0] - eye[0], tgt[1] - eye[1], tgt[2] - eye[2]];
  let l = Math.hypot(...f) + 1e-9; f = f.map((x) => x / l);
  let s = cross(f, up); l = Math.hypot(...s) + 1e-9; s = s.map((x) => x / l);
  const u = cross(s, f), m = new Float64Array(16);
  m[0] = s[0]; m[1] = s[1]; m[2] = s[2]; m[3] = -dot(s, eye);
  m[4] = u[0]; m[5] = u[1]; m[6] = u[2]; m[7] = -dot(u, eye);
  m[8] = -f[0]; m[9] = -f[1]; m[10] = -f[2]; m[11] = dot(f, eye); m[15] = 1;
  return m;
}
export function xform(m, p) {
  return [0, 1, 2, 3].map((r) => m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3]);
}
function glMat(m) { const o = new Float32Array(16); for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[c * 4 + r] = m[r * 4 + c]; return o; }

// TRS model matrix (column scale), quaternion w x y z not renormalised (as meshes.trs)
export function trs(p, q, s, o) {
  const [w, x, y, z] = q;
  const R = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
  for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) o[c * 4 + r] = R[r * 3 + c] * s[c]; o[12 + r] = p[r]; }
  o[3] = 0; o[7] = 0; o[11] = 0; o[15] = 1;
}

// ------------------------------------------------------------------------------------------------ shaders
const TONEMAP = (sat) => `vec3 tonemap(vec3 c) { c = 1.0 - exp(-c * 1.35); float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  return clamp(mix(vec3(l), c, ${sat}), 0.0, 1.0); }`;

const LIT_VS = `#version 300 es
precision highp float;
uniform mat4 u_vp, u_model, u_light_vp;
uniform vec3 u_lo, u_ext;
in vec3 a_pos;
out vec3 v_world; out vec4 v_light;
void main() {
  vec4 w = u_model * vec4(u_lo + a_pos * u_ext, 1.0);
  v_world = w.xyz; v_light = u_light_vp * w; gl_Position = u_vp * w;
}`;

const LIT_FS = `#version 300 es
precision highp float;
precision highp sampler2DShadow;
uniform vec3 u_light_dir, u_color, u_eye, u_bg;
uniform float u_ambient, u_spec, u_shadow_texel;
uniform int u_ground;
uniform vec2 u_fade_c;
uniform sampler2DShadow u_shadow;
in vec3 v_world; in vec4 v_light;
out vec4 o;
${TONEMAP("1.10")}
float shadow_factor(vec3 N, vec3 L) {
  vec3 p = v_light.xyz / v_light.w; p = p * 0.5 + 0.5;
  if (p.z > 1.0 || p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) return 1.0;
  float bias = mix(0.0018, 0.0004, max(dot(N, L), 0.0));
  float lit = 0.0;
  for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy)
    lit += texture(u_shadow, vec3(p.xy + vec2(dx, dy) * u_shadow_texel, p.z - bias));
  return lit / 9.0;
}
void main() {
  vec3 N = u_ground == 1 ? vec3(0.0, 0.0, 1.0) : normalize(cross(dFdx(v_world), dFdy(v_world)));   // flat facets
  vec3 L = normalize(u_light_dir), V = normalize(u_eye - v_world);
  float diff = max(dot(N, L), 0.0);
  float vis = shadow_factor(N, L);
  float hemi = 0.5 + 0.5 * N.z;
  vec3 ambTint = mix(vec3(0.62, 0.55, 0.50), vec3(0.80, 0.86, 1.02), hemi);
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 40.0) * u_spec * vis;
  float body = step(0.01, u_spec);
  vec3 amb = mix(vec3(0.82), mix(ambTint, vec3(1.0), 0.75), body);
  float fill = body * 0.50 * (0.25 + 0.75 * max(dot(N, V), 0.0));
  vec3 col = u_color * (amb * u_ambient + (1.0 - u_ambient) * diff * vis + fill) + vec3(spec);
  col *= 1.0 - body * 0.45 * pow(1.0 - max(dot(N, V), 0.0), 1.8);
  if (u_ground == 1) {
    float r = length(v_world.xy - u_fade_c);
    vec2 g = abs(fract(v_world.xy / 0.25 - 0.5) - 0.5) / fwidth(v_world.xy / 0.25);
    float grid = (1.0 - min(min(g.x, g.y), 1.0)) * (1.0 - smoothstep(1.5, 6.0, r));
    col = mix(col, vec3(0.36), 0.5 * grid);
    col = mix(col, u_bg, smoothstep(2.0, 9.5, r));
  }
  o = vec4(tonemap(col), 1.0);
}`;

// one swept-tube segment per instance: point i (a*) to point i+1 (b*), 15 ring vertices at each end
const TUBE_VS = `#version 300 es
precision highp float;
uniform mat4 u_vp;
in vec3 a_tpl;                       // cos, sin, end
in vec4 a0, a1, a2, a3, b0, b1, b2, b3;
out vec3 v_world, v_normal, v_tangent, v_color;
void main() {
  bool e = a_tpl.z > 0.5;
  vec4 p0 = e ? b0 : a0, p1 = e ? b1 : a1, p2 = e ? b2 : a2, p3 = e ? b3 : a3;
  if (a2.w < 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); v_world = vec3(0.0); v_normal = vec3(0.0, 0.0, 1.0); v_tangent = v_normal; v_color = vec3(0.0); return; }
  vec3 P = p0.xyz, T = p2.xyz, W = p3.xyz, B = cross(T, W);
  float R = p0.w, g = p1.w, ca = a_tpl.x, sa = a_tpl.y;
  vec3 pos = P + W * (R * ca) + B * (R * sa);
  vec3 n = cross(W * (-R * sa) + B * (R * ca), T + W * (g * ca) + B * (g * sa));
  v_normal = n / (length(n) + 1e-12);
  v_world = pos; v_tangent = T; v_color = p1.rgb;
  gl_Position = u_vp * vec4(pos, 1.0);
}`;

const CAP_VS = `#version 300 es
precision highp float;
uniform mat4 u_vp;
in vec3 a_tpl;                       // cos, sin, centre
in vec4 a0, a1, a2, a3;
out vec3 v_world, v_normal, v_tangent, v_color;
void main() {
  vec3 P = a0.xyz, T = a2.xyz, W = a3.xyz, B = cross(T, W);
  float R = a0.w, g = a1.w, ca = a_tpl.x, sa = a_tpl.y;
  vec3 pos = P;
  if (a_tpl.z > 0.5) v_normal = T * a3.w;
  else {
    pos = P + W * (R * ca) + B * (R * sa);
    vec3 n = cross(W * (-R * sa) + B * (R * ca), T + W * (g * ca) + B * (g * sa));
    v_normal = n / (length(n) + 1e-12);
  }
  v_world = pos; v_tangent = T; v_color = a1.rgb;
  gl_Position = u_vp * vec4(pos, 1.0);
}`;

const MUSCLE_FS = `#version 300 es
precision highp float;
uniform vec3 u_light_dir, u_eye;
in vec3 v_world, v_normal, v_tangent, v_color;
out vec4 o;
${TONEMAP("1.12")}
void main() {
  vec3 N = normalize(v_normal), L = normalize(u_light_dir), V = normalize(u_eye - v_world), T = normalize(v_tangent);
  float ndl = max(dot(N, L), 0.0);
  vec3 Hh = normalize(L + V);
  float sinTH = sqrt(max(1.0 - dot(T, Hh) * dot(T, Hh), 0.0));
  float sheen = (pow(sinTH, 64.0) * 0.45 + pow(max(dot(N, Hh), 0.0), 28.0) * 0.42) * ndl;
  float fres = pow(1.0 - max(dot(N, V), 0.0), 3.5);
  vec3 amb = vec3(mix(0.40, 0.48, 0.5 + 0.5 * N.z));
  vec3 col = v_color * (amb + 0.80 * clamp((dot(N, L) + 0.2) / 1.2, 0.0, 1.0) + 0.15 * max(dot(N, V), 0.0) + 0.30 * fres) + vec3(sheen);
  o = vec4(tonemap(col), 1.0);
}`;

const MASK_FS = `#version 300 es
precision highp float;
uniform float u_mask;
out vec4 o;
void main() { o = vec4(u_mask, 0.0, 0.0, 1.0); }`;

const QUAD_VS = `#version 300 es
in vec2 a_xy;
void main() { gl_Position = vec4(a_xy, 0.0, 1.0); }`;

// depth -> distance in front of the eye, capped behind the body (diffneusim.viz.renderer._paper_crease)
const LIN_FS = `#version 300 es
precision highp float;
uniform highp sampler2D u_depth;
uniform float u_p22, u_p23, u_lim;
out vec4 o;
void main() {
  float d = texelFetch(u_depth, ivec2(gl_FragCoord.xy), 0).r;
  float z = u_p23 / (u_p22 + (2.0 * d - 1.0));
  o = vec4(min(z, u_lim), 0.0, 0.0, 1.0);
}`;

const BOX_FS = `#version 300 es
precision highp float;
uniform highp sampler2D u_src;
uniform ivec2 u_dir;
uniform int u_r;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy), mx = textureSize(u_src, 0) - 1;
  float s = 0.0;
  for (int k = -64; k <= 64; k++) {
    if (k < -u_r || k > u_r) continue;
    s += texelFetch(u_src, clamp(p + u_dir * k, ivec2(0), mx), 0).r;
  }
  o = vec4(s / float(2 * u_r + 1), 0.0, 0.0, 1.0);
}`;

const SHADE_FS = `#version 300 es
precision highp float;
uniform highp sampler2D u_z, u_b1, u_b2;
uniform float u_lim, u_crease;
out vec4 o;
float occ(float d) { return clamp(d / 0.03, 0.0, 1.0) * clamp((0.30 - d) / 0.15, 0.0, 1.0); }
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float z = texelFetch(u_z, p, 0).r;
  float oc = 0.6 * occ(z - texelFetch(u_b1, p, 0).r) + 0.4 * occ(z - texelFetch(u_b2, p, 0).r);
  o = vec4(1.0 - u_crease * oc * (z < u_lim ? 1.0 : 0.0), 0.0, 0.0, 1.0);
}`;

const COMP_FS = `#version 300 es
precision highp float;
uniform sampler2D u_color;
uniform highp sampler2D u_shade;
uniform sampler2D u_mask;
uniform vec4 u_tint;
uniform vec2 u_size;
out vec4 o;
void main() {
  vec2 uv = gl_FragCoord.xy / u_size;
  // the shade map's 3x3 box (clamped), read at this pixel's place in it
  ivec2 sz = textureSize(u_shade, 0), q = ivec2(uv * vec2(sz)), mx = sz - 1;
  float s = 0.0;
  for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) s += texelFetch(u_shade, clamp(q + ivec2(dx, dy), ivec2(0), mx), 0).r;
  s /= 9.0;
  vec3 c = texelFetch(u_color, ivec2(gl_FragCoord.xy), 0).rgb * s;
  if (u_tint.a > 0.0) {
    // the picture as lit through the tint colour, where a tinted body is nearest, dilated by one texel (the
    // translucent fringe of the bellies), as the paper video's renderer tints the rigid-tendon body
    float on = 0.0;
    for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) on = max(on, texelFetch(u_mask, clamp(q + ivec2(dx, dy), ivec2(0), mx), 0).r);
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722)), n = dot(u_tint.rgb, vec3(0.2126, 0.7152, 0.0722));
    c = mix(c, clamp(l * u_tint.rgb / max(n, 1e-3), 0.0, 1.0), on * u_tint.a);
  }
  float x = uv.x * 2.0 - 1.0, y = 1.0 - uv.y * 2.0;
  float v = 1.0 - 0.055 * max(x * x * 0.6 + y * y * 0.9 - 0.25, 0.0);
  o = vec4(c * v, 1.0);
}`;

function compile(gl, vs, fs, attribs) {
  const p = gl.createProgram();
  for (const [src, type] of [[vs, gl.VERTEX_SHADER], [fs, gl.FRAGMENT_SHADER]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`shader: ${gl.getShaderInfoLog(s)}`);
    gl.attachShader(p, s);
  }
  attribs.forEach((a, i) => gl.bindAttribLocation(p, i, a));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`program: ${gl.getProgramInfoLog(p)}`);
  const u = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) { const name = gl.getActiveUniform(p, i).name; u[name] = gl.getUniformLocation(p, name); }
  return { p, u };
}

// ------------------------------------------------------------------------------------------------ renderer
export class Renderer {
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, depth: false, stencil: false, premultipliedAlpha: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("This viewer needs WebGL 2.");
    if (!gl.getExtension("EXT_color_buffer_float")) throw new Error("This viewer needs WebGL 2 float render targets.");
    this.gl = gl; this.canvas = canvas;
    const TUBE_ATTR = ["a_tpl", "a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"];
    this.lit = compile(gl, LIT_VS, LIT_FS, ["a_pos"]);
    this.litDepth = compile(gl, LIT_VS, MASK_FS, ["a_pos"]);
    this.tube = compile(gl, TUBE_VS, MUSCLE_FS, TUBE_ATTR);
    this.tubeDepth = compile(gl, TUBE_VS, MASK_FS, TUBE_ATTR);
    this.cap = compile(gl, CAP_VS, MUSCLE_FS, TUBE_ATTR.slice(0, 5));
    this.capDepth = compile(gl, CAP_VS, MASK_FS, TUBE_ATTR.slice(0, 5));
    this.linP = compile(gl, QUAD_VS, LIN_FS, ["a_xy"]);
    this.boxP = compile(gl, QUAD_VS, BOX_FS, ["a_xy"]);
    this.shadeP = compile(gl, QUAD_VS, SHADE_FS, ["a_xy"]);
    this.compP = compile(gl, QUAD_VS, COMP_FS, ["a_xy"]);
    this.samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
    // static geometry: the full-screen triangle, the ground quad, the tube and cap templates
    this.quadVao = this._vao([[new Float32Array([-1, -1, 3, -1, -1, 3]), 2]]);
    const H = 200;
    this.groundVao = this._vao([[new Float32Array([-H, -H, 0, H, -H, 0, H, H, 0, -H, -H, 0, H, H, 0, -H, H, 0]), 3]]);
    const tpl = [], idx = [];
    for (const e of [0, 1]) for (let j = 0; j <= SEG; j++) { const th = 2 * Math.PI * j / SEG; tpl.push(Math.cos(th), Math.sin(th), e); }
    for (let j = 0; j < SEG; j++) { const a = j, b = SEG + 1 + j; idx.push(a, b, a + 1, a + 1, b, b + 1); }
    const ctpl = [0, 0, 1], cidx = [];
    for (let j = 0; j <= SEG; j++) { const th = 2 * Math.PI * j / SEG; ctpl.push(Math.cos(th), Math.sin(th), 0); }
    for (let j = 0; j < SEG; j++) cidx.push(0, j + 2, j + 1);
    this.tubeTpl = this._buf(new Float32Array(tpl)); this.tubeIdx = this._buf(new Uint16Array(idx), gl.ELEMENT_ARRAY_BUFFER); this.tubeN = idx.length;
    this.capTpl = this._buf(new Float32Array(ctpl)); this.capIdx = this._buf(new Uint16Array(cidx), gl.ELEMENT_ARRAY_BUFFER); this.capN = cidx.length;
    // shadow map
    this.shadowTex = this._depthTex(SHADOW, SHADOW, true);
    this.shadowFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.size = [0, 0]; this.creaseSize = [0, 0];
    this.layers = new Map();
  }

  _buf(data, target = this.gl.ARRAY_BUFFER, usage = this.gl.STATIC_DRAW) {
    const gl = this.gl, b = gl.createBuffer();
    gl.bindBuffer(target, b); gl.bufferData(target, data, usage);
    return b;
  }
  _vao(attrs) {
    const gl = this.gl, v = gl.createVertexArray();
    gl.bindVertexArray(v);
    attrs.forEach(([data, n], i) => { gl.bindBuffer(gl.ARRAY_BUFFER, this._buf(data)); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 0, 0); });
    gl.bindVertexArray(null);
    return v;
  }
  _depthTex(w, h, compare) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, w, h);
    const f = compare ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, f); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, f);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (compare) { gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL); }
    return t;
  }
  _colorTex(w, h, fmt) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, w, h);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }
  _fbo(color, depth) {
    const gl = this.gl, f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    if (color) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, color, 0);
    if (depth) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depth, 0);
    const st = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (st !== gl.FRAMEBUFFER_COMPLETE) throw new Error(`framebuffer ${st}`);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return f;
  }

  // the bone meshes: uint16 positions normalised into each mesh's box, uint16 indices
  setMeshes(index, buf) {
    const gl = this.gl;
    const vb = this._buf(new Uint8Array(buf, 0, index.index_offset));
    const ib = this._buf(new Uint8Array(buf, index.index_offset), gl.ELEMENT_ARRAY_BUFFER);
    this.meshes = {};
    for (const m of index.meshes) {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vb);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, true, 6, m.v * 6);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
      gl.bindVertexArray(null);
      this.meshes[m.name] = { vao, n: m.ni, off: m.i * 2, lo: m.lo, ext: m.ext };
    }
  }

  // per body on stage: its muscle point and cap buffers and their vertex arrays
  layer(key) {
    if (this.layers.has(key)) return this.layers.get(key);
    const gl = this.gl;
    const L = { pts: gl.createBuffer(), caps: gl.createBuffer(), ptsCap: 0, capsCap: 0 };
    const mk = (tpl, idx, src, two) => {
      const v = gl.createVertexArray();
      gl.bindVertexArray(v);
      gl.bindBuffer(gl.ARRAY_BUFFER, tpl);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, src);
      for (let k = 0; k < (two ? 8 : 4); k++) {
        gl.enableVertexAttribArray(1 + k);
        gl.vertexAttribPointer(1 + k, 4, gl.FLOAT, false, STRIDE * 4, k * 16);
        gl.vertexAttribDivisor(1 + k, 1);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idx);
      gl.bindVertexArray(null);
      return v;
    };
    L.tubeVao = mk(this.tubeTpl, this.tubeIdx, L.pts, true);
    L.capVao = mk(this.capTpl, this.capIdx, L.caps, false);
    this.layers.set(key, L);
    return L;
  }
  upload(L, mb) {
    const gl = this.gl;
    for (const [name, arr, n] of [["pts", mb.pts, mb.n], ["caps", mb.caps, mb.nc]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, L[name]);
      const bytes = n * STRIDE * 4;
      if (L[name + "Cap"] < bytes) { L[name + "Cap"] = Math.ceil(bytes * 1.25); gl.bufferData(gl.ARRAY_BUFFER, L[name + "Cap"], gl.DYNAMIC_DRAW); }
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, arr, 0, n * STRIDE);
    }
    L.n = mb.n; L.nc = mb.nc;
  }

  resize(w, h, creaseH) {
    const gl = this.gl;
    if (this.size[0] !== w || this.size[1] !== h) {
      this.size = [w, h];
      for (const k of ["msColor", "msDepth"]) if (this[k]) gl.deleteRenderbuffer(this[k]);
      this.msColor = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, this.msColor);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, this.samples, gl.RGBA8, w, h);
      this.msDepth = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, this.msDepth);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, this.samples, gl.DEPTH_COMPONENT24, w, h);
      this.msFbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, this.msFbo);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, this.msColor);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.msDepth);
      this.resolveTex = this._colorTex(w, h, gl.RGBA8);
      this.resolveFbo = this._fbo(this.resolveTex, null);
    }
    const ch = Math.min(h, creaseH), cw = Math.max(1, Math.round(w * ch / h));
    if (this.creaseSize[0] !== cw || this.creaseSize[1] !== ch) {
      this.creaseSize = [cw, ch];
      this.zDepth = this._depthTex(cw, ch, false);
      this.zMask = this._colorTex(cw, ch, gl.RGBA8);
      this.zFbo = this._fbo(this.zMask, this.zDepth);
      this.ct = [0, 1, 2, 3, 4].map(() => this._colorTex(cw, ch, gl.R32F));
      this.cf = this.ct.map((t) => this._fbo(t, null));
    }
  }

  // scene: { bodies: [{ geoms: [{ mesh, model (Float32Array 16, column-major) }], layer, tint }], lightVP, eye, view, proj, fadeC, lim }
  render(sc) {
    const gl = this.gl, [w, h] = this.size, [cw, ch] = this.creaseSize;
    const vp = glMat(mul4(sc.proj, sc.view)), lvp = glMat(sc.lightVP);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.disable(gl.BLEND);
    // 1. shadow map: bones from the light, back faces culled
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.viewport(0, 0, SHADOW, SHADOW);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK);
    this._bones(this.litDepth, sc, lvp);
    gl.disable(gl.CULL_FACE);
    // 2. the lit picture, 4x MSAA
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.msFbo);
    gl.viewport(0, 0, w, h);
    gl.clearColor(BG[0], BG[1], BG[2], 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const L = this.lit;
    gl.useProgram(L.p);
    gl.uniformMatrix4fv(L.u.u_light_vp, false, lvp);
    gl.uniform3fv(L.u.u_light_dir, KEY); gl.uniform3fv(L.u.u_eye, sc.eye); gl.uniform3f(L.u.u_bg, GROUND[0], GROUND[1], GROUND[2]);
    gl.uniform2fv(L.u.u_fade_c, sc.fadeC);
    gl.uniform1f(L.u.u_shadow_texel, 1 / SHADOW);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.shadowTex); gl.uniform1i(L.u.u_shadow, 0);
    // ground: a lit receiver with the grid
    gl.uniformMatrix4fv(L.u.u_vp, false, vp);
    gl.uniformMatrix4fv(L.u.u_model, false, IDENT);
    gl.uniform3f(L.u.u_lo, 0, 0, 0); gl.uniform3f(L.u.u_ext, 1, 1, 1);
    gl.uniform3fv(L.u.u_color, GROUND); gl.uniform1f(L.u.u_ambient, 0.62); gl.uniform1f(L.u.u_spec, 0);
    gl.uniform1i(L.u.u_ground, 1);
    gl.bindVertexArray(this.groundVao); gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.uniform1i(L.u.u_ground, 0); gl.uniform1f(L.u.u_ambient, 0.32); gl.uniform1f(L.u.u_spec, 0.25);
    gl.uniform3fv(L.u.u_color, BONE);
    this._bones(L, sc, vp, true);
    this._muscles(this.tube, this.cap, sc, vp, true);
    // 3. resolve, then the body's eye depth for the crease (no floor)
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.msFbo); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.resolveFbo);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.zFbo);
    gl.viewport(0, 0, cw, ch);
    gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    this._bones(this.litDepth, sc, vp);
    this._muscles(this.tubeDepth, this.capDepth, sc, vp, false);
    // 4. crease: depth unsharp masking at two radii (box of a box, clamped edges)
    gl.disable(gl.DEPTH_TEST);
    gl.bindVertexArray(this.quadVao);
    const pass = (prog, fbo, set) => { gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.useProgram(prog.p); set(prog.u); gl.drawArrays(gl.TRIANGLES, 0, 3); };
    const tex = (u, unit, t) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(u, unit); };
    pass(this.linP, this.cf[0], (u) => { tex(u.u_depth, 0, this.zDepth); gl.uniform1f(u.u_p22, sc.proj[10]); gl.uniform1f(u.u_p23, sc.proj[11]); gl.uniform1f(u.u_lim, sc.lim); });
    const blur = (r, out) => {
      let src = 0;
      const seq = [[1, 0, 3], [0, 1, 4], [1, 0, 3], [0, 1, out]];
      for (const [dx, dy, dst] of seq) { pass(this.boxP, this.cf[dst], (u) => { tex(u.u_src, 0, this.ct[src]); gl.uniform2i(u.u_dir, dx, dy); gl.uniform1i(u.u_r, r); }); src = dst; }
    };
    blur(Math.max(1, Math.round(0.006 * ch)), 1);
    blur(Math.max(1, Math.round(0.018 * ch)), 2);
    pass(this.shadeP, this.cf[3], (u) => { tex(u.u_z, 0, this.ct[0]); tex(u.u_b1, 1, this.ct[1]); tex(u.u_b2, 2, this.ct[2]); gl.uniform1f(u.u_lim, sc.lim); gl.uniform1f(u.u_crease, 0.55); });
    // 5. composite: picture x crease x vignette
    gl.viewport(0, 0, w, h);
    const tints = sc.bodies.filter((b) => b.tint).map((b) => b.tint);
    if (tints.some((t) => t.join() !== tints[0].join())) throw new Error("one tint per scene");
    const tint = tints[0] || [0, 0, 0, 0];
    pass(this.compP, null, (u) => { tex(u.u_color, 0, this.resolveTex); tex(u.u_shade, 1, this.ct[3]); tex(u.u_mask, 2, this.zMask);
      gl.uniform4f(u.u_tint, tint[0], tint[1], tint[2], tint[3]); gl.uniform2f(u.u_size, w, h); });
    gl.bindVertexArray(null);
  }

  _bones(prog, sc, vp, lit = false) {
    const gl = this.gl;
    gl.useProgram(prog.p);
    gl.uniformMatrix4fv(prog.u.u_vp, false, vp);
    for (const b of sc.bodies) {
      if (prog.u.u_mask) gl.uniform1f(prog.u.u_mask, b.tint ? 1 : 0);
      for (const g of b.geoms) {
        const m = this.meshes[g.mesh];
        gl.uniformMatrix4fv(prog.u.u_model, false, g.model);
        gl.uniform3fv(prog.u.u_lo, m.lo); gl.uniform3fv(prog.u.u_ext, m.ext);
        gl.bindVertexArray(m.vao);
        gl.drawElements(gl.TRIANGLES, m.n, gl.UNSIGNED_SHORT, m.off);
      }
    }
  }
  _muscles(tube, cap, sc, vp, lit) {
    const gl = this.gl;
    for (const [prog, isCap] of [[tube, false], [cap, true]]) {
      gl.useProgram(prog.p);
      gl.uniformMatrix4fv(prog.u.u_vp, false, vp);
      if (lit) { gl.uniform3fv(prog.u.u_light_dir, KEY); gl.uniform3fv(prog.u.u_eye, sc.eye); }
      for (const b of sc.bodies) {
        const L = b.layer;
        if (!lit) gl.uniform1f(prog.u.u_mask, b.tint ? 1 : 0);
        if (isCap) { gl.bindVertexArray(L.capVao); gl.drawElementsInstanced(gl.TRIANGLES, this.capN, gl.UNSIGNED_SHORT, 0, L.nc); }
        else { gl.bindVertexArray(L.tubeVao); gl.drawElementsInstanced(gl.TRIANGLES, this.tubeN, gl.UNSIGNED_SHORT, 0, Math.max(0, L.n - 1)); }
      }
    }
  }
}
const IDENT = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

// ------------------------------------------------------------------------------------------------ the key light's camera
// Orthographic, aimed along the key at the casters' box, fitted to its 8 corners in light space (diffneusim.viz.render, Scene._build_light_vp).
export function lightVP(lo, hi) {
  const c = [0, 1, 2].map((i) => 0.5 * (lo[i] + hi[i]));
  const corners = [];
  for (const x of [lo[0], hi[0]]) for (const y of [lo[1], hi[1]]) for (const z of [lo[2], hi[2]]) corners.push([x, y, z]);
  const radius = Math.max(...corners.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]))) + 1e-3;
  const up = Math.abs(KEY[2]) > 0.95 ? [0, 1, 0] : [0, 0, 1];
  const eye = c.map((v, i) => v + KEY[i] * radius * 2);
  const view = lookAt(eye, c, up);
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (const p of corners) { const v = xform(view, p); for (let i = 0; i < 3; i++) { mn[i] = Math.min(mn[i], v[i]); mx[i] = Math.max(mx[i], v[i]); } }
  return mul4(ortho(mn[0], mx[0], mn[1], mx[1], -mx[2] - 0.05, -mn[2] + 0.05), view);
}

// The same light for a body that travels: a box of fixed size that follows it, its window snapped to whole shadow-map
// texels so the shadow edges hold still as it moves.
export function lightVPFollow(lo, hi, size) {
  const up = Math.abs(KEY[2]) > 0.95 ? [0, 1, 0] : [0, 0, 1];
  const view = lookAt(KEY.map((v) => v * 400), [0, 0, 0], up);
  const c = [0, 1, 2].map((i) => 0.5 * (lo[i] + hi[i]));
  const half = size.map((s) => 0.5 * s);
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) {
    const v = xform(view, [c[0] + x * half[0], c[1] + y * half[1], c[2] + z * half[2]]);
    for (let i = 0; i < 3; i++) { mn[i] = Math.min(mn[i], v[i]); mx[i] = Math.max(mx[i], v[i]); }
  }
  for (let i = 0; i < 2; i++) {
    const ext = mx[i] - mn[i], tx = ext / SHADOW;
    mn[i] = Math.floor(mn[i] / tx) * tx; mx[i] = mn[i] + ext;
  }
  return mul4(ortho(mn[0], mx[0], mn[1], mx[1], -mx[2] - 0.05, -mn[2] + 0.05), view);
}
