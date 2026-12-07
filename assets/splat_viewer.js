/* Minimal WebGL2 Gaussian-splat viewer for the offline page (no libraries).
   Data: window.S3D = { meta: {...scene.json + quantization}, b64: base64 of N x 18 bytes } (see tools/pack_scene.py).
   Per splat: u16 x,y,z (over bbox) | u8 log-scale x,y,z | u8 r,g,b,a | 3 bytes rotation | u8 birth, death.
   Rotation: meta.qfmt 'st3' = smallest-three (2-bit index of the largest component + 3 x 7 bits), else legacy x,y,z with w >= 0.
   Cameras use the OpenCV convention (x right, y down, z forward); splats are sorted back to front in a worker and
   blended with premultiplied alpha. Time is a continuous step position p (step i at p = i): a splat born at step b
   fades in over p in [b - 0.5, b] and one that dies at step d fades out over [d - 0.5, d], so playback reads as the
   scene building up while the robot moves. meta.track (the robot's camera at every frame) drives the ego camera
   between steps. Covariances are stored as float16 of (1024 x Sigma) so small variances keep their precision. */
(function () {
  'use strict';
  var COV_SCALE = 1024;
  var VS = [
    '#version 300 es',
    'precision highp float; precision highp int;',
    'uniform highp usampler2D u_tex;',
    'uniform mat4 u_view; uniform vec2 u_focal; uniform vec2 u_vp; uniform float u_p; uniform vec3 u_up; uniform float u_cut;',
    'uniform int u_ne; uniform ivec2 u_er[32]; uniform vec4 u_et[32]; uniform vec3 u_ep[32];',   // moved objects: splat range, move + turn, pivot
    'in vec2 a_pos; in uint a_index;',
    'out vec4 v_col; out vec2 v_pos;',
    'void main() {',
    '  ivec2 tc = ivec2(int((a_index & 1023u) << 1), int(a_index >> 10));',
    '  uvec4 t0 = texelFetch(u_tex, tc, 0); uvec4 t1 = texelFetch(u_tex, tc + ivec2(1, 0), 0);',
    '  float bf = float(t1.w & 255u), df = float((t1.w >> 8) & 255u);',
    '  float w = clamp(2. * (u_p - bf) + 1., 0., 1.) * clamp(2. * (df - u_p), 0., 1.);',
    '  vec3 c = uintBitsToFloat(t0.xyz);',
    '  mat3 Rz = mat3(1.); int ii = int(a_index);',
    '  for (int k = 0; k < 32; k++) { if (k >= u_ne) break; if (ii >= u_er[k].x && ii < u_er[k].y) {',
    '    float sn = sin(u_et[k].w), cs = cos(u_et[k].w); mat3 K = mat3(0., u_up.z, -u_up.y, -u_up.z, 0., u_up.x, u_up.y, -u_up.x, 0.);',
    '    Rz = mat3(1.) + sn * K + (1. - cs) * K * K; c = u_ep[k] + Rz * (c - u_ep[k]) + u_et[k].xyz; break; } }',
    '  if (w <= 0. || dot(c, u_up) > u_cut) { gl_Position = vec4(0., 0., 2., 1.); return; }',
    '  vec4 cam = u_view * vec4(c, 1.);',
    '  if (cam.z < 0.05) { gl_Position = vec4(0., 0., 2., 1.); return; }',
    '  vec2 h1 = unpackHalf2x16(t1.x), h2 = unpackHalf2x16(t1.y), h3 = unpackHalf2x16(t1.z);',
    '  mat3 V = mat3(h1.x, h1.y, h2.x, h1.y, h2.y, h3.x, h2.x, h3.x, h3.y) * (1. / ' + COV_SCALE.toFixed(1) + ');',
    '  V = Rz * V * transpose(Rz);',
    '  float z = cam.z, z2 = z * z;',
    '  mat3 J = mat3(u_focal.x / z, 0., 0., 0., u_focal.y / z, 0., -u_focal.x * cam.x / z2, -u_focal.y * cam.y / z2, 0.);',
    '  mat3 T = J * mat3(u_view);',
    '  mat3 C = T * V * transpose(T);',
    '  float a = C[0][0] + 0.3, b = C[0][1], d = C[1][1] + 0.3;',
    '  float mid = 0.5 * (a + d), rad = length(vec2(0.5 * (a - d), b));',
    '  float l1 = mid + rad, l2 = mid - rad;',
    '  if (l2 < 0.) { gl_Position = vec4(0., 0., 2., 1.); return; }',
    '  vec2 dv = abs(b) < 1e-9 && abs(l1 - a) < 1e-9 ? vec2(1., 0.) : normalize(vec2(b, l1 - a));',
    '  vec2 maj = min(sqrt(2. * l1), 1024.) * dv, mnr = min(sqrt(2. * l2), 1024.) * vec2(dv.y, -dv.x);',
    '  vec2 pc = vec2(u_focal.x * cam.x / z, u_focal.y * cam.y / z);',
    '  vec2 px = pc + a_pos.x * maj + a_pos.y * mnr;',
    '  gl_Position = vec4(px.x / (0.5 * u_vp.x), -px.y / (0.5 * u_vp.y), 0., 1.);',
    '  v_col = vec4((t0.w) & 255u, (t0.w >> 8) & 255u, (t0.w >> 16) & 255u, (t0.w >> 24) & 255u) / 255.;',
    '  v_col.a *= w;',
    '  v_pos = a_pos;',
    '}'].join('\n');
  var FS = [
    '#version 300 es',
    'precision highp float;',
    'in vec4 v_col; in vec2 v_pos; out vec4 o;',
    'void main() {',
    '  float A = -dot(v_pos, v_pos);',
    '  if (A < -4.) discard;',
    '  float B = exp(A) * v_col.a;',
    '  if (B < 1. / 255.) discard;',
    '  o = vec4(B * v_col.rgb, B);',
    '}'].join('\n');
  // depth pre-pass: same splats, NDC depth of the splat centre (near .05, far 500 as LVS), only their opaque cores
  var VSD = VS.replace('gl_Position = vec4(px.x / (0.5 * u_vp.x), -px.y / (0.5 * u_vp.y), 0., 1.);',
    'gl_Position = vec4(px.x / (0.5 * u_vp.x), -px.y / (0.5 * u_vp.y), clamp((z * (500.05 / 499.95) - 50. / 499.95) / z, -.999, .999), 1.);');
  var FSD = FS.replace('if (B < 1. / 255.) discard;\n  o = vec4(B * v_col.rgb, B);', 'if (B < .5) discard;\n  o = vec4(0.);');
  var LVS = [
    '#version 300 es',
    'precision highp float;',
    'uniform mat4 u_view; uniform vec2 u_focal; uniform vec2 u_vp;',
    'in vec3 a_p; in vec4 a_c; out vec4 v_c;',
    'void main() {',
    '  vec4 cam = u_view * vec4(a_p, 1.);',
    '  float n = 0.05, f = 500.;',
    '  gl_Position = vec4(u_focal.x * cam.x / (0.5 * u_vp.x), -u_focal.y * cam.y / (0.5 * u_vp.y), cam.z * (f + n) / (f - n) - 2. * f * n / (f - n), cam.z);',
    '  v_c = a_c;',
    '}'].join('\n');
  var LFS = ['#version 300 es', 'precision highp float;', 'in vec4 v_c; out vec4 o;', 'void main() { o = vec4(v_c.rgb * v_c.a, v_c.a); }'].join('\n');
  // thick anti-aliased lines: one instanced screen-space quad per segment (GL_LINES is 1 px on most platforms), round caps, near-plane
  // clipping in camera space; widths in device pixels (the im3d / instanced-lines recipe)
  var TVS = [
    '#version 300 es',
    'precision highp float;',
    'uniform mat4 u_view; uniform vec2 u_focal; uniform vec2 u_vp; uniform float u_zpull;',
    'in vec2 a_corner; in vec3 a_p0; in vec3 a_p1; in vec4 a_c; in float a_w;',
    'out vec4 v_c; out vec2 v_q; out float v_len; out float v_hw;',
    'vec2 px(vec3 c) { return vec2(u_focal.x * c.x / c.z, -u_focal.y * c.y / c.z); }',
    'void main() {',
    '  vec3 c0 = (u_view * vec4(a_p0, 1.)).xyz, c1 = (u_view * vec4(a_p1, 1.)).xyz; float N = .05;',
    '  if (c0.z < N && c1.z < N) { gl_Position = vec4(0., 0., 2., 1.); return; }',
    '  if (c0.z < N) c0 = mix(c0, c1, (N - c0.z) / (c1.z - c0.z));',
    '  if (c1.z < N) c1 = mix(c1, c0, (N - c1.z) / (c0.z - c1.z));',
    '  vec2 s0 = px(c0), d = px(c1) - s0; float L = length(d);',
    '  vec2 t = L > 1e-4 ? d / L : vec2(1., 0.), n = vec2(-t.y, t.x);',
    '  float hw = .5 * a_w + 1., al = a_corner.x < .5 ? -hw : L + hw;',
    '  float cz = max((a_corner.x < .5 ? c0.z : c1.z) * u_zpull, N);',
    '  gl_Position = vec4((s0 + t * al + n * a_corner.y * hw) / (.5 * u_vp), clamp((cz * (500.05 / 499.95) - 50. / 499.95) / cz, -.999, .999), 1.);',
    '  v_c = a_c; v_q = vec2(al, a_corner.y * hw); v_len = L; v_hw = .5 * a_w;',
    '}'].join('\n');
  var TFS = [
    '#version 300 es',
    'precision highp float;',
    'in vec4 v_c; in vec2 v_q; in float v_len; in float v_hw; out vec4 o;',
    'void main() {',
    '  float a = v_q.x, dist = a < 0. ? length(v_q) : (a > v_len ? length(vec2(a - v_len, v_q.y)) : abs(v_q.y));',
    '  float k = 1. - smoothstep(v_hw - .5, v_hw + .75, dist); if (k <= 0.) discard;',
    '  float al = v_c.a * k; o = vec4(v_c.rgb * al, al);',
    '}'].join('\n');
  // the current robot frame, textured on the camera frustum's image plane
  var IVS = [
    '#version 300 es',
    'precision highp float;',
    'uniform mat4 u_view; uniform vec2 u_focal; uniform vec2 u_vp;',
    'in vec3 a_p; in vec2 a_uv; out vec2 v_uv;',
    'void main() {',
    '  vec4 c = u_view * vec4(a_p, 1.); float n = .05, f = 500.;',
    '  gl_Position = vec4(u_focal.x * c.x / (.5 * u_vp.x), -u_focal.y * c.y / (.5 * u_vp.y), c.z * (f + n) / (f - n) - 2. * f * n / (f - n), c.z);',
    '  v_uv = a_uv;',
    '}'].join('\n');
  var IFS = ['#version 300 es', 'precision highp float;', 'uniform sampler2D u_img; uniform float u_a; in vec2 v_uv; out vec4 o;',
    'void main() { vec3 c = texture(u_img, v_uv).rgb; o = vec4(c * u_a, u_a); }'].join('\n');

  // depth sort, back to front (counting sort on 16-bit keys); self-contained so it can also run in a worker.
  // Keeps splats alive at p or fading in within the next step (birth < p + 1.5, death > p).
  function sorterFactory() {
    var P = null, birth = null, death = null, n = 0, up = [0, 0, 1], mask = null;
    return {
      init: function (d) { P = d.P; birth = d.birth; death = d.death; n = d.n; up = d.up; },
      setMask: function (mk) { mask = mk || null; },
      patch: function (s, a) { P.set(a, 3 * s); },   // new positions for splats s.. (a moved object)   // mask[i] = 1 hides splat i (e.g. every object, to show only the background)
      sort: function (m, p, cut) {
        var depth = new Float32Array(n), vis = new Uint32Array(n), k = 0, lo = Infinity, hi = -Infinity, pb = p + 1.5;
        for (var i = 0; i < n; i++) {
          if (birth[i] >= pb || death[i] <= p) continue;
          if (mask && mask[i]) continue;
          var x = P[3 * i], y = P[3 * i + 1], z = P[3 * i + 2];
          if (x * up[0] + y * up[1] + z * up[2] > cut) continue;
          var d = m[2] * x + m[6] * y + m[10] * z + m[14];
          if (d < 0.05) continue;
          vis[k] = i; depth[k] = d; k++;
          if (d < lo) lo = d; if (d > hi) hi = d;
        }
        var out = new Uint32Array(k);
        if (k) {
          var B = 65536, sc = (B - 1) / Math.max(1e-6, hi - lo), cnt = new Uint32Array(B), key = new Uint16Array(k), j;
          for (j = 0; j < k; j++) { key[j] = Math.floor((depth[j] - lo) * sc); cnt[key[j]]++; }
          var start = new Uint32Array(B), acc = 0;
          for (j = B - 1; j >= 0; j--) { start[j] = acc; acc += cnt[j]; }
          for (j = 0; j < k; j++) out[start[key[j]]++] = vis[j];
        }
        return out;
      }
    };
  }
  var WORKER_SRC = 'var S = (' + sorterFactory.toString() + ')();\n' +
    'self.onmessage = function (e) { var d = e.data; if (d.init) { S.init(d); return; } if (d.setMask) { S.setMask(d.mask); return; } if (d.patch) { S.patch(d.start, d.P); return; } var o = S.sort(d.m, d.p, d.cut); self.postMessage({ idx: o, id: d.id }, [o.buffer]); };';

  function b64bytes(s) {
    var bin = atob(s), n = bin.length, u = new Uint8Array(n);
    for (var i = 0; i < n; i++) u[i] = bin.charCodeAt(i);
    return u;
  }
  var f16 = new Float32Array(1), u32 = new Uint32Array(f16.buffer);
  function half(v) {   // float32 -> float16 bits, with subnormals
    f16[0] = v; var x = u32[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112, mt = x & 0x7fffff;
    if (e <= 0) return e < -10 ? s : s | ((mt | 0x800000) >>> (14 - e));
    if (e >= 31) return s | 0x7c00;
    return s | (e << 10) | (mt >>> 13);
  }
  function decode(S) {
    var m = S.meta, raw = b64bytes(S.b64), n = m.n, Q = 18, st3 = m.qfmt === 'st3', R2 = Math.SQRT1_2;
    var P = new Float32Array(3 * n), RGBA = new Uint32Array(n), COV = new Uint32Array(3 * n), birth = new Uint8Array(n), death = new Uint8Array(n);
    var lo = m.bbox[0], hi = m.bbox[1], sl0 = m.log_scale[0], sl1 = m.log_scale[1], q = [0, 0, 0, 0];
    for (var i = 0; i < n; i++) {
      var o = i * Q;
      P[3 * i] = lo[0] + (hi[0] - lo[0]) * (raw[o] | raw[o + 1] << 8) / 65535;
      P[3 * i + 1] = lo[1] + (hi[1] - lo[1]) * (raw[o + 2] | raw[o + 3] << 8) / 65535;
      P[3 * i + 2] = lo[2] + (hi[2] - lo[2]) * (raw[o + 4] | raw[o + 5] << 8) / 65535;
      var sx = Math.exp(sl0 + (sl1 - sl0) * raw[o + 6] / 255), sy = Math.exp(sl0 + (sl1 - sl0) * raw[o + 7] / 255), sz = Math.exp(sl0 + (sl1 - sl0) * raw[o + 8] / 255);
      RGBA[i] = (raw[o + 9] | raw[o + 10] << 8 | raw[o + 11] << 16 | raw[o + 12] << 24) >>> 0;
      var qw, qx, qy, qz;
      if (st3) {
        var bits = raw[o + 13] | raw[o + 14] << 8 | raw[o + 15] << 16, li = (bits >>> 21) & 3;
        var v0 = (((bits >>> 14) & 127) / 127 * 2 - 1) * R2, v1 = (((bits >>> 7) & 127) / 127 * 2 - 1) * R2, v2 = ((bits & 127) / 127 * 2 - 1) * R2;
        var big = Math.sqrt(Math.max(0, 1 - v0 * v0 - v1 * v1 - v2 * v2)), k = 0, vs = [v0, v1, v2];
        for (var c = 0; c < 4; c++) q[c] = c === li ? big : vs[k++];
        qw = q[0]; qx = q[1]; qy = q[2]; qz = q[3];
      } else {
        qx = (raw[o + 13] - 128) / 127; qy = (raw[o + 14] - 128) / 127; qz = (raw[o + 15] - 128) / 127;
        qw = Math.sqrt(Math.max(0, 1 - qx * qx - qy * qy - qz * qz));
      }
      var qn = Math.hypot(qw, qx, qy, qz) || 1; qw /= qn; qx /= qn; qy /= qn; qz /= qn;
      birth[i] = raw[o + 16]; death[i] = raw[o + 17];
      // Sigma = R S S^T R^T, stored x COV_SCALE as float16
      var r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
      var r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
      var r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);
      var a0 = r00 * sx, a1 = r01 * sy, a2 = r02 * sz, b0 = r10 * sx, b1 = r11 * sy, b2 = r12 * sz, c0 = r20 * sx, c1 = r21 * sy, c2 = r22 * sz;
      var K = COV_SCALE;
      var s11 = K * (a0 * a0 + a1 * a1 + a2 * a2), s12 = K * (a0 * b0 + a1 * b1 + a2 * b2), s13 = K * (a0 * c0 + a1 * c1 + a2 * c2);
      var s22 = K * (b0 * b0 + b1 * b1 + b2 * b2), s23 = K * (b0 * c0 + b1 * c1 + b2 * c2), s33 = K * (c0 * c0 + c1 * c1 + c2 * c2);
      COV[3 * i] = (half(s11) | half(s12) << 16) >>> 0; COV[3 * i + 1] = (half(s13) | half(s22) << 16) >>> 0; COV[3 * i + 2] = (half(s23) | half(s33) << 16) >>> 0;
    }
    return { n: n, P: P, RGBA: RGBA, COV: COV, birth: birth, death: death, meta: m };
  }

  // small vector helpers
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function mul(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function wrap(a) { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; }
  function cr(a, b, c, d, t) {   // Catmull-Rom between b and c
    var t2 = t * t, t3 = t2 * t;
    return 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (3 * b - a - 3 * c + d) * t3);
  }

  function SplatView(canvas, S, opts) {
    opts = opts || {};
    var gl = canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: true, alpha: false, preserveDrawingBuffer: !!opts.preserve });
    if (!gl) throw new Error('WebGL2 is not available');
    var D = decode(S), m = D.meta, self = this, NS = m.ego.length;
    var up = norm(m.up || [0, 0, 1]), floor = m.floor || 0, cutH = m.ceiling_cut || 1.5;
    var e1 = norm(Math.abs(up[0]) < 0.9 ? cross(up, [1, 0, 0]) : cross(up, [0, 1, 0])), e2 = cross(up, e1);
    this.meta = m; this.n = D.n; this.p = 0; this.step = 0; this.mode = 'ego'; this.hl = null;
    function compile(t, s) { var sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh); if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh)); return sh; }
    function program(v, f) { var p = gl.createProgram(); gl.attachShader(p, compile(gl.VERTEX_SHADER, v)); gl.attachShader(p, compile(gl.FRAGMENT_SHADER, f)); gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); return p; }
    var prog = program(VS, FS), lprog = program(LVS, LFS);
    // data texture: 2 texels per splat, 1024 splats per row
    var rows = Math.ceil(D.n / 1024), tex = new Uint32Array(2048 * rows * 4);
    var f32 = new Float32Array(3), fu = new Uint32Array(f32.buffer);
    for (var i = 0; i < D.n; i++) {
      var o = 8 * i; f32[0] = D.P[3 * i]; f32[1] = D.P[3 * i + 1]; f32[2] = D.P[3 * i + 2];
      tex[o] = fu[0]; tex[o + 1] = fu[1]; tex[o + 2] = fu[2]; tex[o + 3] = D.RGBA[i];
      tex[o + 4] = D.COV[3 * i]; tex[o + 5] = D.COV[3 * i + 1]; tex[o + 6] = D.COV[3 * i + 2]; tex[o + 7] = D.birth[i] | (D.death[i] << 8);
    }
    D.RGBA = null; D.COV = null;
    var T = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, T);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, 2048, rows, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    tex = null;
    var vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    var qb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, qb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-2, -2, 2, -2, 2, 2, -2, 2]), gl.STATIC_DRAW);
    var aPos = gl.getAttribLocation(prog, 'a_pos'); gl.enableVertexAttribArray(aPos); gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
    var ib = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, ib);
    var aIdx = gl.getAttribLocation(prog, 'a_index'); gl.enableVertexAttribArray(aIdx); gl.vertexAttribIPointer(aIdx, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(aIdx, 1);
    var eb = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eb); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array([0, 1, 2, 0, 2, 3]), gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    var UN = ['u_tex', 'u_view', 'u_focal', 'u_vp', 'u_p', 'u_up', 'u_cut', 'u_ne', 'u_er', 'u_et', 'u_ep'];
    var U = {}; UN.forEach(function (k) { U[k] = gl.getUniformLocation(prog, k); });
    var dprog = gl.createProgram(), DU = null;   // depth pre-pass (object boxes hidden behind walls); off if it fails to link
    try {
      gl.attachShader(dprog, compile(gl.VERTEX_SHADER, VSD)); gl.attachShader(dprog, compile(gl.FRAGMENT_SHADER, FSD));
      gl.bindAttribLocation(dprog, aPos, 'a_pos'); gl.bindAttribLocation(dprog, aIdx, 'a_index'); gl.linkProgram(dprog);
      if (gl.getProgramParameter(dprog, gl.LINK_STATUS)) { DU = {}; UN.forEach(function (k) { DU[k] = gl.getUniformLocation(dprog, k); }); }
    } catch (e) { DU = null; }
    var LU = {}; ['u_view', 'u_focal', 'u_vp'].forEach(function (k) { LU[k] = gl.getUniformLocation(lprog, k); });
    var lvao = gl.createVertexArray(), lbuf = gl.createBuffer(), lcount = 0;
    gl.bindVertexArray(lvao); gl.bindBuffer(gl.ARRAY_BUFFER, lbuf);
    var lp = gl.getAttribLocation(lprog, 'a_p'), lc = gl.getAttribLocation(lprog, 'a_c');
    gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(lc); gl.vertexAttribPointer(lc, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
    // thick lines: corner quad (4 verts) + per-segment instances [p0 xyz, p1 xyz, rgba, width] (11 floats)
    var tprog = program(TVS, TFS), TU = {}, tvao = gl.createVertexArray(), tcb = gl.createBuffer(), tib = gl.createBuffer();
    ['u_view', 'u_focal', 'u_vp', 'u_zpull'].forEach(function (k) { TU[k] = gl.getUniformLocation(tprog, k); });
    gl.bindVertexArray(tvao);
    gl.bindBuffer(gl.ARRAY_BUFFER, tcb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, -1, 0, 1, 1, -1, 1, 1]), gl.STATIC_DRAW);
    var ta = gl.getAttribLocation(tprog, 'a_corner'); gl.enableVertexAttribArray(ta); gl.vertexAttribPointer(ta, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, tib);
    [['a_p0', 3, 0], ['a_p1', 3, 12], ['a_c', 4, 24], ['a_w', 1, 40]].forEach(function (q) {
      var l = gl.getAttribLocation(tprog, q[0]); gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, q[1], gl.FLOAT, false, 44, q[2]); gl.vertexAttribDivisor(l, 1);
    });
    gl.bindVertexArray(null);
    // textured image plane of the current camera
    var iprog = program(IVS, IFS), IU = {}, ivao = gl.createVertexArray(), ibuf = gl.createBuffer(), itex = gl.createTexture(), hasImg = false;
    ['u_view', 'u_focal', 'u_vp', 'u_img', 'u_a'].forEach(function (k) { IU[k] = gl.getUniformLocation(iprog, k); });
    gl.bindVertexArray(ivao); gl.bindBuffer(gl.ARRAY_BUFFER, ibuf);
    var ip = gl.getAttribLocation(iprog, 'a_p'), iu = gl.getAttribLocation(iprog, 'a_uv');
    gl.enableVertexAttribArray(ip); gl.vertexAttribPointer(ip, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(iu); gl.vertexAttribPointer(iu, 2, gl.FLOAT, false, 20, 12);
    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D, itex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([20, 21, 26, 255]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    var lost = false;
    canvas.addEventListener('webglcontextlost', function (e) { e.preventDefault(); lost = true; if (opts.onLost) opts.onLost(); });

    // sorting (worker with a watchdog, or synchronous fallback)
    var count = 0, sortId = 0, pending = false, again = false, worker = null, sorter = null, watchdog = 0;
    function upload(idx) { gl.bindBuffer(gl.ARRAY_BUFFER, ib); gl.bufferData(gl.ARRAY_BUFFER, idx, gl.DYNAMIC_DRAW); count = idx.length; self.sorted = true; }
    try {
      worker = new Worker(URL.createObjectURL(new Blob([WORKER_SRC], { type: 'text/javascript' })));
      worker.postMessage({ init: 1, P: D.P, birth: D.birth, death: D.death, n: D.n, up: up });
      worker.onmessage = function (e) {
        clearTimeout(watchdog); upload(e.data.idx); pending = false; invalidate();
        if (again) { again = false; requestSort(); }
      };
      worker.onerror = function () { dropWorker(); };
    } catch (err) { worker = null; }
    function dropWorker() { clearTimeout(watchdog); if (worker) { try { worker.terminate(); } catch (e) {} } worker = null; pending = false; requestSort(); }
    var hideMask = null;   // Uint8Array(n) or null: splats left out of the sort (see showOnly)
    function syncSort(mv, cut) {
      if (!sorter) { sorter = sorterFactory(); sorter.init({ P: D.P, birth: D.birth, death: D.death, n: D.n, up: up }); }
      sorter.setMask(hideMask);
      upload(sorter.sort(mv, self.p, cut)); invalidate();
    }

    // cameras: position + yaw/pitch about the world up (the robot's camera has no roll)
    var cam = { pos: [0, 0, 0], yaw: 0, pitch: 0, fov: 60 };
    function basis(yaw, pitch) {
      var cp = Math.cos(pitch), f = norm(add(add(mul(e1, cp * Math.cos(yaw)), mul(e2, cp * Math.sin(yaw))), mul(up, Math.sin(pitch))));
      var r = cross(f, up); r = Math.hypot(r[0], r[1], r[2]) < 1e-9 ? norm(cross(f, e2)) : norm(r);
      return [r, cross(f, r), f];
    }
    function fwdOf(yaw, pitch) { return basis(yaw, pitch)[2]; }
    function yawPitch(f) { return [Math.atan2(dot(f, e2), dot(f, e1)), Math.asin(Math.max(-1, Math.min(1, dot(f, up))))]; }
    var E0 = m.ego[0], egoFov = 2 * Math.atan(0.5 * E0.h / E0.fy) * 180 / Math.PI;
    // the robot's path: one sample per frame (meta.track) or per step; yaw unwrapped so interpolation takes the short way
    var path = (function () {
      var t = m.track, pos = [], yaw = [], pitch = [], fr = [], i, yp, prev = null;
      function push(p, f, frame) { yp = yawPitch(norm(f)); if (prev != null) yp[0] = prev + wrap(yp[0] - prev); prev = yp[0]; pos.push(p); yaw.push(yp[0]); pitch.push(yp[1]); fr.push(frame); }
      if (t && t.pos && t.pos.length >= 6) {
        for (i = 0; i < t.pos.length / 3; i++) push([t.pos[3 * i], t.pos[3 * i + 1], t.pos[3 * i + 2]], [t.fwd[3 * i], t.fwd[3 * i + 1], t.fwd[3 * i + 2]], t.f0 + i);
      } else {
        for (i = 0; i < NS; i++) { var c = m.ego[i].c2w; push([c[3], c[7], c[11]], [c[2], c[6], c[10]], i); }
      }
      // frame position of each step (to map p to the path)
      var sf = m.ego.map(function (e, k) { return t && t.pos && e.frame != null ? e.frame - t.f0 : k; });
      return { pos: pos, yaw: yaw, pitch: pitch, sf: sf, n: pos.length };
    })();
    function pathIndex(p) {   // continuous index into the path for step position p
      var i = Math.max(0, Math.min(NS - 1, Math.floor(p))), u = p - i;
      if (i >= NS - 1) return path.sf[NS - 1];
      return path.sf[i] + u * (path.sf[i + 1] - path.sf[i]);
    }
    function robotPose(p) {
      var x = Math.max(0, Math.min(path.n - 1, pathIndex(p))), k = Math.min(path.n - 2, Math.floor(x)), u = x - k;
      if (path.n < 2) return { pos: path.pos[0].slice(), yaw: path.yaw[0], pitch: path.pitch[0], fov: egoFov };
      var a = Math.max(0, k - 1), b = k, c = k + 1, d = Math.min(path.n - 1, k + 2), P = path.pos;
      return {
        pos: [cr(P[a][0], P[b][0], P[c][0], P[d][0], u), cr(P[a][1], P[b][1], P[c][1], P[d][1], u), cr(P[a][2], P[b][2], P[c][2], P[d][2], u)],
        yaw: cr(path.yaw[a], path.yaw[b], path.yaw[c], path.yaw[d], u),
        pitch: cr(path.pitch[a], path.pitch[b], path.pitch[c], path.pitch[d], u), fov: egoFov
      };
    }
    // ego = the robot's camera plus the viewer's look-around offset (eases back while playing, a moment after a drag)
    var look = { yaw: 0, pitch: 0, at: 0 };
    function egoNow() {
      var r = robotPose(self.p);
      return { pos: r.pos, yaw: r.yaw + look.yaw, pitch: Math.max(-1.55, Math.min(1.55, r.pitch + look.pitch)), fov: r.fov };
    }
    // the house box along the world axes: centre + extents along e1 / e2
    var house = (function () {
      var t = m.top, hb = m.house_bbox || [sub(t.center, [t.extent / 2, t.extent / 2, 0]), add(t.center, [t.extent / 2, t.extent / 2, 0])];
      var lo = hb[0], hi = hb[1], c1 = [Infinity, -Infinity], c2 = [Infinity, -Infinity];
      for (var q = 0; q < 8; q++) {
        var p = [q & 1 ? hi[0] : lo[0], q & 2 ? hi[1] : lo[1], q & 4 ? hi[2] : lo[2]], a1 = dot(p, e1), a2 = dot(p, e2);
        c1[0] = Math.min(c1[0], a1); c1[1] = Math.max(c1[1], a1); c2[0] = Math.min(c2[0], a2); c2[1] = Math.max(c2[1], a2);
      }
      return { d1: c1[1] - c1[0], d2: c2[1] - c2[0], ctr: add(add(mul(e1, 0.5 * (c1[0] + c1[1])), mul(e2, 0.5 * (c2[0] + c2[1]))), mul(up, floor)) };
    })();
    // top-down: fixed orientation (as the floor maps), the house fitted to the canvas; dragging orbits the house
    var orbit = { ctr: house.ctr, dist: 10, yaw: 0, pitch: -Math.PI / 2 + 0.001 };
    function topDist() {
      var fov = 36, tf = Math.tan(fov * Math.PI / 360), asp = Math.max(0.2, canvas.clientWidth / Math.max(1, canvas.clientHeight));
      return Math.max(0.5 * house.d1 / tf, 0.5 * house.d2 / (tf * asp)) * 1.12 + cutH;
    }
    function orbitCam(o) { return { pos: sub(o.ctr, mul(fwdOf(o.yaw, o.pitch), o.dist)), yaw: o.yaw, pitch: o.pitch, fov: 36 }; }
    function topCam() { orbit = { ctr: house.ctr, dist: topDist(), yaw: 0, pitch: -Math.PI / 2 + 0.001 }; return orbitCam(orbit); }
    function viewMatrix(c) {
      var B = basis(c.yaw, c.pitch), r = B[0], d = B[1], f = B[2], p = c.pos;
      return new Float32Array([r[0], d[0], f[0], 0, r[1], d[1], f[1], 0, r[2], d[2], f[2], 0, -dot(r, p), -dot(d, p), -dot(f, p), 1]);
    }
    function cutFor(c) { var h = dot(c.pos, up) - floor; return h > cutH + 0.25 ? floor + cutH : 1e9; }

    // camera moves between modes: blend from where the camera was to the (possibly moving) target
    var trans = null;
    function target() { return self.mode === 'ego' ? egoNow() : self.mode === 'top' ? topCam() : cam; }
    function startTrans(ms) {
      if (!ms) { trans = null; cam = target(); requestSort(); invalidate(); return; }
      trans = { from: { pos: cam.pos.slice(), yaw: cam.yaw, pitch: cam.pitch, fov: cam.fov }, t0: performance.now(), ms: ms };
      loop();
    }
    function stepTrans(now) {
      var u = Math.min(1, (now - trans.t0) / trans.ms), s = u * u * (3 - 2 * u), to = target(), fr = trans.from;
      if (u >= 1) { trans = null; cam = to; } else {
        // lift through the middle of the move when going between the robot's eye level and above the house
        cam = { pos: add(fr.pos, mul(sub(to.pos, fr.pos), s)), yaw: fr.yaw + wrap(to.yaw - fr.yaw) * s, pitch: fr.pitch + (to.pitch - fr.pitch) * s, fov: fr.fov + (to.fov - fr.fov) * s };
      }
      requestSort(); return !!trans;
    }

    // overlay, when not looking through the robot's camera (after the project-page viewers: viser / VGGT / MASt3R-SLAM / Habitat maps):
    //   a floor wedge of its field of view; the path so far as a thick trail coloured by time (old = deep blue and faint, head = cyan) with a
    //   bright head dot; sparse ghost key-frame frustums along the path; the current frustum = translucent sides, the current robot frame on
    //   its image plane, a haloed near-white outline and an up marker. Always: the selected entity's box (thick, haloed).
    var RAMP0 = [0.184, 0.42, 1], RAMP1 = [0.243, 0.902, 1], CORE = [0.918, 0.988, 1], HALO = [0.043, 0.047, 0.063];
    function ramp(u, a) { u = Math.max(0, Math.min(1, u)); return [RAMP0[0] + (RAMP1[0] - RAMP0[0]) * u, RAMP0[1] + (RAMP1[1] - RAMP0[1]) * u, RAMP0[2] + (RAMP1[2] - RAMP0[2]) * u, a]; }
    function halo(a) { return [HALO[0], HALO[1], HALO[2], a]; }
    var ghosts = (function () {   // sparse key frames: a new one after 1.6 m of travel, or 75 degrees of turn once at least 0.8 m away
      var g = [], lp = null, ly = 0;
      for (var i = 0; i < path.n; i++) {
        var pp = path.pos[i], d = lp ? Math.hypot(pp[0] - lp[0], pp[1] - lp[1], pp[2] - lp[2]) : 1e9;
        if (d > 1.6 || (d > 0.8 && Math.abs(path.yaw[i] - ly) > 1.3)) { g.push(i); lp = pp; ly = path.yaw[i]; }
      }
      return g;
    })();
    function frustumCorners(o, B, s) {
      var w = 0.5 * E0.w / E0.fy, h = 0.5 * E0.h / E0.fy, cs = [];
      [[-1, -1], [1, -1], [1, 1], [-1, 1]].forEach(function (q) { cs.push(add(o, mul(add(add(mul(B[0], q[0] * w), mul(B[1], q[1] * h)), B[2]), s))); });
      return cs;
    }
    var OV = { triA: [], segA: [], triB: [], img: null, segB: [], segBox: [] };
    // ---- hover: the object under the mouse, when the camera is close enough (HOVER_MAX m to the box), gets a box and an info card
    // (opts.onHover(hit, mouse)). Boxes per step: the group's info state (the model's node pose: centre, size, yaw) when the scene has
    // it, else the 2nd-98th percentile box of its visible splats; cached per step and visibility mask.
    var EDGES = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    var HOVER_MAX = 6.0, boxCache = { key: null, list: [] }, mouse = null;
    var yx = norm(Math.abs(up[0]) < 0.9 ? sub([1, 0, 0], mul(up, up[0])) : sub([0, 1, 0], mul(up, up[1]))), yy = cross(up, yx);   // node yaw: from world x, in the floor plane
    function obbCorners(c, s, yawDeg) {
      var a = (yawDeg || 0) * Math.PI / 180, ax = add(mul(yx, Math.cos(a)), mul(yy, Math.sin(a))), ay = add(mul(yx, -Math.sin(a)), mul(yy, Math.cos(a))), P = [];
      for (var q = 0; q < 8; q++) P.push(add(add(add(c, mul(ax, (q & 1 ? .5 : -.5) * s[0])), mul(ay, (q & 2 ? .5 : -.5) * s[1])), mul(up, (q & 4 ? .5 : -.5) * s[2])));
      return P;
    }
    function boxesNow() {
      var key = self.step + '|' + editVer + '|' + (self.onlyGroups ? self.onlyGroups.join(',') : '');
      if (boxCache.key === key) return boxCache.list;
      var done = {}, list = [];
      (m.groups || []).forEach(function (g) {
        if (done[g.name] || g.name === 'background' || g.name === 'prenode' || (hideMask && hideMask[g.start])) return;
        done[g.name] = 1;
        var bx = self.groupBox(g.name); if (!bx) return;   // not drawn at this step
        var inf = g.info || null, st = null, P;
        if (inf && inf.states) inf.states.forEach(function (s) { if (self.step >= s.birth && self.step < s.death) st = s; });
        var ed = edits[g.name] || null, c0 = null;
        if (st && st.center && st.size) {   // the node pose; a moved object's box moves with it (splat boxes below already do)
          P = obbCorners(st.center, st.size, st.yaw); c0 = st.center;
          if (ed) { P = P.map(function (p) { return xf(ed, p); }); c0 = xf(ed, c0); }
        }
        else { P = []; for (var q = 0; q < 8; q++) P.push([q & 1 ? bx[1][0] : bx[0][0], q & 2 ? bx[1][1] : bx[0][1], q & 4 ? bx[1][2] : bx[0][2]]); }
        var lo = P[0].slice(), hi = P[0].slice(), c = [0, 0, 0];
        P.forEach(function (p) { for (var a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); c[a] += p[a] / 8; } });
        list.push({ name: g.name, label: g.label || null, kind: g.kind || null, info: inf, state: st, P: P, lo: lo, hi: hi, ctr: c0 || c, edit: ed ? { d: ed.d.slice(), th: ed.th } : null });
      });
      boxCache = { key: key, list: list };
      return list;
    }
    function rayOf(mx, my) {   // the camera ray through a canvas point (CSS px)
      var cw = canvas.clientWidth || 1, ch = canvas.clientHeight || 1, fyc = 0.5 * ch / Math.tan(cam.fov * Math.PI / 360), B = basis(cam.yaw, cam.pitch);
      return { o: cam.pos, d: norm(add(add(B[2], mul(B[0], (mx - 0.5 * cw) / fyc)), mul(B[1], (my - 0.5 * ch) / fyc))) };
    }
    function hitT(b, r) {   // slab test against the box's axis-aligned hull: entry distance, or -1
      var t0 = 0, t1 = 1e9, o = r.o, d = r.d;
      for (var a = 0; a < 3; a++) {
        if (Math.abs(d[a]) < 1e-9) { if (o[a] < b.lo[a] || o[a] > b.hi[a]) return -1; continue; }
        var u = (b.lo[a] - o[a]) / d[a], v = (b.hi[a] - o[a]) / d[a]; if (u > v) { var w = u; u = v; v = w; }
        t0 = Math.max(t0, u); t1 = Math.min(t1, v); if (t0 > t1) return -1;
      }
      return t0;
    }
    function pickAt(mx, my) {
      if (!canvas.clientWidth || !canvas.clientHeight) return null;
      var r = rayOf(mx, my), best = null;
      boxesNow().forEach(function (b) { var t = hitT(b, r); if (t < 0 || t > HOVER_MAX) return; if (!best || t < best.t) best = { t: t, box: b }; });
      return best ? best.box : null;
    }
    function toScreen(p) {   // a world point -> canvas CSS px, or null behind the camera
      var cw = canvas.clientWidth, ch = canvas.clientHeight, fyc = 0.5 * ch / Math.tan(cam.fov * Math.PI / 360), B = basis(cam.yaw, cam.pitch), v = sub(p, cam.pos), z = dot(v, B[2]);
      return z < 0.06 ? null : [0.5 * cw + dot(v, B[0]) / z * fyc, 0.5 * ch + dot(v, B[1]) / z * fyc];
    }
    function planeHit(mx, my, h) {   // where the ray through a canvas point meets the horizontal plane at height h
      var r = rayOf(mx, my), dn = dot(r.d, up); if (Math.abs(dn) < 1e-4) return null;
      var t = (h - dot(r.o, up)) / dn; return t > 0 && t < 60 ? add(r.o, mul(r.d, t)) : null;
    }
    function angleAbout(c, p) { var v = sub(p, c); return Math.atan2(dot(v, yy), dot(v, yx)); }
    // ---- moving objects at one time step: a clicked object is selected (the page pauses), dragged along the floor, and turned
    // about the up axis with a handle on a ring around it. Its splats are rewritten in place (positions and covariances in the
    // data texture rows, positions in the sorter); every edit is undone when time moves on (play, slider), or by resetEdits()
    var edits = {}, editVer = 0, editP = null, sel = null, selA = 0, selRing = null, handleXY = null, SELC = [1, 0.69, 0.18];
    function rotUp(th) {   // rotation by th about the up axis (Rodrigues)
      var c = Math.cos(th), s = Math.sin(th), t = 1 - c, x = up[0], y = up[1], z = up[2];
      return [[c + t * x * x, t * x * y - s * z, t * x * z + s * y], [t * x * y + s * z, c + t * y * y, t * y * z - s * x], [t * x * z - s * y, t * y * z + s * x, c + t * z * z]];
    }
    function xf(e, p) { var R = rotUp(e.th), v = sub(p, e.pv); return add(add(e.pv, [R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2], R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2], R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2]]), e.d); }
    function boxOf(name) { var r = null; if (name) boxesNow().forEach(function (q) { if (q.name === name) r = q; }); return r; }
    function selectable(b) { return !!b && b.kind !== 'human' && b.name !== 'person'; }
    function editOf(name) {   // the edit record of an object: pivot (its box centre now), move, turn, and its original splat rows
      if (edits[name]) return edits[name];
      var b = boxOf(name); if (!b) return null;
      var e = { name: name, pv: b.ctr.slice(), d: [0, 0, 0], th: 0, R: [] };
      (m.groups || []).forEach(function (g) {
        if (g.name !== name || !g.count) return;
        e.R.push({ s: g.start, n: g.count, P: D.P.slice(3 * g.start, 3 * (g.start + g.count)) });
      });
      edits[name] = e; return e;
    }
    // the shader's edit table (u_ne ranges): every splat range of a moved object with its move, turn and pivot
    var EU = { n: 0, er: new Int32Array(64), et: new Float32Array(128), ep: new Float32Array(96) };
    function packEdits() {
      var k = 0;
      for (var nm in edits) {
        var e = edits[nm]; if (!e.th && !e.d[0] && !e.d[1] && !e.d[2]) continue;
        e.R.forEach(function (r) {
          if (k >= 32) return;
          EU.er[2 * k] = r.s; EU.er[2 * k + 1] = r.s + r.n; EU.et.set([e.d[0], e.d[1], e.d[2], e.th], 4 * k); EU.ep.set(e.pv, 3 * k); k++;
        });
      }
      EU.n = k;
    }
    function setEditUniforms(L) { gl.uniform1i(L.u_ne, EU.n); if (EU.n) { gl.uniform2iv(L.u_er, EU.er); gl.uniform4fv(L.u_et, EU.et); gl.uniform3fv(L.u_ep, EU.ep); } }
    function applyEdit(e) {   // the shader moves the splats; the sorter and the boxes get the new positions here
      var R = rotUp(e.th), id = !e.th && !e.d[0] && !e.d[1] && !e.d[2], pv = e.pv, d = e.d;
      var R00 = R[0][0], R01 = R[0][1], R02 = R[0][2], R10 = R[1][0], R11 = R[1][1], R12 = R[1][2], R20 = R[2][0], R21 = R[2][1], R22 = R[2][2];
      e.R.forEach(function (r) {
        for (var j = 0; j < r.n; j++) {
          var i = r.s + j, x = r.P[3 * j], y = r.P[3 * j + 1], z = r.P[3 * j + 2];
          if (id) { D.P[3 * i] = x; D.P[3 * i + 1] = y; D.P[3 * i + 2] = z; continue; }
          var vx = x - pv[0], vy = y - pv[1], vz = z - pv[2];
          D.P[3 * i] = pv[0] + R00 * vx + R01 * vy + R02 * vz + d[0]; D.P[3 * i + 1] = pv[1] + R10 * vx + R11 * vy + R12 * vz + d[1]; D.P[3 * i + 2] = pv[2] + R20 * vx + R21 * vy + R22 * vz + d[2];
        }
        if (worker) worker.postMessage({ patch: 1, start: r.s, P: D.P.slice(3 * r.s, 3 * (r.s + r.n)) });
      });
      packEdits(); editVer++; boxCache.key = null;
      if (self.hl === e.name) self.hlBox = self.groupBox(e.name);
      requestSort(); invalidate();
    }
    function resetEdits() {
      var any = false;
      for (var k in edits) { var e = edits[k]; e.d = [0, 0, 0]; e.th = 0; applyEdit(e); any = true; }
      edits = {}; packEdits(); if (any && opts.onEdit) opts.onEdit(false);
    }
    function select(name) {
      name = name || null; if (name === sel) return;
      if (name && opts.onSelect) opts.onSelect(name);   // (the page pauses first; the edits belong to this time)
      sel = name; editP = self.p;
      if (sel) { var B = basis(cam.yaw, cam.pitch); selA = Math.atan2(dot(B[0], yy), dot(B[0], yx)) - (edits[sel] ? edits[sel].th : 0); }   // handle on the right
      if (!sel && opts.onSelect) opts.onSelect(null);
      invalidate();
    }
    function handleOk(s) {   // a clear place for the turn handle: on the canvas, away from the page's overlays (opts.avoid: canvas-px rects)
      var cw = canvas.clientWidth, ch = canvas.clientHeight;
      if (!s || s[0] < 22 || s[1] < 22 || s[0] > cw - 22 || s[1] > ch - 22) return false;
      return (opts.avoid ? opts.avoid() : []).every(function (r) { return s[0] < r[0] - 18 || s[0] > r[2] + 18 || s[1] < r[1] - 18 || s[1] > r[3] + 18; });
    }
    function nearHandle(pt) { return !!(pt && sel && handleXY && Math.hypot(pt[0] - handleXY[0], pt[1] - handleXY[1]) < 20); }
    function updateHover() {
      var h = mouse && !drag && opts.onHover ? pickAt(mouse[0], mouse[1]) : null;
      self.hover = h;
      if (opts.onHover) opts.onHover(h, mouse);
      if (!drag) canvas.style.cursor = nearHandle(mouse) ? 'grab' : h && h.name === sel ? 'move' : selectable(h) && opts.onSelect ? 'pointer' : '';
    }
    function buildOverlay(mv) {
      var dpr = canvas.width / Math.max(1, canvas.clientWidth), triA = [], segA = [], haloA = [], triB = [], segB = [], haloB = [], bHalo = [], bSeg = [];
      function cz(p) { return mv[2] * p[0] + mv[6] * p[1] + mv[10] * p[2] + mv[14]; }
      function tri(T, a, b, c, ca, cb, cc) {   // (triangles reaching behind the camera are skipped: no clipping in this path)
        if (cz(a) < 0.06 || cz(b) < 0.06 || cz(c) < 0.06) return;
        T.push(a[0], a[1], a[2], ca[0], ca[1], ca[2], ca[3], b[0], b[1], b[2], cb[0], cb[1], cb[2], cb[3], c[0], c[1], c[2], cc[0], cc[1], cc[2], cc[3]);
      }
      function seg(S, a, b, c, w) { S.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2], c[3], w * dpr); }
      OV.img = null;
      if (self.mode !== 'ego' || trans) {
        var r = robotPose(self.p), B = basis(r.yaw, r.pitch), high = dot(cam.pos, up) - floor > 4, s = high ? 0.9 : 0.45, o = r.pos;
        var lift = mul(up, 0.03 + floor), flat = function (p) { return add(sub(p, mul(up, dot(p, up))), lift); };
        if (self.showPath) {   // the camera path (wedge, trail, ghosts, head dot) and the current frustum; all off with setShowPath(false)
        // field-of-view wedge on the floor, fading out with distance
        var f0 = flat(o), fw = norm(sub(B[2], mul(up, dot(B[2], up)))), side = cross(up, fw), hf = Math.atan(0.5 * E0.w / E0.fy), R = high ? 2.2 : 1.6, NW = 18;
        var wc = [RAMP1[0], RAMP1[1], RAMP1[2], 0.3], we = [RAMP1[0], RAMP1[1], RAMP1[2], 0];
        for (var k = 0; k < NW; k++) {
          var a0 = -hf + 2 * hf * k / NW, a1 = -hf + 2 * hf * (k + 1) / NW;
          tri(triA, f0, add(f0, mul(add(mul(fw, Math.cos(a0)), mul(side, Math.sin(a0))), R)), add(f0, mul(add(mul(fw, Math.cos(a1)), mul(side, Math.sin(a1))), R)), wc, we, we);
        }
        // trail: the path so far on the floor, coloured by time, fading toward the start
        // (opaque core: overlapping round caps of translucent segments would leave dark beads at the joints; time is in the colour)
        var xe = Math.max(0, Math.min(path.n - 1, pathIndex(self.p))), prev = null, tw = 1.9;
        for (var j = 0; j <= Math.floor(xe) + 1 && j < path.n; j++) {
          var jj = Math.min(j, xe), pt = flat(j <= xe ? path.pos[j] : o);
          if (prev) { seg(haloA, prev, pt, halo(0.8), tw + 1.4); seg(segA, prev, pt, ramp(jj / Math.max(1, path.n - 1), 1), tw); }
          prev = pt;
        }
        // ghost key-frame frustums (small, faint) up to the present, none right behind the current camera
        ghosts.forEach(function (gi) {
          var gp = path.pos[gi];
          if (gi > xe - 4 || Math.hypot(gp[0] - o[0], gp[1] - o[1], gp[2] - o[2]) < 1.0) return;
          var gc = frustumCorners(gp, basis(path.yaw[gi], path.pitch[gi]), s * 0.5), col = ramp(gi / Math.max(1, path.n - 1), 0.4);
          for (var q = 0; q < 4; q++) { seg(segA, gp, gc[q], col, 1.0); seg(segA, gc[q], gc[(q + 1) % 4], col, 1.0); }
        });
        // head dot on the floor
        seg(haloA, f0, f0, halo(0.6), 9); seg(segA, f0, f0, [CORE[0], CORE[1], CORE[2], 1], 6.5);
        }
        // current frustum: translucent sides, the robot's frame on the image plane, haloed outline, up marker (follows the camera path toggle)
        if (self.showPath) {
        var cs = frustumCorners(o, B, s), fc = [RAMP1[0], RAMP1[1], RAMP1[2], 0.13];
        for (var m2 = 0; m2 < 4; m2++) tri(triB, o, cs[m2], cs[(m2 + 1) % 4], fc, fc, fc);
        var upv = mul(B[1], -1), hh = 0.5 * E0.h / E0.fy * s, bw = 0.5 * E0.w / E0.fy * s, um = [RAMP1[0], RAMP1[1], RAMP1[2], 0.9];
        var base = add(mul(add(cs[0], cs[1]), 0.5), mul(upv, 0.12 * hh));
        tri(triB, add(base, mul(B[0], -0.35 * bw)), add(base, mul(B[0], 0.35 * bw)), add(base, mul(upv, 0.45 * hh)), um, um, um);
        if (hasImg) OV.img = cs;
        for (var q3 = 0; q3 < 4; q3++) {
          seg(haloB, o, cs[q3], halo(0.5), 3.4); seg(haloB, cs[q3], cs[(q3 + 1) % 4], halo(0.5), 3.4);
          seg(segB, o, cs[q3], [CORE[0], CORE[1], CORE[2], 1], 1.3); seg(segB, cs[q3], cs[(q3 + 1) % 4], [CORE[0], CORE[1], CORE[2], 1], 1.3);
        }
        }
      }
      if (self.hl && self.hlBox && self.showBox) {
        var bx = self.hlBox, lo = bx[0], hi = bx[1], hc = self.hlColor || [0.494, 0.294, 0.69, 1], P8 = [];
        for (var q2 = 0; q2 < 8; q2++) P8.push([q2 & 1 ? hi[0] : lo[0], q2 & 2 ? hi[1] : lo[1], q2 & 4 ? hi[2] : lo[2]]);
        EDGES.forEach(function (p) { seg(bHalo, P8[p[0]], P8[p[1]], halo(0.5), 5); seg(bSeg, P8[p[0]], P8[p[1]], hc, 2.2); });
      }
      if (self.hover && self.hover.name !== sel) {   // the object under the mouse (thin, white, haloed)
        var hp = self.hover.P;
        EDGES.forEach(function (p) { seg(bHalo, hp[p[0]], hp[p[1]], halo(0.55), 3.6); seg(bSeg, hp[p[0]], hp[p[1]], [CORE[0], CORE[1], CORE[2], 1], 1.4); });
      }
      selRing = null; handleXY = null;
      var sb = boxOf(sel);
      if (sb) {   // the selected object: amber box, a ring on the floor around it, and the turn handle on the ring (an HTML icon, opts.onHandle)
        var sp = sb.P, ac = [SELC[0], SELC[1], SELC[2], 1], hb = Infinity, rr = 0;
        EDGES.forEach(function (p) { seg(bHalo, sp[p[0]], sp[p[1]], halo(0.55), 5.2); seg(bSeg, sp[p[0]], sp[p[1]], ac, 2.2); });
        sp.forEach(function (p) { hb = Math.min(hb, dot(p, up)); });
        var cb = add(sub(sb.ctr, mul(up, dot(sb.ctr, up))), mul(up, hb + 0.02));
        sp.forEach(function (p) { var v = sub(p, cb); v = sub(v, mul(up, dot(v, up))); rr = Math.max(rr, Math.hypot(v[0], v[1], v[2])); });
        rr = Math.max(0.3, rr + 0.15);
        var ringPt = function (a) { return add(cb, mul(add(mul(yx, Math.cos(a)), mul(yy, Math.sin(a))), rr)); };
        var ha = selA + (edits[sel] ? edits[sel].th : 0), hs = toScreen(ringPt(ha)), prevR = null;
        if (!(drag && drag.op && drag.op.kind === 'turn') && !handleOk(hs)) {   // off screen or under the page's chips: move the handle to a clear spot on the ring
          var best = null, cs = toScreen(cb) || [0.5 * canvas.clientWidth, 0.5 * canvas.clientHeight];
          for (var k3 = 0; k3 < 24; k3++) {
            var a3 = ha + 2 * Math.PI * k3 / 24, s3 = toScreen(ringPt(a3)); if (!handleOk(s3)) continue;
            var sc3 = (s3[0] - cs[0]) - 0.5 * Math.abs(s3[1] - cs[1]); if (!best || sc3 > best.sc) best = { a: a3, sc: sc3, s: s3 };
          }
          if (best) { selA += wrap(best.a - ha); ha = best.a; hs = best.s; }
        }
        for (var k2 = 0; k2 <= 64; k2++) {
          var a2 = 2 * Math.PI * k2 / 64, pr = add(cb, mul(add(mul(yx, Math.cos(a2)), mul(yy, Math.sin(a2))), rr));
          if (prevR) { seg(haloB, prevR, pr, halo(0.5), 3.6); seg(segB, prevR, pr, ac, 1.5); } prevR = pr;
        }
        var hp2 = ringPt(ha);
        seg(segB, cb, hp2, [SELC[0], SELC[1], SELC[2], 0.75], 1.1);
        selRing = { c: cb, r: rr }; handleXY = hs;
      }
      OV.triA = triA; OV.segA = haloA.concat(segA); OV.triB = triB; OV.segB = haloB.concat(segB); OV.segBox = bHalo.concat(bSeg);
    }
    function drawTris(T, mv, fy, W, H) {
      if (!T.length) return;
      gl.useProgram(lprog); gl.bindVertexArray(lvao); gl.bindBuffer(gl.ARRAY_BUFFER, lbuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(T), gl.DYNAMIC_DRAW);
      gl.uniformMatrix4fv(LU.u_view, false, mv); gl.uniform2f(LU.u_focal, fy, fy); gl.uniform2f(LU.u_vp, W, H);
      gl.drawArrays(gl.TRIANGLES, 0, T.length / 7); gl.bindVertexArray(null);
    }
    function drawSegs(S, mv, fy, W, H, zp) {
      if (!S.length) return;
      gl.useProgram(tprog); gl.bindVertexArray(tvao); gl.bindBuffer(gl.ARRAY_BUFFER, tib); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(S), gl.DYNAMIC_DRAW);
      gl.uniformMatrix4fv(TU.u_view, false, mv); gl.uniform2f(TU.u_focal, fy, fy); gl.uniform2f(TU.u_vp, W, H); gl.uniform1f(TU.u_zpull, zp || 1);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, S.length / 11); gl.bindVertexArray(null);
    }
    function drawImg(Q, mv, fy, W, H) {
      if (!Q) return;
      for (var i = 0; i < 4; i++) if (mv[2] * Q[i][0] + mv[6] * Q[i][1] + mv[10] * Q[i][2] + mv[14] < 0.06) return;
      var uv = [[0, 0], [1, 0], [1, 1], [0, 1]], V = [];
      [0, 1, 2, 0, 2, 3].forEach(function (i) { V.push(Q[i][0], Q[i][1], Q[i][2], uv[i][0], uv[i][1]); });
      gl.useProgram(iprog); gl.bindVertexArray(ivao); gl.bindBuffer(gl.ARRAY_BUFFER, ibuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(V), gl.DYNAMIC_DRAW);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, itex); gl.uniform1i(IU.u_img, 0); gl.uniform1f(IU.u_a, 0.95);
      gl.uniformMatrix4fv(IU.u_view, false, mv); gl.uniform2f(IU.u_focal, fy, fy); gl.uniform2f(IU.u_vp, W, H);
      gl.drawArrays(gl.TRIANGLES, 0, 6); gl.bindVertexArray(null);
    }
    // the box of a name's splats visible at the current step (2nd to 98th percentile per axis)
    this.groupBox = function (name) {
      var gs = (m.groups || []).filter(function (q) { return q.name === name; }); if (!gs.length) return null;
      var xs = [], ys = [], zs = [];
      gs.forEach(function (g) {
        for (var i = g.start; i < g.start + g.count; i++) { if (self.step < D.birth[i] || self.step >= D.death[i]) continue; xs.push(D.P[3 * i]); ys.push(D.P[3 * i + 1]); zs.push(D.P[3 * i + 2]); }
      });
      if (xs.length < 20) return null;
      function q(a, t) { a.sort(function (u, v) { return u - v; }); return a[Math.floor(t * (a.length - 1))]; }
      return [[q(xs, .02), q(ys, .02), q(zs, .02)], [q(xs, .98), q(ys, .98), q(zs, .98)]];
    };
    this.groupRange = function (name) {
      var gs = (m.groups || []).filter(function (q) { return q.name === name; }); if (!gs.length) return null;
      var a = Infinity, b = -Infinity; gs.forEach(function (g) { a = Math.min(a, g.start); b = Math.max(b, g.start + g.count); }); return [a, b];
    };

    function resize() {
      var dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      var w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    }
    function requestSort() {
      var mv = viewMatrix(cam), cut = cutFor(cam);
      if (!worker) { syncSort(mv, cut); return; }
      if (pending) { again = true; return; }
      pending = true; worker.postMessage({ m: mv, p: self.p, cut: cut, id: ++sortId });
      clearTimeout(watchdog); watchdog = setTimeout(function () { if (pending) dropWorker(); }, 4000);
    }
    var dq = 0;
    function invalidate() { if (!dq) dq = requestAnimationFrame(function () { dq = 0; draw(); }); }
    function draw() {
      if (lost) return;
      resize();
      var W = canvas.width, H = canvas.height, fy = 0.5 * H / Math.tan(cam.fov * Math.PI / 360), mv = viewMatrix(cam), cut = cutFor(cam);
      gl.viewport(0, 0, W, H);
      var bg = opts.background || [1, 1, 1]; gl.clearColor(bg[0], bg[1], bg[2], 1); gl.depthMask(true); gl.clearDepth(1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      var boxDepth = !!(DU && count && ((self.hl && self.hlBox && self.showBox) || self.hover || mouse || sel));
      if (boxDepth) {   // opaque splat cores -> depth only, so object boxes behind walls are hidden
        gl.useProgram(dprog); gl.bindVertexArray(vao);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, T); gl.uniform1i(DU.u_tex, 0);
        gl.uniformMatrix4fv(DU.u_view, false, mv); gl.uniform2f(DU.u_focal, fy, fy); gl.uniform2f(DU.u_vp, W, H);
        gl.uniform1f(DU.u_p, self.p); gl.uniform3f(DU.u_up, up[0], up[1], up[2]); gl.uniform1f(DU.u_cut, cut); setEditUniforms(DU);
        gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS); gl.colorMask(false, false, false, false);
        gl.drawElementsInstanced(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0, count); gl.bindVertexArray(null);
        gl.colorMask(true, true, true, true);
      }
      gl.depthMask(false);
      gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      if (count) {
        gl.useProgram(prog); gl.bindVertexArray(vao);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, T); gl.uniform1i(U.u_tex, 0);
        gl.uniformMatrix4fv(U.u_view, false, mv); gl.uniform2f(U.u_focal, fy, fy); gl.uniform2f(U.u_vp, W, H);
        gl.uniform1f(U.u_p, self.p); gl.uniform3f(U.u_up, up[0], up[1], up[2]); gl.uniform1f(U.u_cut, cut); setEditUniforms(U);
        gl.drawElementsInstanced(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0, count);
        gl.bindVertexArray(null);
      }
      if (mouse || self.hover) updateHover();
      buildOverlay(mv);
      drawTris(OV.triA, mv, fy, W, H); drawSegs(OV.segA, mv, fy, W, H);
      drawTris(OV.triB, mv, fy, W, H); drawImg(OV.img, mv, fy, W, H); drawSegs(OV.segB, mv, fy, W, H);
      if (OV.segBox.length) {   // object boxes: hidden where the scene is in front of them
        if (boxDepth) { gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); }
        drawSegs(OV.segBox, mv, fy, W, H, 0.985); gl.disable(gl.DEPTH_TEST);
      }
      if (opts.onHandle) opts.onHandle(handleXY);
      if (opts.onDraw) opts.onDraw();
    }
    // navigation: drag looks around (ego: offset from the robot's view, which keeps moving; free: the camera), drag
    // orbits the house (top-down); keys fly a free camera; wheel zooms when the view is focused
    var keys = {}, raf = 0, lastT = 0;
    function setMode(mode) { if (self.mode !== mode) { self.mode = mode; if (opts.onMode) opts.onMode(mode); } }
    function toFree() {
      trans = null; look.yaw = look.pitch = 0;
      if (self.mode !== 'free') { cam = { pos: cam.pos.slice(), yaw: cam.yaw, pitch: Math.max(-1.55, Math.min(1.55, cam.pitch)), fov: cam.fov }; setMode('free'); }
    }
    function loop() { if (!raf) { lastT = performance.now(); raf = requestAnimationFrame(frame); } }
    function frame(now) {
      raf = 0; var dt = Math.min(0.05, (now - lastT) / 1000); lastT = now; var moving = false;
      if (trans) moving = stepTrans(now) || moving;
      var sp = (keys.Shift ? 3.5 : 1.4) * dt, rs = 1.6 * dt;
      var B = basis(cam.yaw, cam.pitch), fwd = norm(sub(B[2], mul(up, dot(B[2], up)))), rt = B[0];
      var mv = [0, 0, 0], any = false;
      if (keys.KeyW) { mv = add(mv, fwd); any = true; } if (keys.KeyS) { mv = sub(mv, fwd); any = true; }
      if (keys.KeyD) { mv = add(mv, rt); any = true; } if (keys.KeyA) { mv = sub(mv, rt); any = true; }
      if (keys.KeyE) { mv = add(mv, up); any = true; } if (keys.KeyQ) { mv = sub(mv, up); any = true; }
      if (keys.ArrowLeft) { cam.yaw += rs; any = true; } if (keys.ArrowRight) { cam.yaw -= rs; any = true; }
      if (keys.ArrowUp) { cam.pitch = Math.min(1.55, cam.pitch + rs); any = true; } if (keys.ArrowDown) { cam.pitch = Math.max(-1.55, cam.pitch - rs); any = true; }
      if (any) { cam.pos = add(cam.pos, mul(mv, sp)); requestSort(); moving = true; }
      draw();
      if (moving) raf = requestAnimationFrame(frame);
    }
    var KEYS = { KeyW: 1, KeyA: 1, KeyS: 1, KeyD: 1, KeyQ: 1, KeyE: 1, ArrowLeft: 1, ArrowRight: 1, ArrowUp: 1, ArrowDown: 1, ShiftLeft: 1, ShiftRight: 1 };
    canvas.addEventListener('keydown', function (ev) {
      if (ev.code === 'Escape' && sel) { ev.preventDefault(); select(null); return; }
      if (!KEYS[ev.code]) return;
      ev.preventDefault();
      if (ev.code === 'ShiftLeft' || ev.code === 'ShiftRight') { keys.Shift = true; return; }
      toFree(); keys[ev.code] = true; loop();
    });
    canvas.addEventListener('keyup', function (ev) { if (ev.code === 'ShiftLeft' || ev.code === 'ShiftRight') keys.Shift = false; else keys[ev.code] = false; });
    canvas.addEventListener('blur', function () { keys = {}; });
    var drag = null;
    function local(ev) { var rc = canvas.getBoundingClientRect(); return [ev.clientX - rc.left, ev.clientY - rc.top]; }
    canvas.addEventListener('pointerdown', function (ev) {
      canvas.focus({ preventScroll: true }); drag = { x: ev.clientX, y: ev.clientY, sx: ev.clientX, sy: ev.clientY, dist: 0, op: null, touch: ev.pointerType === 'touch' };
      if (sel) {   // on the handle: turn; on the selected object (any distance): move; else the camera as usual
        var pt = local(ev), e0 = null, sb0 = boxOf(sel);
        if (nearHandle(pt) && selRing) {
          var hh = planeHit(pt[0], pt[1], dot(selRing.c, up)); e0 = editOf(sel);
          if (e0 && hh) drag.op = { kind: 'turn', e: e0, c: selRing.c, h: dot(selRing.c, up), last: angleAbout(selRing.c, hh) };
        } else if (sb0 && hitT(sb0, rayOf(pt[0], pt[1])) >= 0) {
          var hz = dot(sb0.ctr, up), h0 = planeHit(pt[0], pt[1], hz); e0 = editOf(sel);
          if (e0 && h0) drag.op = { kind: 'move', e: e0, h0: h0, d0: e0.d.slice(), h: hz };
        }
        if (drag.op) { mouse = null; self.hover = null; if (opts.onHover) opts.onHover(null, null); canvas.style.cursor = 'grabbing'; }
      }
      try { canvas.setPointerCapture(ev.pointerId); } catch (e) {}
    });
    canvas.addEventListener('pointerleave', function () { mouse = null; if (self.hover) { self.hover = null; if (opts.onHover) opts.onHover(null, null); invalidate(); } });
    canvas.addEventListener('pointermove', function (ev) {
      if (!drag) {   // hover only (mouse pointers; touch has no hover)
        if (ev.pointerType === 'touch') return;
        var rc = canvas.getBoundingClientRect(); mouse = [ev.clientX - rc.left, ev.clientY - rc.top]; invalidate(); return;
      }
      mouse = null; drag.dist = Math.max(drag.dist, Math.abs(ev.clientX - drag.sx) + Math.abs(ev.clientY - drag.sy));
      if (drag.op) {   // move along the floor (at most 12 m from where it was) or turn about the up axis
        var q = local(ev), o2 = drag.op, h2 = planeHit(q[0], q[1], o2.h);
        if (h2) {
          if (o2.kind === 'move') { var dd = add(o2.d0, sub(h2, o2.h0)); dd = sub(dd, mul(up, dot(dd, up))); var L = Math.hypot(dd[0], dd[1], dd[2]); o2.e.d = L > 12 ? mul(dd, 12 / L) : dd; }
          else { var an = angleAbout(o2.c, h2); o2.e.th += wrap(an - o2.last); o2.last = an; }
          applyEdit(o2.e); if (opts.onEdit) opts.onEdit(true);
        }
        return;
      }
      var dx = ev.clientX - drag.x, dy = drag.touch ? 0 : ev.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) < 2) return;
      drag.x = ev.clientX; drag.y = ev.clientY;
      if (self.mode === 'top' || self.mode === 'orbit') {   // from above: orbit the house, pitch between -90 and -35 degrees
        trans = null; setMode('orbit');
        orbit.yaw -= dx * 0.006; orbit.pitch = Math.max(-Math.PI / 2 + 0.001, Math.min(-0.61, orbit.pitch - dy * 0.006));
        cam = orbitCam(orbit);
      } else if (self.mode === 'ego') {   // look around from the robot's camera while it keeps moving
        trans = null; var k0 = cam.fov / 60 * 0.005;
        look.yaw -= dx * k0; look.pitch = Math.max(-1.2, Math.min(1.2, look.pitch - dy * k0)); look.at = performance.now();
        cam = egoNow();
      } else {
        var k = cam.fov / 60 * 0.005; cam.yaw -= dx * k; cam.pitch = Math.max(-1.55, Math.min(1.55, cam.pitch - dy * k));
      }
      requestSort(); loop();
    });
    canvas.addEventListener('pointerup', function (ev) {
      var d0 = drag; drag = null; look.at = performance.now();
      if (d0 && !d0.op && d0.dist < 5 && opts.onSelect) {   // a click: select the object under it, or let go
        var pt = local(ev), pk = pickAt(pt[0], pt[1]);
        if (selectable(pk)) select(pk.name); else if (sel) select(null);
      }
      if (ev.pointerType !== 'touch') mouse = local(ev);
      canvas.style.cursor = ''; invalidate();
    });
    canvas.addEventListener('pointercancel', function () { drag = null; });
    canvas.addEventListener('wheel', function (ev) {
      if (document.activeElement !== canvas && !ev.ctrlKey) return;   // let the page scroll unless the view is focused
      ev.preventDefault(); trans = null;
      if (self.mode === 'top' || self.mode === 'orbit') { setMode('orbit'); orbit.dist = Math.max(2, Math.min(80, orbit.dist * Math.exp(ev.deltaY * 0.0012))); cam = orbitCam(orbit); }
      else { toFree(); cam.pos = add(cam.pos, mul(basis(cam.yaw, cam.pitch)[2], -ev.deltaY * 0.004)); }
      requestSort(); loop();
    }, { passive: false });
    if (window.ResizeObserver) new ResizeObserver(function () { if (self.mode === 'top' && !trans) cam = topCam(); requestSort(); invalidate(); }).observe(canvas);
    else window.addEventListener('resize', function () { invalidate(); });

    // time: continuous step position p in [0, steps - 1]; playing = the caller advances p every frame
    var lastSet = 0;
    this.setTime = function (p, playing) {
      p = Math.max(0, Math.min(NS - 1, p));
      if (editP != null && Math.abs(p - editP) > 1e-6) { editP = null; resetEdits(); select(null); }   // moved objects go back when time moves
      var now = performance.now(), dt = lastSet ? Math.min(0.1, (now - lastSet) / 1000) : 0; lastSet = now;
      self.p = p; var st = Math.floor(p + 1e-6);
      if (st !== self.step) { self.step = st; if (self.hl) self.hlBox = self.groupBox(self.hl); if (opts.onStep) opts.onStep(); }
      if (playing && !drag && now - look.at > 1200 && (look.yaw || look.pitch)) {   // drift back to the robot's view
        var kk = Math.exp(-dt / 0.6); look.yaw *= kk; look.pitch *= kk; if (Math.abs(look.yaw) + Math.abs(look.pitch) < 1e-3) look.yaw = look.pitch = 0;
      }
      if (self.mode === 'ego' && !trans) cam = egoNow();
      requestSort(); invalidate();
    };
    this.setStep = function (i) { self.setTime(i); };
    this.setMode = function (mode, ms) {
      if (mode === 'ego') look.yaw = look.pitch = 0;
      setMode(mode);
      if (mode === 'ego') startTrans(ms == null ? 1200 : ms);
      else if (mode === 'top') startTrans(ms == null ? 1400 : ms);
      else { requestSort(); invalidate(); }
    };
    // showOnly(['background']) keeps only those groups' splats (every object and the person are left out); showOnly(null) shows all
    this.showOnly = function (names) {
      if (names && names.length) {
        hideMask = new Uint8Array(D.n); hideMask.fill(1);
        (m.groups || []).forEach(function (g) { if (names.indexOf(g.name) >= 0) hideMask.fill(0, g.start, g.start + g.count); });
      } else hideMask = null;
      self.onlyGroups = hideMask ? names.slice() : null;
      if (sel && hideMask) { var gr = self.groupRange(sel); if (gr && hideMask[gr[0]]) select(null); }
      if (worker) worker.postMessage({ setMask: 1, mask: hideMask });
      requestSort(); invalidate();
    };
    // camera path on/off (trail, ghost key frames, floor wedge, head dot; the current frustum always stays)
    this.showPath = true;
    this.setShowPath = function (on) { self.showPath = !!on; invalidate(); };
    // the selected entity's box on/off; the hover box is separate
    this.showBox = true;
    this.setShowBox = function (on) { self.showBox = !!on; invalidate(); };
    this.pickAt = function (mx, my) { return pickAt(mx, my); };   // (the object a canvas point would hover; also used by tests)
    // moving objects: select(name | null), the selection, put every moved object back, and (tests) an object's move, screen points
    this.select = function (name) { select(name); };
    this.selected = function () { return sel; };
    this.resetEdits = function () { resetEdits(); editP = null; select(null); invalidate(); };
    this.editOf = function (name) { var e = edits[name]; return e ? { d: e.d.slice(), th: e.th } : null; };
    this.handleXY = function () { return handleXY; };
    this.toScreen = function (p) { return toScreen(p); };
    this.boxOf = function (name) { return boxOf(name); };
    this.setEdit = function (name, d, th) { var e = editOf(name); if (!e) return false; e.d = d.slice(); e.th = th; applyEdit(e); if (opts.onEdit) opts.onEdit(true); return true; };   // (tests)
    // the robot's frame for the current step, drawn on the current frustum's image plane (an <img> from a data URI: WebGL may not read
    // file:// images on the offline page)
    this.setFrameImage = function (img) {
      if (!img || !img.naturalWidth) return;
      try { gl.bindTexture(gl.TEXTURE_2D, itex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img); hasImg = true; } catch (e) { hasImg = false; }
      invalidate();
    };
    this.highlight = function (name, color) { self.hl = name; self.hlColor = color; self.hlBox = name ? self.groupBox(name) : null; invalidate(); };
    this.hasBox = function () { return !!(self.hl && self.hlBox); };
    this.redraw = invalidate;
    cam = egoNow(); requestSort(); invalidate();
  }
  // is this a software rasterizer (seconds per frame)? the page then opens on the image panels
  SplatView.isSoftware = function () {
    try {
      var c = document.createElement('canvas'), g = c.getContext('webgl2'); if (!g) return true;
      var ext = g.getExtension('WEBGL_debug_renderer_info'), r = ext ? String(g.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : '';
      var lose = g.getExtension('WEBGL_lose_context'); if (lose) lose.loseContext();
      return /swiftshader|llvmpipe|softpipe|software/i.test(r);
    } catch (e) { return false; }
  };
  window.SplatView = SplatView;
})();
