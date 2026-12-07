// Crema Web Host (`host/web/crema.js`)
// Zero-dependency ES Module executing Crema's 8-byte word-aligned binary `DrawList`
// from Sidra's native WebAssembly GC (`wasm-gc`) module via an instanced WebGL2 GPU
// pipeline (SDF rects/shadows/ellipses/dashed capsules, dual-page 4K Glyph Atlas,
// batched ear-clipped polygons/ribbons, and stencil circle clips) with automatic
// optimized Canvas2D fallback and transparent `<input>` CJK IME proxy.

const DEFAULT_FONTS = {
  sans: 'system-ui, -apple-system, "PingFang SC", "Hiragino Sans GB", "Noto Sans SC", sans-serif',
  serif: 'Georgia, "Songti SC", "Noto Serif CJK SC", "Source Han Serif SC", serif',
  mono: 'ui-monospace, "SF Mono", "JetBrains Mono", Menlo, Consolas, monospace',
};

const COLOR_CACHE = new Map();

function unpackCssColor(col) {
  const u = col >>> 0;
  if (u === 0) return "";
  let cached = COLOR_CACHE.get(u);
  if (cached !== undefined) return cached;
  const r = (u >>> 24) & 255;
  const g = (u >>> 16) & 255;
  const b = (u >>> 8) & 255;
  const a = u & 255;
  cached = a === 255 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${(a / 255).toFixed(3)})`;
  if (COLOR_CACHE.size < 4096) COLOR_CACHE.set(u, cached);
  return cached;
}

function hasSurrogatePair(str) {
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdfff) return true;
  }
  return false;
}

const TEXT_ENCODER = new TextEncoder();

function resolveAssetUrl(url) {
  if (!url || typeof url !== "string") return "";
  try {
    const base =
      (typeof document !== "undefined" && document && document.baseURI) ||
      (typeof location !== "undefined" && location && location.href) ||
      import.meta.url;
    return new URL(url, base).href;
  } catch (_) {
    return url;
  }
}

function deriveGlueUrl(resolvedWasmUrl) {
  if (!resolvedWasmUrl) return "";
  try {
    const u = new URL(resolvedWasmUrl);
    u.pathname = u.pathname.replace(/\.wasm$/, ".mjs");
    return u.href;
  } catch (_) {
    return resolvedWasmUrl.replace(/\.wasm(\?[^#]*)?(#.*)?$/, ".mjs$1$2");
  }
}

function wrapInstanceExports(rawExports, wasmMod) {
  const wrapped = Object.assign(Object.create(null), rawExports);
  const rawBound = wasmMod && wasmMod.wasmExports ? wasmMod.wasmExports : null;
  if (wasmMod) {
    // Delegate custom app exports (e.g. `tf_*`) to Sidra's generated JS-marshaling glue wrappers
    // so JS strings / Int64 arguments and return values marshal cleanly across WasmGC, unless the
    // caller explicitly overrode `rawExports[key]` on the returned instance.
    for (const key of Object.keys(wasmMod)) {
      if (
        key === "instantiate" ||
        key === "instantiateSync" ||
        key === "wasmExports" ||
        key === "default" ||
        key === "main" ||
        key.startsWith("crema_")
      ) {
        continue;
      }
      if (
        typeof wasmMod[key] === "function" &&
        typeof rawExports[key] === "function" &&
        (!rawBound || rawExports[key] === rawBound[key])
      ) {
        wrapped[key] = wasmMod[key];
      }
    }
  }
  const toWasmStr =
    rawExports.__sidra_mem &&
    typeof rawExports.__sidra_mem_ensure === "function" &&
    typeof rawExports.__sidra_str_from_mem === "function"
      ? (s) => {
          const u = TEXT_ENCODER.encode(s == null ? "" : String(s));
          if (u.length > 0) {
            rawExports.__sidra_mem_ensure(u.length);
            new Uint8Array(rawExports.__sidra_mem.buffer, 0, u.length).set(u);
          }
          return rawExports.__sidra_str_from_mem(u.length);
        }
      : typeof rawExports.__sidra_str_new === "function" &&
          typeof rawExports.__sidra_str_set === "function"
        ? (s) => {
            const u = TEXT_ENCODER.encode(s == null ? "" : String(s));
            const ref = rawExports.__sidra_str_new(u.length);
            for (let i = 0; i < u.length; i++) rawExports.__sidra_str_set(ref, i, u[i]);
            return ref;
          }
        : (s) => (s == null ? "" : String(s));

  if (typeof rawExports.crema_step_frame === "function") {
    wrapped.crema_step_frame = (dt, w, h) => rawExports.crema_step_frame(dt, w, h) !== 0;
  }
  if (typeof rawExports.crema_text_input === "function") {
    wrapped.crema_text_input = (id, val) =>
      rawExports.crema_text_input(toWasmStr(id), toWasmStr(val));
  }
  if (typeof rawExports.crema_text_submit === "function") {
    wrapped.crema_text_submit = (id) => rawExports.crema_text_submit(toWasmStr(id));
  }
  if (typeof rawExports.crema_key_down === "function") {
    wrapped.crema_key_down = (key) => rawExports.crema_key_down(toWasmStr(key));
  }
  return wrapped;
}

// ============================================================================
// Instanced WebGL2 GPU Renderer (SDF Shapes + 4K Glyph Atlas + 2D Stage Vectors)
// ============================================================================

const UBER_STRIDE_FLOATS = 32; // 8 x vec4

const UBER_VS = `#version 300 es
precision highp float;

uniform vec2 u_viewport;

// Oriented quad: origin + corner.x * uAxis + corner.y * vAxis
layout(location = 0) in vec4 a_originU;   // ox, oy, ux, uy
layout(location = 1) in vec4 a_vSize;     // vx, vy, logicalW, logicalH
layout(location = 2) in vec4 a_col0;      // fillTop RGBA (or UV0..1 for text/image, or topCol for bg)
layout(location = 3) in vec4 a_col1;      // fillBot RGBA (or tint RGBA for text/image, or midCol for bg)
layout(location = 4) in vec4 a_col2;      // border/stroke RGBA (or botCol for bg)
layout(location = 5) in vec4 a_params;    // radius, borderW/lw, extra0 (shadowBlur / dashFlag / tinted), mode
layout(location = 6) in vec4 a_clip;      // screen clip [x0, y0, x1, y1]
layout(location = 7) in vec4 a_extra;     // gradDir (0=vert,1=horiz) / shadowOffsetY / etc.

out vec2 v_localPos;
out vec2 v_screenPos;
out vec2 v_uv;
flat out vec2 v_size;
flat out vec4 v_col0;
flat out vec4 v_col1;
flat out vec4 v_col2;
flat out vec4 v_params;
flat out vec4 v_clip;
flat out vec4 v_extra;

void main() {
  int vid = gl_VertexID;
  vec2 corner = vec2(float(vid & 1), float((vid >> 1) & 1));
  vec2 origin = a_originU.xy;
  vec2 uAxis = a_originU.zw;
  vec2 vAxis = a_vSize.xy;
  vec2 sz = a_vSize.zw;
  float mode = a_params.w;

  // Expand quad slightly in both local units (border/blur) and screen pixels (AA)
  float localPad = 0.0;
  float screenAaPx = 0.0;
  if (mode < 0.5) { localPad = a_params.y * 0.5; screenAaPx = 1.5; }
  else if (mode > 1.5 && mode < 2.5) { localPad = a_params.y * 0.5; screenAaPx = 1.5; }
  else if (mode > 2.5 && mode < 3.5) { localPad = 0.0; screenAaPx = 1.5; }
  else if (mode > 5.5 && mode < 6.5 && a_params.x > 0.001) { localPad = 0.0; screenAaPx = 1.5; }
  else if (mode > 6.5 && mode < 7.5) { localPad = a_params.z * 2.0; screenAaPx = 2.0; }

  vec2 invSz = vec2(sz.x > 0.0001 ? 1.0 / sz.x : 0.0, sz.y > 0.0001 ? 1.0 / sz.y : 0.0);
  float uLen = length(uAxis);
  float vLen = length(vAxis);
  vec2 aaFrac = vec2(uLen > 0.0001 ? screenAaPx / uLen : 0.0, vLen > 0.0001 ? screenAaPx / vLen : 0.0);
  vec2 padFrac = vec2(localPad) * invSz + aaFrac;
  vec2 cExp = mix(-padFrac, vec2(1.0) + padFrac, corner);

  vec2 p = origin + uAxis * cExp.x + vAxis * cExp.y;
  vec2 ndc = vec2((p.x / u_viewport.x) * 2.0 - 1.0, 1.0 - (p.y / u_viewport.y) * 2.0);
  gl_Position = vec4(ndc, 0.0, 1.0);
  v_screenPos = p;
  v_localPos = cExp * sz;
  v_size = sz;
  v_col0 = a_col0;
  v_col1 = a_col1;
  v_col2 = a_col2;
  v_params = a_params;
  v_clip = a_clip;
  v_extra = a_extra;
  v_uv = mix(a_col0.xy, a_col0.zw, cExp);
}
`;

const UBER_FS = `#version 300 es
precision highp float;

uniform sampler2D u_atlas0;
uniform sampler2D u_atlas1;
uniform sampler2D u_image;
uniform float u_dpr;

in vec2 v_localPos;
in vec2 v_screenPos;
in vec2 v_uv;
flat in vec2 v_size;
flat in vec4 v_col0;
flat in vec4 v_col1;
flat in vec4 v_col2;
flat in vec4 v_params;
flat in vec4 v_clip;
flat in vec4 v_extra;

out vec4 fragColor;

float sdRoundedBox(vec2 p, vec2 halfSize, float r) {
  float cr = clamp(r, 0.0, min(halfSize.x, halfSize.y));
  vec2 q = abs(p) - halfSize + cr;
  return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - cr;
}

float sdfAa(float d) {
  vec2 g = vec2(dFdx(d), dFdy(d));
  return max(length(g) * 0.70710678, 1e-4);
}

void main() {
  if (v_screenPos.x < v_clip.x || v_screenPos.y < v_clip.y ||
      v_screenPos.x > v_clip.z || v_screenPos.y > v_clip.w) {
    discard;
  }

  float mode = v_params.w;

  // Mode 0: SDF Rounded Rect (solid / vert or horiz gradient / border in exact local space)
  if (mode < 0.5) {
    float rad = v_params.x;
    float bw = v_params.y;
    vec2 halfSz = v_size * 0.5;
    float outerD = sdRoundedBox(v_localPos - halfSz, halfSz, rad);
    float aa = sdfAa(outerD);
    float outerAlpha = 1.0 - smoothstep(-aa, aa, outerD);
    bool hasBorder = v_col2.a > 0.001 && bw > 0.0;
    if (!hasBorder && outerAlpha <= 0.001) discard;

    float t = v_extra.x > 0.5
      ? clamp(v_localPos.x / max(0.001, v_size.x), 0.0, 1.0)
      : clamp(v_localPos.y / max(0.001, v_size.y), 0.0, 1.0);
    vec4 fillCol = mix(v_col0, v_col1, t);

    if (hasBorder) {
      // Stroke centered on outer edge (matching Canvas2D ctx.stroke() along path)
      float borderDist = abs(outerD) - bw * 0.5;
      float borderAlpha = 1.0 - smoothstep(-aa, aa, borderDist);
      float fillCov = fillCol.a * outerAlpha;
      float strkCov = v_col2.a * borderAlpha;
      vec3 outRgb = v_col2.rgb * strkCov + fillCol.rgb * fillCov * (1.0 - strkCov);
      float outA = strkCov + fillCov * (1.0 - strkCov);
      if (outA <= 0.001) discard;
      fragColor = vec4(outRgb, outA);
      return;
    }
    float a = fillCol.a * outerAlpha;
    if (a <= 0.001) discard;
    fragColor = vec4(fillCol.rgb * a, a);
    return;
  }

  // Mode 1: 3-Stop Vertical Clear Background (0.0 -> 0.55 -> 1.0)
  if (mode < 1.5) {
    float t = clamp(v_localPos.y / max(1.0, v_size.y), 0.0, 1.0);
    vec4 c = t < 0.55
      ? mix(v_col0, v_col1, t / 0.55)
      : mix(v_col1, v_col2, (t - 0.55) / 0.45);
    fragColor = vec4(c.rgb * c.a, c.a);
    return;
  }

  // Mode 2: Analytic SDF Ellipse (fill + AA stroke in exact local space)
  if (mode < 2.5) {
    vec2 halfSz = max(vec2(0.001), v_size * 0.5);
    vec2 p = v_localPos - halfSz;
    vec2 pn = p / halfSz;
    float k0 = length(pn);
    float k1 = length(pn / halfSz);
    float d = k1 > 1e-6 ? k0 * (k0 - 1.0) / k1 : -min(halfSz.x, halfSz.y);
    float aa = sdfAa(d);

    float fillCov = v_col0.a * (1.0 - smoothstep(-aa, aa, d));
    float lw = v_params.y;
    float strkCov = 0.0;
    if (v_col2.a > 0.001 && lw > 0.0) {
      float sd = abs(d) - lw * 0.5;
      strkCov = v_col2.a * (1.0 - smoothstep(-aa, aa, sd));
    }
    vec3 outRgb = v_col2.rgb * strkCov + v_col0.rgb * fillCov * (1.0 - strkCov);
    float outA = strkCov + fillCov * (1.0 - strkCov);
    if (outA <= 0.001) discard;
    fragColor = vec4(outRgb, outA);
    return;
  }

  // Mode 3: Oriented Capsule Line (unified single-pass round caps + analytic 5px/5px dashed SDF in local space)
  if (mode < 3.5) {
    float segLen = v_params.x;
    float halfW = v_params.y * 0.5;
    float dashed = v_params.z;
    // Local space: x runs along segment [0 .. segLen], y centered at 0
    vec2 p = v_localPos - vec2(halfW, halfW);
    float d;
    if (dashed > 0.5) {
      float maxK = floor(max(0.0, segLen - 1e-4) / 10.0);
      float k0 = clamp(floor(p.x / 10.0), 0.0, maxK);
      float dBest = 1e9;
      for (int di = -1; di <= 1; di++) {
        float k = clamp(k0 + float(di), 0.0, maxK);
        float a = k * 10.0;
        float b = min(segLen, a + 5.0);
        float dk = length(p - vec2(clamp(p.x, a, b), 0.0)) - halfW;
        dBest = min(dBest, dk);
      }
      d = dBest;
    } else {
      float clampedX = clamp(p.x, 0.0, segLen);
      d = length(p - vec2(clampedX, 0.0)) - halfW;
    }
    float aa = sdfAa(d);
    float alpha = 1.0 - smoothstep(-aa, aa, d);
    float a = v_col0.a * alpha;
    if (a <= 0.001) discard;
    fragColor = vec4(v_col0.rgb * a, a);
    return;
  }

  // Mode 7: Analytic Soft Drop Shadow for Rounded Rect
  if (mode > 6.5) {
    float rad = v_params.x;
    float blur = max(0.5, v_params.z);
    vec2 halfSz = v_size * 0.5;
    float d = sdRoundedBox(v_localPos - halfSz, halfSz, rad);
    float sigma = blur * 0.5;
    float cov = 1.0 - smoothstep(-sigma, sigma * 1.35, d);
    float a = v_col0.a * cov * cov;
    if (a <= 0.001) discard;
    fragColor = vec4(v_col0.rgb * a, a);
    return;
  }

  // Modes 4, 5 (Glyph Atlas Page 0/1) & Mode 6 (Image / Overlay Texture)
  vec2 sampleUv = clamp(v_uv, min(v_col0.xy, v_col0.zw), max(v_col0.xy, v_col0.zw));
  vec4 c = (mode < 4.5)
    ? texture(u_atlas0, sampleUv)
    : ((mode < 5.5) ? texture(u_atlas1, sampleUv) : texture(u_image, sampleUv));

  if (mode < 5.5 && v_params.z > 0.5) {
    // Premultiplied white glyph mask tinted by text color
    c *= vec4(v_col1.rgb * v_col1.a, v_col1.a);
  } else {
    c *= v_col1.a;
  }
  if (c.a <= 0.001) discard;

  float rad = v_params.x;
  if (rad > 0.001) {
    vec2 halfSz = v_size * 0.5;
    float rd = sdRoundedBox(v_localPos - halfSz, halfSz, rad);
    float aa = sdfAa(rd);
    float mask = 1.0 - smoothstep(-aa, aa, rd);
    if (mask <= 0.001) discard;
    c *= mask;
  }
  fragColor = c;
}
`;

const POLY_VS = `#version 300 es
precision highp float;

uniform vec2 u_viewport;

layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec4 a_color;

out vec4 v_color;

void main() {
  vec2 ndc = vec2((a_pos.x / u_viewport.x) * 2.0 - 1.0, 1.0 - (a_pos.y / u_viewport.y) * 2.0);
  gl_Position = vec4(ndc, 0.0, 1.0);
  v_color = a_color;
}
`;

const POLY_FS = `#version 300 es
precision highp float;

in vec4 v_color;
out vec4 fragColor;

void main() {
  fragColor = vec4(v_color.rgb * v_color.a, v_color.a);
}
`;

function compileWebGLProgram(gl, vsSrc, fsSrc) {
  const mk = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const info = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error("crema WebGL2 shader compile error: " + info);
    }
    return sh;
  };
  const prog = gl.createProgram();
  const vs = mk(gl.VERTEX_SHADER, vsSrc);
  const fs = mk(gl.FRAGMENT_SHADER, fsSrc);
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error("crema WebGL2 link error: " + info);
  }
  return prog;
}

class CremaWebGLRenderer {
  constructor(gl, canvas, fonts, assetsPrefix, onClearBg, onImageReady, cacheClearBg = false) {
    this.gl = gl;
    this.canvas = canvas;
    this.fonts = fonts;
    this.assetsPrefix = assetsPrefix;
    this.onClearBg = onClearBg;
    this.onImageReady = onImageReady;
    this.cacheClearBg = !!cacheClearBg;
    this.disposed = false;

    this.uberProg = compileWebGLProgram(gl, UBER_VS, UBER_FS);
    this.uUberVp = gl.getUniformLocation(this.uberProg, "u_viewport");
    this.uUberDpr = gl.getUniformLocation(this.uberProg, "u_dpr");
    this.uAtlas0 = gl.getUniformLocation(this.uberProg, "u_atlas0");
    this.uAtlas1 = gl.getUniformLocation(this.uberProg, "u_atlas1");
    this.uImage = gl.getUniformLocation(this.uberProg, "u_image");

    this.polyProg = compileWebGLProgram(gl, POLY_VS, POLY_FS);
    this.uPolyVp = gl.getUniformLocation(this.polyProg, "u_viewport");

    // Instanced Uber VBO/VAO
    this.uberCap = 4096 * UBER_STRIDE_FLOATS;
    this.uberBuf = new Float32Array(this.uberCap);
    this.uberLen = 0;
    this.uberVao = gl.createVertexArray();
    this.uberVbo = gl.createBuffer();
    this.uberVboCap = this.uberCap;
    gl.bindVertexArray(this.uberVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.uberVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.uberVboCap * 4, gl.DYNAMIC_DRAW);
    const stride = UBER_STRIDE_FLOATS * 4;
    for (let loc = 0; loc < 8; loc++) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, stride, loc * 16);
      gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);

    // Dynamic 2D Vector Geometry VBO/VAO (pos2 + rgba4 = 6 floats/vert)
    this.polyCap = 32768 * 6;
    this.polyBuf = new Float32Array(this.polyCap);
    this.polyLen = 0;
    this.polyVao = gl.createVertexArray();
    this.polyVbo = gl.createBuffer();
    this.polyVboCap = this.polyCap;
    gl.bindVertexArray(this.polyVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.polyVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.polyVboCap * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 24, 8);
    gl.bindVertexArray(null);

    // Scratch buffers for polygon ear-clipping & ribbons (zero per-frame alloc)
    this.tmpPolyX = new Float64Array(256);
    this.tmpPolyY = new Float64Array(256);
    this.tmpIdx = new Int32Array(256);
    this.tmpRibLx = new Float64Array(128);
    this.tmpRibLy = new Float64Array(128);
    this.tmpRibRx = new Float64Array(128);
    this.tmpRibRy = new Float64Array(128);

    // Dummy 1x1 transparent texture
    this.dummyTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));

    // Dual-page 4K Glyph Atlas
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 2048;
    this.atlasSize = Math.min(4096, maxTex);
    this.pages = [this.makeAtlasPage(0), null];
    this.activePage = 0;
    this.atlasEvictions = 0;
    this.cachedDpr = 0;

    this.scratchCanvas = document.createElement("canvas");
    this.scratchCanvas.width = 1536;
    this.scratchCanvas.height = 128;
    this.scratchCtx = this.scratchCanvas.getContext("2d", { willReadFrequently: true });
    this.measureCtx = document.createElement("canvas").getContext("2d");
    this.lastMeasureFont = "";
    this.fontCache = new Map();
    this.monoStyleCache = new Map();
    this.emojiStyleCache = new Map();
    this.imgCache = new Map();

    // Cached offscreen texture for `options.onClearBg(ctx, w, h)` & high-winding (>=180 vert) complex polygon fallback
    this.clearBgCanvas = null;
    this.clearBgTex = null;
    this.clearBgW = 0;
    this.clearBgH = 0;
    this.polyMaskTex = null;
    this.polyMaskUsedThisFrame = false;

    // Draw command queue (interleaving Uber batches, Vector batches, scissor & stencil ops)
    this.cmds = [];
    this.curUberBatch = null;
    this.curPolyBatch = null;
    this.curScissor = null;
    this.stencilDepth = 0;
    this.pageUsedThisFrame = [false, false];
    this.frameCleared = false;
    this.framePxW = 1;
    this.framePxH = 1;
    this.frameCssW = 1;
    this.frameCssH = 1;
    this.frameDpr = 1;
    this.frameHasStencil = false;
    this.frameStencilDepth = 0;

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.useProgram(this.uberProg);
    gl.uniform1i(this.uAtlas0, 0);
    gl.uniform1i(this.uAtlas1, 1);
    gl.uniform1i(this.uImage, 2);
  }

  resolveFontStr(famCode, weight, sz) {
    const key = `${famCode & 7}|${weight}|${sz}`;
    let s = this.fontCache.get(key);
    if (s === undefined) {
      const fam = famCode === 1 ? this.fonts.serif : famCode === 2 ? this.fonts.mono : this.fonts.sans;
      s = `${weight} ${sz}px ${fam}`;
      if (this.fontCache.size < 512) this.fontCache.set(key, s);
    }
    return s;
  }

  measureTextWidth(text, fontStr) {
    if (!text) return 0;
    if (this.lastMeasureFont !== fontStr) {
      this.measureCtx.font = fontStr;
      this.lastMeasureFont = fontStr;
    }
    return this.measureCtx.measureText(text).width;
  }

  makeAtlasPage(pageIdx) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0 + pageIdx);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, this.atlasSize, this.atlasSize, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    return { tex, shelfX: 2, shelfY: 2, shelfH: 0 };
  }

  clearAtlasPage(pageIdx, p) {
    if (!p) return;
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + pageIdx);
    gl.bindTexture(gl.TEXTURE_2D, p.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, this.atlasSize, this.atlasSize, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    p.shelfX = 2; p.shelfY = 2; p.shelfH = 0;
  }

  resetAllPages(dpr) {
    for (let i = 0; i < this.pages.length; i++) {
      if (this.pages[i]) this.clearAtlasPage(i, this.pages[i]);
    }
    this.activePage = 0;
    this.cachedDpr = dpr;
    this.monoStyleCache.clear();
    this.emojiStyleCache.clear();
  }

  rotatePage() {
    const nextIdx = (this.activePage + 1) % this.pages.length;
    if (this.pageUsedThisFrame[nextIdx] && this.cmds.length > 0) {
      // Flush already-queued draws referencing `nextIdx` before wiping & reusing the page
      this.flushPending();
    }
    if (!this.pages[nextIdx]) this.pages[nextIdx] = this.makeAtlasPage(nextIdx);
    else {
      this.clearAtlasPage(nextIdx, this.pages[nextIdx]);
      this.atlasEvictions++;
    }
    const evictFrom = (outer) => {
      for (const sub of outer.values()) {
        for (const [k, v] of sub.entries()) {
          if (v.page === nextIdx) sub.delete(k);
        }
      }
    };
    evictFrom(this.monoStyleCache);
    evictFrom(this.emojiStyleCache);
    this.activePage = nextIdx;
    return this.pages[nextIdx];
  }

  getAtlasEntry(str, famCode, weight, sz, r, g, b, dpr) {
    if (!str) return null;
    if (this.cachedDpr === 0) this.cachedDpr = dpr;
    else if (Math.abs(dpr - this.cachedDpr) > 0.01) {
      if (this.cmds.length > 0) this.flushPending();
      this.resetAllPages(dpr);
    }

    const isColorEmoji = hasSurrogatePair(str);
    const styleKey = `${famCode & 7}|${weight}|${sz}`;
    let sub;
    if (!isColorEmoji) {
      sub = this.monoStyleCache.get(styleKey);
      if (!sub) { sub = new Map(); this.monoStyleCache.set(styleKey, sub); }
    } else {
      const ck = `${styleKey}:${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)}`;
      sub = this.emojiStyleCache.get(ck);
      if (!sub) { sub = new Map(); this.emojiStyleCache.set(ck, sub); }
    }
    const hit = sub.get(str);
    if (hit) {
      this.pageUsedThisFrame[hit.page] = true;
      return hit;
    }

    const fontStr = this.resolveFontStr(famCode, weight, sz);
    const invDpr = dpr > 0 ? 1.0 / dpr : 1.0;
    const adv = this.measureTextWidth(str, fontStr);
    const padX = Math.max(2, Math.ceil(sz * 0.15));
    const ascentPx = Math.ceil(sz * 1.05);
    const descentPx = Math.ceil(sz * 0.42);
    const logicalW = adv + padX * 2;
    const logicalH = ascentPx + descentPx;
    const pxW = Math.max(1, Math.ceil(logicalW * dpr));
    const pxH = Math.max(1, Math.ceil(logicalH * dpr));
    if (pxW > this.atlasSize - 4 || pxH > this.atlasSize - 4) return null;

    let p = this.pages[this.activePage];
    if (p.shelfX + pxW + 2 >= this.atlasSize) {
      p.shelfX = 2; p.shelfY += p.shelfH + 2; p.shelfH = 0;
    }
    if (p.shelfY + pxH + 2 >= this.atlasSize) p = this.rotatePage();

    const padW = pxW + 2, padH = pxH + 2;
    const sc = this.scratchCanvas;
    if (sc.width < padW) sc.width = Math.max(padW, sc.width * 2);
    if (sc.height < padH) sc.height = Math.max(padH, sc.height * 2);
    const sctx = this.scratchCtx;
    sctx.setTransform(1, 0, 0, 1, 0, 0);
    sctx.clearRect(0, 0, padW, padH);
    sctx.save();
    sctx.beginPath();
    sctx.rect(1, 1, pxW, pxH);
    sctx.clip();
    sctx.translate(1, 1);
    sctx.scale(dpr, dpr);
    sctx.font = fontStr;
    sctx.textAlign = "left";
    sctx.textBaseline = "alphabetic";
    sctx.fillStyle = isColorEmoji
      ? `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`
      : "#FFFFFF";
    sctx.fillText(str, padX, ascentPx);
    sctx.restore();

    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + this.activePage);
    gl.bindTexture(gl.TEXTURE_2D, p.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, p.shelfX - 1, p.shelfY - 1, padW, padH, gl.RGBA, gl.UNSIGNED_BYTE, sc);

    const entry = {
      page: this.activePage,
      u0: p.shelfX / this.atlasSize,
      v0: p.shelfY / this.atlasSize,
      u1: (p.shelfX + pxW) / this.atlasSize,
      v1: (p.shelfY + pxH) / this.atlasSize,
      logicalW: pxW * invDpr,
      logicalH: pxH * invDpr,
      padX,
      ascent: ascentPx,
      adv,
      tinted: !isColorEmoji,
    };
    p.shelfX += pxW + 2;
    if (pxH > p.shelfH) p.shelfH = pxH;
    sub.set(str, entry);
    this.pageUsedThisFrame[entry.page] = true;
    return entry;
  }

  getAtlasTileEntry(fullStr, px0, px1, leftPadPx, rightPadPx, famCode, weight, sz, r, g, b, dpr) {
    const contentPxW = px1 - px0;
    if (!fullStr || contentPxW <= 0) return null;
    if (this.cachedDpr === 0) this.cachedDpr = dpr;
    else if (Math.abs(dpr - this.cachedDpr) > 0.01) {
      if (this.cmds.length > 0) this.flushPending();
      this.resetAllPages(dpr);
    }

    const isColorEmoji = hasSurrogatePair(fullStr);
    const styleKey = `${famCode & 7}|${weight}|${sz}`;
    const cacheKey = `${fullStr}\u0000tp:${px0}:${px1}:${leftPadPx}:${rightPadPx}`;
    let sub;
    if (!isColorEmoji) {
      sub = this.monoStyleCache.get(styleKey);
      if (!sub) { sub = new Map(); this.monoStyleCache.set(styleKey, sub); }
    } else {
      const ck = `${styleKey}:${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)}`;
      sub = this.emojiStyleCache.get(ck);
      if (!sub) { sub = new Map(); this.emojiStyleCache.set(ck, sub); }
    }
    const hit = sub.get(cacheKey);
    if (hit) {
      this.pageUsedThisFrame[hit.page] = true;
      return hit;
    }

    const fontStr = this.resolveFontStr(famCode, weight, sz);
    const invDpr = dpr > 0 ? 1.0 / dpr : 1.0;
    const ascentPx = Math.ceil(sz * 1.05);
    const descentPx = Math.ceil(sz * 0.42);
    const logicalH = ascentPx + descentPx;
    const pxW = Math.max(1, contentPxW + leftPadPx + rightPadPx);
    const pxH = Math.max(1, Math.ceil(logicalH * dpr));
    if (pxW > this.atlasSize - 4 || pxH > this.atlasSize - 4) return null;

    let p = this.pages[this.activePage];
    if (p.shelfX + pxW + 2 >= this.atlasSize) {
      p.shelfX = 2; p.shelfY += p.shelfH + 2; p.shelfH = 0;
    }
    if (p.shelfY + pxH + 2 >= this.atlasSize) p = this.rotatePage();

    const padW = pxW + 2, padH = pxH + 2;
    const sc = this.scratchCanvas;
    if (sc.width < padW) sc.width = Math.max(padW, sc.width * 2);
    if (sc.height < padH) sc.height = Math.max(padH, sc.height * 2);
    const sctx = this.scratchCtx;
    sctx.setTransform(1, 0, 0, 1, 0, 0);
    sctx.clearRect(0, 0, padW, padH);
    sctx.save();
    sctx.beginPath();
    sctx.rect(1, 1, pxW, pxH);
    sctx.clip();
    sctx.translate(1 + leftPadPx - px0, 1);
    sctx.scale(dpr, dpr);
    sctx.font = fontStr;
    sctx.textAlign = "left";
    sctx.textBaseline = "alphabetic";
    sctx.fillStyle = isColorEmoji
      ? `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`
      : "#FFFFFF";
    sctx.fillText(fullStr, 0, ascentPx);
    sctx.restore();

    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0 + this.activePage);
    gl.bindTexture(gl.TEXTURE_2D, p.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, p.shelfX - 1, p.shelfY - 1, padW, padH, gl.RGBA, gl.UNSIGNED_BYTE, sc);

    const entry = {
      page: this.activePage,
      u0: p.shelfX / this.atlasSize,
      v0: p.shelfY / this.atlasSize,
      u1: (p.shelfX + pxW) / this.atlasSize,
      v1: (p.shelfY + pxH) / this.atlasSize,
      logicalW: pxW * invDpr,
      logicalH: pxH * invDpr,
      padX: leftPadPx * invDpr,
      ascent: ascentPx,
      adv: contentPxW * invDpr,
      tinted: !isColorEmoji,
    };
    p.shelfX += pxW + 2;
    if (pxH > p.shelfH) p.shelfH = pxH;
    sub.set(cacheKey, entry);
    this.pageUsedThisFrame[entry.page] = true;
    return entry;
  }

  emitTextRun(txt, x, y, famCode, weight, sz, alignCode, cr, cg, cb, ca, dpr, xf, clipX0, clipY0, clipX1, clipY1) {
    if (!txt) return;
    const isAxisAligned = xf[1] === 0 && xf[2] === 0 && xf[0] === 1 && xf[3] === 1;
    const invDpr = dpr > 0 ? 1.0 / dpr : 1.0;

    const boxVisible = (lx, ly, lw, lh) => {
      const p0x = xf[0] * lx + xf[2] * ly + xf[4];
      const p0y = xf[1] * lx + xf[3] * ly + xf[5];
      const p1x = xf[0] * (lx + lw) + xf[2] * ly + xf[4];
      const p1y = xf[1] * (lx + lw) + xf[3] * ly + xf[5];
      const p2x = xf[0] * lx + xf[2] * (ly + lh) + xf[4];
      const p2y = xf[1] * lx + xf[3] * (ly + lh) + xf[5];
      const p3x = xf[0] * (lx + lw) + xf[2] * (ly + lh) + xf[4];
      const p3y = xf[1] * (lx + lw) + xf[3] * (ly + lh) + xf[5];
      const minX = Math.min(p0x, p1x, p2x, p3x);
      const maxX = Math.max(p0x, p1x, p2x, p3x);
      const minY = Math.min(p0y, p1y, p2y, p3y);
      const maxY = Math.max(p0y, p1y, p2y, p3y);
      return maxX >= clipX0 - 32 && minX <= clipX1 + 32 && maxY >= clipY0 - 32 && minY <= clipY1 + 32;
    };

    const emitEntry = (e, baseX, exactScreenPx = null) => {
      const gx = baseX - e.padX;
      const gy = y - e.ascent;
      const ox = xf[0] * gx + xf[2] * gy + xf[4];
      const oy = xf[1] * gx + xf[3] * gy + xf[5];
      const ux = xf[0] * e.logicalW, uy = xf[1] * e.logicalW;
      const vx = xf[2] * e.logicalH, vy = xf[3] * e.logicalH;
      const sx = exactScreenPx !== null ? exactScreenPx * invDpr : (isAxisAligned ? Math.round(ox * dpr) * invDpr : ox);
      const sy = isAxisAligned ? Math.round(oy * dpr) * invDpr : oy;
      this.pushUber(
        sx, sy, ux, uy, vx, vy, e.logicalW, e.logicalH,
        e.u0, e.v0, e.u1, e.v1,
        e.tinted ? cr : 1.0, e.tinted ? cg : 1.0, e.tinted ? cb : 1.0, ca,
        0, 0, 0, 0,
        0, 0, e.tinted ? 1.0 : 0.0, e.page === 0 ? 4.0 : 5.0,
        clipX0, clipY0, clipX1, clipY1,
        0, 0, 0, 0, null
      );
    };

    const direct = this.getAtlasEntry(txt, famCode, weight, sz, cr, cg, cb, dpr);
    if (direct) {
      const drawX = alignCode === 1 ? x - direct.adv * 0.5 : (alignCode === 2 ? x - direct.adv : x);
      emitEntry(direct, drawX);
      return;
    }

    // Oversized text (> single atlas page width):
    // Rasterize viewport-visible horizontal tiles of the full shaped string so grapheme clusters,
    // kerning, ligatures and bidi runs stay 100% intact, using full transformed bbox culling.
    const fontStr = this.resolveFontStr(famCode, weight, sz);
    const totalAdv = this.measureTextWidth(txt, fontStr);
    if (!(totalAdv > 0)) return;
    const baseX = alignCode === 1 ? x - totalAdv * 0.5 : (alignCode === 2 ? x - totalAdv : x);
    const ascentPx = Math.ceil(sz * 1.05);
    const logicalH = ascentPx + Math.ceil(sz * 0.42);
    const padX = Math.max(2, Math.ceil(sz * 0.15));
    if (!boxVisible(baseX - padX, y - ascentPx, totalAdv + padX * 2, logicalH)) return;

    // Partition directly on integer physical pixel boundaries so adjacent tiles share exact pixel edges
    // even at fractional DPR (e.g. 1.25 / 1.375 / 1.5), eliminating 1px seam overlap or gaps.
    const padLeftPx = Math.ceil(padX * dpr);
    const padRightPx = Math.ceil(padX * dpr);
    const totalPx = Math.max(1, Math.ceil(totalAdv * dpr));
    const maxTilePx = Math.max(64, Math.min(Math.floor((this.atlasSize - 64) * 0.5), this.atlasSize - 8 - padLeftPx - padRightPx));
    const baseScreenPx = isAxisAligned ? Math.round((baseX + xf[4]) * dpr) : 0;
    for (let px0 = 0; px0 < totalPx; px0 += maxTilePx) {
      const px1 = Math.min(totalPx, px0 + maxTilePx);
      const lpPx = px0 === 0 ? padLeftPx : 0;
      const rpPx = px1 >= totalPx ? padRightPx : 0;
      const tilePxW = (px1 - px0) + lpPx + rpPx;
      const tileStartCss = baseX + (px0 - lpPx) * invDpr;
      if (!boxVisible(tileStartCss, y - ascentPx, tilePxW * invDpr, logicalH)) continue;
      const te = this.getAtlasTileEntry(txt, px0, px1, lpPx, rpPx, famCode, weight, sz, cr, cg, cb, dpr);
      if (te) {
        emitEntry(te, baseX + px0 * invDpr, isAxisAligned ? (baseScreenPx + px0 - lpPx) : null);
      }
    }
  }

  getImageEntry(key) {
    if (!key) return null;
    let entry = this.imgCache.get(key);
    if (entry) return entry;
    entry = { tex: null, width: 0, height: 0, loaded: false };
    this.imgCache.set(key, entry);
    const img = new Image();
    img.decoding = "async";
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (this.disposed) return;
      const gl = this.gl;
      if (typeof gl.isContextLost === "function" && gl.isContextLost()) return;
      const tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      entry.tex = tex;
      entry.width = img.naturalWidth || img.width;
      entry.height = img.naturalHeight || img.height;
      entry.loaded = true;
      if (this.onImageReady) this.onImageReady();
    };
    img.src = key.startsWith("/") || key.startsWith("http") || key.startsWith("data:")
      ? key
      : `${this.assetsPrefix}${key}`;
    return entry;
  }

  ensureClearBgTex(cssW, cssH) {
    const cw = Math.max(1, Math.round(cssW));
    const ch = Math.max(1, Math.round(cssH));
    if (this.cacheClearBg && this.clearBgTex && this.clearBgW === cw && this.clearBgH === ch) {
      return this.clearBgTex;
    }
    if (!this.clearBgCanvas) this.clearBgCanvas = document.createElement("canvas");
    if (this.clearBgCanvas.width !== cw) this.clearBgCanvas.width = cw;
    if (this.clearBgCanvas.height !== ch) this.clearBgCanvas.height = ch;
    const octx = this.clearBgCanvas.getContext("2d");
    octx.save();
    octx.setTransform(1, 0, 0, 1, 0, 0);
    octx.clearRect(0, 0, cw, ch);
    try {
      this.onClearBg(octx, cssW, cssH);
    } finally {
      octx.restore();
    }
    const gl = this.gl;
    if (!this.clearBgTex) this.clearBgTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.clearBgTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.clearBgCanvas);
    this.clearBgW = cw;
    this.clearBgH = ch;
    return this.clearBgTex;
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    const gl = this.gl;
    try {
      for (const p of this.pages) {
        if (p && p.tex) gl.deleteTexture(p.tex);
      }
      if (this.dummyTex) gl.deleteTexture(this.dummyTex);
      if (this.clearBgTex) gl.deleteTexture(this.clearBgTex);
      if (this.polyMaskTex) gl.deleteTexture(this.polyMaskTex);
      for (const e of this.imgCache.values()) {
        if (e && e.tex) gl.deleteTexture(e.tex);
      }
      this.imgCache.clear();
      if (this.uberVbo) gl.deleteBuffer(this.uberVbo);
      if (this.polyVbo) gl.deleteBuffer(this.polyVbo);
      if (this.uberVao) gl.deleteVertexArray(this.uberVao);
      if (this.polyVao) gl.deleteVertexArray(this.polyVao);
      if (this.uberProg) gl.deleteProgram(this.uberProg);
      if (this.polyProg) gl.deleteProgram(this.polyProg);
    } catch (_) {}
  }

  ensureUberCap(needFloats) {
    if (needFloats <= this.uberBuf.length) return;
    let cap = this.uberBuf.length;
    while (cap < needFloats) cap *= 2;
    const next = new Float32Array(cap);
    next.set(this.uberBuf.subarray(0, this.uberLen));
    this.uberBuf = next;
  }

  ensurePolyCap(needFloats) {
    if (needFloats <= this.polyBuf.length) return;
    let cap = this.polyBuf.length;
    while (cap < needFloats) cap *= 2;
    const next = new Float32Array(cap);
    next.set(this.polyBuf.subarray(0, this.polyLen));
    this.polyBuf = next;
  }

  pushUber(
    ox, oy, ux, uy, vx, vy, lw, lh,
    c0r, c0g, c0b, c0a,
    c1r, c1g, c1b, c1a,
    c2r, c2g, c2b, c2a,
    p0, p1, p2, mode,
    clipX0, clipY0, clipX1, clipY1,
    e0, e1, e2, e3,
    imgTex
  ) {
    this.syncStencilClip();
    const off = this.uberLen;
    this.ensureUberCap(off + UBER_STRIDE_FLOATS);
    const b = this.uberBuf;
    b[off + 0] = ox;  b[off + 1] = oy;  b[off + 2] = ux;  b[off + 3] = uy;
    b[off + 4] = vx;  b[off + 5] = vy;  b[off + 6] = lw;  b[off + 7] = lh;
    b[off + 8] = c0r; b[off + 9] = c0g; b[off + 10] = c0b; b[off + 11] = c0a;
    b[off + 12] = c1r; b[off + 13] = c1g; b[off + 14] = c1b; b[off + 15] = c1a;
    b[off + 16] = c2r; b[off + 17] = c2g; b[off + 18] = c2b; b[off + 19] = c2a;
    b[off + 20] = p0; b[off + 21] = p1; b[off + 22] = p2; b[off + 23] = mode;
    b[off + 24] = clipX0; b[off + 25] = clipY0; b[off + 26] = clipX1; b[off + 27] = clipY1;
    b[off + 28] = e0; b[off + 29] = e1; b[off + 30] = e2; b[off + 31] = e3;
    const instIdx = off / UBER_STRIDE_FLOATS;
    this.uberLen = off + UBER_STRIDE_FLOATS;
    this.curPolyBatch = null;
    if (this.curUberBatch && (!imgTex || !this.curUberBatch.imgTex || this.curUberBatch.imgTex === imgTex)) {
      if (imgTex && !this.curUberBatch.imgTex) this.curUberBatch.imgTex = imgTex;
      this.curUberBatch.count++;
    } else {
      this.curUberBatch = { kind: 0, start: instIdx, count: 1, imgTex: imgTex || null };
      this.cmds.push(this.curUberBatch);
    }
  }

  beginPolyBatch(clipX0, clipY0, clipX1, clipY1) {
    this.syncStencilClip();
    this.curUberBatch = null;
    if (
      this.curPolyBatch &&
      this.curPolyBatch.cx0 === clipX0 &&
      this.curPolyBatch.cy0 === clipY0 &&
      this.curPolyBatch.cx1 === clipX1 &&
      this.curPolyBatch.cy1 === clipY1
    ) {
      return this.curPolyBatch;
    }
    this.curPolyBatch = {
      kind: 1,
      startVert: this.polyLen / 6,
      vertCount: 0,
      cx0: clipX0, cy0: clipY0, cx1: clipX1, cy1: clipY1,
    };
    this.cmds.push(this.curPolyBatch);
    return this.curPolyBatch;
  }

  pushPolyTri(batch, x0, y0, r0, g0, b0, a0, x1, y1, r1, g1, b1, a1, x2, y2, r2, g2, b2, a2) {
    const off = this.polyLen;
    this.ensurePolyCap(off + 18);
    const p = this.polyBuf;
    p[off + 0] = x0; p[off + 1] = y0; p[off + 2] = r0; p[off + 3] = g0; p[off + 4] = b0; p[off + 5] = a0;
    p[off + 6] = x1; p[off + 7] = y1; p[off + 8] = r1; p[off + 9] = g1; p[off + 10] = b1; p[off + 11] = a1;
    p[off + 12] = x2; p[off + 13] = y2; p[off + 14] = r2; p[off + 15] = g2; p[off + 16] = b2; p[off + 17] = a2;
    this.polyLen = off + 18;
    batch.vertCount += 3;
  }

  appendCircleStencilVerts(cx, cy, r, xf) {
    const rxEst = Math.hypot(xf[0], xf[1]) * r;
    const ryEst = Math.hypot(xf[2], xf[3]) * r;
    const segs = Math.max(16, Math.min(48, Math.ceil(Math.max(rxEst, ryEst) * 0.5) * 2));
    const startVert = this.polyLen / 6;
    this.ensurePolyCap(this.polyLen + segs * 18);
    const p = this.polyBuf;
    let off = this.polyLen;
    const scx = xf[0] * cx + xf[2] * cy + xf[4];
    const scy = xf[1] * cx + xf[3] * cy + xf[5];
    const step = (Math.PI * 2) / segs;
    let lx = cx + r, ly = cy;
    let px = xf[0] * lx + xf[2] * ly + xf[4];
    let py = xf[1] * lx + xf[3] * ly + xf[5];
    for (let i = 1; i <= segs; i++) {
      const ang = i * step;
      lx = cx + Math.cos(ang) * r;
      ly = cy + Math.sin(ang) * r;
      const nx = xf[0] * lx + xf[2] * ly + xf[4];
      const ny = xf[1] * lx + xf[3] * ly + xf[5];
      p[off + 0] = scx; p[off + 1] = scy; p[off + 2] = 0; p[off + 3] = 0; p[off + 4] = 0; p[off + 5] = 0;
      p[off + 6] = px;  p[off + 7] = py;  p[off + 8] = 0; p[off + 9] = 0; p[off + 10] = 0; p[off + 11] = 0;
      p[off + 12] = nx; p[off + 13] = ny; p[off + 14] = 0; p[off + 15] = 0; p[off + 16] = 0; p[off + 17] = 0;
      off += 18;
      px = nx; py = ny;
    }
    this.polyLen = off;
    return { startVert, vertCount: segs * 3 };
  }

  appendQuadStencilVerts(x0, y0, x1, y1, x2, y2, x3, y3, r = 0, g = 0, b = 0, a = 0) {
    const startVert = this.polyLen / 6;
    this.ensurePolyCap(this.polyLen + 36);
    const p = this.polyBuf;
    let off = this.polyLen;
    // Quad corners: (x0,y0)=TL, (x1,y1)=TR, (x2,y2)=BL, (x3,y3)=BR -> tris (0,1,3) and (0,3,2)
    p[off + 0] = x0; p[off + 1] = y0; p[off + 2] = r; p[off + 3] = g; p[off + 4] = b; p[off + 5] = a;
    p[off + 6] = x1; p[off + 7] = y1; p[off + 8] = r; p[off + 9] = g; p[off + 10] = b; p[off + 11] = a;
    p[off + 12] = x3; p[off + 13] = y3; p[off + 14] = r; p[off + 15] = g; p[off + 16] = b; p[off + 17] = a;
    p[off + 18] = x0; p[off + 19] = y0; p[off + 20] = r; p[off + 21] = g; p[off + 22] = b; p[off + 23] = a;
    p[off + 24] = x3; p[off + 25] = y3; p[off + 26] = r; p[off + 27] = g; p[off + 28] = b; p[off + 29] = a;
    p[off + 30] = x2; p[off + 31] = y2; p[off + 32] = r; p[off + 33] = g; p[off + 34] = b; p[off + 35] = a;
    this.polyLen = off + 36;
    return { startVert, vertCount: 6 };
  }

  emitStencilClipEntry(entry, isFirst) {
    this.curUberBatch = null;
    this.curPolyBatch = null;
    const v = entry.stencilKind === 1
      ? this.appendCircleStencilVerts(entry.cx, entry.cy, entry.r, entry.xf)
      : this.appendQuadStencilVerts(entry.qx0, entry.qy0, entry.qx1, entry.qy1, entry.qx2, entry.qy2, entry.qx3, entry.qy3);
    let fullStartVert = 0;
    if (!isFirst) {
      const fv = this.appendQuadStencilVerts(0, 0, this.frameCssW, 0, 0, this.frameCssH, this.frameCssW, this.frameCssH);
      fullStartVert = fv.startVert;
    }
    this.cmds.push({
      kind: 2, // stencil clip set (isFirst) or 2-bit intersection (nested, unlimited depth)
      isFirst,
      startVert: v.startVert,
      vertCount: v.vertCount,
      fullStartVert,
      cx0: entry.scx0, cy0: entry.scy0, cx1: entry.scx1, cy1: entry.scy1,
    });
  }

  emitStencilClipClearAndRebuild(activeStencilClips) {
    this.curUberBatch = null;
    this.curPolyBatch = null;
    const fv = this.appendQuadStencilVerts(0, 0, this.frameCssW, 0, 0, this.frameCssH, this.frameCssW, this.frameCssH);
    this.cmds.push({
      kind: 3, // clear clip mask bits 0xC0
      startVert: fv.startVert,
      vertCount: 6,
    });
    for (let i = 0; i < activeStencilClips.length; i++) {
      this.emitStencilClipEntry(activeStencilClips[i], i === 0);
    }
  }

  isSelfIntersectingPoly(xs, ys, n) {
    if (n < 4) return false;
    if (n > 256) return true; // route very large polys through exact non-zero winding
    for (let i = 0; i < n; i++) {
      const i2 = (i + 1) % n;
      const ax = xs[i], ay = ys[i], bx = xs[i2], by = ys[i2];
      const lenA = Math.hypot(bx - ax, by - ay);
      for (let j = i + 2; j < n; j++) {
        if (i === 0 && j === n - 1) continue;
        const j2 = (j + 1) % n;
        const cx = xs[j], cy = ys[j], dx = xs[j2], dy = ys[j2];
        const d1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        const d2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax);
        if (Math.abs(d1) <= 1e-6 && Math.abs(d2) <= 1e-6) {
          // Collinear segments: check 1D overlap (catches double-wound / coincident edges!)
          const minAx = Math.min(ax, bx), maxAx = Math.max(ax, bx);
          const minAy = Math.min(ay, by), maxAy = Math.max(ay, by);
          const minCx = Math.min(cx, dx), maxCx = Math.max(cx, dx);
          const minCy = Math.min(cy, dy), maxCy = Math.max(cy, dy);
          if (maxAx >= minCx - 1e-6 && maxCx >= minAx - 1e-6 &&
              maxAy >= minCy - 1e-6 && maxCy >= minAy - 1e-6 &&
              (lenA > 1e-6 || Math.hypot(dx - cx, dy - cy) > 1e-6)) {
            return true;
          }
          continue;
        }
        if ((d1 >= -1e-7 && d2 >= -1e-7) || (d1 <= 1e-7 && d2 <= 1e-7)) continue;
        const d3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx);
        const d4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx);
        if ((d3 >= -1e-7 && d4 >= -1e-7) || (d3 <= 1e-7 && d4 <= 1e-7)) continue;
        return true;
      }
    }
    return false;
  }

  syncStencilClip() {
    if (!this.gpuStencilNeedsClear && this.gpuStencilClipLen === this.activeStencilClips.length) return;
    this.curUberBatch = null;
    this.curPolyBatch = null;
    if (this.gpuStencilNeedsClear) {
      const fv = this.appendQuadStencilVerts(0, 0, this.frameCssW, 0, 0, this.frameCssH, this.frameCssW, this.frameCssH);
      this.cmds.push({ kind: 3, startVert: fv.startVert, vertCount: 6 });
      this.gpuStencilNeedsClear = false;
      this.gpuStencilClipLen = 0;
    }
    while (this.gpuStencilClipLen < this.activeStencilClips.length) {
      this.emitStencilClipEntry(this.activeStencilClips[this.gpuStencilClipLen], this.gpuStencilClipLen === 0);
      this.gpuStencilClipLen++;
    }
  }

  emitPolygonNonZeroMask(xs, ys, n, fr, fg, fb, fa, clipX0, clipY0, clipX1, clipY1) {
    // Exact Canvas2D nonzero rasterization into a viewport-clipped texture for high-vertex (>=180)
    // self-intersecting/multi-turn paths where 6-bit stencil winding could reach >= 64.
    let minX = xs[0], maxX = xs[0], minY = ys[0], maxY = ys[0];
    for (let i = 1; i < n; i++) {
      if (xs[i] < minX) minX = xs[i];
      if (xs[i] > maxX) maxX = xs[i];
      if (ys[i] < minY) minY = ys[i];
      if (ys[i] > maxY) maxY = ys[i];
    }
    const bx0 = Math.max(Math.floor(minX) - 1, Math.floor(clipX0));
    const by0 = Math.max(Math.floor(minY) - 1, Math.floor(clipY0));
    const bx1 = Math.min(Math.ceil(maxX) + 1, Math.ceil(clipX1));
    const by1 = Math.min(Math.ceil(maxY) + 1, Math.ceil(clipY1));
    const cssBw = bx1 - bx0, cssBh = by1 - by0;
    if (cssBw <= 0 || cssBh <= 0) return;

    const dpr = this.frameDpr || 1;
    const pxW = Math.min(this.atlasSize, Math.max(1, Math.ceil(cssBw * dpr)));
    const pxH = Math.min(this.atlasSize, Math.max(1, Math.ceil(cssBh * dpr)));
    const sx = pxW / cssBw, sy = pxH / cssBh;

    if (this.polyMaskUsedThisFrame && this.cmds.length > 0) {
      this.flushPending();
    }
    const sc = this.scratchCanvas;
    if (sc.width < pxW) sc.width = Math.max(pxW, sc.width * 2);
    if (sc.height < pxH) sc.height = Math.max(pxH, sc.height * 2);
    const sctx = this.scratchCtx;
    sctx.save();
    sctx.setTransform(1, 0, 0, 1, 0, 0);
    sctx.clearRect(0, 0, pxW, pxH);
    sctx.scale(sx, sy);
    sctx.translate(-bx0, -by0);
    sctx.beginPath();
    sctx.moveTo(xs[0], ys[0]);
    for (let i = 1; i < n; i++) sctx.lineTo(xs[i], ys[i]);
    sctx.closePath();
    sctx.fillStyle = `rgba(${Math.round(fr * 255)},${Math.round(fg * 255)},${Math.round(fb * 255)},${fa.toFixed(4)})`;
    sctx.fill("nonzero");
    sctx.restore();

    const gl = this.gl;
    if (!this.polyMaskTex) this.polyMaskTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.polyMaskTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, pxW, pxH, 0, gl.RGBA, gl.UNSIGNED_BYTE, sc);

    this.pushUber(
      bx0, by0, cssBw, 0, 0, cssBh, cssBw, cssBh,
      0, 0, 1, 1,
      1, 1, 1, 1,
      0, 0, 0, 0,
      0, 0, 0, 6.0,
      clipX0, clipY0, clipX1, clipY1,
      0, 0, 0, 0, this.polyMaskTex
    );
    this.polyMaskUsedThisFrame = true;
  }

  emitPolygonStencilWinding(xs, ys, n, fr, fg, fb, fa, clipX0, clipY0, clipX1, clipY1) {
    // Exact winding upper bound for any n-gon is |w| <= floor((n - 1) / 2); for n <= 127,
    // |w| <= 63 < 64 so 6-bit stencil (0x3F) can never wrap to 0. For n >= 128 use non-zero mask.
    if (n >= 128) {
      this.emitPolygonNonZeroMask(xs, ys, n, fr, fg, fb, fa, clipX0, clipY0, clipX1, clipY1);
      return;
    }
    this.syncStencilClip();
    this.curUberBatch = null;
    this.curPolyBatch = null;
    this.frameHasStencil = true;
    const fanStart = this.polyLen / 6;
    const triCount = n - 2;
    this.ensurePolyCap(this.polyLen + triCount * 18 + 36);
    const p = this.polyBuf;
    let off = this.polyLen;
    const x0 = xs[0], y0 = ys[0];
    let minX = x0, maxX = x0, minY = y0, maxY = y0;
    for (let i = 1; i < n; i++) {
      if (xs[i] < minX) minX = xs[i];
      if (xs[i] > maxX) maxX = xs[i];
      if (ys[i] < minY) minY = ys[i];
      if (ys[i] > maxY) maxY = ys[i];
    }
    for (let i = 1; i < n - 1; i++) {
      p[off + 0] = x0;        p[off + 1] = y0;        p[off + 2] = 0; p[off + 3] = 0; p[off + 4] = 0; p[off + 5] = 0;
      p[off + 6] = xs[i];     p[off + 7] = ys[i];     p[off + 8] = 0; p[off + 9] = 0; p[off + 10] = 0; p[off + 11] = 0;
      p[off + 12] = xs[i + 1]; p[off + 13] = ys[i + 1]; p[off + 14] = 0; p[off + 15] = 0; p[off + 16] = 0; p[off + 17] = 0;
      off += 18;
    }
    this.polyLen = off;
    const cover = this.appendQuadStencilVerts(minX - 1, minY - 1, maxX + 1, minY - 1, minX - 1, maxY + 1, maxX + 1, maxY + 1, fr, fg, fb, fa);
    this.cmds.push({
      kind: 4, // 2-pass non-zero stencil winding fill (uses bits 0..5; mathematically exact for n < 180)
      fanStart,
      fanCount: triCount * 3,
      coverStart: cover.startVert,
      cx0: clipX0, cy0: clipY0, cx1: clipX1, cy1: clipY1,
    });
  }

  emitPolygonFill(xs, ys, n, fr, fg, fb, fa, clipX0, clipY0, clipX1, clipY1) {
    if (n < 3) return;
    if (n >= 4 && this.isSelfIntersectingPoly(xs, ys, n)) {
      this.emitPolygonStencilWinding(xs, ys, n, fr, fg, fb, fa, clipX0, clipY0, clipX1, clipY1);
      return;
    }
    let area2 = 0;
    for (let i = 0, j = n - 1; i < n; j = i++) {
      area2 += xs[j] * ys[i] - xs[i] * ys[j];
    }
    if (Math.abs(area2) < 1e-6) return;
    const sign = area2 >= 0 ? 1 : -1;

    // Strict simple convex check: consistent turn sign AND total turning angle == +/-2*PI (rejects multi-turn polygons!)
    let isConvex = true;
    let turnSum = 0;
    let nonZeroEdges = 0;
    for (let i = 0; i < n; i++) {
      const i0 = (i + n - 1) % n, i2 = (i + 1) % n;
      const e1x = xs[i] - xs[i0], e1y = ys[i] - ys[i0];
      const e2x = xs[i2] - xs[i], e2y = ys[i2] - ys[i];
      if (Math.hypot(e1x, e1y) < 1e-6 || Math.hypot(e2x, e2y) < 1e-6) { isConvex = false; break; }
      nonZeroEdges++;
      const cross = e1x * e2y - e1y * e2x;
      if (cross * sign < -1e-5) { isConvex = false; break; }
      const dot = e1x * e2x + e1y * e2y;
      turnSum += Math.atan2(cross, dot);
    }
    if (isConvex && nonZeroEdges >= 3 && Math.abs(Math.abs(turnSum) - Math.PI * 2) > 0.05) {
      isConvex = false;
    }
    if ((isConvex && nonZeroEdges >= 3) || n === 3) {
      const batch = this.beginPolyBatch(clipX0, clipY0, clipX1, clipY1);
      const x0 = xs[0], y0 = ys[0];
      for (let i = 1; i < n - 1; i++) {
        this.pushPolyTri(batch, x0, y0, fr, fg, fb, fa, xs[i], ys[i], fr, fg, fb, fa, xs[i + 1], ys[i + 1], fr, fg, fb, fa);
      }
      return;
    }

    // Ear-clipping triangulation for simple concave polygons.
    // Sync stencil clip BEFORE snapshotting rollback cursors so rollback never deletes queued stencil commands!
    this.syncStencilClip();
    if (this.tmpIdx.length < n) this.tmpIdx = new Int32Array(Math.max(n, this.tmpIdx.length * 2));
    const idx = this.tmpIdx;
    for (let i = 0; i < n; i++) idx[i] = i;
    const savedPolyLen = this.polyLen;
    const savedCmdLen = this.cmds.length;
    const savedCurPolyBatch = this.curPolyBatch;
    const savedBatchVerts = savedCurPolyBatch ? savedCurPolyBatch.vertCount : 0;
    const batch = this.beginPolyBatch(clipX0, clipY0, clipX1, clipY1);
    let rem = n;
    let guard = rem * rem + 16;
    let cursor = 0;
    while (rem > 3 && guard-- > 0) {
      let clipped = false;
      for (let k = 0; k < rem; k++) {
        const cur = (cursor + k) % rem;
        const ip = idx[(cur + rem - 1) % rem];
        const ic = idx[cur];
        const inx = idx[(cur + 1) % rem];
        const ax = xs[ip], ay = ys[ip], bx = xs[ic], by = ys[ic], cx = xs[inx], cy = ys[inx];
        const cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        if (cross * sign <= 1e-6) continue;

        let inside = false;
        for (let m = 0; m < rem; m++) {
          const im = idx[m];
          if (im === ip || im === ic || im === inx) continue;
          const px = xs[im], py = ys[im];
          const c1 = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) * sign;
          const c2 = ((cx - bx) * (py - by) - (cy - by) * (px - bx)) * sign;
          const c3 = ((ax - cx) * (py - cy) - (ay - cy) * (px - cx)) * sign;
          if (c1 >= -1e-6 && c2 >= -1e-6 && c3 >= -1e-6) { inside = true; break; }
        }
        if (inside) continue;

        this.pushPolyTri(batch, ax, ay, fr, fg, fb, fa, bx, by, fr, fg, fb, fa, cx, cy, fr, fg, fb, fa);
        for (let m = cur; m < rem - 1; m++) idx[m] = idx[m + 1];
        rem--;
        cursor = cur % rem;
        clipped = true;
        break;
      }
      if (!clipped) break;
    }
    if (rem === 3) {
      const a = idx[0], b = idx[1], c = idx[2];
      this.pushPolyTri(batch, xs[a], ys[a], fr, fg, fb, fa, xs[b], ys[b], fr, fg, fb, fa, xs[c], ys[c], fr, fg, fb, fa);
    } else if (rem > 3) {
      // Roll back partial ear-clipping and use exact non-zero stencil winding
      this.polyLen = savedPolyLen;
      this.cmds.length = savedCmdLen;
      this.curPolyBatch = savedCurPolyBatch;
      if (savedCurPolyBatch) savedCurPolyBatch.vertCount = savedBatchVerts;
      this.emitPolygonStencilWinding(xs, ys, n, fr, fg, fb, fa, clipX0, clipY0, clipX1, clipY1);
    }
  }

  emitPolygonStrokeLocal(f64, ptBase, n, lw, xf, sr, sg, sb, sa, clipX0, clipY0, clipX1, clipY1) {
    if (n < 2 || !Number.isFinite(lw) || lw <= 0 || sa <= 0.001) return;
    const hw = lw * 0.5;
    const batch = this.beginPolyBatch(clipX0, clipY0, clipX1, clipY1);
    const tx = (lx, ly) => xf[0] * lx + xf[2] * ly + xf[4];
    const ty = (lx, ly) => xf[1] * lx + xf[3] * ly + xf[5];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      const x1 = f64[ptBase + i * 2], y1 = f64[ptBase + i * 2 + 1];
      const x2 = f64[ptBase + j * 2], y2 = f64[ptBase + j * 2 + 1];
      const dx = x2 - x1, dy = y2 - y1;
      const len = Math.hypot(dx, dy);
      if (len < 1e-5) continue;
      const nx = (-dy / len) * hw, ny = (dx / len) * hw;
      const ax = tx(x1 + nx, y1 + ny), ay = ty(x1 + nx, y1 + ny);
      const bx = tx(x2 + nx, y2 + ny), by = ty(x2 + nx, y2 + ny);
      const cx = tx(x2 - nx, y2 - ny), cy = ty(x2 - nx, y2 - ny);
      const ex = tx(x1 - nx, y1 - ny), ey = ty(x1 - nx, y1 - ny);
      this.pushPolyTri(batch, ax, ay, sr, sg, sb, sa, bx, by, sr, sg, sb, sa, cx, cy, sr, sg, sb, sa);
      this.pushPolyTri(batch, ax, ay, sr, sg, sb, sa, cx, cy, sr, sg, sb, sa, ex, ey, sr, sg, sb, sa);
      if (hw >= 0.4) {
        const segs = 6;
        const c0x = tx(x1, y1), c0y = ty(x1, y1);
        let px = tx(x1 + hw, y1), py = ty(x1 + hw, y1);
        for (let k = 1; k <= segs; k++) {
          const ang = (k * Math.PI * 2) / segs;
          const qx = tx(x1 + Math.cos(ang) * hw, y1 + Math.sin(ang) * hw);
          const qy = ty(x1 + Math.cos(ang) * hw, y1 + Math.sin(ang) * hw);
          this.pushPolyTri(batch, c0x, c0y, sr, sg, sb, sa, px, py, sr, sg, sb, sa, qx, qy, sr, sg, sb, sa);
          px = qx; py = qy;
        }
      }
    }
  }

  renderDrawList(i32, f64, wordCount, getStr, cssW, cssH, dpr, imeHandlers, imeClip) {
    let frameIme = null;
    let seenImeId = "";
    const gl = this.gl;
    const pxW = Math.max(1, Math.round(cssW * dpr));
    const pxH = Math.max(1, Math.round(cssH * dpr));
    if (this.canvas.width !== pxW) this.canvas.width = pxW;
    if (this.canvas.height !== pxH) this.canvas.height = pxH;

    this.uberLen = 0;
    this.polyLen = 0;
    this.cmds.length = 0;
    this.curUberBatch = null;
    this.curPolyBatch = null;
    this.pageUsedThisFrame[0] = false;
    this.pageUsedThisFrame[1] = false;
    this.frameCleared = false;
    this.framePxW = pxW;
    this.framePxH = pxH;
    this.frameCssW = cssW;
    this.frameCssH = cssH;
    this.frameDpr = dpr;
    this.frameHasStencil = false;
    this.frameStencilClipActive = false;
    this.activeStencilClips = [];
    this.gpuStencilClipLen = 0;
    this.gpuStencilNeedsClear = false;
    const activeStencilClips = this.activeStencilClips;

    // 2D affine transform stack: [a, b, c, d, tx, ty]
    // Screen point: x' = a*x + c*y + tx, y' = b*x + d*y + ty
    const xfStack = [[1, 0, 0, 1, 0, 0]];
    let xf = xfStack[0];
    // Clip stack entry: { x0, y0, x1, y1, stencilKind: 0=none|1=circle|2=quad, ... }
    void imeClip;
    const clipStack = [{ x0: 0, y0: 0, x1: cssW, y1: cssH, stencilKind: 0 }];
    let clip = clipStack[0];

    const uR = (c) => (((c >>> 24) & 255) / 255);
    const uG = (c) => (((c >>> 16) & 255) / 255);
    const uB = (c) => (((c >>> 8) & 255) / 255);
    const uA = (c) => ((c & 255) / 255);

    let w = 0;
    while (w < wordCount) {
      const op = i32[w * 2];
      const aux = i32[w * 2 + 1];
      switch (op) {
        case 1: { // OP_CLEAR_BG (3 words)
          if (w + 3 > wordCount) { w = wordCount; break; }
          const topU = (i32[(w + 1) * 2] >>> 0) || 0xf8fafcff;
          const midU = (i32[(w + 1) * 2 + 1] >>> 0) || topU;
          const botU = (i32[(w + 2) * 2] >>> 0) || midU;
          this.pushUber(
            0, 0, cssW, 0, 0, cssH, cssW, cssH,
            uR(topU), uG(topU), uB(topU), uA(topU),
            uR(midU), uG(midU), uB(midU), uA(midU),
            uR(botU), uG(botU), uB(botU), uA(botU),
            0, 0, 0, 1.0,
            clip.x0, clip.y0, clip.x1, clip.y1,
            0, 0, 0, 0, null
          );
          if (this.onClearBg) {
            const bgTex = this.ensureClearBgTex(cssW, cssH);
            this.pushUber(
              0, 0, cssW, 0, 0, cssH, cssW, cssH,
              0, 0, 1, 1,
              1, 1, 1, 1,
              0, 0, 0, 0,
              0, 0, 0, 6.0,
              clip.x0, clip.y0, clip.x1, clip.y1,
              0, 0, 0, 0, bgTex
            );
          }
          w += 3;
          break;
        }
        case 2: { // OP_RECT (11 words)
          if (w + 11 > wordCount) { w = wordCount; break; }
          const x = f64[w + 1], y = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4], rad = f64[w + 5];
          const fillTop = i32[(w + 6) * 2] >>> 0, fillBot = i32[(w + 6) * 2 + 1] >>> 0;
          const bdCol = i32[(w + 7) * 2] >>> 0, shCol = i32[(w + 7) * 2 + 1] >>> 0;
          const lw = f64[w + 8], shY = f64[w + 9], shBlur = f64[w + 10];
          if (rw > 0 && rh > 0) {
            const ox = xf[0] * x + xf[2] * y + xf[4];
            const oy = xf[1] * x + xf[3] * y + xf[5];
            const ux = xf[0] * rw, uy = xf[1] * rw;
            const vx = xf[2] * rh, vy = xf[3] * rh;
            if (shCol !== 0 && shBlur > 0) {
              const sox = ox + xf[2] * shY, soy = oy + xf[3] * shY;
              this.pushUber(
                sox, soy, ux, uy, vx, vy, rw, rh,
                uR(shCol), uG(shCol), uB(shCol), uA(shCol),
                0, 0, 0, 0, 0, 0, 0, 0,
                rad, 0, shBlur, 7.0,
                clip.x0, clip.y0, clip.x1, clip.y1,
                0, 0, 0, 0, null
              );
            }
            const f1 = fillTop || fillBot;
            const f2 = fillBot || fillTop;
            if (f1 !== 0 || (bdCol !== 0 && lw > 0)) {
              this.pushUber(
                ox, oy, ux, uy, vx, vy, rw, rh,
                f1 ? uR(f1) : 0, f1 ? uG(f1) : 0, f1 ? uB(f1) : 0, f1 ? uA(f1) : 0,
                f2 ? uR(f2) : 0, f2 ? uG(f2) : 0, f2 ? uB(f2) : 0, f2 ? uA(f2) : 0,
                bdCol ? uR(bdCol) : 0, bdCol ? uG(bdCol) : 0, bdCol ? uB(bdCol) : 0, bdCol ? uA(bdCol) : 0,
                rad, lw, 0, 0.0,
                clip.x0, clip.y0, clip.x1, clip.y1,
                0, 0, 0, 0, null
              );
            }
          }
          w += 11;
          break;
        }
        case 3: { // OP_PROGRESS_BAR (10 words)
          if (w + 10 > wordCount) { w = wordCount; break; }
          const x = f64[w + 1], y = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4], rad = f64[w + 5];
          const ratio = f64[w + 6], trail = f64[w + 7];
          const cStart = i32[(w + 8) * 2] >>> 0, cEnd = (i32[(w + 8) * 2 + 1] >>> 0) || cStart;
          const cTrail = i32[(w + 9) * 2] >>> 0, cTrack = i32[(w + 9) * 2 + 1] >>> 0;
          if (rw > 0 && rh > 0) {
            const emitBar = (bw, col0, col1) => {
              const ox = xf[0] * x + xf[2] * y + xf[4];
              const oy = xf[1] * x + xf[3] * y + xf[5];
              const ux = xf[0] * bw, uy = xf[1] * bw;
              const vx = xf[2] * rh, vy = xf[3] * rh;
              this.pushUber(
                ox, oy, ux, uy, vx, vy, bw, rh,
                uR(col0), uG(col0), uB(col0), uA(col0),
                uR(col1), uG(col1), uB(col1), uA(col1),
                0, 0, 0, 0,
                rad, 0, 0, 0.0,
                clip.x0, clip.y0, clip.x1, clip.y1,
                1.0, 0, 0, 0, null
              );
            };
            if (cTrack !== 0) emitBar(rw, cTrack, cTrack);
            if (trail > ratio + 0.004 && cTrail !== 0) emitBar(rw * trail, cTrail, cTrail);
            if (ratio > 0.003 && cStart !== 0) emitBar(Math.max(rh, rw * ratio), cStart, cEnd);
          }
          w += 10;
          break;
        }
        case 4: { // OP_ELLIPSE (7 words)
          if (w + 7 > wordCount) { w = wordCount; break; }
          const cx = f64[w + 1], cy = f64[w + 2], rx = f64[w + 3], ry = f64[w + 4];
          const fillCol = i32[(w + 5) * 2] >>> 0, strokeCol = i32[(w + 5) * 2 + 1] >>> 0;
          const lw = f64[w + 6];
          if (rx > 0 && ry > 0 && (fillCol !== 0 || (strokeCol !== 0 && lw > 0))) {
            const x = cx - rx, y = cy - ry, rw = rx * 2, rh = ry * 2;
            const ox = xf[0] * x + xf[2] * y + xf[4];
            const oy = xf[1] * x + xf[3] * y + xf[5];
            const ux = xf[0] * rw, uy = xf[1] * rw;
            const vx = xf[2] * rh, vy = xf[3] * rh;
            this.pushUber(
              ox, oy, ux, uy, vx, vy, rw, rh,
              fillCol ? uR(fillCol) : 0, fillCol ? uG(fillCol) : 0, fillCol ? uB(fillCol) : 0, fillCol ? uA(fillCol) : 0,
              0, 0, 0, 0,
              strokeCol ? uR(strokeCol) : 0, strokeCol ? uG(strokeCol) : 0, strokeCol ? uB(strokeCol) : 0, strokeCol ? uA(strokeCol) : 0,
              0, lw, 0, 2.0,
              clip.x0, clip.y0, clip.x1, clip.y1,
              0, 0, 0, 0, null
            );
          }
          w += 7;
          break;
        }
        case 5: { // OP_LINE (7 words) — split & evaluate in local space, then transform by full 2x2 matrix
          if (w + 7 > wordCount) { w = wordCount; break; }
          const x1 = f64[w + 1], y1 = f64[w + 2], x2 = f64[w + 3], y2 = f64[w + 4], lw = f64[w + 5];
          const col = i32[(w + 6) * 2] >>> 0;
          if (col !== 0 && Number.isFinite(lw) && lw > 0 &&
              Number.isFinite(x1) && Number.isFinite(y1) && Number.isFinite(x2) && Number.isFinite(y2)) {
            const ldx = x2 - x1, ldy = y2 - y1;
            const localLen = Math.hypot(ldx, ldy);
            const dirX = localLen > 1e-5 ? ldx / localLen : 1;
            const dirY = localLen > 1e-5 ? ldy / localLen : 0;
            const normX = -dirY, normY = dirX;
            const hw = lw * 0.5;
            const cr = uR(col), cg = uG(col), cb = uB(col), ca = uA(col);
            const uxUnit = xf[0] * dirX + xf[2] * dirY;
            const uyUnit = xf[1] * dirX + xf[3] * dirY;
            const vxUnit = xf[0] * normX + xf[2] * normY;
            const vyUnit = xf[1] * normX + xf[3] * normY;
            const screenScaleAlong = Math.hypot(uxUnit, uyUnit);
            const screenScalePerp = Math.hypot(vxUnit, vyUnit);
            if (screenScaleAlong > 1e-6 || screenScalePerp > 1e-6) {
              const emitLocalSeg = (d0, d1, dashedFlag) => {
                const sLen = Math.max(0, d1 - d0);
                const totalLen = sLen + lw;
                const lax = x1 + dirX * (d0 - hw) - normX * hw;
                const lay = y1 + dirY * (d0 - hw) - normY * hw;
                const ox = xf[0] * lax + xf[2] * lay + xf[4];
                const oy = xf[1] * lax + xf[3] * lay + xf[5];
                this.pushUber(
                  ox, oy,
                  uxUnit * totalLen, uyUnit * totalLen,
                  vxUnit * lw, vyUnit * lw,
                  totalLen, lw,
                  cr, cg, cb, ca,
                  0, 0, 0, 0, 0, 0, 0, 0,
                  sLen, lw, dashedFlag, 3.0,
                  clip.x0, clip.y0, clip.x1, clip.y1,
                  0, 0, 0, 0, null
                );
              };
              const dashedFlag = (aux & 1) !== 0 && localLen > 0.1 ? 1.0 : 0.0;
              emitLocalSeg(0, localLen, dashedFlag);
            }
          }
          w += 7;
          break;
        }
        case 6: { // OP_POLYGON (3 + 2*N words)
          const nPts = aux;
          if (nPts < 0 || w + 3 > wordCount || nPts > ((wordCount - w - 3) >>> 1)) { w = wordCount; break; }
          const fillCol = i32[(w + 1) * 2] >>> 0, strokeCol = i32[(w + 1) * 2 + 1] >>> 0;
          const lw = f64[w + 2];
          if (nPts >= 2 && (fillCol !== 0 || (strokeCol !== 0 && lw > 0))) {
            if (this.tmpPolyX.length < nPts) {
              const nc = Math.max(nPts, this.tmpPolyX.length * 2);
              this.tmpPolyX = new Float64Array(nc);
              this.tmpPolyY = new Float64Array(nc);
            }
            const xs = this.tmpPolyX, ys = this.tmpPolyY;
            for (let i = 0; i < nPts; i++) {
              const px = f64[w + 3 + i * 2], py = f64[w + 4 + i * 2];
              xs[i] = xf[0] * px + xf[2] * py + xf[4];
              ys[i] = xf[1] * px + xf[3] * py + xf[5];
            }
            if (fillCol !== 0 && nPts >= 3) {
              this.emitPolygonFill(xs, ys, nPts, uR(fillCol), uG(fillCol), uB(fillCol), uA(fillCol), clip.x0, clip.y0, clip.x1, clip.y1);
            }
            if (strokeCol !== 0 && lw > 0) {
              this.emitPolygonStrokeLocal(f64, w + 3, nPts, lw, xf, uR(strokeCol), uG(strokeCol), uB(strokeCol), uA(strokeCol), clip.x0, clip.y0, clip.x1, clip.y1);
            }
          }
          w += 3 + nPts * 2;
          break;
        }
        case 7: { // OP_RIBBON (3 + 3*N words)
          const nPts = aux;
          if (nPts < 0 || w + 3 > wordCount || nPts > Math.floor((wordCount - w - 3) / 3)) { w = wordCount; break; }
          const rawCol = i32[(w + 1) * 2] >>> 0;
          const baseAlpha = f64[w + 2];
          if (nPts >= 2 && rawCol !== 0 && baseAlpha > 0.001) {
            if (this.tmpRibLx.length < nPts) {
              const nc = Math.max(nPts, this.tmpRibLx.length * 2);
              this.tmpRibLx = new Float64Array(nc);
              this.tmpRibLy = new Float64Array(nc);
              this.tmpRibRx = new Float64Array(nc);
              this.tmpRibRy = new Float64Array(nc);
            }
            const lx = this.tmpRibLx, ly = this.tmpRibLy, rx = this.tmpRibRx, ry = this.tmpRibRy;
            const r = uR(rawCol), g = uG(rawCol), b = uB(rawCol);
            const a0 = uA(rawCol) * baseAlpha;
            for (let i = 0; i < nPts; i++) {
              const prev = w + 3 + Math.max(0, i - 1) * 3;
              const curr = w + 3 + i * 3;
              const next = w + 3 + Math.min(nPts - 1, i + 1) * 3;
              let tx = f64[next] - f64[prev], ty = f64[next + 1] - f64[prev + 1];
              const len = Math.hypot(tx, ty) || 1;
              tx /= len; ty /= len;
              const nx = -ty, ny = tx;
              const taper = 0.18 + 0.82 * (i / (nPts - 1));
              const hw = Math.max(0.4, f64[curr + 2] * 0.5 * taper);
              const cx = f64[curr], cy = f64[curr + 1];
              const plx = cx + nx * hw, ply = cy + ny * hw;
              const prx = cx - nx * hw, pry = cy - ny * hw;
              lx[i] = xf[0] * plx + xf[2] * ply + xf[4];
              ly[i] = xf[1] * plx + xf[3] * ply + xf[5];
              rx[i] = xf[0] * prx + xf[2] * pry + xf[4];
              ry[i] = xf[1] * prx + xf[3] * pry + xf[5];
            }
            const batch = this.beginPolyBatch(clip.x0, clip.y0, clip.x1, clip.y1);
            const invNm1 = 1.0 / (nPts - 1);
            const alphaAt = (t) => {
              const k = t < 0.55 ? 0.06 + (0.55 - 0.06) * (t / 0.55) : 0.55 + (1.0 - 0.55) * ((t - 0.55) / 0.45);
              return a0 * k;
            };
            for (let i = 0; i < nPts - 1; i++) {
              const al0 = alphaAt(i * invNm1);
              const al1 = alphaAt((i + 1) * invNm1);
              this.pushPolyTri(batch, lx[i], ly[i], r, g, b, al0, lx[i + 1], ly[i + 1], r, g, b, al1, rx[i + 1], ry[i + 1], r, g, b, al1);
              this.pushPolyTri(batch, lx[i], ly[i], r, g, b, al0, rx[i + 1], ry[i + 1], r, g, b, al1, rx[i], ry[i], r, g, b, al0);
            }
          }
          w += 3 + nPts * 3;
          break;
        }
        case 8: { // OP_TEXT (5 words)
          if (w + 5 > wordCount) { w = wordCount; break; }
          const x = f64[w + 1], y = f64[w + 2], sz = f64[w + 3];
          const txt = getStr(aux);
          const styleBits = i32[(w + 4) * 2], col = i32[(w + 4) * 2 + 1] >>> 0;
          if (txt && col !== 0) {
            const famCode = (styleBits >>> 16) & 255;
            const alignCode = (styleBits >>> 8) & 255;
            const weight = Math.max(100, Math.min(900, (styleBits & 255) * 100));
            this.emitTextRun(txt, x, y, famCode, weight, sz, alignCode, uR(col), uG(col), uB(col), uA(col), dpr, xf, clip.x0, clip.y0, clip.x1, clip.y1);
          }
          w += 5;
          break;
        }
        case 9: { // OP_IMAGE (7 words)
          if (w + 7 > wordCount) { w = wordCount; break; }
          const key = getStr(aux);
          const x = f64[w + 1], y = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4], rad = f64[w + 5], al = f64[w + 6];
          if (rw > 0 && rh > 0 && al > 0.001) {
            const ox = xf[0] * x + xf[2] * y + xf[4];
            const oy = xf[1] * x + xf[3] * y + xf[5];
            const ux = xf[0] * rw, uy = xf[1] * rw;
            const vx = xf[2] * rh, vy = xf[3] * rh;
            const ie = this.getImageEntry(key);
            if (ie && ie.loaded && ie.tex) {
              this.pushUber(
                ox, oy, ux, uy, vx, vy, rw, rh,
                0, 0, 1, 1,
                1, 1, 1, al,
                0, 0, 0, 0,
                rad, 0, 0, 6.0,
                clip.x0, clip.y0, clip.x1, clip.y1,
                0, 0, 0, 0, ie.tex
              );
            } else {
              this.pushUber(
                ox, oy, ux, uy, vx, vy, rw, rh,
                0.5, 0.5, 0.5, 0.14 * al,
                0.5, 0.5, 0.5, 0.14 * al,
                0, 0, 0, 0,
                rad, 0, 0, 0.0,
                clip.x0, clip.y0, clip.x1, clip.y1,
                0, 0, 0, 0, null
              );
            }
          }
          w += 7;
          break;
        }
        case 10: { // OP_PUSH_CLIP (5 words)
          if (w + 5 > wordCount) { w = wordCount; break; }
          const rx = f64[w + 1], ry = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4];
          const x0 = xf[0] * rx + xf[2] * ry + xf[4];
          const y0 = xf[1] * rx + xf[3] * ry + xf[5];
          const x1 = xf[0] * (rx + rw) + xf[2] * ry + xf[4];
          const y1 = xf[1] * (rx + rw) + xf[3] * ry + xf[5];
          const x2 = xf[0] * rx + xf[2] * (ry + rh) + xf[4];
          const y2 = xf[1] * rx + xf[3] * (ry + rh) + xf[5];
          const x3 = xf[0] * (rx + rw) + xf[2] * (ry + rh) + xf[4];
          const y3 = xf[1] * (rx + rw) + xf[3] * (ry + rh) + xf[5];
          const nx0 = Math.max(clip.x0, Math.min(x0, x1, x2, x3));
          const ny0 = Math.max(clip.y0, Math.min(y0, y1, y2, y3));
          const nx1 = Math.min(clip.x1, Math.max(x0, x1, x2, x3));
          const ny1 = Math.min(clip.y1, Math.max(y0, y1, y2, y3));
          const isAxisAligned =
            (Math.abs(xf[1]) < 1e-6 && Math.abs(xf[2]) < 1e-6) ||
            (Math.abs(xf[0]) < 1e-6 && Math.abs(xf[3]) < 1e-6);
          if (isAxisAligned) {
            clip = { x0: nx0, y0: ny0, x1: Math.max(nx0, nx1), y1: Math.max(ny0, ny1), stencilKind: 0 };
          } else {
            this.frameHasStencil = true;
            const stEntry = {
              stencilKind: 2,
              qx0: x0, qy0: y0, qx1: x1, qy1: y1, qx2: x2, qy2: y2, qx3: x3, qy3: y3,
              scx0: clip.x0, scy0: clip.y0, scx1: clip.x1, scy1: clip.y1,
            };
            activeStencilClips.push(stEntry);
            clip = { x0: nx0, y0: ny0, x1: Math.max(nx0, nx1), y1: Math.max(ny0, ny1), stencilKind: 2 };
          }
          clipStack.push(clip);
          w += 5;
          break;
        }
        case 11: { // OP_POP_CLIP (1 word)
          if (clipStack.length > 1) {
            const popped = clipStack.pop();
            clip = clipStack[clipStack.length - 1];
            if (popped.stencilKind !== 0 && activeStencilClips.length > 0) {
              activeStencilClips.pop();
              if (activeStencilClips.length < this.gpuStencilClipLen) {
                this.gpuStencilClipLen = 0;
                this.gpuStencilNeedsClear = true;
              }
            }
          }
          w += 1;
          break;
        }
        case 12: { // OP_PUSH_TRANSFORM (6 words)
          if (w + 6 > wordCount) { w = wordCount; break; }
          const tx = f64[w + 1], ty = f64[w + 2], sx = f64[w + 3], sy = f64[w + 4], rotDeg = f64[w + 5];
          let ma = sx, mb = 0, mc = 0, md = sy;
          if (rotDeg !== 0) {
            const rad = (rotDeg * Math.PI) / 180;
            const cs = Math.cos(rad), sn = Math.sin(rad);
            ma = cs * sx; mb = sn * sx; mc = -sn * sy; md = cs * sy;
          }
          const nextXf = [
            xf[0] * ma + xf[2] * mb,
            xf[1] * ma + xf[3] * mb,
            xf[0] * mc + xf[2] * md,
            xf[1] * mc + xf[3] * md,
            xf[0] * tx + xf[2] * ty + xf[4],
            xf[1] * tx + xf[3] * ty + xf[5],
          ];
          xfStack.push(nextXf);
          xf = nextXf;
          w += 6;
          break;
        }
        case 13: { // OP_POP_TRANSFORM (1 word)
          if (xfStack.length > 1) {
            xfStack.pop();
            xf = xfStack[xfStack.length - 1];
          }
          w += 1;
          break;
        }
        case 14: { // OP_IME_INPUT (10 words)
          if (w + 10 > wordCount) { w = wordCount; break; }
          const id = getStr(aux);
          const val = getStr(i32[(w + 1) * 2]);
          const ph = getStr(i32[(w + 1) * 2 + 1]);
          const bx = f64[w + 2], by = f64[w + 3], bw = f64[w + 4], bh = f64[w + 5];
          const padX = f64[w + 6], sz = f64[w + 7];
          const styleBits = i32[(w + 8) * 2], textCol = i32[(w + 8) * 2 + 1] >>> 0;
          const phCol = i32[(w + 9) * 2] >>> 0, caretCol = i32[(w + 9) * 2 + 1] >>> 0;
          const famCode = (styleBits >>> 16) & 255;
          const weight = Math.max(100, Math.min(900, (styleBits & 255) * 100));
          const fontStr = this.resolveFontStr(famCode, weight, sz);
          const st = imeHandlers.resolveImeState(id, val, bx, by, bw, bh, padX, fontStr, (s) => this.measureTextWidth(s, fontStr));
          seenImeId = id;
          frameIme = st.frameIme;

          const ix = bx + padX;
          const iw = Math.max(4, bw - padX * 2);
          const ty = by + bh * 0.5 + sz * 0.36;
          const icx0 = Math.max(clip.x0, ix - 1);
          const icy0 = Math.max(clip.y0, by + 2);
          const icx1 = Math.min(clip.x1, ix + iw + 1);
          const icy1 = Math.min(clip.y1, by + bh - 2);

          if (st.selEnd > st.selStart && st.liveVal.length > 0) {
            const selStartW = st.selStart > 0 ? this.measureTextWidth(st.liveVal.slice(0, st.selStart), fontStr) : 0;
            const selEndW = st.selEnd > 0 ? this.measureTextWidth(st.liveVal.slice(0, st.selEnd), fontStr) : 0;
            const sx = ix + selStartW - st.scrollX;
            const sw = Math.max(2, selEndW - selStartW);
            const sh = sz * 1.24;
            const sy = by + (bh - sh) * 0.5;
            this.pushUber(
              sx, sy, sw, 0, 0, sh, sw, sh,
              59 / 255, 130 / 255, 246 / 255, 0.28,
              59 / 255, 130 / 255, 246 / 255, 0.28,
              0, 0, 0, 0, 0, 0, 0, 0.0,
              icx0, icy0, icx1, icy1, 0, 0, 0, 0, null
            );
          }

          const displayStr = st.liveVal.length === 0 ? ph : st.liveVal;
          const drawCol = st.liveVal.length === 0 ? phCol : textCol;
          if (displayStr && drawCol !== 0) {
            const textX = st.liveVal.length === 0 ? ix : ix - st.scrollX;
            this.emitTextRun(displayStr, textX, ty, famCode, weight, sz, 0, uR(drawCol), uG(drawCol), uB(drawCol), uA(drawCol), dpr, [1, 0, 0, 1, 0, 0], icx0, icy0, icx1, icy1);
          }

          if (st.blinkOn && caretCol !== 0 && st.selStart === st.selEnd) {
            const padAfter = st.caretIdx >= st.liveVal.length && st.liveVal.length > 0 ? 1.0 : 0.0;
            const cx = ix + st.prefixW - st.scrollX + padAfter;
            const ch = sz * 1.18;
            const cy = by + (bh - ch) * 0.5;
            this.pushUber(
              cx, cy, 1.6, 0, 0, ch, 1.6, ch,
              uR(caretCol), uG(caretCol), uB(caretCol), uA(caretCol),
              uR(caretCol), uG(caretCol), uB(caretCol), uA(caretCol),
              0, 0, 0, 0, 0.8, 0, 0, 0.0,
              icx0, icy0, icx1, icy1, 0, 0, 0, 0, null
            );
          }
          w += 10;
          break;
        }
        case 15: { // OP_IME_CLEAR (1 word)
          frameIme = null;
          seenImeId = "";
          w += 1;
          break;
        }
        case 16: { // OP_PUSH_CIRCLE_CLIP (4 words)
          if (w + 4 > wordCount) { w = wordCount; break; }
          const cx = f64[w + 1], cy = f64[w + 2], r = Math.max(0, f64[w + 3]);
          const xfCopy = [xf[0], xf[1], xf[2], xf[3], xf[4], xf[5]];
          this.frameHasStencil = true;
          const stEntry = {
            stencilKind: 1, cx, cy, r, xf: xfCopy,
            scx0: clip.x0, scy0: clip.y0, scx1: clip.x1, scy1: clip.y1,
          };
          activeStencilClips.push(stEntry);
          clip = { x0: clip.x0, y0: clip.y0, x1: clip.x1, y1: clip.y1, stencilKind: 1 };
          clipStack.push(clip);
          w += 4;
          break;
        }
        default:
          w = wordCount;
          break;
      }
    }

    this.flushPending();
    if (this.frameStencilClipActive) {
      gl.disable(gl.STENCIL_TEST);
      this.frameStencilClipActive = false;
    }
    return { seenImeId, frameIme };
  }

  flushPending() {
    const gl = this.gl;
    const pxW = this.framePxW, pxH = this.framePxH;
    const cssW = this.frameCssW, cssH = this.frameCssH;
    const dpr = this.frameDpr;

    gl.viewport(0, 0, pxW, pxH);
    if (!this.frameCleared) {
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.STENCIL_TEST);
      gl.stencilMask(0xff);
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
      this.frameCleared = true;
      this.frameStencilClipActive = false;
    }

    if (this.cmds.length === 0) return;

    if (this.uberLen > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.uberVbo);
      if (this.uberLen > this.uberVboCap) {
        this.uberVboCap = this.uberBuf.length;
        gl.bufferData(gl.ARRAY_BUFFER, this.uberVboCap * 4, gl.DYNAMIC_DRAW);
      }
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.uberBuf, 0, this.uberLen);
    }
    if (this.polyLen > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.polyVbo);
      if (this.polyLen > this.polyVboCap) {
        this.polyVboCap = this.polyBuf.length;
        gl.bufferData(gl.ARRAY_BUFFER, this.polyVboCap * 4, gl.DYNAMIC_DRAW);
      }
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.polyBuf, 0, this.polyLen);
    }

    const vpW = pxW / dpr, vpH = pxH / dpr;
    let activeProg = -1;
    let boundImg = null;
    let scissorOn = false;
    let clipActive = this.frameStencilClipActive;
    const applyClipStencilState = () => {
      gl.stencilMask(0x00);
      if (clipActive) {
        gl.enable(gl.STENCIL_TEST);
        gl.stencilFunc(gl.EQUAL, 0x80, 0x80);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
      } else {
        gl.disable(gl.STENCIL_TEST);
      }
    };
    applyClipStencilState();

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.pages[0].tex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.pages[1] ? this.pages[1].tex : this.dummyTex);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.dummyTex);
    boundImg = this.dummyTex;

    const applyScissor = (cx0, cy0, cx1, cy1) => {
      if (cx0 <= 0.1 && cy0 <= 0.1 && cx1 >= cssW - 0.1 && cy1 >= cssH - 0.1) {
        if (scissorOn) { gl.disable(gl.SCISSOR_TEST); scissorOn = false; }
      } else {
        if (!scissorOn) { gl.enable(gl.SCISSOR_TEST); scissorOn = true; }
        const sx = Math.max(0, Math.floor(cx0 * dpr));
        const sw = Math.max(0, Math.ceil(cx1 * dpr) - sx);
        const syTop = Math.max(0, Math.floor(cy0 * dpr));
        const syBot = Math.min(pxH, Math.ceil(cy1 * dpr));
        gl.scissor(sx, Math.max(0, pxH - syBot), sw, Math.max(0, syBot - syTop));
      }
    };

    const bindPolyProg = () => {
      if (activeProg !== 1) {
        gl.useProgram(this.polyProg);
        gl.uniform2f(this.uPolyVp, vpW, vpH);
        gl.bindVertexArray(this.polyVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.polyVbo);
        activeProg = 1;
      }
    };

    const uberStrideBytes = UBER_STRIDE_FLOATS * 4;
    for (let ci = 0; ci < this.cmds.length; ci++) {
      const cmd = this.cmds[ci];
      if (cmd.kind === 0) {
        if (scissorOn) { gl.disable(gl.SCISSOR_TEST); scissorOn = false; }
        if (activeProg !== 0) {
          gl.useProgram(this.uberProg);
          gl.uniform2f(this.uUberVp, vpW, vpH);
          gl.uniform1f(this.uUberDpr, dpr);
          gl.bindVertexArray(this.uberVao);
          gl.bindBuffer(gl.ARRAY_BUFFER, this.uberVbo);
          activeProg = 0;
        }
        const wantImg = cmd.imgTex || this.dummyTex;
        if (boundImg !== wantImg) {
          gl.activeTexture(gl.TEXTURE2);
          gl.bindTexture(gl.TEXTURE_2D, wantImg);
          boundImg = wantImg;
        }
        const baseBytes = cmd.start * uberStrideBytes;
        for (let loc = 0; loc < 8; loc++) {
          gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, uberStrideBytes, baseBytes + loc * 16);
        }
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, cmd.count);
      } else if (cmd.kind === 1) {
        if (cmd.vertCount <= 0) continue;
        applyScissor(cmd.cx0, cmd.cy0, cmd.cx1, cmd.cy1);
        bindPolyProg();
        gl.drawArrays(gl.TRIANGLES, cmd.startVert, cmd.vertCount);
      } else if (cmd.kind === 2) {
        // 2-bit exact clip mask in bits 7 (active=0x80) and 6 (scratch=0x40), supporting unlimited nesting depth
        bindPolyProg();
        gl.enable(gl.STENCIL_TEST);
        gl.colorMask(false, false, false, false);
        if (cmd.isFirst) {
          applyScissor(cmd.cx0, cmd.cy0, cmd.cx1, cmd.cy1);
          gl.stencilMask(0x80);
          gl.stencilFunc(gl.ALWAYS, 0x80, 0x00);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
          gl.drawArrays(gl.TRIANGLES, cmd.startVert, cmd.vertCount);
        } else {
          // Pass A: set scratch bit 0x40 where old active bit 0x80 is set AND pixel is inside new clip shape
          applyScissor(cmd.cx0, cmd.cy0, cmd.cx1, cmd.cy1);
          gl.stencilMask(0x40);
          gl.stencilFunc(gl.EQUAL, 0xc0, 0x80);
          gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
          gl.drawArrays(gl.TRIANGLES, cmd.startVert, cmd.vertCount);
          // Pass B: move bit 0x40 -> bit 0x80 and clear bit 0x40 across full viewport
          if (scissorOn) { gl.disable(gl.SCISSOR_TEST); scissorOn = false; }
          gl.stencilMask(0xc0);
          gl.stencilFunc(gl.NOTEQUAL, 0x80, 0x40);
          gl.stencilOp(gl.ZERO, gl.ZERO, gl.REPLACE);
          gl.drawArrays(gl.TRIANGLES, cmd.fullStartVert, 6);
        }
        gl.colorMask(true, true, true, true);
        clipActive = true;
        applyClipStencilState();
      } else if (cmd.kind === 3) {
        // Clear clip mask bits 0xC0 across full viewport
        if (scissorOn) { gl.disable(gl.SCISSOR_TEST); scissorOn = false; }
        bindPolyProg();
        gl.enable(gl.STENCIL_TEST);
        gl.colorMask(false, false, false, false);
        gl.stencilMask(0xc0);
        gl.stencilFunc(gl.ALWAYS, 0x00, 0x00);
        gl.stencilOp(gl.ZERO, gl.ZERO, gl.ZERO);
        gl.drawArrays(gl.TRIANGLES, cmd.startVert, cmd.vertCount);
        gl.colorMask(true, true, true, true);
        clipActive = false;
        applyClipStencilState();
      } else if (cmd.kind === 4) {
        // 2-pass exact non-zero winding rule in low 6 stencil bits (0x3F), preserving clip bit 0x80
        applyScissor(cmd.cx0, cmd.cy0, cmd.cx1, cmd.cy1);
        bindPolyProg();
        gl.enable(gl.STENCIL_TEST);
        gl.colorMask(false, false, false, false);
        gl.stencilMask(0x3f);
        if (clipActive) {
          gl.stencilFuncSeparate(gl.FRONT_AND_BACK, gl.EQUAL, 0x80, 0x80);
        } else {
          gl.stencilFuncSeparate(gl.FRONT_AND_BACK, gl.ALWAYS, 0x00, 0x00);
        }
        gl.stencilOpSeparate(gl.FRONT, gl.KEEP, gl.KEEP, gl.INCR_WRAP);
        gl.stencilOpSeparate(gl.BACK, gl.KEEP, gl.KEEP, gl.DECR_WRAP);
        gl.drawArrays(gl.TRIANGLES, cmd.fanStart, cmd.fanCount);
        // Cover bbox where winding != 0 and simultaneously zero bits 0x3F
        gl.colorMask(true, true, true, true);
        gl.stencilMask(0x3f);
        gl.stencilFuncSeparate(gl.FRONT_AND_BACK, gl.NOTEQUAL, 0x00, 0x3f);
        gl.stencilOpSeparate(gl.FRONT_AND_BACK, gl.KEEP, gl.KEEP, gl.ZERO);
        gl.drawArrays(gl.TRIANGLES, cmd.coverStart, 6);
        applyClipStencilState();
      }
    }
    if (scissorOn) gl.disable(gl.SCISSOR_TEST);
    this.frameStencilClipActive = clipActive;
    this.uberLen = 0;
    this.polyLen = 0;
    this.cmds.length = 0;
    this.curUberBatch = null;
    this.curPolyBatch = null;
    this.pageUsedThisFrame[0] = false;
    this.pageUsedThisFrame[1] = false;
    this.polyMaskUsedThisFrame = false;
  }
}

// ============================================================================
// Main Crema Web Mount Entrypoint (`mountCremaApp`)
// ============================================================================

const mountedCremaInstances = [];
let activeCremaInstance = null;

function activateCremaInstance(inst) {
  const idx = mountedCremaInstances.indexOf(inst);
  if (idx >= 0) mountedCremaInstances.splice(idx, 1);
  mountedCremaInstances.push(inst);
  activeCremaInstance = inst;
}

function deactivateCremaInstance(inst) {
  const idx = mountedCremaInstances.indexOf(inst);
  if (idx >= 0) mountedCremaInstances.splice(idx, 1);
  if (activeCremaInstance === inst) {
    activeCremaInstance = mountedCremaInstances.length > 0
      ? mountedCremaInstances[mountedCremaInstances.length - 1]
      : null;
  }
}

function probeWebGL2Shaders() {
  if (typeof document === "undefined" || typeof document.createElement !== "function") return true;
  try {
    const probe = document.createElement("canvas");
    probe.width = 1;
    probe.height = 1;
    const pgl = probe.getContext("webgl2", { alpha: false, depth: false, stencil: true });
    if (!pgl || typeof pgl.createProgram !== "function" || typeof pgl.drawArraysInstanced !== "function") {
      return false;
    }
    const p1 = compileWebGLProgram(pgl, UBER_VS, UBER_FS);
    const p2 = compileWebGLProgram(pgl, POLY_VS, POLY_FS);
    pgl.deleteProgram(p1);
    pgl.deleteProgram(p2);
    const lose = pgl.getExtension("WEBGL_lose_context");
    if (lose) lose.loseContext();
    return true;
  } catch (_) {
    return false;
  }
}

export async function mountCremaApp(options = {}) {
  const canvas = options.canvas || document.getElementById("crema-canvas");
  let renderCanvas = canvas;
  let fallbackOverlay = null;
  const imeInput =
    "imeInput" in options
      ? options.imeInput
      : typeof document !== "undefined" && typeof document.getElementById === "function"
        ? document.getElementById("crema-ime")
        : null;
  const wasmUrl = options.wasmUrl || "./app.wasm";
  const assetsPrefix = options.assetsPrefix || "";
  const fitVisualViewport = options.fitVisualViewport !== false;
  const captureWheel = options.captureWheel !== false;
  const onClearBg = typeof options.onClearBg === "function" ? options.onClearBg : null;
  const cacheClearBg = options.cacheClearBg === true;
  const fonts = {
    sans: options.fonts?.sans || DEFAULT_FONTS.sans,
    serif: options.fonts?.serif || DEFAULT_FONTS.serif,
    mono: options.fonts?.mono || DEFAULT_FONTS.mono,
  };

  let destroyed = false;
  let glContextLost = false;
  const glAttrs = {
    alpha: false,
    antialias: true,
    depth: false,
    stencil: true,
    preserveDrawingBuffer: !!options.preserveDrawingBuffer,
    powerPreference: options.powerPreference || "high-performance",
  };

  // Probe WebGL2 shader support on an offscreen 1x1 canvas first so `canvas` is rarely tainted
  let glRenderer = null;
  let ctx = null;
  let rafId = 0;
  let mountedApi = null;
  const cleanupFns = [];
  let cssW = Math.max(320, (canvas && canvas.clientWidth) || window.innerWidth || 320);
  let cssH = Math.max(220, (canvas && canvas.clientHeight) || window.innerHeight || 220);
  let layoutH = cssH;
  let dpr = Math.min(2.0, window.devicePixelRatio || 1);

  const cleanupEarlyInit = () => {
    if (rafId && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    for (let i = 0; i < cleanupFns.length; i++) {
      try { cleanupFns[i](); } catch (_) {}
    }
    cleanupFns.length = 0;
    if (glRenderer) {
      try { glRenderer.dispose(); } catch (_) {}
      glRenderer = null;
    }
    if (fallbackOverlay && fallbackOverlay.parentNode) {
      try { fallbackOverlay.parentNode.removeChild(fallbackOverlay); } catch (_) {}
      fallbackOverlay = null;
    }
    ctx = null;
    renderCanvas = canvas;
  };

  try {
  const createGlRenderer = (targetCanvas) => {
    const gl = targetCanvas.getContext("webgl2", glAttrs);
    if (!gl || typeof gl.createProgram !== "function" || typeof gl.drawArraysInstanced !== "function") {
      return null;
    }
    return new CremaWebGLRenderer(
      gl,
      targetCanvas,
      fonts,
      assetsPrefix,
      onClearBg,
      () => { if (!destroyed && lastDrawSnap) repaintCachedFrame(false); },
      cacheClearBg
    );
  };

  const syncFallbackOverlayLayout = () => {
    if (!fallbackOverlay || !canvas || typeof canvas.getBoundingClientRect !== "function") return;
    const r = canvas.getBoundingClientRect();
    const st = fallbackOverlay.style;
    if (!st) return;
    const w = r.width || canvas.clientWidth || 0;
    const h = r.height || canvas.clientHeight || 0;
    if (w <= 0 || h <= 0) {
      st.display = "none";
      return;
    }
    st.display = "block";
    const parent = canvas.parentNode;
    let useAbs = false;
    if (parent && typeof window !== "undefined" && typeof window.getComputedStyle === "function") {
      try {
        const pos = window.getComputedStyle(parent).position;
        if (pos && pos !== "static") useAbs = true;
      } catch (_) {}
    }
    if (useAbs && typeof canvas.offsetLeft === "number") {
      st.position = "absolute";
      st.left = `${canvas.offsetLeft}px`;
      st.top = `${canvas.offsetTop}px`;
    } else {
      st.position = "fixed";
      st.left = `${r.left}px`;
      st.top = `${r.top}px`;
    }
    st.width = `${w}px`;
    st.height = `${h}px`;
  };

  const acquire2DFallback = () => {
    if (!canvas || typeof canvas.getContext !== "function") return false;
    if (fallbackOverlay) {
      const existingCtx = fallbackOverlay.getContext("2d", { alpha: false });
      if (existingCtx) {
        renderCanvas = fallbackOverlay;
        ctx = existingCtx;
        syncFallbackOverlayLayout();
        return true;
      }
    }
    let nextCtx = null;
    try {
      nextCtx = canvas.getContext("2d", { alpha: false });
    } catch (_) {
      nextCtx = null;
    }
    if (nextCtx) {
      renderCanvas = canvas;
      ctx = nextCtx;
      return true;
    }
    if (canvas.parentNode && typeof document !== "undefined" && typeof document.createElement === "function") {
      // Main canvas is locked to WebGL2: keep caller's original `canvas` connected (preserving caller listeners & styles)
      // and overlay a dedicated pointer-events:none 2D surface synced to `canvas`'s exact bounding rect.
      const overlay = document.createElement("canvas");
      overlay.width = canvas.width;
      overlay.height = canvas.height;
      if (overlay.style) {
        overlay.style.pointerEvents = "none";
        overlay.style.display = "block";
        overlay.style.margin = "0";
        overlay.style.padding = "0";
        overlay.style.border = "0";
      }
      try {
        nextCtx = overlay.getContext("2d", { alpha: false });
      } catch (_) {
        nextCtx = null;
      }
      if (nextCtx) {
        if (typeof canvas.parentNode.insertBefore === "function") {
          canvas.parentNode.insertBefore(overlay, canvas.nextSibling || null);
        } else if (typeof canvas.parentNode.appendChild === "function") {
          canvas.parentNode.appendChild(overlay);
        }
        fallbackOverlay = overlay;
        renderCanvas = overlay;
        ctx = nextCtx;
        syncFallbackOverlayLayout();
        return true;
      }
    }
    ctx = null;
    return false;
  };

  if (options.renderer !== "2d" && canvas && typeof canvas.getContext === "function" && probeWebGL2Shaders()) {
    try {
      glRenderer = createGlRenderer(canvas);
    } catch (_) {
      glRenderer = null;
    }
  }
  if (!glRenderer && !acquire2DFallback()) {
    throw new Error("crema: failed to acquire a usable WebGL2 or 2D canvas context");
  }

  // Reusable persistent string table & frame snapshot buffers
  const persistStrs = [];
  let lastDrawSnap = null;
  let snapWordBuf = new ArrayBuffer(0);
  let snapI32View = null;
  let snapF64View = null;
  let snapImeId = "";

  // Canvas2D cached state & scratch buffers
  const fontCache = new Map();
  let cachedBgKey = "";
  let cachedBgGrad = null;
  let ribScratchCap = 0;
  let ribLx = null, ribLy = null, ribRx = null, ribRy = null;

  function resolveFontStr(famCode, weight, sz) {
    const key = `${famCode & 7}|${weight}|${sz}`;
    let s = fontCache.get(key);
    if (s === undefined) {
      const fam = famCode === 1 ? fonts.serif : famCode === 2 ? fonts.mono : fonts.sans;
      s = `${weight} ${sz}px ${fam}`;
      if (fontCache.size < 512) fontCache.set(key, s);
    }
    return s;
  }

  function syncCanvasSize() {
    cssW = Math.max(320, canvas.clientWidth || window.innerWidth);
    cssH = Math.max(220, canvas.clientHeight || window.innerHeight);
    const vv = window.visualViewport;
    layoutH = fitVisualViewport && vv
      ? Math.max(220, Math.min(cssH, Math.round(vv.height)))
      : cssH;
    dpr = Math.min(2.0, window.devicePixelRatio || 1);
    const pw = Math.round(cssW * dpr);
    const ph = Math.round(cssH * dpr);
    if (fallbackOverlay) syncFallbackOverlayLayout();
    let resized = false;
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
      resized = true;
    }
    if (renderCanvas !== canvas && (renderCanvas.width !== pw || renderCanvas.height !== ph)) {
      renderCanvas.width = pw;
      renderCanvas.height = ph;
      resized = true;
    }
    if (resized && lastDrawSnap) repaintCachedFrame(false, true);
  }
  function syncVisualViewport() {
    const vv = window.visualViewport;
    if (!vv || !fitVisualViewport) return;
    layoutH = Math.max(220, Math.min(cssH, Math.round(vv.height)));
    if (window.scrollY !== 0) window.scrollTo(0, 0);
  }
  const on = (target, type, fn, opts) => {
    if (!target || typeof target.addEventListener !== "function") return;
    target.addEventListener(type, fn, opts);
    cleanupFns.push(() => {
      if (typeof target.removeEventListener === "function") {
        target.removeEventListener(type, fn, opts);
      }
    });
  };

  if (glRenderer) {
    on(canvas, "webglcontextlost", (e) => {
      if (e && typeof e.preventDefault === "function") e.preventDefault();
      glContextLost = true;
    });
    on(canvas, "webglcontextrestored", () => {
      if (destroyed) return;
      glContextLost = false;
      try {
        if (glRenderer) glRenderer.dispose();
        glRenderer = createGlRenderer(canvas);
        if (glRenderer && fallbackOverlay && fallbackOverlay.parentNode) {
          fallbackOverlay.parentNode.removeChild(fallbackOverlay);
          fallbackOverlay = null;
          renderCanvas = canvas;
          ctx = null;
        }
      } catch (_) {
        glRenderer = null;
      }
      if (!glRenderer) {
        acquire2DFallback();
      }
      if ((glRenderer || ctx) && lastDrawSnap) {
        repaintCachedFrame(false, true);
      }
    });
  }

  on(window, "resize", syncCanvasSize);
  if (window.visualViewport) {
    on(window.visualViewport, "resize", syncVisualViewport);
    on(window.visualViewport, "scroll", syncVisualViewport);
  }
  syncCanvasSize();

  const imageCache = new Map();
  function getImage(key) {
    let img = imageCache.get(key);
    if (!img) {
      img = new Image();
      img.decoding = "async";
      img.src = key.startsWith("/") || key.startsWith("http") || key.startsWith("data:")
        ? key
        : `${assetsPrefix}${key}`;
      imageCache.set(key, img);
    }
    return img;
  }

  let wasmExports = null;
  let activeImeId = "";
  let lastImeKey = "none";
  let lastCaretActivityMs = 0;
  let lastRenderedBlinkOn = true;
  let lastImeRender = null;
  let pendingClickX = null;
  let pendingFocusClick = null;
  let blurringFromHost = false;
  let isComposing = false;
  let lastDispatchedImeVal = "";
  let frameCount = 0;
  let presentCount = 0;

  const computeBlinkOn = (now) => (now - lastCaretActivityMs < 480) || (Math.floor(now / 530) % 2 === 0);

  function readStr(val) {
    return val == null ? "" : String(val);
  }

  function writeStr(str) {
    return str == null ? "" : String(str);
  }

  function invokeWasm(fn) {
    return fn();
  }

  function syncImeBox(info) {
    if (!imeInput) return;
    if (!info) {
      if (lastImeKey !== "none") {
        lastImeKey = "none";
        imeInput.style.left = "-9999px";
        imeInput.style.top = "0px";
        imeInput.style.width = "1px";
        imeInput.style.height = "1px";
        imeInput.style.pointerEvents = "none";
      }
      return;
    }
    const padPx = Math.max(0, Math.round(info.padX || 0));
    const key = `${info.id}:${Math.round(info.x)},${Math.round(info.y)},${Math.round(info.w)},${Math.round(info.h)},${padPx}`;
    if (key !== lastImeKey) {
      lastImeKey = key;
      imeInput.style.left = `${info.x}px`;
      imeInput.style.top = `${info.y}px`;
      imeInput.style.width = `${info.w}px`;
      imeInput.style.height = `${info.h}px`;
      imeInput.style.paddingLeft = `${padPx}px`;
      imeInput.style.paddingRight = `${padPx}px`;
      imeInput.style.pointerEvents = "auto";
    }
    if (document.activeElement !== imeInput && imeInput.value !== info.val) {
      imeInput.value = info.val;
    }
  }

  function measureTextAny(text, fontStr) {
    if (glRenderer) return glRenderer.measureTextWidth(text, fontStr);
    ctx.save();
    if (fontStr) ctx.font = fontStr;
    const w = ctx.measureText(text).width;
    ctx.restore();
    return w;
  }

  function caretIndexFromX(text, clickX, boxX, padX, scrollX, fontStr) {
    if (!text || text.length === 0) return 0;
    const ix = boxX + padX;
    const relX = clickX - ix + (scrollX || 0);
    if (relX <= 0) return 0;
    let prevW = 0;
    let i = 0;
    if (!glRenderer) {
      ctx.save();
      if (fontStr) ctx.font = fontStr;
    }
    while (i < text.length) {
      const code = text.charCodeAt(i);
      const cpLen = (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) ? 2 : 1;
      const nextW = glRenderer
        ? glRenderer.measureTextWidth(text.slice(0, i + cpLen), fontStr)
        : ctx.measureText(text.slice(0, i + cpLen)).width;
      if (relX < (prevW + nextW) * 0.5) {
        if (!glRenderer) ctx.restore();
        return i;
      }
      prevW = nextW;
      i += cpLen;
    }
    if (!glRenderer) ctx.restore();
    return text.length;
  }

  function resolveImeState(id, val, bx, by, bw, bh, padX, fontStr, measureFn, isCachedRepaint) {
    const hasDomFocus = !!(imeInput && document.activeElement === imeInput && activeImeId === id);
    let liveVal = val;
    if (hasDomFocus && imeInput.value !== undefined) {
      if (!isCachedRepaint && !isComposing && val !== lastDispatchedImeVal) {
        const prevLen = imeInput.value.length;
        const prevEnd = typeof imeInput.selectionEnd === "number" ? imeInput.selectionEnd : prevLen;
        const nextPos = prevEnd >= prevLen ? val.length : Math.min(val.length, prevEnd);
        imeInput.value = val;
        lastDispatchedImeVal = val;
        try { imeInput.setSelectionRange(nextPos, nextPos); } catch (_) {}
      }
      liveVal = imeInput.value;
    }
    let selStart = liveVal.length;
    let selEnd = liveVal.length;
    let caretIdx = liveVal.length;
    if (hasDomFocus && typeof imeInput.selectionStart === "number") {
      selStart = Math.max(0, Math.min(liveVal.length, imeInput.selectionStart));
      selEnd = typeof imeInput.selectionEnd === "number"
        ? Math.max(selStart, Math.min(liveVal.length, imeInput.selectionEnd))
        : selStart;
      caretIdx = imeInput.selectionDirection === "backward" ? selStart : selEnd;
    }
    if (pendingFocusClick && pendingFocusClick.id === id && hasDomFocus) {
      if (selStart === selEnd) {
        const snapped = caretIndexFromX(liveVal, pendingFocusClick.x, bx, padX, pendingFocusClick.scrollX || 0, fontStr);
        try { imeInput.setSelectionRange(snapped, snapped); } catch (_) {}
        selStart = snapped;
        selEnd = snapped;
        caretIdx = snapped;
      }
      pendingFocusClick = null;
    }
    const iw = Math.max(4, bw - padX * 2);
    const prefixW = caretIdx > 0 ? measureFn(liveVal.slice(0, caretIdx)) : 0;
    const scrollX = prefixW > iw - 4 ? prefixW - (iw - 4) : 0;
    const blinkOn = computeBlinkOn(performance.now());
    lastRenderedBlinkOn = blinkOn;
    lastImeRender = { id, val: liveVal, bx, by, bw, bh, padX, scrollX, font: fontStr };
    return {
      liveVal, selStart, selEnd, caretIdx, prefixW, scrollX, blinkOn,
      frameIme: { id, val: liveVal, x: bx, y: by, w: bw, h: bh, padX },
    };
  }

  function renderDrawListCanvas2D(i32, f64, wordCount, getStr, isCachedRepaint = false, imeClip = null) {
    let frameIme = null;
    let seenImeId = "";
    const hasClipBox = imeClip !== null;
    const cL = hasClipBox ? imeClip.bx - 2 : 0;
    const cT = hasClipBox ? imeClip.by - 2 : 0;
    const cR = hasClipBox ? imeClip.bx + imeClip.bw + 2 : 0;
    const cB = hasClipBox ? imeClip.by + imeClip.bh + 2 : 0;

    ctx.save();
    ctx.scale(dpr, dpr);
    if (hasClipBox) {
      ctx.beginPath();
      ctx.rect(cL, cT, cR - cL, cB - cT);
      ctx.clip();
    }

    let curFill = "";
    let curStroke = "";
    let curFont = "";
    let curAlign = "";
    let curLineW = -1;
    let curLineCap = "";
    let curLineJoin = "";
    const resetTracked = () => {
      curFill = ""; curStroke = ""; curFont = ""; curAlign = "";
      curLineW = -1; curLineCap = ""; curLineJoin = "";
    };
    const setFill = (c) => { if (curFill !== c) { ctx.fillStyle = c; curFill = c; } };
    const setStroke = (c) => { if (curStroke !== c) { ctx.strokeStyle = c; curStroke = c; } };
    const setLineW = (lw) => { if (curLineW !== lw) { ctx.lineWidth = lw; curLineW = lw; } };
    const setLineJoinCap = () => {
      if (curLineJoin !== "round") { ctx.lineJoin = "round"; curLineJoin = "round"; }
      if (curLineCap !== "round") { ctx.lineCap = "round"; curLineCap = "round"; }
    };

    let w = 0;
    while (w < wordCount) {
      const op = i32[w * 2];
      const aux = i32[w * 2 + 1];
      switch (op) {
        case 1: { // OP_CLEAR_BG (3 words)
          if (w + 3 > wordCount) { w = wordCount; break; }
          const c0 = i32[(w + 1) * 2] >>> 0;
          const c1 = i32[(w + 1) * 2 + 1] >>> 0;
          const c2 = i32[(w + 2) * 2] >>> 0;
          const bgKey = `${c0}:${c1}:${c2}:${cssH}`;
          if (bgKey !== cachedBgKey || !cachedBgGrad) {
            const topCol = unpackCssColor(c0) || "#f8fafc";
            const midCol = unpackCssColor(c1) || topCol;
            const botCol = unpackCssColor(c2) || midCol;
            if (topCol === midCol && midCol === botCol) {
              cachedBgGrad = topCol;
            } else {
              const grad = ctx.createLinearGradient(0, 0, 0, cssH);
              grad.addColorStop(0, topCol);
              grad.addColorStop(0.55, midCol);
              grad.addColorStop(1, botCol);
              cachedBgGrad = grad;
            }
            cachedBgKey = bgKey;
          }
          ctx.fillStyle = cachedBgGrad;
          curFill = typeof cachedBgGrad === "string" ? cachedBgGrad : "";
          if (hasClipBox) ctx.fillRect(cL, cT, cR - cL, cB - cT);
          else ctx.fillRect(0, 0, cssW, cssH);
          if (onClearBg) {
            ctx.save();
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            try {
              onClearBg(ctx, cssW, cssH);
            } finally {
              ctx.restore();
            }
            resetTracked();
          }
          w += 3;
          break;
        }
        case 2: { // OP_RECT (11 words)
          if (w + 11 > wordCount) { w = wordCount; break; }
          const x = f64[w + 1], y = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4], rad = f64[w + 5];
          const fillTop = i32[(w + 6) * 2], fillBot = i32[(w + 6) * 2 + 1];
          const bdCol = i32[(w + 7) * 2], shCol = i32[(w + 7) * 2 + 1];
          const lw = f64[w + 8], shY = f64[w + 9], shBlur = f64[w + 10];
          if (rw > 0 && rh > 0 && (!hasClipBox || (x + rw + shBlur >= cL && x - shBlur <= cR && y + rh + shBlur + Math.max(0, shY) >= cT && y - shBlur <= cB))) {
            const hasShadow = shCol !== 0 && shBlur > 0;
            if (hasShadow) {
              ctx.shadowColor = unpackCssColor(shCol);
              ctx.shadowBlur = shBlur;
              ctx.shadowOffsetX = 0;
              ctx.shadowOffsetY = shY;
            }
            const hasSolidFill = (fillTop !== 0 || fillBot !== 0) && (fillTop === fillBot || fillBot === 0);
            const hasGradFill = fillTop !== 0 && fillBot !== 0 && fillTop !== fillBot;
            const hasBorder = bdCol !== 0 && lw > 0;
            if (rad <= 0.1 && !hasGradFill) {
              if (hasSolidFill) {
                setFill(unpackCssColor(fillTop || fillBot));
                ctx.fillRect(x, y, rw, rh);
              }
              if (hasShadow) {
                ctx.shadowColor = "transparent"; ctx.shadowBlur = 0; ctx.shadowOffsetY = 0;
              }
              if (hasBorder) {
                setStroke(unpackCssColor(bdCol)); setLineW(lw);
                ctx.beginPath(); ctx.rect(x, y, rw, rh); ctx.stroke();
              }
            } else {
              ctx.beginPath();
              ctx.roundRect(x, y, rw, rh, rad);
              if (hasSolidFill || hasGradFill) {
                if (hasSolidFill) {
                  setFill(unpackCssColor(fillTop || fillBot));
                } else {
                  const g = ctx.createLinearGradient(x, y, x, y + rh);
                  g.addColorStop(0, unpackCssColor(fillTop));
                  g.addColorStop(1, unpackCssColor(fillBot));
                  ctx.fillStyle = g;
                  curFill = "";
                }
                ctx.fill();
              }
              if (hasShadow) {
                ctx.shadowColor = "transparent"; ctx.shadowBlur = 0; ctx.shadowOffsetY = 0;
              }
              if (hasBorder) {
                setStroke(unpackCssColor(bdCol)); setLineW(lw); ctx.stroke();
              }
            }
          }
          w += 11;
          break;
        }
        case 3: { // OP_PROGRESS_BAR (10 words)
          if (w + 10 > wordCount) { w = wordCount; break; }
          const x = f64[w + 1], y = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4], rad = f64[w + 5];
          const ratio = f64[w + 6], trail = f64[w + 7];
          const cStart = i32[(w + 8) * 2], cEnd = i32[(w + 8) * 2 + 1];
          const cTrail = i32[(w + 9) * 2], cTrack = i32[(w + 9) * 2 + 1];
          if (rw > 0 && rh > 0 && (!hasClipBox || (x + rw >= cL && x <= cR && y + rh >= cT && y <= cB))) {
            if (cTrack !== 0) {
              ctx.beginPath(); ctx.roundRect(x, y, rw, rh, rad);
              setFill(unpackCssColor(cTrack)); ctx.fill();
            }
            if (trail > ratio + 0.004 && cTrail !== 0) {
              ctx.beginPath(); ctx.roundRect(x, y, rw * trail, rh, rad);
              setFill(unpackCssColor(cTrail)); ctx.fill();
            }
            if (ratio > 0.003 && cStart !== 0) {
              const fw = Math.max(rh, rw * ratio);
              ctx.beginPath(); ctx.roundRect(x, y, fw, rh, rad);
              if (cEnd === 0 || cEnd === cStart) {
                setFill(unpackCssColor(cStart));
              } else {
                const g = ctx.createLinearGradient(x, y, x + fw, y);
                g.addColorStop(0, unpackCssColor(cStart));
                g.addColorStop(1, unpackCssColor(cEnd));
                ctx.fillStyle = g;
                curFill = "";
              }
              ctx.fill();
            }
          }
          w += 10;
          break;
        }
        case 4: { // OP_ELLIPSE (7 words)
          if (w + 7 > wordCount) { w = wordCount; break; }
          const cx = f64[w + 1], cy = f64[w + 2], rx = f64[w + 3], ry = f64[w + 4];
          const fillCol = i32[(w + 5) * 2], strokeCol = i32[(w + 5) * 2 + 1];
          const lw = f64[w + 6];
          if (!hasClipBox || (cx + rx + lw >= cL && cx - rx - lw <= cR && cy + ry + lw >= cT && cy - ry - lw <= cB)) {
            ctx.beginPath();
            ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
            if (fillCol !== 0) { setFill(unpackCssColor(fillCol)); ctx.fill(); }
            if (strokeCol !== 0 && lw > 0) { setStroke(unpackCssColor(strokeCol)); setLineW(lw); ctx.stroke(); }
          }
          w += 7;
          break;
        }
        case 5: { // OP_LINE (7 words)
          if (w + 7 > wordCount) { w = wordCount; break; }
          const x1 = f64[w + 1], y1 = f64[w + 2], x2 = f64[w + 3], y2 = f64[w + 4], lw = f64[w + 5];
          const col = i32[(w + 6) * 2];
          if (col !== 0 && lw > 0 && (!hasClipBox || (Math.max(x1, x2) + lw >= cL && Math.min(x1, x2) - lw <= cR && Math.max(y1, y2) + lw >= cT && Math.min(y1, y2) - lw <= cB))) {
            setStroke(unpackCssColor(col));
            setLineW(lw);
            if (curLineCap !== "round") { ctx.lineCap = "round"; curLineCap = "round"; }
            const dashed = (aux & 1) !== 0;
            if (dashed) ctx.setLineDash([5, 5]);
            ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
            if (dashed) ctx.setLineDash([]);
          }
          w += 7;
          break;
        }
        case 6: { // OP_POLYGON (3 + 2*N words)
          const nPts = aux;
          if (nPts < 0 || w + 3 > wordCount || nPts > ((wordCount - w - 3) >>> 1)) { w = wordCount; break; }
          const fillCol = i32[(w + 1) * 2], strokeCol = i32[(w + 1) * 2 + 1];
          const lw = f64[w + 2];
          if (nPts >= 2 && !hasClipBox) {
            setLineJoinCap();
            ctx.beginPath();
            ctx.moveTo(f64[w + 3], f64[w + 4]);
            for (let i = 1; i < nPts; i++) ctx.lineTo(f64[w + 3 + i * 2], f64[w + 4 + i * 2]);
            ctx.closePath();
            if (fillCol !== 0) { setFill(unpackCssColor(fillCol)); ctx.fill(); }
            if (strokeCol !== 0 && lw > 0) { setStroke(unpackCssColor(strokeCol)); setLineW(lw); ctx.stroke(); }
          }
          w += 3 + nPts * 2;
          break;
        }
        case 7: { // OP_RIBBON (3 + 3*N words)
          const nPts = aux;
          if (nPts < 0 || w + 3 > wordCount || nPts > Math.floor((wordCount - w - 3) / 3)) { w = wordCount; break; }
          const rawCol = i32[(w + 1) * 2] >>> 0;
          const baseAlpha = f64[w + 2];
          if (nPts >= 2 && rawCol !== 0 && !hasClipBox) {
            if (nPts > ribScratchCap) {
              ribScratchCap = Math.max(nPts, ribScratchCap ? ribScratchCap * 2 : 64);
              ribLx = new Float64Array(ribScratchCap); ribLy = new Float64Array(ribScratchCap);
              ribRx = new Float64Array(ribScratchCap); ribRy = new Float64Array(ribScratchCap);
            }
            const r = (rawCol >>> 24) & 255, g = (rawCol >>> 16) & 255, b = (rawCol >>> 8) & 255;
            const a0 = ((rawCol & 255) / 255) * baseAlpha;
            for (let i = 0; i < nPts; i++) {
              const prev = w + 3 + Math.max(0, i - 1) * 3;
              const curr = w + 3 + i * 3;
              const next = w + 3 + Math.min(nPts - 1, i + 1) * 3;
              let tx = f64[next] - f64[prev], ty = f64[next + 1] - f64[prev + 1];
              const len = Math.hypot(tx, ty) || 1;
              tx /= len; ty /= len;
              const nx = -ty, ny = tx;
              const taper = 0.18 + 0.82 * (i / (nPts - 1));
              const hw = Math.max(0.4, f64[curr + 2] * 0.5 * taper);
              ribLx[i] = f64[curr] + nx * hw; ribLy[i] = f64[curr + 1] + ny * hw;
              ribRx[i] = f64[curr] - nx * hw; ribRy[i] = f64[curr + 1] - ny * hw;
            }
            const pStart = w + 3, pEnd = w + 3 + (nPts - 1) * 3;
            const grad = ctx.createLinearGradient(f64[pStart], f64[pStart + 1], f64[pEnd], f64[pEnd + 1]);
            grad.addColorStop(0, `rgba(${r},${g},${b},${(a0 * 0.06).toFixed(3)})`);
            grad.addColorStop(0.55, `rgba(${r},${g},${b},${(a0 * 0.55).toFixed(3)})`);
            grad.addColorStop(1, `rgba(${r},${g},${b},${a0.toFixed(3)})`);
            ctx.fillStyle = grad; curFill = "";
            ctx.beginPath();
            ctx.moveTo(ribLx[0], ribLy[0]);
            for (let i = 1; i < nPts; i++) ctx.lineTo(ribLx[i], ribLy[i]);
            for (let i = nPts - 1; i >= 0; i--) ctx.lineTo(ribRx[i], ribRy[i]);
            ctx.closePath(); ctx.fill();
          }
          w += 3 + nPts * 3;
          break;
        }
        case 8: { // OP_TEXT (5 words)
          if (w + 5 > wordCount) { w = wordCount; break; }
          const x = f64[w + 1], y = f64[w + 2], sz = f64[w + 3];
          if (!hasClipBox || (y + sz >= cT && y - sz * 1.5 <= cB && x + sz * 40 >= cL && x - sz * 40 <= cR)) {
            const txt = getStr(aux);
            const styleBits = i32[(w + 4) * 2], col = i32[(w + 4) * 2 + 1];
            const famCode = (styleBits >>> 16) & 255;
            const alignCode = (styleBits >>> 8) & 255;
            const weight = Math.max(100, Math.min(900, (styleBits & 255) * 100));
            const fontStr = resolveFontStr(famCode, weight, sz);
            const alignStr = alignCode === 1 ? "center" : alignCode === 2 ? "right" : "left";
            setFill(unpackCssColor(col));
            if (curFont !== fontStr) { ctx.font = fontStr; curFont = fontStr; }
            if (curAlign !== alignStr) { ctx.textAlign = alignStr; curAlign = alignStr; }
            ctx.fillText(txt, x, y);
          }
          w += 5;
          break;
        }
        case 9: { // OP_IMAGE (7 words)
          if (w + 7 > wordCount) { w = wordCount; break; }
          const key = getStr(aux);
          const x = f64[w + 1], y = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4], rad = f64[w + 5], al = f64[w + 6];
          if (!hasClipBox || (x + rw >= cL && x <= cR && y + rh >= cT && y <= cB)) {
            const img = getImage(key);
            ctx.save();
            ctx.globalAlpha = al;
            ctx.beginPath(); ctx.roundRect(x, y, rw, rh, rad); ctx.clip();
            if (img.complete && img.naturalWidth > 0) ctx.drawImage(img, x, y, rw, rh);
            else { ctx.fillStyle = "rgba(128,128,128,0.14)"; ctx.fillRect(x, y, rw, rh); }
            ctx.restore();
            resetTracked();
          }
          w += 7;
          break;
        }
        case 10: { // OP_PUSH_CLIP (5 words)
          if (w + 5 > wordCount) { w = wordCount; break; }
          ctx.save();
          ctx.beginPath(); ctx.rect(f64[w + 1], f64[w + 2], f64[w + 3], f64[w + 4]); ctx.clip();
          w += 5;
          break;
        }
        case 11: { ctx.restore(); resetTracked(); w += 1; break; }
        case 12: { // OP_PUSH_TRANSFORM (6 words)
          if (w + 6 > wordCount) { w = wordCount; break; }
          ctx.save();
          ctx.translate(f64[w + 1], f64[w + 2]);
          if (f64[w + 5] !== 0) ctx.rotate((f64[w + 5] * Math.PI) / 180);
          ctx.scale(f64[w + 3], f64[w + 4]);
          w += 6;
          break;
        }
        case 13: { ctx.restore(); resetTracked(); w += 1; break; }
        case 14: { // OP_IME_INPUT (10 words)
          if (w + 10 > wordCount) { w = wordCount; break; }
          const id = getStr(aux);
          const val = getStr(i32[(w + 1) * 2]);
          const ph = getStr(i32[(w + 1) * 2 + 1]);
          const bx = f64[w + 2], by = f64[w + 3], bw = f64[w + 4], bh = f64[w + 5];
          const padX = f64[w + 6], sz = f64[w + 7];
          const styleBits = i32[(w + 8) * 2], textCol = i32[(w + 8) * 2 + 1];
          const phCol = i32[(w + 9) * 2], caretCol = i32[(w + 9) * 2 + 1];
          const famCode = (styleBits >>> 16) & 255;
          const weight = Math.max(100, Math.min(900, (styleBits & 255) * 100));
          const fontStr = resolveFontStr(famCode, weight, sz);
          const ix = bx + padX;
          const iw = Math.max(4, bw - padX * 2);
          const ty = by + bh * 0.5 + sz * 0.36;

          ctx.save();
          ctx.beginPath();
          ctx.rect(ix - 1, by + 2, iw + 2, Math.max(0, bh - 4));
          ctx.clip();
          ctx.font = fontStr;
          ctx.textAlign = "left";

          const st = resolveImeState(id, val, bx, by, bw, bh, padX, fontStr, (s) => ctx.measureText(s).width, isCachedRepaint);
          seenImeId = id;
          frameIme = st.frameIme;

          if (st.selEnd > st.selStart && st.liveVal.length > 0) {
            const selStartW = st.selStart > 0 ? ctx.measureText(st.liveVal.slice(0, st.selStart)).width : 0;
            const selEndW = st.selEnd > 0 ? ctx.measureText(st.liveVal.slice(0, st.selEnd)).width : 0;
            const sx = ix + selStartW - st.scrollX;
            const sw = Math.max(2, selEndW - selStartW);
            const sh = sz * 1.24;
            const sy = by + (bh - sh) * 0.5;
            ctx.fillStyle = "rgba(59, 130, 246, 0.28)";
            ctx.fillRect(sx, sy, sw, sh);
          }

          if (st.liveVal.length === 0) {
            if (ph) { ctx.fillStyle = unpackCssColor(phCol); ctx.fillText(ph, ix, ty); }
          } else {
            ctx.fillStyle = unpackCssColor(textCol);
            ctx.fillText(st.liveVal, ix - st.scrollX, ty);
          }

          if (st.blinkOn && caretCol !== 0 && st.selStart === st.selEnd) {
            const padAfter = st.caretIdx >= st.liveVal.length && st.liveVal.length > 0 ? 1.0 : 0.0;
            const cx = ix + st.prefixW - st.scrollX + padAfter;
            const ch = sz * 1.18;
            const cy = by + (bh - ch) * 0.5;
            ctx.fillStyle = unpackCssColor(caretCol);
            ctx.beginPath();
            ctx.roundRect(cx, cy, 1.6, ch, 0.8);
            ctx.fill();
          }
          ctx.restore();
          resetTracked();
          w += 10;
          break;
        }
        case 15: { frameIme = null; seenImeId = ""; w += 1; break; }
        case 16: { // OP_PUSH_CIRCLE_CLIP (4 words)
          if (w + 4 > wordCount) { w = wordCount; break; }
          const cx = f64[w + 1], cy = f64[w + 2], r = Math.max(0, f64[w + 3]);
          ctx.save();
          ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.clip();
          w += 4;
          break;
        }
        default:
          w = wordCount;
          break;
      }
    }

    ctx.restore();
    syncImeBox(frameIme);
    return seenImeId;
  }

  function renderDrawListArrays(i32, f64, wordCount, getStr, isCachedRepaint = false, imeClip = null) {
    if (destroyed) return "";
    if (glRenderer) {
      if (glContextLost) return "";
      const res = glRenderer.renderDrawList(
        i32, f64, wordCount, getStr, cssW, cssH, dpr,
        {
          resolveImeState: (id, val, bx, by, bw, bh, padX, fontStr, mFn) =>
            resolveImeState(id, val, bx, by, bw, bh, padX, fontStr, mFn, isCachedRepaint),
        },
        imeClip
      );
      syncImeBox(res.frameIme);
      return res.seenImeId;
    }
    if (!ctx) return "";
    if (fallbackOverlay) syncFallbackOverlayLayout();
    return renderDrawListCanvas2D(i32, f64, wordCount, getStr, isCachedRepaint, imeClip);
  }

  function executeBinaryDrawList(words, wordCount, strs, strCount) {
    if (destroyed || !words || !words.buffer) return;
    const rawOff = words.byteOffset || 0;
    const maxWords = Math.floor((words.byteLength || (words.buffer.byteLength - rawOff)) / 8);
    const wc = Number(wordCount) | 0;
    const scRaw = Number(strCount) | 0;
    if (wc < 0 || wc > maxWords) return;

    const availStrs = strs ? (strs.length | 0) : 0;
    let activeStrs;
    let activeStrLen;
    if (scRaw < 0) {
      // Persistent delta string table protocol:
      // code = -scRaw - 1; reset = (code & 1); deltaCount = (code >>> 1)
      const code = (-scRaw - 1) >>> 0;
      const reset = (code & 1) !== 0;
      const deltaCount = code >>> 1;
      if (deltaCount > availStrs) return;
      if (reset) persistStrs.length = 0;
      for (let i = 0; i < deltaCount; i++) {
        persistStrs.push(readStr(strs[i]));
      }
      activeStrs = persistStrs;
      activeStrLen = persistStrs.length;
    } else {
      if (scRaw > availStrs) return;
      // Switching to legacy full-table mode resets persistent table ownership (matching native host)
      if (persistStrs.length > 0) persistStrs.length = 0;
      const strList = new Array(scRaw);
      for (let i = 0; i < scRaw; i++) strList[i] = readStr(strs[i]);
      activeStrs = strList;
      activeStrLen = scRaw;
    }

    presentCount++;
    const rawBuf = words.buffer;
    const i32View = new Int32Array(rawBuf, rawOff, wc * 2);
    const f64View = new Float64Array(rawBuf, rawOff, wc);

    const needBytes = wc * 8;
    if (snapWordBuf.byteLength < needBytes) {
      const nextCap = Math.max(needBytes, snapWordBuf.byteLength ? snapWordBuf.byteLength * 2 : 4096);
      snapWordBuf = new ArrayBuffer(nextCap);
      snapI32View = new Int32Array(snapWordBuf);
      snapF64View = new Float64Array(snapWordBuf);
    }
    if (wc > 0) snapF64View.set(f64View);
    lastDrawSnap = {
      i32: snapI32View,
      f64: snapF64View,
      wordCount: wc,
      strs: activeStrs,
      strCount: activeStrLen,
    };
    if (glRenderer && glContextLost) {
      return;
    }
    snapImeId = renderDrawListArrays(
      i32View, f64View, wc,
      (idx) => (idx >= 0 && idx < activeStrLen ? activeStrs[idx] : ""),
      false, null
    );
  }

  function repaintCachedFrame(imeOnly = false, forceReplay = false) {
    if (!lastDrawSnap) return;
    if (!forceReplay && activeImeId && snapImeId !== activeImeId) return;
    const imeClip = imeOnly && !forceReplay && lastImeRender && lastImeRender.id === activeImeId ? lastImeRender : null;
    const strsRef = lastDrawSnap.strs;
    const sc = lastDrawSnap.strCount;
    // Always pass isCachedRepaint=true so cached repaints (resize / context restore / IME blink)
    // NEVER overwrite live DOM IME text or selection with an older snapshot.
    const seen = renderDrawListArrays(
      lastDrawSnap.i32,
      lastDrawSnap.f64,
      lastDrawSnap.wordCount,
      (idx) => (idx >= 0 && idx < sc ? strsRef[idx] : ""),
      true,
      imeClip
    );
    if (forceReplay) snapImeId = seen;
  }

  const resolvedWasmUrl = resolveAssetUrl(wasmUrl);
  const resolvedGlueUrl = options.glueUrl
    ? resolveAssetUrl(options.glueUrl)
    : deriveGlueUrl(resolvedWasmUrl);
  const wasmMod = options.module || (await import(resolvedGlueUrl));
  const wasmBytes =
    options.wasmBytes ||
    (resolvedWasmUrl ? new Uint8Array(await (await fetch(resolvedWasmUrl)).arrayBuffer()) : null);
  const envImports = {
    crema_host_present: executeBinaryDrawList,
    crema_host_set_cursor: (cur) => {
      const nextCur = readStr(cur) || "default";
      if (canvas.style.cursor !== nextCur) canvas.style.cursor = nextCur;
    },
    crema_host_focus_ime: (rawId, rawVal, x, y, w, h, padX) => {
      const id = readStr(rawId);
      const val = readStr(rawVal);
      const effPadX = Number.isFinite(padX) ? padX : 8;
      activeImeId = id;
      lastDispatchedImeVal = val;
      lastCaretActivityMs = performance.now();
      syncImeBox({ id, val, x, y, w, h, padX: effPadX });
      if (imeInput) {
        imeInput.value = val;
        imeInput.focus({ preventScroll: true });
        let caretPos = val.length;
        if (pendingClickX !== null) {
          const fontStr = (lastImeRender && lastImeRender.id === id)
            ? lastImeRender.font
            : `400 14px ${fonts.sans}`;
          const scrollX = (lastImeRender && lastImeRender.id === id) ? lastImeRender.scrollX : 0;
          caretPos = caretIndexFromX(val, pendingClickX, x, effPadX, scrollX, fontStr);
          pendingFocusClick = { id, x: pendingClickX, scrollX };
        }
        try { imeInput.setSelectionRange(caretPos, caretPos); } catch (_) {}
      }
    },
    crema_host_blur_ime: () => {
      const wasFocused = !!(imeInput && document.activeElement === imeInput);
      activeImeId = "";
      isComposing = false;
      lastDispatchedImeVal = "";
      pendingClickX = null;
      pendingFocusClick = null;
      lastImeRender = null;
      syncImeBox(null);
      if (imeInput) {
        try { imeInput.setSelectionRange(0, 0); } catch (_) {}
        if (wasFocused) {
          blurringFromHost = true;
          try { imeInput.blur(); } finally { blurringFromHost = false; }
        }
      }
    },
    ...(options.extraImports ? options.extraImports({ readStr, writeStr, invokeWasm, getExports: () => wasmExports }) : {}),
  };
  const wasmInstance = await wasmMod.instantiate(wasmBytes, { env: envImports });

  wasmExports =
    wasmInstance && wasmInstance.exports
      ? wrapInstanceExports(wasmInstance.exports, wasmMod)
      : wasmMod;
  if (options.beforeInit) {
    await options.beforeInit({ exports: wasmExports, readStr, writeStr, invokeWasm, cssW, cssH: layoutH });
  }
  invokeWasm(() => wasmExports.crema_init(cssW, layoutH));

  // Event listeners (unified pointer tap + touch/mouse drag + wheel + IME + keyboard on original `canvas`)
  const rectOffset = (e) => {
    const r = canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  let dragging = false, dragMoved = false, startX = 0, startY = 0, lastX = 0, lastY = 0;

  on(canvas, "pointerdown", (e) => {
    if (e.button > 0) return;
    activateCremaInstance(api);
    const { x, y } = rectOffset(e);
    dragging = true;
    dragMoved = false;
    startX = x;
    startY = y;
    lastX = x;
    lastY = y;
  });

  on(canvas, "pointermove", (e) => {
    const { x, y } = rectOffset(e);
    if (dragging) {
      if (!dragMoved && Math.hypot(x - startX, y - startY) > 8) {
        dragMoved = true;
      }
      if (dragMoved) {
        const dx = x - lastX;
        const dy = y - lastY;
        lastX = x;
        lastY = y;
        if (wasmExports.crema_pointer_drag) {
          invokeWasm(() => wasmExports.crema_pointer_drag(startX, startY, x, y, dx, dy));
        }
        return;
      }
    }
    if (wasmExports.crema_pointer_move) invokeWasm(() => wasmExports.crema_pointer_move(x, y));
  });

  on(canvas, "pointerup", (e) => {
    const wasTap = dragging && !dragMoved;
    dragging = false;
    dragMoved = false;
    if (wasTap && e.button <= 0) {
      const { x, y } = rectOffset(e);
      pendingClickX = x;
      try {
        if (wasmExports.crema_pointer_click) invokeWasm(() => wasmExports.crema_pointer_click(x, y));
      } finally {
        pendingClickX = null;
      }
      if (activeImeId && imeInput) {
        imeInput.focus({ preventScroll: true });
      }
    }
  });

  on(canvas, "wheel", (e) => {
    if (!captureWheel) return;
    e.preventDefault();
    const { x, y } = rectOffset(e);
    if (wasmExports.crema_scroll_wheel) invokeWasm(() => wasmExports.crema_scroll_wheel(x, y, e.deltaY));
  }, { passive: false });

  on(window, "pointerup", () => { dragging = false; dragMoved = false; });
  on(window, "pointercancel", () => { dragging = false; dragMoved = false; });
  on(window, "scroll", () => { if (fallbackOverlay) syncFallbackOverlayLayout(); }, { passive: true });

  on(window, "keydown", (e) => {
    if (destroyed) return;
    if (activeCremaInstance !== api) return;
    if (imeInput && document.activeElement === imeInput) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (wasmExports.crema_key_down) invokeWasm(() => wasmExports.crema_key_down(writeStr(e.key)));
  });

  if (imeInput) {
    const syncText = () => {
      pendingFocusClick = null;
      lastCaretActivityMs = performance.now();
      lastDispatchedImeVal = imeInput.value;
      if (activeImeId && wasmExports.crema_text_input) {
        invokeWasm(() => wasmExports.crema_text_input(writeStr(activeImeId), writeStr(imeInput.value)));
      }
      repaintCachedFrame(true);
    };
    const syncSelectionOnly = () => {
      if (activeImeId && document.activeElement === imeInput) {
        lastCaretActivityMs = performance.now();
        repaintCachedFrame(true);
      }
    };
    on(imeInput, "input", syncText);
    on(imeInput, "compositionstart", () => {
      isComposing = true;
      pendingFocusClick = null;
    });
    on(imeInput, "compositionupdate", syncText);
    on(imeInput, "compositionend", () => {
      isComposing = false;
      syncText();
    });
    on(imeInput, "keyup", syncSelectionOnly);
    let imeDownX = 0, imeDownY = 0;
    on(imeInput, "pointerdown", (ev) => {
      activateCremaInstance(api);
      imeDownX = ev.clientX;
      imeDownY = ev.clientY;
    });
    on(imeInput, "mouseup", (ev) => {
      if (
        !isComposing &&
        activeImeId &&
        document.activeElement === imeInput &&
        lastImeRender &&
        lastImeRender.id === activeImeId &&
        (ev.detail || 1) <= 1 &&
        Math.hypot(ev.clientX - imeDownX, ev.clientY - imeDownY) <= 4
      ) {
        const r = canvas.getBoundingClientRect();
        const clickX = ev.clientX - r.left;
        const idx = caretIndexFromX(
          imeInput.value,
          clickX,
          lastImeRender.bx,
          lastImeRender.padX,
          lastImeRender.scrollX,
          lastImeRender.font
        );
        try { imeInput.setSelectionRange(idx, idx); } catch (_) {}
      }
      syncSelectionOnly();
    });
    on(imeInput, "touchend", syncSelectionOnly);
    on(document, "selectionchange", syncSelectionOnly);
    on(imeInput, "keydown", (ev) => {
      const composing = isComposing || ev.isComposing || ev.keyCode === 229;
      if (
        !composing &&
        !ev.metaKey &&
        !ev.ctrlKey &&
        !ev.altKey &&
        (ev.key.length === 1 ||
          ev.key === "Backspace" ||
          ev.key === "Delete" ||
          ev.key === "ArrowLeft" ||
          ev.key === "ArrowRight" ||
          ev.key === "Home" ||
          ev.key === "End")
      ) {
        pendingFocusClick = null;
      }
      if (ev.key === "Enter" && !composing && activeImeId && wasmExports.crema_text_submit) {
        ev.preventDefault();
        invokeWasm(() => wasmExports.crema_text_submit(writeStr(activeImeId)));
      } else if (ev.key === "Escape" && !composing) {
        ev.preventDefault();
        imeInput.blur();
      }
    });
    on(imeInput, "blur", () => {
      activeImeId = "";
      isComposing = false;
      lastDispatchedImeVal = "";
      pendingClickX = null;
      pendingFocusClick = null;
      lastImeRender = null;
      syncImeBox(null);
      try { imeInput.setSelectionRange(0, 0); } catch (_) {}
      if (!blurringFromHost && wasmExports.crema_blur_input) {
        invokeWasm(() => wasmExports.crema_blur_input());
      }
    });
  }

  let lastTs = performance.now();
  const loop = (ts) => {
    if (destroyed) return;
    const dt = Math.min(200, Math.max(1, ts - lastTs));
    lastTs = ts;
    if (!document.hidden && wasmExports.crema_step_frame) {
      frameCount++;
      const rendered = invokeWasm(() => wasmExports.crema_step_frame(dt, cssW, layoutH));
      if (!rendered && activeImeId && imeInput && document.activeElement === imeInput && lastDrawSnap) {
        const blinkOn = computeBlinkOn(performance.now());
        if (blinkOn !== lastRenderedBlinkOn) {
          repaintCachedFrame(true);
        }
      }
      if (options.onAfterFrame) options.onAfterFrame(!!rendered);
    }
    if (!destroyed) rafId = requestAnimationFrame(loop);
  };

  const destroy = () => {
    if (destroyed) return;
    destroyed = true;
    if (rafId && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    for (let i = 0; i < cleanupFns.length; i++) {
      try { cleanupFns[i](); } catch (_) {}
    }
    cleanupFns.length = 0;
    if (glRenderer) {
      glRenderer.dispose();
      glRenderer = null;
    }
    if (fallbackOverlay && fallbackOverlay.parentNode) {
      try { fallbackOverlay.parentNode.removeChild(fallbackOverlay); } catch (_) {}
      fallbackOverlay = null;
    }
    imageCache.clear();
    lastDrawSnap = null;
    deactivateCremaInstance(api);
    if (window.__crema === api) {
      if (activeCremaInstance) window.__crema = activeCremaInstance;
      else delete window.__crema;
    }
  };

  const api = {
    exports: wasmExports,
    readStr,
    writeStr,
    invokeWasm,
    get canvas() { return canvas; },
    get renderCanvas() { return renderCanvas; },
    get renderer() { return glRenderer ? "webgl2" : (ctx ? "2d" : "none"); },
    syncSize: syncCanvasSize,
    destroy,
    stats: () => ({
      frameCount,
      presentCount,
      renderer: glRenderer ? "webgl2" : (ctx ? "2d" : "none"),
      heapLiveBytes: 0,
      heapUsedBytes: 0,
    }),
    click: (x, y) => invokeWasm(() => wasmExports.crema_pointer_click(x, y)),
    move: (x, y) => invokeWasm(() => wasmExports.crema_pointer_move(x, y)),
    drag: (sx, sy, cx, cy, dx, dy) =>
      wasmExports.crema_pointer_drag && invokeWasm(() => wasmExports.crema_pointer_drag(sx, sy, cx, cy, dx, dy)),
    wheel: (x, y, dy) => invokeWasm(() => wasmExports.crema_scroll_wheel(x, y, dy)),
    key: (k) => invokeWasm(() => wasmExports.crema_key_down(writeStr(k))),
    step: (dt = 16.6) => invokeWasm(() => wasmExports.crema_step_frame(dt, cssW, layoutH)),
  };
  mountedApi = api;
  activateCremaInstance(api);
  window.__crema = api;

  // Render initial frame synchronously before starting rAF
  if (wasmExports.crema_step_frame) {
    frameCount++;
    const rendered = invokeWasm(() => wasmExports.crema_step_frame(16.6, cssW, layoutH));
    if (options.onAfterFrame) options.onAfterFrame(!!rendered);
  }
  if (!destroyed) rafId = requestAnimationFrame(loop);

  if (options.onReady) options.onReady(api);
  return api;
  } catch (err) {
    if (mountedApi) {
      try { mountedApi.destroy(); } catch (_) {}
    } else {
      cleanupEarlyInit();
    }
    throw err;
  }
}
