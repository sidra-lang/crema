import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const wasmPath = path.join(rootDir, "build", "studio.wasm");
const gluePath = path.join(rootDir, "build", "studio.mjs");

function makeEventTarget() {
  const listeners = new Map();
  return {
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(type, ev = {}) {
      for (const fn of listeners.get(type) || []) {
        fn({ preventDefault() {}, ...ev });
      }
    },
  };
}

const fillRectCalls = [];
const fillTextCalls = [];
let fakeNowMs = 1000;

const ctx2d = {
  font: "400 14px sans-serif",
  textAlign: "left",
  fillStyle: "#000",
  strokeStyle: "#000",
  lineWidth: 1,
  shadowColor: "transparent",
  shadowBlur: 0,
  shadowOffsetX: 0,
  shadowOffsetY: 0,
  lineCap: "butt",
  lineJoin: "miter",
  globalAlpha: 1,
  save() {},
  restore() {},
  scale() {},
  translate() {},
  rotate() {},
  beginPath() {},
  closePath() {},
  rect() {},
  roundRect() {},
  arc() {},
  ellipse() {},
  moveTo() {},
  lineTo() {},
  clip() {},
  fill() {},
  stroke() {},
  setLineDash() {},
  createLinearGradient() {
    return { addColorStop() {} };
  },
  measureText(txt) {
    return { width: String(txt).length * 8 };
  },
  fillRect(x, y, w, h) {
    fillRectCalls.push({ x, y, w, h, fillStyle: this.fillStyle });
  },
  fillText(txt, x, y) {
    fillTextCalls.push({ txt, x, y, fillStyle: this.fillStyle });
  },
};

const docTarget = makeEventTarget();
const winTarget = makeEventTarget();

const canvas = {
  ...makeEventTarget(),
  width: 0,
  height: 0,
  clientWidth: 960,
  clientHeight: 640,
  style: { width: "", height: "", cursor: "default" },
  getContext() {
    return ctx2d;
  },
  getBoundingClientRect() {
    return { left: 0, top: 0, width: 960, height: 640 };
  },
};

const imeInput = {
  ...makeEventTarget(),
  value: "",
  selectionStart: 0,
  selectionEnd: 0,
  selectionDirection: "none",
  style: {
    left: "-9999px",
    top: "0px",
    width: "1px",
    height: "1px",
    paddingLeft: "0px",
    paddingRight: "0px",
    pointerEvents: "none",
  },
  setSelectionRange(s, e) {
    this.selectionStart = s;
    this.selectionEnd = e;
    this.selectionDirection = "forward";
  },
  focus() {
    globalThis.document.activeElement = this;
  },
  blur() {
    if (globalThis.document.activeElement === this) {
      globalThis.document.activeElement = null;
      this.dispatchEvent("blur");
    }
  },
};

globalThis.performance = {
  now: () => fakeNowMs,
};
globalThis.window = {
  ...winTarget,
  innerWidth: 960,
  innerHeight: 640,
  devicePixelRatio: 1,
};
globalThis.document = {
  ...docTarget,
  hidden: false,
  activeElement: null,
};
let rafCallback = null;
globalThis.requestAnimationFrame = (cb) => {
  rafCallback = cb;
  return 1;
};
globalThis.fetch = async () => ({
  arrayBuffer: async () => fs.readFileSync(wasmPath).buffer,
});
globalThis.Image = class {};

const { mountCremaApp } = await import(pathToFileURL(path.join(rootDir, "host", "web", "crema.js")).href);
const studioMod = await import(pathToFileURL(gluePath).href);

let capturedEnv = null;
let fakeNextClickFocus = null;
let idleStepOverride = false;
const wrappedMod = {
  ...studioMod,
  async instantiate(src, extraImports) {
    const inst = await studioMod.instantiate(src, extraImports);
    const baseExports = inst.exports;
    capturedEnv = { imports: extraImports.env, exports: baseExports };
    return {
      exports: {
        ...baseExports,
        crema_pointer_click(x, y) {
          if (fakeNextClickFocus) {
            const fn = fakeNextClickFocus;
            fakeNextClickFocus = null;
            fn(x, y);
            return;
          }
          return baseExports.crema_pointer_click(x, y);
        },
        crema_step_frame(dt, w, h) {
          if (idleStepOverride) return 0;
          return baseExports.crema_step_frame(dt, w, h);
        },
      },
    };
  },
};

let helperCtx = null;
await mountCremaApp({
  canvas,
  imeInput,
  wasmUrl: "studio.wasm",
  module: wrappedMod,
  width: 960,
  height: 640,
  beforeInit(info) {
    helperCtx = info;
  },
});

const strPtr = (s) => helperCtx.writeStr(s);
const idPtr = strPtr("note-input");
const valPtr = strPtr("HelloWorld");

function emitImeFrame(idStr, valStr, padX = 8) {
  const words = new BigInt64Array(10);
  const i32 = new Int32Array(words.buffer, words.byteOffset, 20);
  const f64 = new Float64Array(words.buffer, words.byteOffset, 10);
  i32[0] = 14; // OP_IME_INPUT
  i32[1] = 0;
  i32[2] = 1;
  i32[3] = 2;
  f64[2] = 100; f64[3] = 500; f64[4] = 200; f64[5] = 32;
  f64[6] = padX;
  f64[7] = 14;
  i32[16] = 500; i32[17] = 0xff111111 | 0;
  i32[18] = 0xff888888 | 0; i32[19] = 0xff2563eb | 0;
  capturedEnv.imports.crema_host_present(words, 10, [idStr, valStr, "placeholder"], 3);
}

// 1. Initial focus via pointerdown -> pointerup: real padX=8, caret at index 3, AND selectionchange before rAF must NOT hide imeInput
fakeNextClickFocus = () => {
  capturedEnv.imports.crema_host_focus_ime(idPtr, valPtr, 100, 500, 200, 32, 8);
};
canvas.dispatchEvent("pointerdown", { button: 0, clientX: 132, clientY: 515 });
canvas.dispatchEvent("pointerup", { button: 0, clientX: 132, clientY: 515 });
assert.equal(imeInput.style.paddingLeft, "8px", "crema_host_focus_ime must use real padX=8");
assert.equal(imeInput.selectionStart, 3, "initial pointerup tap at x=132 must place caret at index 3");
assert.equal(imeInput.selectionEnd, 3);

// P1 #1: selectionchange before next rAF (while lastDrawSnap still has OP_IME_CLEAR) must NOT hide imeInput
globalThis.document.dispatchEvent("selectionchange");
assert.equal(imeInput.style.left, "100px", "selectionchange before rAF must not hide imeInput");
assert.equal(imeInput.style.pointerEvents, "auto");

// P1 #1: typing 'X' before rAF must clear pendingFocusClick so OP_IME_INPUT does not revert caret from 4 to 3
imeInput.value = "HelXloWorld";
imeInput.setSelectionRange(4, 4);
imeInput.dispatchEvent("input");
emitImeFrame("note-input", "HelXloWorld", 8);
assert.equal(imeInput.selectionStart, 4, "typing before rAF must not be overwritten by pendingFocusClick");

// 2. Click inside already-focused imeInput with existing selection (P2 #6b)
imeInput.setSelectionRange(0, 11);
imeInput.dispatchEvent("pointerdown", { clientX: 132, clientY: 515 });
imeInput.dispatchEvent("mouseup", { detail: 1, clientX: 132, clientY: 515 });
assert.equal(imeInput.selectionStart, 3, "clicking inside existing selection must snap caret to index 3");
assert.equal(imeInput.selectionEnd, 3);

// 3. Selection highlight rendering when selectionStart !== selectionEnd
fillRectCalls.length = 0;
imeInput.setSelectionRange(2, 6);
globalThis.document.dispatchEvent("selectionchange");
const selRect = fillRectCalls.find((r) => r.fillStyle === "rgba(59, 130, 246, 0.28)");
assert.ok(selRect, "selectionchange with selectionStart !== selectionEnd must draw selection highlight rect");
assert.equal(selRect.x, 100 + 8 + 2 * 8, "selection highlight x must start at selStart");
assert.equal(selRect.w, 4 * 8, "selection highlight width must span selEnd - selStart");

// 4. Composing Escape must NOT blur; non-composing Escape DOES blur (P1 #2)
imeInput.dispatchEvent("compositionstart");
imeInput.dispatchEvent("keydown", { key: "Escape", isComposing: true, keyCode: 229 });
assert.equal(globalThis.document.activeElement, imeInput, "Escape during composition must not blur imeInput");
imeInput.dispatchEvent("compositionend");

// 5. Model-side clear (e.g. Enter submit clearing smDraft="") syncs imeInput.value while focused (P1 #2)
emitImeFrame("note-input", "", 8);
assert.equal(imeInput.value, "", "model-side clear while focused must sync imeInput.value to empty");
assert.equal(imeInput.selectionStart, 0);

// 6. Idle-tick caret blink in rAF loop & DPR resize repaint (P1 #3)
emitImeFrame("note-input", "BlinkTest", 8);
idleStepOverride = true;
// Move time into blink-off phase (now - lastCaretActivityMs >= 480 and floor(now/530) % 2 === 1)
fakeNowMs += 1060;
fillTextCalls.length = 0;
rafCallback(fakeNowMs);
assert.ok(fillTextCalls.length > 0, "rAF idle frame must repaint when caret blink state flips");

fillTextCalls.length = 0;
globalThis.window.devicePixelRatio = 2;
globalThis.window.dispatchEvent("resize");
assert.equal(canvas.width, 1920, "DPR resize must update canvas backing width");
assert.ok(fillTextCalls.length > 0, "DPR resize on idle frame must repaint cached DrawList");
idleStepOverride = false;

// 7. Clean blur via Escape & crema_host_blur_ime
imeInput.dispatchEvent("keydown", { key: "Escape", isComposing: false, keyCode: 27 });
assert.equal(globalThis.document.activeElement, null, "non-composing Escape must blur imeInput");
assert.equal(imeInput.style.left, "-9999px", "blur must hide imeInput offscreen");
assert.equal(imeInput.style.pointerEvents, "none", "blur must disable pointerEvents");
assert.equal(imeInput.selectionStart, 0, "blur must reset selectionStart");
assert.equal(imeInput.selectionEnd, 0, "blur must reset selectionEnd");

// 8. ScrollX click positioning on long text
capturedEnv.imports.crema_host_focus_ime(idPtr, strPtr("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), 100, 500, 200, 32, 8);
emitImeFrame("note-input", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", 8);
imeInput.setSelectionRange(36, 36);
globalThis.document.dispatchEvent("selectionchange");
imeInput.dispatchEvent("pointerdown", { clientX: 120, clientY: 515 });
imeInput.dispatchEvent("mouseup", { detail: 1, clientX: 120, clientY: 515 });
assert.equal(imeInput.selectionStart, 15, "click with scrollX > 0 must account for scrollX offset");
capturedEnv.imports.crema_host_blur_ime();
assert.equal(globalThis.document.activeElement, null);

// 9. P0 regression: sequential typing 'H','e','l','l','o' after frame render must NOT reverse to "elloH"
capturedEnv.imports.crema_host_focus_ime(idPtr, strPtr(""), 100, 500, 200, 32, 8);
emitImeFrame("note-input", "", 8);
let typed = "";
for (const ch of ["H", "e", "l", "l", "o"]) {
  typed += ch;
  imeInput.value = typed;
  imeInput.setSelectionRange(typed.length, typed.length);
  imeInput.dispatchEvent("input"); // triggers repaintCachedFrame() with stale snapshot
  assert.equal(imeInput.value, typed, `cached repaint must not revert typed value "${typed}"`);
  emitImeFrame("note-input", typed, 8);
}
assert.equal(imeInput.value, "Hello", "sequential typing must produce Hello, not elloH");
assert.equal(imeInput.selectionStart, 5, "caret must stay at end (5) after sequential typing");

// 10. P0/P1 regression: compositionend("你好") + repaintCachedFrame() + canvas resize MUST NOT revert to "ni"
emitImeFrame("note-input", "ni", 8);
imeInput.dispatchEvent("compositionstart");
imeInput.value = "ni";
imeInput.dispatchEvent("compositionupdate");
imeInput.value = "你好";
imeInput.setSelectionRange(2, 2);
imeInput.dispatchEvent("compositionend");
assert.equal(imeInput.value, "你好", "compositionend must keep 你好 and not revert to stale snapshot ni");
fillTextCalls.length = 0;
globalThis.window.devicePixelRatio = 1.5;
globalThis.window.dispatchEvent("resize");
assert.equal(canvas.width, 1440, "resize must actually reallocate canvas backing store");
assert.ok(fillTextCalls.length > 0, "resize must actually run forced cached repaint");
assert.equal(imeInput.value, "你好", "canvas resize forced repaint before next app present must NOT overwrite committed 你好 with stale ni");
assert.equal(imeInput.selectionStart, 2, "canvas resize forced repaint must preserve live IME caret position");
capturedEnv.imports.crema_host_blur_ime();

// 11. Relative wasmUrl resolution (bare "studio.wasm" & "./studio.wasm" against document.baseURI, no options.module)
function makeFreshCanvas() {
  return {
    ...makeEventTarget(),
    width: 0,
    height: 0,
    clientWidth: 640,
    clientHeight: 400,
    style: { width: "", height: "", cursor: "default" },
    getContext() {
      return ctx2d;
    },
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 640, height: 400 };
    },
  };
}

const fetchedUrls = [];
globalThis.document.baseURI = pathToFileURL(path.join(rootDir, "build", "index.html")).href;
globalThis.fetch = async (url) => {
  fetchedUrls.push(String(url));
  const parsed = String(url).startsWith("file://") ? new URL(String(url)) : null;
  if (parsed) {
    parsed.search = "";
    parsed.hash = "";
  }
  const targetPath = parsed ? fileURLToPath(parsed) : wasmPath;
  return {
    arrayBuffer: async () => fs.readFileSync(targetPath).buffer,
  };
};

const bareApp = await mountCremaApp({
  canvas: makeFreshCanvas(),
  imeInput: null,
  wasmUrl: "studio.wasm",
});
assert.equal(bareApp.stats().presentCount, 1, 'bare wasmUrl "studio.wasm" must mount and present initial frame');
assert.equal(
  fetchedUrls[fetchedUrls.length - 1],
  pathToFileURL(wasmPath).href,
  'bare wasmUrl "studio.wasm" must resolve against document.baseURI'
);

// 12. Multi-instance isolation: two canvases mounted from the same relative "./studio.wasm" URL
const appA = await mountCremaApp({
  canvas: makeFreshCanvas(),
  imeInput: null,
  wasmUrl: "./studio.wasm",
});
const appB = await mountCremaApp({
  canvas: makeFreshCanvas(),
  imeInput: null,
  wasmUrl: "./studio.wasm",
});
assert.deepEqual(
  [appA.stats().presentCount, appB.stats().presentCount],
  [1, 1],
  "two mounted canvases must each present once initially"
);
assert.notEqual(appA.exports, appB.exports, "each mounted canvas must own distinct instance exports");

// Stepping instance A must present ONLY on canvas A (not canvas B!)
appA.step(16.6);
assert.deepEqual(
  [appA.stats().presentCount, appB.stats().presentCount],
  [2, 1],
  "stepping canvas A must increment only canvas A's presentCount"
);

// Stepping instance B must present ONLY on canvas B
appB.step(16.6);
assert.deepEqual(
  [appA.stats().presentCount, appB.stats().presentCount],
  [2, 2],
  "stepping canvas B must increment only canvas B's presentCount"
);

// String-taking export on instance A must work via A's own instance without perturbing B
appA.key("ArrowRight");
appA.exports.crema_text_input("note-input", "alpha");
appA.step(16.6);
assert.deepEqual(
  [appA.stats().presentCount, appB.stats().presentCount],
  [3, 2],
  "string exports + step on instance A must stay isolated from instance B"
);

// 13. Persistent delta string table protocol (strCount < 0): reset, steady -1, incremental append & legacy compat
{
  function makeTextWord(strIdx, x = 10, y = 20) {
    const words = new BigInt64Array(5);
    const i32 = new Int32Array(words.buffer, words.byteOffset, 10);
    const f64 = new Float64Array(words.buffer, words.byteOffset, 5);
    i32[0] = 8; // OP_TEXT
    i32[1] = strIdx;
    f64[1] = x;
    f64[2] = y;
    f64[3] = 14;
    i32[8] = 5; // weight 500
    i32[9] = 0x112233ff | 0;
    return words;
  }

  // Frame 1: reset=1, delta=2 => code = (2 << 1) | 1 = 5 => strCount = -6
  fillTextCalls.length = 0;
  capturedEnv.imports.crema_host_present(makeTextWord(1), 5, ["Alpha", "Beta"], -6);
  assert.equal(fillTextCalls[fillTextCalls.length - 1]?.txt, "Beta", "persistent delta reset+2 must resolve index 1 to Beta");

  // Frame 2: reset=0, delta=0 => strCount = -1 (0 strings transferred)
  fillTextCalls.length = 0;
  capturedEnv.imports.crema_host_present(makeTextWord(0), 5, [], -1);
  assert.equal(fillTextCalls[fillTextCalls.length - 1]?.txt, "Alpha", "steady persistent delta (-1) must resolve index 0 to Alpha");

  // Frame 3: reset=0, delta=1 => code = (1 << 1) | 0 = 2 => strCount = -3 (appends index 2)
  fillTextCalls.length = 0;
  capturedEnv.imports.crema_host_present(makeTextWord(2), 5, ["Gamma"], -3);
  assert.equal(fillTextCalls[fillTextCalls.length - 1]?.txt, "Gamma", "incremental persistent delta (-3) must append and resolve index 2 to Gamma");

  // Frame 4: legacy strCount >= 0 replaces active table and clears persistent state cleanly
  fillTextCalls.length = 0;
  capturedEnv.imports.crema_host_present(makeTextWord(0), 5, ["LegacyOnly"], 1);
  assert.equal(fillTextCalls[fillTextCalls.length - 1]?.txt, "LegacyOnly", "legacy strCount>=0 must continue to resolve frame-local strings");

  // Frame 5: steady -1 after legacy frame must NOT reuse stale pre-legacy persistent strings
  fillTextCalls.length = 0;
  capturedEnv.imports.crema_host_present(makeTextWord(0), 5, [], -1);
  assert.equal(fillTextCalls[fillTextCalls.length - 1]?.txt, "", "steady -1 after legacy frame must see cleared persistent table");

  // Frame 6: font size key must NOT wrap at 204.8px (14px vs 218.8px)
  const makeSizedText = (sz) => {
    const words = new BigInt64Array(5);
    const i32 = new Int32Array(words.buffer, words.byteOffset, 10);
    const f64 = new Float64Array(words.buffer, words.byteOffset, 5);
    i32[0] = 8; i32[1] = 0;
    f64[1] = 10; f64[2] = 20; f64[3] = sz;
    i32[8] = 5; i32[9] = 0x112233ff | 0;
    return words;
  };
  capturedEnv.imports.crema_host_present(makeSizedText(14), 5, ["Small"], 1);
  const smallFont = ctx2d.font;
  capturedEnv.imports.crema_host_present(makeSizedText(218.8), 5, ["Huge"], 1);
  const hugeFont = ctx2d.font;
  assert.ok(smallFont.includes("14px") && hugeFont.includes("218.8px"), "font cache key must not wrap/collide at 204.8px");

  // Frame 7: fractional font sizes (14.01px vs 14.04px) must preserve exact fontSize without 0.1px quantization
  capturedEnv.imports.crema_host_present(makeSizedText(14.01), 5, ["F1"], 1);
  const f1401 = ctx2d.font;
  capturedEnv.imports.crema_host_present(makeSizedText(14.04), 5, ["F2"], 1);
  const f1404 = ctx2d.font;
  assert.ok(f1401.includes("14.01px") && f1404.includes("14.04px"), "font cache key must preserve exact fractional font size");
}

// 14. Backward-compatibility check: default studio.wasm (envHost) sends strCount >= 0 so old v0.5 hosts work on frame 1
{
  const seenCounts = [];
  const legacyEnv = {
    crema_host_present(_w, _wc, _s, sc) { seenCounts.push(sc); },
    crema_host_set_cursor() {},
    crema_host_focus_ime() {},
    crema_host_blur_ime() {},
  };
  const legacyInst = await studioMod.instantiate(fs.readFileSync(wasmPath), { env: legacyEnv });
  const ex = legacyInst.exports;
  ex.crema_init(960, 640);
  ex.crema_step_frame(16.6, 960, 640);
  assert.ok(seenCounts.length >= 1 && seenCounts.every((c) => c >= 0), "default envHost() must emit non-negative strCount for old host compatibility");
}

// 15. Multi-instance keyboard ownership: mounting A, B, C then destroying active C must hand ownership to B alone (never both A and B)
{
  const counts = { a: 0, b: 0, c: 0 };
  const mkMockMod = (tag) => ({
    instantiate: async (_bytes, { env }) => ({
      exports: {
        crema_init() {},
        crema_step_frame() {
          const w = new BigInt64Array(3);
          const i32 = new Int32Array(w.buffer);
          i32[0] = 1; i32[2] = 0xffffffff | 0; i32[3] = 0xffffffff | 0; i32[4] = 0xffffffff | 0;
          env.crema_host_present(w, 3, [], 0);
          return 1;
        },
        crema_key_down() { counts[tag]++; },
      },
    }),
  });
  const mA = await mountCremaApp({ canvas: makeFreshCanvas(), imeInput: null, module: mkMockMod("a"), wasmBytes: new Uint8Array([0]) });
  const mB = await mountCremaApp({ canvas: makeFreshCanvas(), imeInput: null, module: mkMockMod("b"), wasmBytes: new Uint8Array([0]) });
  const mC = await mountCremaApp({ canvas: makeFreshCanvas(), imeInput: null, module: mkMockMod("c"), wasmBytes: new Uint8Array([0]) });
  mC.destroy();
  assert.equal(globalThis.window.__crema, mB, "destroying active C must restore window.__crema to previous active B");
  globalThis.window.dispatchEvent("keydown", { key: "j", metaKey: false, ctrlKey: false, altKey: false });
  assert.deepEqual(counts, { a: 0, b: 1, c: 0 }, "after destroying active C, only previous focused owner B may receive keydown");
  mA.destroy();
  mB.destroy();

  // 15b. Failed mount of B in beforeInit / onAfterFrame / onReady must leave A owning keyboard & window.__crema without re-clicking A
  const failCounts = { a: 0, b: 0 };
  const mkFailMod = (tag) => ({
    instantiate: async (_bytes, { env }) => ({
      exports: {
        crema_init() {},
        crema_step_frame() {
          const w = new BigInt64Array(3);
          const i32 = new Int32Array(w.buffer);
          i32[0] = 1; i32[2] = 0xffffffff | 0; i32[3] = 0xffffffff | 0; i32[4] = 0xffffffff | 0;
          env.crema_host_present(w, 3, [], 0);
          return 1;
        },
        crema_key_down() { failCounts[tag]++; },
      },
    }),
  });
  const ownerA = await mountCremaApp({ canvas: makeFreshCanvas(), imeInput: null, module: mkFailMod("a"), wasmBytes: new Uint8Array([0]) });
  for (const hookName of ["beforeInit", "onAfterFrame", "onReady"]) {
    let threw = false;
    try {
      await mountCremaApp({
        canvas: makeFreshCanvas(),
        imeInput: null,
        module: mkFailMod("b"),
        wasmBytes: new Uint8Array([0]),
        [hookName]() { throw new Error(`fail in ${hookName}`); },
      });
    } catch (_) {
      threw = true;
    }
    assert.ok(threw, `B failing in ${hookName} must reject`);
    assert.equal(globalThis.window.__crema, ownerA, `after B fails in ${hookName}, window.__crema must remain ownerA`);
    const prevA = failCounts.a;
    globalThis.window.dispatchEvent("keydown", { key: "k", metaKey: false, ctrlKey: false, altKey: false });
    assert.equal(failCounts.a, prevA + 1, `after B fails in ${hookName}, ownerA must immediately receive next keydown without re-click`);
    assert.equal(failCounts.b, 0, `failed B (${hookName}) must never receive keydown`);
  }
  ownerA.destroy();
}

// 15c. Custom Sidra WasmGC app exports (non-crema_*) delegate to wasmMod JS-marshaling wrappers
{
  let rawRefReceived = null;
  const rawExportsObj = {
    crema_init() {},
    crema_step_frame() { return 0; },
    app_echo(wasmRef) { rawRefReceived = wasmRef; return { tag: "wasm_str", val: wasmRef.val + "!" }; },
  };
  const mockGlueMod = {
    wasmExports: null,
    app_echo(jsStr) {
      const res = mockGlueMod.wasmExports.app_echo({ tag: "wasm_str", val: String(jsStr) });
      return res.val;
    },
    async instantiate() {
      mockGlueMod.wasmExports = rawExportsObj;
      return { exports: rawExportsObj };
    },
  };
  let echoInBeforeInit = "";
  const customApp = await mountCremaApp({
    canvas: makeFreshCanvas(),
    imeInput: null,
    module: mockGlueMod,
    wasmBytes: new Uint8Array([0]),
    beforeInit({ exports, writeStr, readStr }) {
      echoInBeforeInit = readStr(exports.app_echo(writeStr("tingfeng")));
    },
  });
  assert.equal(echoInBeforeInit, "tingfeng!", "beforeInit must receive JS-marshaled custom Sidra WasmGC exports");
  assert.equal(rawRefReceived && rawRefReceived.tag, "wasm_str", "custom export must route through Sidra glue marshaler");
  assert.equal(customApp.exports.app_echo("ok"), "ok!", "app.exports must preserve JS-marshaled custom Sidra exports");
  customApp.destroy();
}

// 16. Idempotent destroy() releases listeners & rAF cleanly
appA.destroy();
appA.destroy();
appB.destroy();
bareApp.destroy();

console.log("  [PASS] crema.js IME, persistent delta strings, legacy host compat, destroy & multi-instance isolation verified");
