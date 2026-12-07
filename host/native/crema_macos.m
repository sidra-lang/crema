// Crema Native macOS Metal GPU + CoreText Host (`host/native/crema_macos.m`)
//
// Executes the exact same 8-byte word-aligned binary `DrawList` produced by `crema.gfx`
// in a Retina `NSWindow` via:
//   1. Primary: Instanced Metal GPU pipeline (SDF rounded rects/shadows/ellipses/dashed
//      capsules, dual-page 4K CoreText RGBA8 Glyph Atlas, batched ear-clipped polygons &
//      tapered ribbons, nested Stencil8 circle clips, local image texture cache).
//   2. Fallback: Fast CoreText (`CTLineRef` cache) + `CGContext` Quartz2D renderer when
//      no Metal device is available (e.g., virtualized headless CI runners) or `--renderer=2d`.
// Supports persistent delta string table protocol (`str_count < 0`) with zero per-frame
// `NSString` allocations in steady state, and full backward compatibility for `str_count >= 0`.

#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreText/CoreText.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <simd/simd.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Sidra runtime & exported Crema entry points (note trailing `void *fv` closure param!)
extern void gc_init_with_stack(int64_t heap_words, void *stack_anchor);
extern void gc_enable_generational(void);
extern void *gc_alloc_atomic(int64_t bytes);
extern void __sidra_crema_boot(void);
extern void crema_init(double w, double h, void *fv);
extern uint8_t crema_step_frame(double dt_ms, double w, double h, void *fv);
extern void crema_pointer_move(double x, double y, void *fv);
extern void crema_pointer_click(double x, double y, void *fv);
extern void crema_pointer_drag(double sx, double sy, double cx, double cy, double dx, double dy, void *fv);
extern void crema_scroll_wheel(double x, double y, double dy, void *fv);
extern void crema_key_down(const void *key, void *fv);

// Allocate a Sidra GC String (`{ int64_t byte_len; char utf8[len + 1]; }`) from explicit byte slice (preserves embedded NUL).
static const void *sdr_dup_bytes(const char *src, size_t len) {
    if (!src) len = 0;
    char *dst = (char *)gc_alloc_atomic((int64_t)(8 + len + 1));
    int64_t slen = (int64_t)len;
    memcpy(dst, &slen, 8);
    if (len > 0) memcpy(dst + 8, src, len);
    dst[8 + len] = '\0';
    return (const void *)dst;
}

// Lossy UTF-8 decoder following WHATWG Encoding Standard maximal-subpart replacement (matching Web TextDecoder).
static NSString *ns_from_utf8_lossy(const uint8_t *bytes, size_t len) {
    NSMutableString *out = [[NSMutableString alloc] initWithCapacity:len];
    CFMutableStringRef cfOut = (__bridge CFMutableStringRef)out;
    const UniChar rep = 0xFFFD;
    size_t i = 0;
    while (i < len) {
        uint8_t b0 = bytes[i];
        if (b0 < 0x80) {
            UniChar u = (UniChar)b0;
            CFStringAppendCharacters(cfOut, &u, 1);
            i += 1;
        } else if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 < len && (bytes[i + 1] & 0xC0) == 0x80) {
                uint32_t cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(bytes[i + 1] & 0x3F);
                UniChar u = (UniChar)cp;
                CFStringAppendCharacters(cfOut, &u, 1);
                i += 2;
            } else {
                CFStringAppendCharacters(cfOut, &rep, 1);
                i += 1;
            }
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            uint8_t lo1 = (b0 == 0xE0) ? 0xA0 : 0x80;
            uint8_t hi1 = (b0 == 0xED) ? 0x9F : 0xBF;
            if (i + 1 < len && bytes[i + 1] >= lo1 && bytes[i + 1] <= hi1) {
                if (i + 2 < len && (bytes[i + 2] & 0xC0) == 0x80) {
                    uint32_t cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(bytes[i + 1] & 0x3F) << 6) | (uint32_t)(bytes[i + 2] & 0x3F);
                    UniChar u = (UniChar)cp;
                    CFStringAppendCharacters(cfOut, &u, 1);
                    i += 3;
                } else {
                    // Valid 2-byte prefix truncated -> single U+FFFD
                    CFStringAppendCharacters(cfOut, &rep, 1);
                    i += 2;
                }
            } else {
                CFStringAppendCharacters(cfOut, &rep, 1);
                i += 1;
            }
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            uint8_t lo1 = (b0 == 0xF0) ? 0x90 : 0x80;
            uint8_t hi1 = (b0 == 0xF4) ? 0x8F : 0xBF;
            if (i + 1 < len && bytes[i + 1] >= lo1 && bytes[i + 1] <= hi1) {
                if (i + 2 < len && (bytes[i + 2] & 0xC0) == 0x80) {
                    if (i + 3 < len && (bytes[i + 3] & 0xC0) == 0x80) {
                        uint32_t cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(bytes[i + 1] & 0x3F) << 12) |
                                      ((uint32_t)(bytes[i + 2] & 0x3F) << 6) | (uint32_t)(bytes[i + 3] & 0x3F);
                        cp -= 0x10000;
                        UniChar pair[2] = { (UniChar)(0xD800 + (cp >> 10)), (UniChar)(0xDC00 + (cp & 0x3FF)) };
                        CFStringAppendCharacters(cfOut, pair, 2);
                        i += 4;
                    } else {
                        // Valid 3-byte prefix truncated -> single U+FFFD
                        CFStringAppendCharacters(cfOut, &rep, 1);
                        i += 3;
                    }
                } else {
                    // Valid 2-byte prefix truncated -> single U+FFFD
                    CFStringAppendCharacters(cfOut, &rep, 1);
                    i += 2;
                }
            } else {
                CFStringAppendCharacters(cfOut, &rep, 1);
                i += 1;
            }
        } else {
            CFStringAppendCharacters(cfOut, &rep, 1);
            i += 1;
        }
    }
    return out;
}

// Decode a Sidra GC String (`{ int64_t byte_len; char utf8[len + 1]; }`) from a `MutArray String` slot.
static inline NSString *ns_from_sdr_str(const void *sp) {
    if (!sp) return @"";
    int64_t slen = 0;
    memcpy(&slen, sp, 8);
    if (slen <= 0) return @"";
    const char *raw = (const char *)sp + 8;
    NSString *s = [[NSString alloc] initWithBytes:raw length:(NSUInteger)slen encoding:NSUTF8StringEncoding];
    if (s) return s;
    return ns_from_utf8_lossy((const uint8_t *)raw, (size_t)slen);
}

static inline void unpack_rgba_f(uint32_t u, float *r, float *g, float *b, float *a) {
    *r = ((u >> 24) & 0xFFu) * (1.0f / 255.0f);
    *g = ((u >> 16) & 0xFFu) * (1.0f / 255.0f);
    *b = ((u >> 8)  & 0xFFu) * (1.0f / 255.0f);
    *a = (u & 0xFFu)         * (1.0f / 255.0f);
}

static BOOL str_has_surrogate_pair(NSString *s) {
    NSUInteger n = s.length;
    for (NSUInteger i = 0; i < n; i++) {
        unichar ch = [s characterAtIndex:i];
        if (ch >= 0xD800 && ch <= 0xDFFF) return YES;
    }
    return NO;
}

static CTFontRef crema_ctfont(int32_t famCode, CGFloat sz, int32_t wtClass) {
    static NSMutableDictionary<NSString *, NSFont *> *fontCache = nil;
    if (!fontCache) fontCache = [[NSMutableDictionary alloc] initWithCapacity:64];
    NSString *keyObj = [NSString stringWithFormat:@"%d|%d|%.17g", (int)(famCode & 0xFF), (int)(wtClass & 0xFF), (double)sz];
    NSFont *cached = fontCache[keyObj];
    if (cached) return (__bridge CTFontRef)cached;

    NSFontWeight wt = wtClass >= 7 ? NSFontWeightBold : (wtClass >= 6 ? NSFontWeightSemibold : NSFontWeightRegular);
    NSFont *res = nil;
    if (famCode == 2) {
        res = [NSFont monospacedSystemFontOfSize:sz weight:wt];
    } else {
        NSFont *base = [NSFont systemFontOfSize:sz weight:wt];
        if (famCode == 1) {
            NSFontDescriptor *desc = [base.fontDescriptor fontDescriptorWithDesign:NSFontDescriptorSystemDesignSerif];
            if (desc) {
                res = [NSFont fontWithDescriptor:desc size:sz];
            }
        }
        if (!res) res = base;
    }
    if (res && fontCache.count < 256) fontCache[keyObj] = res;
    return (__bridge CTFontRef)res;
}

// ============================================================================
// Shared Presented Frame Snapshot & Persistent Delta String Table
// ============================================================================

static int64_t *g_words_buf = NULL;
static int32_t  g_word_len  = 0;
static int32_t  g_word_cap  = 0;
static NSMutableArray<NSString *> *g_persist_strs = nil;
static NSMutableArray<NSString *> *g_frame_strs = nil;
static NSMutableArray<NSString *> *g_strs = nil;
static int32_t  g_present_calls = 0;
static int32_t  g_last_str_count = 0;
static NSView  *g_active_view = nil;
static BOOL     g_force_2d = NO;

static inline NSString *crema_str_at(int32_t idx) {
    if (idx >= 0 && idx < (int32_t)g_strs.count) {
        return g_strs[(NSUInteger)idx];
    }
    return @"";
}

void crema_host_present(const void *words_arr, int32_t word_count, const void *strs_arr, int32_t str_count) {
    if (!words_arr || !strs_arr || word_count < 0) return;

    int64_t arr_word_len = 0;
    int64_t arr_str_len = 0;
    memcpy(&arr_word_len, words_arr, 8);
    memcpy(&arr_str_len, strs_arr, 8);
    if (arr_word_len < 0 || (int64_t)word_count > arr_word_len || arr_str_len < 0) return;

    // Validate string count BEFORE mutating any global snapshot state
    BOOL is_delta = (str_count < 0);
    BOOL delta_reset = NO;
    uint32_t need_strs = 0;
    if (is_delta) {
        uint64_t code64 = (uint64_t)(-(int64_t)str_count - 1);
        delta_reset = (code64 & 1ull) != 0ull;
        uint64_t dc64 = code64 >> 1;
        if (dc64 > (uint64_t)arr_str_len || dc64 > (uint64_t)INT32_MAX) return;
        need_strs = (uint32_t)dc64;
    } else {
        if ((int64_t)str_count > arr_str_len) return;
        need_strs = (uint32_t)str_count;
    }

    if (word_count > g_word_cap) {
        int64_t next_cap64 = (int64_t)word_count * 2 + 256;
        if (next_cap64 > (int64_t)INT32_MAX) next_cap64 = (int64_t)word_count;
        int64_t *next_buf = (int64_t *)realloc(g_words_buf, (size_t)next_cap64 * sizeof(int64_t));
        if (!next_buf) return;
        g_words_buf = next_buf;
        g_word_cap = (int32_t)next_cap64;
    }

    const int64_t *src_words = (const int64_t *)((const char *)words_arr + 8);
    const void * const *src_strs = (const void * const *)((const char *)strs_arr + 8);

    if (word_count > 0) {
        memcpy(g_words_buf, src_words, (size_t)word_count * sizeof(int64_t));
    }
    g_word_len = word_count;
    g_present_calls++;
    g_last_str_count = str_count;

    if (!g_persist_strs) g_persist_strs = [NSMutableArray arrayWithCapacity:256];
    if (!g_frame_strs) g_frame_strs = [NSMutableArray arrayWithCapacity:256];
    if (is_delta) {
        if (delta_reset) [g_persist_strs removeAllObjects];
        for (uint32_t i = 0; i < need_strs; i++) {
            [g_persist_strs addObject:ns_from_sdr_str(src_strs[i])];
        }
        g_strs = g_persist_strs;
    } else {
        // Legacy full-table mode resets persistent table ownership and renders from separate per-frame table (100% parity with host/web/crema.js)
        [g_persist_strs removeAllObjects];
        [g_frame_strs removeAllObjects];
        for (uint32_t i = 0; i < need_strs; i++) {
            [g_frame_strs addObject:ns_from_sdr_str(src_strs[i])];
        }
        g_strs = g_frame_strs;
    }
    if (g_active_view) {
        [g_active_view setNeedsDisplay:YES];
    }
}

void crema_host_set_cursor(const char *cursor) {
    if (!g_active_view || !cursor) return;
    if (strcmp(cursor, "pointer") == 0) [[NSCursor pointingHandCursor] set];
    else if (strcmp(cursor, "text") == 0) [[NSCursor IBeamCursor] set];
    else [[NSCursor arrowCursor] set];
}

void crema_host_focus_ime(const char *inp_id, const char *val, double x, double y, double w, double h, double pad_x) {
    (void)inp_id; (void)val; (void)x; (void)y; (void)w; (void)h; (void)pad_x;
}

void crema_host_blur_ime(void) {}

// ============================================================================
// Metal GPU Renderer (Instanced SDF Uber + Dual-Page 4K CoreText Glyph Atlas
// + Ear-Clipped Polygons/Ribbons + Nested Stencil8 Circle Clips)
// ============================================================================

typedef struct {
    simd_float4 originU; // ox, oy, ux, uy
    simd_float4 vSize;   // vx, vy, logicalW, logicalH
    simd_float4 col0;    // fillTop RGBA (or UV0..1, or bg top)
    simd_float4 col1;    // fillBot RGBA (or tint RGBA, or bg mid)
    simd_float4 col2;    // border/stroke RGBA (or bg bot)
    simd_float4 params;  // radius, borderW/lw, extra0 (shadowBlur/dashFlag/tinted), mode
    simd_float4 clip;    // screen clip [x0, y0, x1, y1]
    simd_float4 extra;   // gradDir (0=vert, 1=horiz), ...
} CremaUberInst;

typedef struct {
    simd_float2 pos;
    simd_float4 col;
} CremaPolyVert;

typedef struct {
    simd_float2 viewport;
    float dpr;
    float _pad;
} CremaUniforms;

typedef struct {
    int32_t kind;      // 0 = uber batch, 1 = poly batch, 2 = stencil clip set/intersect, 3 = stencil clip clear, 4 = stencil winding fill
    int32_t start;     // instance or vertex start (fanStart for kind 4)
    int32_t count;     // instance or vertex count (fanCount for kind 4)
    int32_t auxVert;   // fullQuadStart (kind 2 nested) or coverStart (kind 4)
    int32_t isFirst;   // 1 = first clip (set bit 0x80), 0 = nested intersect (bit 0x40 -> 0x80)
    float cx0, cy0, cx1, cy1;
    __unsafe_unretained id<MTLTexture> imgTex;
} CremaDrawCmd;

typedef struct {
    double a, b, c, d, tx, ty;
} CremaXform;

typedef struct {
    double x0, y0, x1, y1;
    int32_t stencilKind; // 0 = none, 1 = transformed circle, 2 = transformed quad
} CremaClip;

typedef struct {
    int32_t stencilKind; // 1 = circle, 2 = quad
    double cx, cy, r;
    CremaXform xf;
    double qx0, qy0, qx1, qy1, qx2, qy2, qx3, qy3;
    float scx0, scy0, scx1, scy1;
} CremaStencilClipEntry;

static NSString * const kCremaMetalShaderSource = @""
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct CremaUberInst {\n"
"    float4 originU;\n"
"    float4 vSize;\n"
"    float4 col0;\n"
"    float4 col1;\n"
"    float4 col2;\n"
"    float4 params;\n"
"    float4 clip;\n"
"    float4 extra;\n"
"};\n"
"\n"
"struct CremaUniforms {\n"
"    float2 viewport;\n"
"    float dpr;\n"
"    float _pad;\n"
"};\n"
"\n"
"struct UberOut {\n"
"    float4 position [[position]];\n"
"    float2 localPos;\n"
"    float2 screenPos;\n"
"    float2 uv;\n"
"    float2 size [[flat]];\n"
"    float4 col0 [[flat]];\n"
"    float4 col1 [[flat]];\n"
"    float4 col2 [[flat]];\n"
"    float4 params [[flat]];\n"
"    float4 clip [[flat]];\n"
"    float4 extra [[flat]];\n"
"};\n"
"\n"
"static inline float sdRoundedBox(float2 p, float2 halfSize, float r) {\n"
"    float cr = clamp(r, 0.0f, min(halfSize.x, halfSize.y));\n"
"    float2 q = abs(p) - halfSize + cr;\n"
"    return min(max(q.x, q.y), 0.0f) + length(max(q, 0.0f)) - cr;\n"
"}\n"
"\n"
"static inline float sdfAa(float d) {\n"
"    float2 g = float2(dfdx(d), dfdy(d));\n"
"    return max(length(g) * 0.70710678f, 1e-4f);\n"
"}\n"
"\n"
"vertex UberOut crema_uber_vs(\n"
"    uint vid [[vertex_id]],\n"
"    uint iid [[instance_id]],\n"
"    constant CremaUberInst *insts [[buffer(0)]],\n"
"    constant CremaUniforms &u [[buffer(1)]],\n"
"    constant uint &baseInst [[buffer(2)]]\n"
") {\n"
"    CremaUberInst ins = insts[baseInst + iid];\n"
"    float2 corner = float2(float(vid & 1u), float((vid >> 1u) & 1u));\n"
"    float2 origin = ins.originU.xy;\n"
"    float2 uAxis = ins.originU.zw;\n"
"    float2 vAxis = ins.vSize.xy;\n"
"    float2 sz = ins.vSize.zw;\n"
"    float mode = ins.params.w;\n"
"\n"
"    float localPad = 0.0f;\n"
"    float screenAaPx = 0.0f;\n"
"    if (mode < 0.5f) { localPad = ins.params.y * 0.5f; screenAaPx = 1.5f; }\n"
"    else if (mode > 1.5f && mode < 2.5f) { localPad = ins.params.y * 0.5f; screenAaPx = 1.5f; }\n"
"    else if (mode > 2.5f && mode < 3.5f) { localPad = 0.0f; screenAaPx = 1.5f; }\n"
"    else if (mode > 5.5f && mode < 6.5f && ins.params.x > 0.001f) { localPad = 0.0f; screenAaPx = 1.5f; }\n"
"    else if (mode > 6.5f && mode < 7.5f) { localPad = ins.params.z * 2.0f; screenAaPx = 2.0f; }\n"
"\n"
"    float2 invSz = float2(sz.x > 0.0001f ? 1.0f / sz.x : 0.0f, sz.y > 0.0001f ? 1.0f / sz.y : 0.0f);\n"
"    float uLen = length(uAxis);\n"
"    float vLen = length(vAxis);\n"
"    float2 aaFrac = float2(uLen > 0.0001f ? screenAaPx / uLen : 0.0f, vLen > 0.0001f ? screenAaPx / vLen : 0.0f);\n"
"    float2 padFrac = float2(localPad) * invSz + aaFrac;\n"
"    float2 cExp = mix(-padFrac, float2(1.0f) + padFrac, corner);\n"
"\n"
"    float2 p = origin + uAxis * cExp.x + vAxis * cExp.y;\n"
"    float2 ndc = float2((p.x / u.viewport.x) * 2.0f - 1.0f, 1.0f - (p.y / u.viewport.y) * 2.0f);\n"
"\n"
"    UberOut o;\n"
"    o.position = float4(ndc, 0.0f, 1.0f);\n"
"    o.screenPos = p;\n"
"    o.localPos = cExp * sz;\n"
"    o.uv = mix(ins.col0.xy, ins.col0.zw, cExp);\n"
"    o.size = sz;\n"
"    o.col0 = ins.col0;\n"
"    o.col1 = ins.col1;\n"
"    o.col2 = ins.col2;\n"
"    o.params = ins.params;\n"
"    o.clip = ins.clip;\n"
"    o.extra = ins.extra;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 crema_uber_fs(\n"
"    UberOut in [[stage_in]],\n"
"    constant CremaUniforms &u [[buffer(1)]],\n"
"    texture2d<float> atlas0 [[texture(0)]],\n"
"    texture2d<float> atlas1 [[texture(1)]],\n"
"    texture2d<float> imgTex [[texture(2)]],\n"
"    sampler samp [[sampler(0)]]\n"
") {\n"
"    if (in.screenPos.x < in.clip.x || in.screenPos.y < in.clip.y ||\n"
"        in.screenPos.x > in.clip.z || in.screenPos.y > in.clip.w) {\n"
"        discard_fragment();\n"
"    }\n"
"\n"
"    float mode = in.params.w;\n"
"\n"
"    // Mode 0: SDF Rounded Rect (exact local space)\n"
"    if (mode < 0.5f) {\n"
"        float rad = in.params.x;\n"
"        float bw = in.params.y;\n"
"        float2 halfSz = in.size * 0.5f;\n"
"        float outerD = sdRoundedBox(in.localPos - halfSz, halfSz, rad);\n"
"        float aa = sdfAa(outerD);\n"
"        float outerAlpha = 1.0f - smoothstep(-aa, aa, outerD);\n"
"        bool hasBorder = in.col2.a > 0.001f && bw > 0.0f;\n"
"        if (!hasBorder && outerAlpha <= 0.001f) discard_fragment();\n"
"\n"
"        float t = in.extra.x > 0.5f\n"
"            ? clamp(in.localPos.x / max(0.001f, in.size.x), 0.0f, 1.0f)\n"
"            : clamp(in.localPos.y / max(0.001f, in.size.y), 0.0f, 1.0f);\n"
"        float4 fillCol = mix(in.col0, in.col1, t);\n"
"\n"
"        if (hasBorder) {\n"
"            float borderDist = abs(outerD) - bw * 0.5f;\n"
"            float borderAlpha = 1.0f - smoothstep(-aa, aa, borderDist);\n"
"            float fillCov = fillCol.a * outerAlpha;\n"
"            float strkCov = in.col2.a * borderAlpha;\n"
"            float3 outRgb = in.col2.rgb * strkCov + fillCol.rgb * fillCov * (1.0f - strkCov);\n"
"            float outA = strkCov + fillCov * (1.0f - strkCov);\n"
"            if (outA <= 0.001f) discard_fragment();\n"
"            return float4(outRgb, outA);\n"
"        }\n"
"        float a = fillCol.a * outerAlpha;\n"
"        if (a <= 0.001f) discard_fragment();\n"
"        return float4(fillCol.rgb * a, a);\n"
"    }\n"
"\n"
"    // Mode 1: 3-Stop Vertical Clear Background\n"
"    if (mode < 1.5f) {\n"
"        float t = clamp(in.localPos.y / max(1.0f, in.size.y), 0.0f, 1.0f);\n"
"        float4 c = t < 0.55f\n"
"            ? mix(in.col0, in.col1, t / 0.55f)\n"
"            : mix(in.col1, in.col2, (t - 0.55f) / 0.45f);\n"
"        return float4(c.rgb * c.a, c.a);\n"
"    }\n"
"\n"
"    // Mode 2: Analytic SDF Ellipse (exact local space)\n"
"    if (mode < 2.5f) {\n"
"        float2 halfSz = max(float2(0.001f), in.size * 0.5f);\n"
"        float2 p = in.localPos - halfSz;\n"
"        float2 pn = p / halfSz;\n"
"        float k0 = length(pn);\n"
"        float k1 = length(pn / halfSz);\n"
"        float d = k1 > 1e-6f ? k0 * (k0 - 1.0f) / k1 : -min(halfSz.x, halfSz.y);\n"
"        float aa = sdfAa(d);\n"
"        float fillCov = in.col0.a * (1.0f - smoothstep(-aa, aa, d));\n"
"        float lw = in.params.y;\n"
"        float strkCov = 0.0f;\n"
"        if (in.col2.a > 0.001f && lw > 0.0f) {\n"
"            float sd = abs(d) - lw * 0.5f;\n"
"            strkCov = in.col2.a * (1.0f - smoothstep(-aa, aa, sd));\n"
"        }\n"
"        float3 outRgb = in.col2.rgb * strkCov + in.col0.rgb * fillCov * (1.0f - strkCov);\n"
"        float outA = strkCov + fillCov * (1.0f - strkCov);\n"
"        if (outA <= 0.001f) discard_fragment();\n"
"        return float4(outRgb, outA);\n"
"    }\n"
"\n"
"    // Mode 3: Oriented Capsule Line (unified single-pass round caps + analytic 5px/5px dashed SDF in local space)\n"
"    if (mode < 3.5f) {\n"
"        float segLen = in.params.x;\n"
"        float halfW = in.params.y * 0.5f;\n"
"        float dashed = in.params.z;\n"
"        float2 p = in.localPos - float2(halfW, halfW);\n"
"        float d;\n"
"        if (dashed > 0.5f) {\n"
"            float maxK = floor(max(0.0f, segLen - 1e-4f) / 10.0f);\n"
"            float k0 = clamp(floor(p.x / 10.0f), 0.0f, maxK);\n"
"            float dBest = 1e9f;\n"
"            for (int di = -1; di <= 1; di++) {\n"
"                float k = clamp(k0 + float(di), 0.0f, maxK);\n"
"                float a = k * 10.0f;\n"
"                float b = min(segLen, a + 5.0f);\n"
"                float dk = length(p - float2(clamp(p.x, a, b), 0.0f)) - halfW;\n"
"                dBest = min(dBest, dk);\n"
"            }\n"
"            d = dBest;\n"
"        } else {\n"
"            float clampedX = clamp(p.x, 0.0f, segLen);\n"
"            d = length(p - float2(clampedX, 0.0f)) - halfW;\n"
"        }\n"
"        float aa = sdfAa(d);\n"
"        float alpha = 1.0f - smoothstep(-aa, aa, d);\n"
"        float a = in.col0.a * alpha;\n"
"        if (a <= 0.001f) discard_fragment();\n"
"        return float4(in.col0.rgb * a, a);\n"
"    }\n"
"\n"
"    // Mode 7: Analytic Soft Drop Shadow for Rounded Rect\n"
"    if (mode > 6.5f) {\n"
"        float rad = in.params.x;\n"
"        float blur = max(0.5f, in.params.z);\n"
"        float2 halfSz = in.size * 0.5f;\n"
"        float d = sdRoundedBox(in.localPos - halfSz, halfSz, rad);\n"
"        float sigma = blur * 0.5f;\n"
"        float cov = 1.0f - smoothstep(-sigma, sigma * 1.35f, d);\n"
"        float a = in.col0.a * cov * cov;\n"
"        if (a <= 0.001f) discard_fragment();\n"
"        return float4(in.col0.rgb * a, a);\n"
"    }\n"
"\n"
"    // Modes 4, 5 (Glyph Atlas Page 0/1) & Mode 6 (Image)\n"
"    float2 sampleUv = clamp(in.uv, min(in.col0.xy, in.col0.zw), max(in.col0.xy, in.col0.zw));\n"
"    float4 c = (mode < 4.5f)\n"
"        ? atlas0.sample(samp, sampleUv)\n"
"        : ((mode < 5.5f) ? atlas1.sample(samp, sampleUv) : imgTex.sample(samp, sampleUv));\n"
"\n"
"    if (mode < 5.5f && in.params.z > 0.5f) {\n"
"        c *= float4(in.col1.rgb * in.col1.a, in.col1.a);\n"
"    } else {\n"
"        c *= in.col1.a;\n"
"    }\n"
"    if (c.a <= 0.001f) discard_fragment();\n"
"\n"
"    float rad = in.params.x;\n"
"    if (mode > 5.5f && rad > 0.001f) {\n"
"        float2 halfSz = in.size * 0.5f;\n"
"        float d = sdRoundedBox(in.localPos - halfSz, halfSz, rad);\n"
"        float aa = sdfAa(d);\n"
"        float mask = 1.0f - smoothstep(-aa, aa, d);\n"
"        if (mask <= 0.001f) discard_fragment();\n"
"        c *= mask;\n"
"    }\n"
"    return c;\n"
"}\n"
"\n"
"struct CremaPolyVert {\n"
"    float2 pos;\n"
"    float4 col;\n"
"};\n"
"\n"
"struct PolyOut {\n"
"    float4 position [[position]];\n"
"    float4 col;\n"
"};\n"
"\n"
"vertex PolyOut crema_poly_vs(\n"
"    uint vid [[vertex_id]],\n"
"    constant CremaPolyVert *verts [[buffer(0)]],\n"
"    constant CremaUniforms &u [[buffer(1)]]\n"
") {\n"
"    CremaPolyVert v = verts[vid];\n"
"    float2 ndc = float2((v.pos.x / u.viewport.x) * 2.0f - 1.0f, 1.0f - (v.pos.y / u.viewport.y) * 2.0f);\n"
"    PolyOut o;\n"
"    o.position = float4(ndc, 0.0f, 1.0f);\n"
"    o.col = v.col;\n"
"    return o;\n"
"}\n"
"\n"
"fragment float4 crema_poly_fs(PolyOut in [[stage_in]]) {\n"
"    return float4(in.col.rgb * in.col.a, in.col.a);\n"
"}\n";

@interface CremaGlyphEntry : NSObject {
@public
    int32_t page;
    float u0, v0, u1, v1;
    float logicalW, logicalH;
    float padX, ascent, adv;
    BOOL tinted;
}
@end
@implementation CremaGlyphEntry
@end

#define CREMA_INFLIGHT 3
#define CREMA_ATLAS_SIZE 4096

@interface CremaMetalRenderer : NSObject {
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    id<MTLRenderPipelineState> _uberPso;
    id<MTLRenderPipelineState> _polyPso;
    id<MTLRenderPipelineState> _stencilOnlyPso;
    id<MTLDepthStencilState> _dsNone;
    id<MTLDepthStencilState> _dsClipSet;
    id<MTLDepthStencilState> _dsClipIntersectA;
    id<MTLDepthStencilState> _dsClipIntersectB;
    id<MTLDepthStencilState> _dsClipClear;
    id<MTLDepthStencilState> _dsClipTest;
    id<MTLDepthStencilState> _dsWindCountUnclipped;
    id<MTLDepthStencilState> _dsWindCountClipped;
    id<MTLDepthStencilState> _dsWindCover;
    id<MTLSamplerState> _sampler;
    id<MTLTexture> _dummyTex;
    id<MTLTexture> _stencilTex;
    NSUInteger _stencilW, _stencilH;

    // Triple-buffered GPU vertex/instance buffers with explicit free-slot pool (prevents slot mismatch on failed submit)
    dispatch_semaphore_t _inFlightSem;
    pthread_mutex_t _slotLock;
    NSUInteger _freeSlots[CREMA_INFLIGHT];
    int32_t _freeSlotCount;
    BOOL _slotInUse[CREMA_INFLIGHT];
    int32_t _asyncGpuErrors;
    id<MTLBuffer> _uberMetalBufs[CREMA_INFLIGHT];
    NSUInteger _uberMetalCaps[CREMA_INFLIGHT];
    id<MTLBuffer> _polyMetalBufs[CREMA_INFLIGHT];
    NSUInteger _polyMetalCaps[CREMA_INFLIGHT];

    // CPU staging arrays
    CremaUberInst *_uberCpu;
    int32_t _uberLen, _uberCap;
    CremaPolyVert *_polyCpu;
    int32_t _polyLen, _polyCap;
    CremaDrawCmd *_cmds;
    int32_t _cmdLen, _cmdCap;
    int32_t _curUberCmdIdx;
    int32_t _curPolyCmdIdx;

    // Scratch arrays for polygons & ribbons
    double *_tmpPolyX, *_tmpPolyY;
    int32_t *_tmpIdx;
    int32_t _tmpPolyCap;
    double *_tmpRibLx, *_tmpRibLy, *_tmpRibRx, *_tmpRibRy;
    int32_t _tmpRibCap;

    // Dynamic transform, clip, and active stencil clip stacks (unlimited nesting depth)
    CremaXform *_xfStack;
    int32_t _xfCap;
    CremaClip *_clipStack;
    int32_t _clipCap;
    CremaStencilClipEntry *_stencilClips;
    int32_t _stencilClipLen, _stencilClipCap;
    int32_t _gpuStencilClipLen;
    BOOL _gpuStencilNeedsClear;

    // Active frame state for safe mid-frame atlas sub-pass flushing
    id<MTLTexture> _curTargetTex;
    double _curCssW, _curCssH, _curDpr;
    NSUInteger _curSlot;
    BOOL _frameCleared;
    BOOL _pageUsedThisFrame[2];
    BOOL _frameStencilClipActive;
    BOOL _frameFailed;
    BOOL _finalCommitted;
    id<MTLTexture> _polyMaskTex;
    NSUInteger _polyMaskW, _polyMaskH;
    BOOL _polyMaskUsedThisFrame;

    // Dual-page 4K Glyph Atlas
    id<MTLTexture> _atlasPages[2];
    int32_t _shelfX[2], _shelfY[2], _shelfH[2];
    int32_t _activePage;
    float _cachedDpr;
    CGColorSpaceRef _srgbCs;
    CGContextRef _scratchCtx;
    uint8_t *_scratchData;
    int32_t _scratchW, _scratchH;
    NSMutableDictionary<NSString *, NSMutableDictionary<NSString *, CremaGlyphEntry *> *> *_monoCache;
    NSMutableDictionary<NSString *, NSMutableDictionary<NSString *, CremaGlyphEntry *> *> *_emojiCache;
    NSMutableDictionary<NSString *, id> *_imgCache;
}
@property (nonatomic, readonly) id<MTLDevice> device;
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device;
- (BOOL)renderToTexture:(id<MTLTexture>)targetTex
           logicalWidth:(double)cssW
          logicalHeight:(double)cssH
                    dpr:(double)dpr
               drawable:(nullable id<CAMetalDrawable>)drawable
          waitUntilDone:(BOOL)waitDone;
@end

@implementation CremaMetalRenderer

- (id<MTLDevice>)device { return _device; }

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (!self || !device) return nil;
    _device = device;
    _queue = [device newCommandQueue];
    if (!_queue) return nil;

    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:kCremaMetalShaderSource options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "Crema Metal shader compile error: %s\n", err.localizedDescription.UTF8String);
        return nil;
    }

    MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    rpd.colorAttachments[0].blendingEnabled = YES;
    rpd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
    rpd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
    rpd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
    rpd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    rpd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
    rpd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    rpd.stencilAttachmentPixelFormat = MTLPixelFormatStencil8;

    rpd.vertexFunction = [lib newFunctionWithName:@"crema_uber_vs"];
    rpd.fragmentFunction = [lib newFunctionWithName:@"crema_uber_fs"];
    _uberPso = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (!_uberPso) {
        fprintf(stderr, "Crema Metal uber PSO error: %s\n", err.localizedDescription.UTF8String);
        return nil;
    }

    rpd.vertexFunction = [lib newFunctionWithName:@"crema_poly_vs"];
    rpd.fragmentFunction = [lib newFunctionWithName:@"crema_poly_fs"];
    _polyPso = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (!_polyPso) {
        fprintf(stderr, "Crema Metal poly PSO error: %s\n", err.localizedDescription.UTF8String);
        return nil;
    }

    rpd.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
    _stencilOnlyPso = [device newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (!_stencilOnlyPso) return nil;

    MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = MTLCompareFunctionAlways;
    dsd.depthWriteEnabled = NO;
    _dsNone = [device newDepthStencilStateWithDescriptor:dsd];

    // Bit 7 (0x80) = active clip mask, Bit 6 (0x40) = clip intersection scratch, Bits 0..5 (0x3F) = winding counter
    MTLStencilDescriptor *st = [[MTLStencilDescriptor alloc] init];
    st.stencilCompareFunction = MTLCompareFunctionAlways;
    st.stencilFailureOperation = MTLStencilOperationKeep;
    st.depthFailureOperation = MTLStencilOperationKeep;
    st.depthStencilPassOperation = MTLStencilOperationReplace;
    st.readMask = 0x00;
    st.writeMask = 0x80;
    dsd.frontFaceStencil = st;
    dsd.backFaceStencil = st;
    _dsClipSet = [device newDepthStencilStateWithDescriptor:dsd];

    st = [[MTLStencilDescriptor alloc] init];
    st.stencilCompareFunction = MTLCompareFunctionEqual;
    st.stencilFailureOperation = MTLStencilOperationKeep;
    st.depthFailureOperation = MTLStencilOperationKeep;
    st.depthStencilPassOperation = MTLStencilOperationReplace;
    st.readMask = 0x80;
    st.writeMask = 0x40;
    dsd.frontFaceStencil = st;
    dsd.backFaceStencil = st;
    _dsClipIntersectA = [device newDepthStencilStateWithDescriptor:dsd];

    st = [[MTLStencilDescriptor alloc] init];
    st.stencilCompareFunction = MTLCompareFunctionNotEqual;
    st.stencilFailureOperation = MTLStencilOperationZero;
    st.depthFailureOperation = MTLStencilOperationZero;
    st.depthStencilPassOperation = MTLStencilOperationReplace;
    st.readMask = 0x40;
    st.writeMask = 0xC0;
    dsd.frontFaceStencil = st;
    dsd.backFaceStencil = st;
    _dsClipIntersectB = [device newDepthStencilStateWithDescriptor:dsd];

    st = [[MTLStencilDescriptor alloc] init];
    st.stencilCompareFunction = MTLCompareFunctionAlways;
    st.stencilFailureOperation = MTLStencilOperationZero;
    st.depthFailureOperation = MTLStencilOperationZero;
    st.depthStencilPassOperation = MTLStencilOperationZero;
    st.readMask = 0x00;
    st.writeMask = 0xC0;
    dsd.frontFaceStencil = st;
    dsd.backFaceStencil = st;
    _dsClipClear = [device newDepthStencilStateWithDescriptor:dsd];

    st = [[MTLStencilDescriptor alloc] init];
    st.stencilCompareFunction = MTLCompareFunctionEqual;
    st.stencilFailureOperation = MTLStencilOperationKeep;
    st.depthFailureOperation = MTLStencilOperationKeep;
    st.depthStencilPassOperation = MTLStencilOperationKeep;
    st.readMask = 0x80;
    st.writeMask = 0x00;
    dsd.frontFaceStencil = st;
    dsd.backFaceStencil = st;
    _dsClipTest = [device newDepthStencilStateWithDescriptor:dsd];

    MTLStencilDescriptor *stFront = [[MTLStencilDescriptor alloc] init];
    stFront.stencilCompareFunction = MTLCompareFunctionAlways;
    stFront.stencilFailureOperation = MTLStencilOperationKeep;
    stFront.depthFailureOperation = MTLStencilOperationKeep;
    stFront.depthStencilPassOperation = MTLStencilOperationIncrementWrap;
    stFront.readMask = 0x00;
    stFront.writeMask = 0x3F;
    MTLStencilDescriptor *stBack = [[MTLStencilDescriptor alloc] init];
    stBack.stencilCompareFunction = MTLCompareFunctionAlways;
    stBack.stencilFailureOperation = MTLStencilOperationKeep;
    stBack.depthFailureOperation = MTLStencilOperationKeep;
    stBack.depthStencilPassOperation = MTLStencilOperationDecrementWrap;
    stBack.readMask = 0x00;
    stBack.writeMask = 0x3F;
    dsd.frontFaceStencil = stFront;
    dsd.backFaceStencil = stBack;
    _dsWindCountUnclipped = [device newDepthStencilStateWithDescriptor:dsd];

    stFront.stencilCompareFunction = MTLCompareFunctionEqual;
    stFront.readMask = 0x80;
    stBack.stencilCompareFunction = MTLCompareFunctionEqual;
    stBack.readMask = 0x80;
    dsd.frontFaceStencil = stFront;
    dsd.backFaceStencil = stBack;
    _dsWindCountClipped = [device newDepthStencilStateWithDescriptor:dsd];

    st = [[MTLStencilDescriptor alloc] init];
    st.stencilCompareFunction = MTLCompareFunctionNotEqual;
    st.stencilFailureOperation = MTLStencilOperationKeep;
    st.depthFailureOperation = MTLStencilOperationKeep;
    st.depthStencilPassOperation = MTLStencilOperationZero;
    st.readMask = 0x3F;
    st.writeMask = 0x3F;
    dsd.frontFaceStencil = st;
    dsd.backFaceStencil = st;
    _dsWindCover = [device newDepthStencilStateWithDescriptor:dsd];

    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    _sampler = [device newSamplerStateWithDescriptor:sd];

    MTLTextureDescriptor *dtd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
    dtd.usage = MTLTextureUsageShaderRead;
    _dummyTex = [device newTextureWithDescriptor:dtd];
    uint8_t zeroPx[4] = {0, 0, 0, 0};
    [_dummyTex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:zeroPx bytesPerRow:4];

    _inFlightSem = dispatch_semaphore_create(CREMA_INFLIGHT);
    pthread_mutex_init(&_slotLock, NULL);
    _freeSlotCount = CREMA_INFLIGHT;
    for (int i = 0; i < CREMA_INFLIGHT; i++) {
        _freeSlots[i] = (NSUInteger)(CREMA_INFLIGHT - 1 - i);
        _slotInUse[i] = NO;
    }
    _asyncGpuErrors = 0;

    _uberCap = 2048;
    _uberCpu = (CremaUberInst *)malloc((size_t)_uberCap * sizeof(CremaUberInst));
    _polyCap = 16384;
    _polyCpu = (CremaPolyVert *)malloc((size_t)_polyCap * sizeof(CremaPolyVert));
    _cmdCap = 256;
    _cmds = (CremaDrawCmd *)malloc((size_t)_cmdCap * sizeof(CremaDrawCmd));

    _tmpPolyCap = 256;
    _tmpPolyX = (double *)malloc((size_t)_tmpPolyCap * sizeof(double));
    _tmpPolyY = (double *)malloc((size_t)_tmpPolyCap * sizeof(double));
    _tmpIdx = (int32_t *)malloc((size_t)_tmpPolyCap * sizeof(int32_t));
    _tmpRibCap = 128;
    _tmpRibLx = (double *)malloc((size_t)_tmpRibCap * sizeof(double));
    _tmpRibLy = (double *)malloc((size_t)_tmpRibCap * sizeof(double));
    _tmpRibRx = (double *)malloc((size_t)_tmpRibCap * sizeof(double));
    _tmpRibRy = (double *)malloc((size_t)_tmpRibCap * sizeof(double));
    _xfCap = 64;
    _xfStack = (CremaXform *)malloc((size_t)_xfCap * sizeof(CremaXform));
    _clipCap = 64;
    _clipStack = (CremaClip *)malloc((size_t)_clipCap * sizeof(CremaClip));
    _stencilClipCap = 32;
    _stencilClipLen = 0;
    _stencilClips = (CremaStencilClipEntry *)malloc((size_t)_stencilClipCap * sizeof(CremaStencilClipEntry));

    _srgbCs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    _monoCache = [[NSMutableDictionary alloc] initWithCapacity:64];
    _emojiCache = [[NSMutableDictionary alloc] initWithCapacity:16];
    _imgCache = [[NSMutableDictionary alloc] initWithCapacity:32];
    _atlasPages[0] = [self makeAtlasPage:0];
    _atlasPages[1] = nil;
    _activePage = 0;
    _cachedDpr = 0.0f;

    [self ensureScratchW:1024 h:128];
    return self;
}

- (void)dealloc {
    pthread_mutex_destroy(&_slotLock);
    free(_uberCpu);
    free(_polyCpu);
    free(_cmds);
    free(_tmpPolyX);
    free(_tmpPolyY);
    free(_tmpIdx);
    free(_tmpRibLx);
    free(_tmpRibLy);
    free(_tmpRibRx);
    free(_tmpRibRy);
    free(_xfStack);
    free(_clipStack);
    free(_stencilClips);
    if (_scratchCtx) CGContextRelease(_scratchCtx);
    free(_scratchData);
    if (_srgbCs) CGColorSpaceRelease(_srgbCs);
}

- (NSUInteger)acquireFrameSlot {
    dispatch_semaphore_wait(_inFlightSem, DISPATCH_TIME_FOREVER);
    pthread_mutex_lock(&_slotLock);
    NSUInteger slot = (_freeSlotCount > 0) ? _freeSlots[--_freeSlotCount] : 0;
    _slotInUse[slot] = YES;
    pthread_mutex_unlock(&_slotLock);
    return slot;
}

- (void)releaseFrameSlot:(NSUInteger)slot {
    BOOL shouldSignal = NO;
    pthread_mutex_lock(&_slotLock);
    if (slot < CREMA_INFLIGHT && _slotInUse[slot]) {
        _slotInUse[slot] = NO;
        if (_freeSlotCount < CREMA_INFLIGHT) {
            _freeSlots[_freeSlotCount++] = slot;
        }
        shouldSignal = YES;
    }
    pthread_mutex_unlock(&_slotLock);
    if (shouldSignal) {
        dispatch_semaphore_signal(_inFlightSem);
    }
}

- (id<MTLTexture>)makeAtlasPage:(int32_t)idx {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:CREMA_ATLAS_SIZE
                                                                                 height:CREMA_ATLAS_SIZE
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [_device newTextureWithDescriptor:td];
    _shelfX[idx] = 2;
    _shelfY[idx] = 2;
    _shelfH[idx] = 0;
    return tex;
}

- (void)clearAtlasPage:(int32_t)idx {
    _shelfX[idx] = 2;
    _shelfY[idx] = 2;
    _shelfH[idx] = 0;
}

- (void)drainPriorInFlightFrames {
    // Caller holds 1 slot; acquire & release the other (CREMA_INFLIGHT - 1) slots so all prior GPU frames finish sampling shared atlas pages.
    NSUInteger held[CREMA_INFLIGHT];
    for (int i = 0; i < CREMA_INFLIGHT - 1; i++) {
        held[i] = [self acquireFrameSlot];
    }
    for (int i = 0; i < CREMA_INFLIGHT - 1; i++) {
        [self releaseFrameSlot:held[i]];
    }
}

- (void)resetAllPages:(float)dpr {
    if (_curTargetTex && _cmdLen > 0) {
        if (![self flushSubPassWithDrawable:nil waitUntilDone:YES isFinal:NO]) {
            _frameFailed = YES;
        }
    }
    [self drainPriorInFlightFrames];
    if (_atlasPages[0]) [self clearAtlasPage:0];
    if (_atlasPages[1]) [self clearAtlasPage:1];
    _activePage = 0;
    _cachedDpr = dpr;
    [_monoCache removeAllObjects];
    [_emojiCache removeAllObjects];
}

- (void)rotateAtlasPage {
    int32_t nextIdx = (_activePage + 1) & 1;
    if (_pageUsedThisFrame[nextIdx] && _curTargetTex && _cmdLen > 0) {
        // Flush already-queued draws referencing `nextIdx` before wiping & reusing it
        if (![self flushSubPassWithDrawable:nil waitUntilDone:YES isFinal:NO]) {
            _frameFailed = YES;
        }
    }
    [self drainPriorInFlightFrames];
    if (!_atlasPages[nextIdx]) {
        _atlasPages[nextIdx] = [self makeAtlasPage:nextIdx];
    } else {
        [self clearAtlasPage:nextIdx];
    }
    void (^evictDict)(NSMutableDictionary *) = ^(NSMutableDictionary *outer) {
        for (NSMutableDictionary *sub in outer.allValues) {
            NSMutableArray *toRemove = nil;
            for (NSString *k in sub) {
                CremaGlyphEntry *e = sub[k];
                if (e->page == nextIdx) {
                    if (!toRemove) toRemove = [NSMutableArray array];
                    [toRemove addObject:k];
                }
            }
            if (toRemove) [sub removeObjectsForKeys:toRemove];
        }
    };
    evictDict(_monoCache);
    evictDict(_emojiCache);
    _activePage = nextIdx;
}

- (void)ensureScratchW:(int32_t)w h:(int32_t)h {
    if (_scratchCtx && w <= _scratchW && h <= _scratchH) return;
    int32_t nw = _scratchW > 0 ? _scratchW : 1024;
    int32_t nh = _scratchH > 0 ? _scratchH : 128;
    while (nw < w) nw *= 2;
    while (nh < h) nh *= 2;
    if (_scratchCtx) CGContextRelease(_scratchCtx);
    free(_scratchData);
    _scratchW = nw;
    _scratchH = nh;
    _scratchData = (uint8_t *)calloc((size_t)nw * (size_t)nh * 4, 1);
    _scratchCtx = CGBitmapContextCreate(
        _scratchData, (size_t)nw, (size_t)nh, 8, (size_t)nw * 4, _srgbCs,
        (CGBitmapInfo)kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGContextSetAllowsAntialiasing(_scratchCtx, true);
    CGContextSetShouldAntialias(_scratchCtx, true);
    CGContextSetAllowsFontSmoothing(_scratchCtx, false);
}

- (double)measureTextWidth:(NSString *)txt famCode:(int32_t)famCode sz:(double)sz wtClass:(int32_t)wtClass {
    if (txt.length == 0) return 0.0;
    CTFontRef font = crema_ctfont(famCode, sz, wtClass);
    NSDictionary *attrs = @{(id)kCTFontAttributeName: (__bridge id)font};
    NSAttributedString *as = [[NSAttributedString alloc] initWithString:txt attributes:attrs];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)as);
    double w = CTLineGetTypographicBounds(line, NULL, NULL, NULL);
    CFRelease(line);
    return w;
}

- (nullable CremaGlyphEntry *)glyphEntryFor:(NSString *)txt
                                    famCode:(int32_t)famCode
                                    wtClass:(int32_t)wtClass
                                         sz:(double)sz
                                   rgbaCol:(uint32_t)rgbaCol
                                       dpr:(float)dpr {
    if (txt.length == 0) return nil;
    if (_cachedDpr == 0.0f) _cachedDpr = dpr;
    else if (fabsf(dpr - _cachedDpr) > 0.01f) [self resetAllPages:dpr];

    BOOL isEmoji = str_has_surrogate_pair(txt);
    NSString *styleKey = [NSString stringWithFormat:@"%d|%d|%.17g", (int)(famCode & 7), (int)(wtClass & 0xFF), sz];

    NSMutableDictionary<NSString *, CremaGlyphEntry *> *sub = nil;
    if (!isEmoji) {
        sub = _monoCache[styleKey];
        if (!sub) {
            sub = [[NSMutableDictionary alloc] initWithCapacity:64];
            _monoCache[styleKey] = sub;
        }
    } else {
        NSString *ek = [NSString stringWithFormat:@"%@|%06x", styleKey, (unsigned)((rgbaCol >> 8) & 0xFFFFFFu)];
        sub = _emojiCache[ek];
        if (!sub) {
            sub = [[NSMutableDictionary alloc] initWithCapacity:16];
            _emojiCache[ek] = sub;
        }
    }
    CremaGlyphEntry *hit = sub[txt];
    if (hit) {
        _pageUsedThisFrame[hit->page] = YES;
        return hit;
    }

    CTFontRef font = crema_ctfont(famCode, sz, wtClass);
    CGColorRef fgCol = NULL;
    if (!isEmoji) {
        CGFloat white[4] = {1.0, 1.0, 1.0, 1.0};
        fgCol = CGColorCreate(_srgbCs, white);
    } else {
        float r, g, b, a;
        unpack_rgba_f(rgbaCol, &r, &g, &b, &a);
        CGFloat comps[4] = {r, g, b, 1.0};
        fgCol = CGColorCreate(_srgbCs, comps);
    }
    NSDictionary *attrs = @{
        (id)kCTFontAttributeName: (__bridge id)font,
        (id)kCTForegroundColorAttributeName: (__bridge id)fgCol,
    };
    NSAttributedString *as = [[NSAttributedString alloc] initWithString:txt attributes:attrs];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)as);
    CGFloat ctAsc = 0, ctDesc = 0, ctLead = 0;
    double adv = CTLineGetTypographicBounds(line, &ctAsc, &ctDesc, &ctLead);

    double padX = fmax(2.0, ceil(sz * 0.15));
    double ascentPx = fmax(ceil(sz * 1.05), ceil(ctAsc + 1.0));
    double descentPx = fmax(ceil(sz * 0.42), ceil(ctDesc + 1.0));
    double logicalW = adv + padX * 2.0;
    double logicalH = ascentPx + descentPx;
    int32_t pxW = (int32_t)fmax(1.0, ceil(logicalW * dpr));
    int32_t pxH = (int32_t)fmax(1.0, ceil(logicalH * dpr));
    if (pxW > CREMA_ATLAS_SIZE - 4 || pxH > CREMA_ATLAS_SIZE - 4) {
        CFRelease(line);
        CGColorRelease(fgCol);
        return nil;
    }

    int32_t pi = _activePage;
    if (_shelfX[pi] + pxW + 2 >= CREMA_ATLAS_SIZE) {
        _shelfX[pi] = 2;
        _shelfY[pi] += _shelfH[pi] + 2;
        _shelfH[pi] = 0;
    }
    if (_shelfY[pi] + pxH + 2 >= CREMA_ATLAS_SIZE) {
        [self rotateAtlasPage];
        pi = _activePage;
    }

    int32_t padW = pxW + 2;
    int32_t padH = pxH + 2;
    [self ensureScratchW:padW h:padH];

    // Clear the top-left `padW x padH` region (rows 0..padH-1 in memory = CG y [scratchH - padH, scratchH])
    CGContextSaveGState(_scratchCtx);
    CGContextClearRect(_scratchCtx, CGRectMake(0, _scratchH - padH, padW, padH));
    CGContextClipToRect(_scratchCtx, CGRectMake(1, _scratchH - padH + 1, pxW, pxH));
    CGContextTranslateCTM(_scratchCtx, 1.0, (CGFloat)(_scratchH - padH + 1));
    CGContextScaleCTM(_scratchCtx, dpr, dpr);
    CGContextSetTextMatrix(_scratchCtx, CGAffineTransformIdentity);
    CGContextSetTextPosition(_scratchCtx, padX, descentPx);
    CTLineDraw(line, _scratchCtx);
    CGContextRestoreGState(_scratchCtx);

    CFRelease(line);
    CGColorRelease(fgCol);

    [_atlasPages[pi] replaceRegion:MTLRegionMake2D((NSUInteger)(_shelfX[pi] - 1), (NSUInteger)(_shelfY[pi] - 1),
                                                   (NSUInteger)padW, (NSUInteger)padH)
                       mipmapLevel:0
                         withBytes:_scratchData
                       bytesPerRow:(NSUInteger)_scratchW * 4];

    float invAtlas = 1.0f / (float)CREMA_ATLAS_SIZE;
    float invDpr = dpr > 0.0f ? (1.0f / dpr) : 1.0f;
    CremaGlyphEntry *e = [[CremaGlyphEntry alloc] init];
    e->page = pi;
    e->u0 = (float)_shelfX[pi] * invAtlas;
    e->v0 = (float)_shelfY[pi] * invAtlas;
    e->u1 = (float)(_shelfX[pi] + pxW) * invAtlas;
    e->v1 = (float)(_shelfY[pi] + pxH) * invAtlas;
    e->logicalW = (float)pxW * invDpr;
    e->logicalH = (float)pxH * invDpr;
    e->padX = (float)padX;
    e->ascent = (float)ascentPx;
    e->adv = (float)adv;
    e->tinted = !isEmoji;

    _shelfX[pi] += pxW + 2;
    if (pxH > _shelfH[pi]) _shelfH[pi] = pxH;
    sub[txt] = e;
    _pageUsedThisFrame[pi] = YES;
    return e;
}

- (nullable CremaGlyphEntry *)glyphTileEntryFor:(NSString *)txt
                                           line:(CTLineRef)line
                                        isEmoji:(BOOL)isEmoji
                                            px0:(int32_t)px0
                                            px1:(int32_t)px1
                                      leftPadPx:(int32_t)leftPadPx
                                     rightPadPx:(int32_t)rightPadPx
                                        famCode:(int32_t)famCode
                                        wtClass:(int32_t)wtClass
                                             sz:(double)sz
                                        rgbaCol:(uint32_t)rgbaCol
                                            dpr:(float)dpr {
    int32_t contentPxW = px1 - px0;
    if (txt.length == 0 || !line || contentPxW <= 0) return nil;
    if (_cachedDpr == 0.0f) _cachedDpr = dpr;
    else if (fabsf(dpr - _cachedDpr) > 0.01f) [self resetAllPages:dpr];

    NSString *styleKey = [NSString stringWithFormat:@"%d|%d|%.17g", (int)(famCode & 7), (int)(wtClass & 0xFF), sz];
    NSString *cacheKey = [NSString stringWithFormat:@"%@\x01tp:%d:%d:%d:%d", txt, px0, px1, leftPadPx, rightPadPx];
    NSMutableDictionary<NSString *, CremaGlyphEntry *> *sub = nil;
    if (!isEmoji) {
        sub = _monoCache[styleKey];
        if (!sub) { sub = [[NSMutableDictionary alloc] initWithCapacity:64]; _monoCache[styleKey] = sub; }
    } else {
        NSString *ek = [NSString stringWithFormat:@"%@|%06x", styleKey, (unsigned)((rgbaCol >> 8) & 0xFFFFFFu)];
        sub = _emojiCache[ek];
        if (!sub) { sub = [[NSMutableDictionary alloc] initWithCapacity:16]; _emojiCache[ek] = sub; }
    }
    CremaGlyphEntry *hit = sub[cacheKey];
    if (hit) {
        _pageUsedThisFrame[hit->page] = YES;
        return hit;
    }

    double ascentPx = ceil(sz * 1.05);
    double descentPx = ceil(sz * 0.42);
    double logicalH = ascentPx + descentPx;
    int32_t pxW = contentPxW + leftPadPx + rightPadPx;
    if (pxW < 1) pxW = 1;
    int32_t pxH = (int32_t)fmax(1.0, ceil(logicalH * (double)dpr));
    if (pxW > CREMA_ATLAS_SIZE - 4 || pxH > CREMA_ATLAS_SIZE - 4) return nil;

    int32_t pi = _activePage;
    if (_shelfX[pi] + pxW + 2 >= CREMA_ATLAS_SIZE) {
        _shelfX[pi] = 2; _shelfY[pi] += _shelfH[pi] + 2; _shelfH[pi] = 0;
    }
    if (_shelfY[pi] + pxH + 2 >= CREMA_ATLAS_SIZE) {
        [self rotateAtlasPage];
        pi = _activePage;
    }

    int32_t padW = pxW + 2, padH = pxH + 2;
    [self ensureScratchW:padW h:padH];
    CGContextSaveGState(_scratchCtx);
    CGContextClearRect(_scratchCtx, CGRectMake(0, _scratchH - padH, padW, padH));
    CGContextClipToRect(_scratchCtx, CGRectMake(1, _scratchH - padH + 1, pxW, pxH));
    CGContextTranslateCTM(_scratchCtx, 1.0 + (CGFloat)(leftPadPx - px0), (CGFloat)(_scratchH - padH + 1));
    CGContextScaleCTM(_scratchCtx, dpr, dpr);
    CGContextSetTextMatrix(_scratchCtx, CGAffineTransformIdentity);
    CGContextSetTextPosition(_scratchCtx, 0.0, descentPx);
    CTLineDraw(line, _scratchCtx);
    CGContextRestoreGState(_scratchCtx);

    [_atlasPages[pi] replaceRegion:MTLRegionMake2D((NSUInteger)(_shelfX[pi] - 1), (NSUInteger)(_shelfY[pi] - 1),
                                                   (NSUInteger)padW, (NSUInteger)padH)
                       mipmapLevel:0
                         withBytes:_scratchData
                       bytesPerRow:(NSUInteger)_scratchW * 4];

    float invAtlas = 1.0f / (float)CREMA_ATLAS_SIZE;
    float invDpr = dpr > 0.0f ? (1.0f / dpr) : 1.0f;
    CremaGlyphEntry *e = [[CremaGlyphEntry alloc] init];
    e->page = pi;
    e->u0 = (float)_shelfX[pi] * invAtlas;
    e->v0 = (float)_shelfY[pi] * invAtlas;
    e->u1 = (float)(_shelfX[pi] + pxW) * invAtlas;
    e->v1 = (float)(_shelfY[pi] + pxH) * invAtlas;
    e->logicalW = (float)pxW * invDpr;
    e->logicalH = (float)pxH * invDpr;
    e->padX = (float)leftPadPx * invDpr;
    e->ascent = (float)ascentPx;
    e->adv = (float)contentPxW * invDpr;
    e->tinted = !isEmoji;

    _shelfX[pi] += pxW + 2;
    if (pxH > _shelfH[pi]) _shelfH[pi] = pxH;
    sub[cacheKey] = e;
    _pageUsedThisFrame[pi] = YES;
    return e;
}

- (void)emitTextRun:(NSString *)txt
                  x:(double)x y:(double)y
            famCode:(int32_t)famCode wtClass:(int32_t)wtClass sz:(double)sz
          alignCode:(int32_t)alignCode rgbaCol:(uint32_t)col dpr:(float)fDpr
                 xf:(CremaXform)xf clipV:(simd_float4)clipV {
    if (txt.length == 0 || col == 0) return;
    BOOL axisAligned = (xf.b == 0.0 && xf.c == 0.0 && xf.a == 1.0 && xf.d == 1.0);
    float invDpr = fDpr > 0.0f ? (1.0f / fDpr) : 1.0f;
    float cr, cg, cb, ca;
    unpack_rgba_f(col, &cr, &cg, &cb, &ca);

    BOOL (^boxVisible)(double, double, double, double) = ^BOOL(double lx, double ly, double lw, double lh) {
        double p0x = xf.a * lx + xf.c * ly + xf.tx;
        double p0y = xf.b * lx + xf.d * ly + xf.ty;
        double p1x = xf.a * (lx + lw) + xf.c * ly + xf.tx;
        double p1y = xf.b * (lx + lw) + xf.d * ly + xf.ty;
        double p2x = xf.a * lx + xf.c * (ly + lh) + xf.tx;
        double p2y = xf.b * lx + xf.d * (ly + lh) + xf.ty;
        double p3x = xf.a * (lx + lw) + xf.c * (ly + lh) + xf.tx;
        double p3y = xf.b * (lx + lw) + xf.d * (ly + lh) + xf.ty;
        double minX = fmin(fmin(p0x, p1x), fmin(p2x, p3x));
        double maxX = fmax(fmax(p0x, p1x), fmax(p2x, p3x));
        double minY = fmin(fmin(p0y, p1y), fmin(p2y, p3y));
        double maxY = fmax(fmax(p0y, p1y), fmax(p2y, p3y));
        return maxX >= (double)clipV.x - 32.0 && minX <= (double)clipV.z + 32.0 &&
               maxY >= (double)clipV.y - 32.0 && minY <= (double)clipV.w + 32.0;
    };

    void (^emitEntry)(CremaGlyphEntry *, double, BOOL, int32_t) = ^(CremaGlyphEntry *e, double baseX, BOOL hasExactPx, int32_t exactPx) {
        double gx = baseX - e->padX;
        double gy = y - e->ascent;
        double ox = xf.a * gx + xf.c * gy + xf.tx;
        double oy = xf.b * gx + xf.d * gy + xf.ty;
        double ux = xf.a * e->logicalW, uy = xf.b * e->logicalW;
        double vx = xf.c * e->logicalH, vy = xf.d * e->logicalH;
        float sx = hasExactPx ? ((float)exactPx * invDpr) : (axisAligned ? roundf((float)ox * fDpr) * invDpr : (float)ox);
        float sy = axisAligned ? roundf((float)oy * fDpr) * invDpr : (float)oy;
        CremaUberInst ins = {
            simd_make_float4(sx, sy, (float)ux, (float)uy),
            simd_make_float4((float)vx, (float)vy, e->logicalW, e->logicalH),
            simd_make_float4(e->u0, e->v0, e->u1, e->v1),
            simd_make_float4(e->tinted ? cr : 1.0f, e->tinted ? cg : 1.0f, e->tinted ? cb : 1.0f, ca),
            simd_make_float4(0, 0, 0, 0),
            simd_make_float4(0, 0, e->tinted ? 1.0f : 0.0f, e->page == 0 ? 4.0f : 5.0f),
            clipV,
            simd_make_float4(0, 0, 0, 0),
        };
        [self pushUberInst:ins imgTex:nil];
    };

    CremaGlyphEntry *direct = [self glyphEntryFor:txt famCode:famCode wtClass:wtClass sz:sz rgbaCol:col dpr:fDpr];
    if (direct) {
        double drawX = alignCode == 1 ? (x - direct->adv * 0.5) : (alignCode == 2 ? (x - direct->adv) : x);
        emitEntry(direct, drawX, NO, 0);
        return;
    }

    // Oversized text (> single atlas page width): shape the full line once with CoreText (preserving grapheme clusters,
    // kerning, ligatures, and bidi runs) and rasterize only viewport-visible horizontal tiles using transformed bbox culling.
    BOOL isEmoji = str_has_surrogate_pair(txt);
    CTFontRef font = crema_ctfont(famCode, sz, wtClass);
    CGColorRef fgCol = NULL;
    if (!isEmoji) {
        CGFloat white[4] = {1.0, 1.0, 1.0, 1.0};
        fgCol = CGColorCreate(_srgbCs, white);
    } else {
        CGFloat comps[4] = {cr, cg, cb, 1.0};
        fgCol = CGColorCreate(_srgbCs, comps);
    }
    NSDictionary *attrs = @{
        (id)kCTFontAttributeName: (__bridge id)font,
        (id)kCTForegroundColorAttributeName: (__bridge id)fgCol,
    };
    NSAttributedString *as = [[NSAttributedString alloc] initWithString:txt attributes:attrs];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)as);
    double totalAdv = CTLineGetTypographicBounds(line, NULL, NULL, NULL);
    if (totalAdv > 0.0) {
        double baseX = alignCode == 1 ? (x - totalAdv * 0.5) : (alignCode == 2 ? (x - totalAdv) : x);
        double padX = fmax(2.0, ceil(sz * 0.15));
        double ascentPx = ceil(sz * 1.05);
        double logicalH = ascentPx + ceil(sz * 0.42);
        if (boxVisible(baseX - padX, y - ascentPx, totalAdv + padX * 2.0, logicalH)) {
            int32_t padLeftPx = (int32_t)ceil(padX * (double)fDpr);
            int32_t padRightPx = (int32_t)ceil(padX * (double)fDpr);
            int32_t totalPx = (int32_t)fmax(1.0, ceil(totalAdv * (double)fDpr));
            int32_t halfAtlas = (CREMA_ATLAS_SIZE - 64) / 2;
            int32_t maxFit = CREMA_ATLAS_SIZE - 8 - padLeftPx - padRightPx;
            int32_t maxTilePx = halfAtlas < maxFit ? halfAtlas : maxFit;
            if (maxTilePx < 64) maxTilePx = 64;
            int32_t baseScreenPx = axisAligned ? (int32_t)llround((baseX + xf.tx) * (double)fDpr) : 0;
            for (int32_t px0 = 0; px0 < totalPx; px0 += maxTilePx) {
                int32_t px1 = px0 + maxTilePx;
                if (px1 > totalPx) px1 = totalPx;
                int32_t lpPx = (px0 == 0) ? padLeftPx : 0;
                int32_t rpPx = (px1 >= totalPx) ? padRightPx : 0;
                int32_t tilePxW = (px1 - px0) + lpPx + rpPx;
                double tileStartCss = baseX + (double)(px0 - lpPx) * (double)invDpr;
                if (!boxVisible(tileStartCss, y - ascentPx, (double)tilePxW * (double)invDpr, logicalH)) continue;
                CremaGlyphEntry *te = [self glyphTileEntryFor:txt line:line isEmoji:isEmoji
                                                          px0:px0 px1:px1 leftPadPx:lpPx rightPadPx:rpPx
                                                      famCode:famCode wtClass:wtClass sz:sz rgbaCol:col dpr:fDpr];
                if (te) emitEntry(te, baseX + (double)px0 * (double)invDpr, axisAligned, baseScreenPx + px0 - lpPx);
            }
        }
    }
    CFRelease(line);
    CGColorRelease(fgCol);
}

- (nullable id<MTLTexture>)imageTextureForKey:(NSString *)key {
    if (key.length == 0) return nil;
    id cached = _imgCache[key];
    if (cached) return (cached == [NSNull null]) ? nil : (id<MTLTexture>)cached;

    NSImage *img = [[NSImage alloc] initWithContentsOfFile:key];
    if (!img) {
        _imgCache[key] = [NSNull null];
        return nil;
    }
    CGImageRef cgImg = [img CGImageForProposedRect:NULL context:nil hints:nil];
    if (!cgImg) {
        _imgCache[key] = [NSNull null];
        return nil;
    }
    size_t w = CGImageGetWidth(cgImg);
    size_t h = CGImageGetHeight(cgImg);
    if (w == 0 || h == 0) {
        _imgCache[key] = [NSNull null];
        return nil;
    }
    uint8_t *pixels = (uint8_t *)calloc(w * h * 4, 1);
    CGContextRef ctx = CGBitmapContextCreate(
        pixels, w, h, 8, w * 4, _srgbCs,
        (CGBitmapInfo)kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)w, (CGFloat)h), cgImg);
    CGContextRelease(ctx);

    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [_device newTextureWithDescriptor:td];
    [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:pixels bytesPerRow:w * 4];
    free(pixels);
    _imgCache[key] = tex ?: (id)[NSNull null];
    return tex;
}

- (void)ensureCmdCap:(int32_t)need {
    if (need <= _cmdCap) return;
    while (_cmdCap < need) _cmdCap *= 2;
    _cmds = (CremaDrawCmd *)realloc(_cmds, (size_t)_cmdCap * sizeof(CremaDrawCmd));
}

- (void)syncStencilClip {
    if (!_gpuStencilNeedsClear && _gpuStencilClipLen == _stencilClipLen) return;
    _curUberCmdIdx = -1;
    _curPolyCmdIdx = -1;
    if (_gpuStencilNeedsClear) {
        simd_float4 zc = simd_make_float4(0, 0, 0, 0);
        int32_t fullStart = [self appendQuadVertsX0:0 y0:0 x1:_curCssW y1:0 x2:0 y2:_curCssH x3:_curCssW y3:_curCssH col:zc];
        [self ensureCmdCap:_cmdLen + 1];
        _cmds[_cmdLen++] = (CremaDrawCmd){ 3, fullStart, 6, 0, 0, 0, 0, (float)_curCssW, (float)_curCssH, nil };
        _gpuStencilNeedsClear = NO;
        _gpuStencilClipLen = 0;
    }
    while (_gpuStencilClipLen < _stencilClipLen) {
        [self emitStencilClipEntry:&_stencilClips[_gpuStencilClipLen] isFirst:(_gpuStencilClipLen == 0)];
        _gpuStencilClipLen++;
    }
}

- (void)pushUberInst:(CremaUberInst)inst imgTex:(nullable id<MTLTexture>)imgTex {
    [self syncStencilClip];
    if (_uberLen + 1 > _uberCap) {
        _uberCap *= 2;
        _uberCpu = (CremaUberInst *)realloc(_uberCpu, (size_t)_uberCap * sizeof(CremaUberInst));
    }
    _curPolyCmdIdx = -1;
    if (_curUberCmdIdx < 0 || _cmds[_curUberCmdIdx].imgTex != imgTex) {
        [self ensureCmdCap:_cmdLen + 1];
        _curUberCmdIdx = _cmdLen++;
        _cmds[_curUberCmdIdx] = (CremaDrawCmd){ 0, _uberLen, 0, 0, 0, 0, 0, 0, 0, imgTex };
    }
    _uberCpu[_uberLen++] = inst;
    _cmds[_curUberCmdIdx].count++;
}

- (int32_t)beginPolyBatchClipX0:(float)x0 y0:(float)y0 x1:(float)x1 y1:(float)y1 {
    [self syncStencilClip];
    _curUberCmdIdx = -1;
    if (_curPolyCmdIdx >= 0) {
        CremaDrawCmd *c = &_cmds[_curPolyCmdIdx];
        if (c->cx0 == x0 && c->cy0 == y0 && c->cx1 == x1 && c->cy1 == y1) {
            return _curPolyCmdIdx;
        }
    }
    [self ensureCmdCap:_cmdLen + 1];
    _curPolyCmdIdx = _cmdLen++;
    _cmds[_curPolyCmdIdx] = (CremaDrawCmd){ 1, _polyLen, 0, 0, 0, x0, y0, x1, y1, nil };
    return _curPolyCmdIdx;
}

- (void)pushPolyTriBatch:(int32_t)cmdIdx
                      x0:(float)x0 y0:(float)y0 c0:(simd_float4)c0
                      x1:(float)x1 y1:(float)y1 c1:(simd_float4)c1
                      x2:(float)x2 y2:(float)y2 c2:(simd_float4)c2 {
    if (_polyLen + 3 > _polyCap) {
        while (_polyCap < _polyLen + 3) _polyCap *= 2;
        _polyCpu = (CremaPolyVert *)realloc(_polyCpu, (size_t)_polyCap * sizeof(CremaPolyVert));
    }
    _polyCpu[_polyLen++] = (CremaPolyVert){ {x0, y0}, c0 };
    _polyCpu[_polyLen++] = (CremaPolyVert){ {x1, y1}, c1 };
    _polyCpu[_polyLen++] = (CremaPolyVert){ {x2, y2}, c2 };
    _cmds[cmdIdx].count += 3;
}

- (int32_t)appendCircleStencilVertsCx:(double)cx cy:(double)cy r:(double)r xf:(CremaXform)xf outCount:(int32_t *)outCount {
    double rxEst = hypot(xf.a, xf.b) * r;
    double ryEst = hypot(xf.c, xf.d) * r;
    int32_t segs = (int32_t)fmax(16.0, fmin(48.0, ceil(fmax(rxEst, ryEst) * 0.5) * 2.0));
    int32_t startVert = _polyLen;
    if (_polyLen + segs * 3 > _polyCap) {
        while (_polyCap < _polyLen + segs * 3) _polyCap *= 2;
        _polyCpu = (CremaPolyVert *)realloc(_polyCpu, (size_t)_polyCap * sizeof(CremaPolyVert));
    }
    simd_float4 zc = simd_make_float4(0, 0, 0, 0);
    double scx = xf.a * cx + xf.c * cy + xf.tx;
    double scy = xf.b * cx + xf.d * cy + xf.ty;
    double step = (M_PI * 2.0) / (double)segs;
    double lx = cx + r, ly = cy;
    double px = xf.a * lx + xf.c * ly + xf.tx;
    double py = xf.b * lx + xf.d * ly + xf.ty;
    for (int32_t i = 1; i <= segs; i++) {
        double ang = (double)i * step;
        lx = cx + cos(ang) * r;
        ly = cy + sin(ang) * r;
        double nx = xf.a * lx + xf.c * ly + xf.tx;
        double ny = xf.b * lx + xf.d * ly + xf.ty;
        _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)scx, (float)scy}, zc };
        _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)px, (float)py}, zc };
        _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)nx, (float)ny}, zc };
        px = nx; py = ny;
    }
    if (outCount) *outCount = segs * 3;
    return startVert;
}

- (int32_t)appendQuadVertsX0:(double)x0 y0:(double)y0 x1:(double)x1 y1:(double)y1
                          x2:(double)x2 y2:(double)y2 x3:(double)x3 y3:(double)y3 col:(simd_float4)col {
    int32_t startVert = _polyLen;
    if (_polyLen + 6 > _polyCap) {
        while (_polyCap < _polyLen + 6) _polyCap *= 2;
        _polyCpu = (CremaPolyVert *)realloc(_polyCpu, (size_t)_polyCap * sizeof(CremaPolyVert));
    }
    _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)x0, (float)y0}, col };
    _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)x1, (float)y1}, col };
    _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)x3, (float)y3}, col };
    _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)x0, (float)y0}, col };
    _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)x3, (float)y3}, col };
    _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)x2, (float)y2}, col };
    return startVert;
}

- (void)emitStencilClipEntry:(const CremaStencilClipEntry *)entry isFirst:(BOOL)isFirst {
    _curUberCmdIdx = -1;
    _curPolyCmdIdx = -1;
    int32_t vertCount = 6;
    int32_t startVert = 0;
    simd_float4 zc = simd_make_float4(0, 0, 0, 0);
    if (entry->stencilKind == 1) {
        startVert = [self appendCircleStencilVertsCx:entry->cx cy:entry->cy r:entry->r xf:entry->xf outCount:&vertCount];
    } else {
        startVert = [self appendQuadVertsX0:entry->qx0 y0:entry->qy0 x1:entry->qx1 y1:entry->qy1
                                         x2:entry->qx2 y2:entry->qy2 x3:entry->qx3 y3:entry->qy3 col:zc];
    }
    int32_t fullStart = 0;
    if (!isFirst) {
        fullStart = [self appendQuadVertsX0:0 y0:0 x1:_curCssW y1:0 x2:0 y2:_curCssH x3:_curCssW y3:_curCssH col:zc];
    }
    [self ensureCmdCap:_cmdLen + 1];
    _cmds[_cmdLen++] = (CremaDrawCmd){
        2, startVert, vertCount, fullStart, isFirst ? 1 : 0,
        entry->scx0, entry->scy0, entry->scx1, entry->scy1, nil
    };
}

- (void)emitStencilClipClearAndRebuild {
    _curUberCmdIdx = -1;
    _curPolyCmdIdx = -1;
    simd_float4 zc = simd_make_float4(0, 0, 0, 0);
    int32_t fullStart = [self appendQuadVertsX0:0 y0:0 x1:_curCssW y1:0 x2:0 y2:_curCssH x3:_curCssW y3:_curCssH col:zc];
    [self ensureCmdCap:_cmdLen + 1];
    _cmds[_cmdLen++] = (CremaDrawCmd){ 3, fullStart, 6, 0, 0, 0, 0, (float)_curCssW, (float)_curCssH, nil };
    for (int32_t i = 0; i < _stencilClipLen; i++) {
        [self emitStencilClipEntry:&_stencilClips[i] isFirst:(i == 0)];
    }
}

- (BOOL)isSelfIntersectingPolyX:(const double *)xs y:(const double *)ys n:(int32_t)n {
    if (n < 4) return NO;
    if (n > 256) return YES;
    for (int32_t i = 0; i < n; i++) {
        int32_t i2 = (i + 1) % n;
        double ax = xs[i], ay = ys[i], bx = xs[i2], by = ys[i2];
        double lenA = hypot(bx - ax, by - ay);
        for (int32_t j = i + 2; j < n; j++) {
            if (i == 0 && j == n - 1) continue;
            int32_t j2 = (j + 1) % n;
            double cx = xs[j], cy = ys[j], dx = xs[j2], dy = ys[j2];
            double d1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            double d2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax);
            if (fabs(d1) <= 1e-6 && fabs(d2) <= 1e-6) {
                double minAx = fmin(ax, bx), maxAx = fmax(ax, bx);
                double minAy = fmin(ay, by), maxAy = fmax(ay, by);
                double minCx = fmin(cx, dx), maxCx = fmax(cx, dx);
                double minCy = fmin(cy, dy), maxCy = fmax(cy, dy);
                if (maxAx >= minCx - 1e-6 && maxCx >= minAx - 1e-6 &&
                    maxAy >= minCy - 1e-6 && maxCy >= minAy - 1e-6 &&
                    (lenA > 1e-6 || hypot(dx - cx, dy - cy) > 1e-6)) {
                    return YES;
                }
                continue;
            }
            if ((d1 >= -1e-7 && d2 >= -1e-7) || (d1 <= 1e-7 && d2 <= 1e-7)) continue;
            double d3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx);
            double d4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx);
            if ((d3 >= -1e-7 && d4 >= -1e-7) || (d3 <= 1e-7 && d4 <= 1e-7)) continue;
            return YES;
        }
    }
    return NO;
}

- (void)emitPolygonNonZeroMaskX:(const double *)xs y:(const double *)ys n:(int32_t)n col:(simd_float4)col
                         clipX0:(float)cx0 y0:(float)cy0 x1:(float)cx1 y1:(float)cy1 {
    double minX = xs[0], maxX = xs[0], minY = ys[0], maxY = ys[0];
    for (int32_t i = 1; i < n; i++) {
        if (xs[i] < minX) minX = xs[i];
        if (xs[i] > maxX) maxX = xs[i];
        if (ys[i] < minY) minY = ys[i];
        if (ys[i] > maxY) maxY = ys[i];
    }
    double bx0 = fmax(floor(minX) - 1.0, floor((double)cx0));
    double by0 = fmax(floor(minY) - 1.0, floor((double)cy0));
    double bx1 = fmin(ceil(maxX) + 1.0, ceil((double)cx1));
    double by1 = fmin(ceil(maxY) + 1.0, ceil((double)cy1));
    double cssBw = bx1 - bx0, cssBh = by1 - by0;
    if (cssBw <= 0.0 || cssBh <= 0.0) return;

    double dpr = _curDpr > 0.0 ? _curDpr : 1.0;
    int32_t pxW = (int32_t)fmin((double)CREMA_ATLAS_SIZE, fmax(1.0, ceil(cssBw * dpr)));
    int32_t pxH = (int32_t)fmin((double)CREMA_ATLAS_SIZE, fmax(1.0, ceil(cssBh * dpr)));
    double sx = (double)pxW / cssBw, sy = (double)pxH / cssBh;

    if (_polyMaskUsedThisFrame && _curTargetTex && _cmdLen > 0) {
        if (![self flushSubPassWithDrawable:nil waitUntilDone:YES isFinal:NO]) _frameFailed = YES;
    }
    [self drainPriorInFlightFrames];
    [self ensureScratchW:pxW h:pxH];

    CGContextSaveGState(_scratchCtx);
    CGContextClearRect(_scratchCtx, CGRectMake(0, _scratchH - pxH, pxW, pxH));
    CGContextClipToRect(_scratchCtx, CGRectMake(0, _scratchH - pxH, pxW, pxH));
    // Flip Y inside CGBitmapContext so top-left of region maps to row 0 of _scratchData
    CGContextTranslateCTM(_scratchCtx, 0.0, (CGFloat)_scratchH);
    CGContextScaleCTM(_scratchCtx, sx, -sy);
    CGContextTranslateCTM(_scratchCtx, -bx0, -by0);
    CGContextBeginPath(_scratchCtx);
    CGContextMoveToPoint(_scratchCtx, xs[0], ys[0]);
    for (int32_t i = 1; i < n; i++) CGContextAddLineToPoint(_scratchCtx, xs[i], ys[i]);
    CGContextClosePath(_scratchCtx);
    CGFloat comps[4] = { col.x, col.y, col.z, col.w };
    CGColorRef fillCg = CGColorCreate(_srgbCs, comps);
    CGContextSetFillColorWithColor(_scratchCtx, fillCg);
    CGContextFillPath(_scratchCtx);
    CGColorRelease(fillCg);
    CGContextRestoreGState(_scratchCtx);

    if (!_polyMaskTex || _polyMaskW != (NSUInteger)pxW || _polyMaskH != (NSUInteger)pxH) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                      width:(NSUInteger)pxW height:(NSUInteger)pxH mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        _polyMaskTex = [_device newTextureWithDescriptor:td];
        _polyMaskW = (NSUInteger)pxW;
        _polyMaskH = (NSUInteger)pxH;
    }
    if (!_polyMaskTex) return;
    [_polyMaskTex replaceRegion:MTLRegionMake2D(0, 0, (NSUInteger)pxW, (NSUInteger)pxH)
                    mipmapLevel:0
                      withBytes:_scratchData
                    bytesPerRow:(NSUInteger)_scratchW * 4];

    CremaUberInst ins = {
        simd_make_float4((float)bx0, (float)by0, (float)cssBw, 0.0f),
        simd_make_float4(0.0f, (float)cssBh, (float)cssBw, (float)cssBh),
        simd_make_float4(0, 0, 1, 1),
        simd_make_float4(1, 1, 1, 1),
        simd_make_float4(0, 0, 0, 0),
        simd_make_float4(0, 0, 0, 6.0f),
        simd_make_float4(cx0, cy0, cx1, cy1),
        simd_make_float4(0, 0, 0, 0),
    };
    [self pushUberInst:ins imgTex:_polyMaskTex];
    _polyMaskUsedThisFrame = YES;
}

- (void)emitPolygonStencilWindingX:(const double *)xs y:(const double *)ys n:(int32_t)n col:(simd_float4)col
                            clipX0:(float)cx0 y0:(float)cy0 x1:(float)cx1 y1:(float)cy1 {
    // Exact winding upper bound for any n-gon is |w| <= floor((n - 1) / 2); for n <= 127,
    // |w| <= 63 < 64 so 6-bit stencil (0x3F) can never wrap to 0. For n >= 128 use non-zero mask.
    if (n >= 128) {
        [self emitPolygonNonZeroMaskX:xs y:ys n:n col:col clipX0:cx0 y0:cy0 x1:cx1 y1:cy1];
        return;
    }
    [self syncStencilClip];
    _curUberCmdIdx = -1;
    _curPolyCmdIdx = -1;
    int32_t triCount = n - 2;
    int32_t fanStart = _polyLen;
    if (_polyLen + triCount * 3 + 6 > _polyCap) {
        while (_polyCap < _polyLen + triCount * 3 + 6) _polyCap *= 2;
        _polyCpu = (CremaPolyVert *)realloc(_polyCpu, (size_t)_polyCap * sizeof(CremaPolyVert));
    }
    simd_float4 zc = simd_make_float4(0, 0, 0, 0);
    double x0 = xs[0], y0 = ys[0];
    double minX = x0, maxX = x0, minY = y0, maxY = y0;
    for (int32_t i = 1; i < n; i++) {
        if (xs[i] < minX) minX = xs[i];
        if (xs[i] > maxX) maxX = xs[i];
        if (ys[i] < minY) minY = ys[i];
        if (ys[i] > maxY) maxY = ys[i];
    }
    for (int32_t i = 1; i < n - 1; i++) {
        _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)x0, (float)y0}, zc };
        _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)xs[i], (float)ys[i]}, zc };
        _polyCpu[_polyLen++] = (CremaPolyVert){ {(float)xs[i + 1], (float)ys[i + 1]}, zc };
    }
    int32_t coverStart = [self appendQuadVertsX0:minX - 1.0 y0:minY - 1.0 x1:maxX + 1.0 y1:minY - 1.0
                                              x2:minX - 1.0 y2:maxY + 1.0 x3:maxX + 1.0 y3:maxY + 1.0 col:col];
    [self ensureCmdCap:_cmdLen + 1];
    _cmds[_cmdLen++] = (CremaDrawCmd){ 4, fanStart, triCount * 3, coverStart, 0, cx0, cy0, cx1, cy1, nil };
}

- (void)emitPolygonFillX:(const double *)xs y:(const double *)ys n:(int32_t)n col:(simd_float4)col
                  clipX0:(float)cx0 y0:(float)cy0 x1:(float)cx1 y1:(float)cy1 {
    if (n < 3) return;
    if (n >= 4 && [self isSelfIntersectingPolyX:xs y:ys n:n]) {
        [self emitPolygonStencilWindingX:xs y:ys n:n col:col clipX0:cx0 y0:cy0 x1:cx1 y1:cy1];
        return;
    }
    double area2 = 0.0;
    for (int32_t i = 0, j = n - 1; i < n; j = i++) {
        area2 += xs[j] * ys[i] - xs[i] * ys[j];
    }
    if (fabs(area2) < 1e-6) return;
    double sign = area2 >= 0.0 ? 1.0 : -1.0;

    BOOL isConvex = YES;
    double turnSum = 0.0;
    int32_t nonZeroEdges = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t i0 = (i + n - 1) % n, i2 = (i + 1) % n;
        double e1x = xs[i] - xs[i0], e1y = ys[i] - ys[i0];
        double e2x = xs[i2] - xs[i], e2y = ys[i2] - ys[i];
        if (hypot(e1x, e1y) < 1e-6 || hypot(e2x, e2y) < 1e-6) { isConvex = NO; break; }
        nonZeroEdges++;
        double cross = e1x * e2y - e1y * e2x;
        if (cross * sign < -1e-5) { isConvex = NO; break; }
        double dot = e1x * e2x + e1y * e2y;
        turnSum += atan2(cross, dot);
    }
    if (isConvex && nonZeroEdges >= 3 && fabs(fabs(turnSum) - M_PI * 2.0) > 0.05) {
        isConvex = NO;
    }
    if ((isConvex && nonZeroEdges >= 3) || n == 3) {
        int32_t batch = [self beginPolyBatchClipX0:cx0 y0:cy0 x1:cx1 y1:cy1];
        float x0 = (float)xs[0], y0 = (float)ys[0];
        for (int32_t i = 1; i < n - 1; i++) {
            [self pushPolyTriBatch:batch x0:x0 y0:y0 c0:col
                                x1:(float)xs[i] y1:(float)ys[i] c1:col
                                x2:(float)xs[i + 1] y2:(float)ys[i + 1] c2:col];
        }
        return;
    }

    // Sync stencil clip BEFORE snapshotting rollback cursors so rollback never deletes queued stencil commands!
    [self syncStencilClip];
    int32_t savedPolyLen = _polyLen;
    int32_t savedCmdLen = _cmdLen;
    int32_t savedCurPolyCmdIdx = _curPolyCmdIdx;
    int32_t savedBatchCount = (savedCurPolyCmdIdx >= 0) ? _cmds[savedCurPolyCmdIdx].count : 0;
    int32_t batch = [self beginPolyBatchClipX0:cx0 y0:cy0 x1:cx1 y1:cy1];

    int32_t *idx = _tmpIdx;
    for (int32_t i = 0; i < n; i++) idx[i] = i;
    int32_t rem = n, cursor = 0;
    int64_t guard = (int64_t)rem * (int64_t)rem + 16;
    while (rem > 3 && guard-- > 0) {
        BOOL clipped = NO;
        for (int32_t k = 0; k < rem; k++) {
            int32_t cur = (cursor + k) % rem;
            int32_t ip = idx[(cur + rem - 1) % rem];
            int32_t ic = idx[cur];
            int32_t inx = idx[(cur + 1) % rem];
            double ax = xs[ip], ay = ys[ip], bx = xs[ic], by = ys[ic], cx = xs[inx], cy = ys[inx];
            double cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            if (cross * sign <= 1e-6) continue;
            BOOL inside = NO;
            for (int32_t m = 0; m < rem; m++) {
                int32_t im = idx[m];
                if (im == ip || im == ic || im == inx) continue;
                double px = xs[im], py = ys[im];
                double c1 = ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) * sign;
                double c2 = ((cx - bx) * (py - by) - (cy - by) * (px - bx)) * sign;
                double c3 = ((ax - cx) * (py - cy) - (ay - cy) * (px - cx)) * sign;
                if (c1 >= -1e-6 && c2 >= -1e-6 && c3 >= -1e-6) { inside = YES; break; }
            }
            if (inside) continue;
            [self pushPolyTriBatch:batch x0:(float)ax y0:(float)ay c0:col
                                x1:(float)bx y1:(float)by c1:col
                                x2:(float)cx y2:(float)cy c2:col];
            for (int32_t m = cur; m < rem - 1; m++) idx[m] = idx[m + 1];
            rem--;
            cursor = cur % rem;
            clipped = YES;
            break;
        }
        if (!clipped) break;
    }
    if (rem == 3) {
        int32_t a = idx[0], b = idx[1], c = idx[2];
        [self pushPolyTriBatch:batch x0:(float)xs[a] y0:(float)ys[a] c0:col
                            x1:(float)xs[b] y1:(float)ys[b] c1:col
                            x2:(float)xs[c] y2:(float)ys[c] c2:col];
    } else if (rem > 3) {
        _polyLen = savedPolyLen;
        _cmdLen = savedCmdLen;
        _curPolyCmdIdx = savedCurPolyCmdIdx;
        if (savedCurPolyCmdIdx >= 0) _cmds[savedCurPolyCmdIdx].count = savedBatchCount;
        [self emitPolygonStencilWindingX:xs y:ys n:n col:col clipX0:cx0 y0:cy0 x1:cx1 y1:cy1];
    }
}

- (void)emitPolygonStrokeLocal:(const double *)pts n:(int32_t)n lw:(double)lw xf:(CremaXform)xf col:(simd_float4)col
                        clipX0:(float)cx0 y0:(float)cy0 x1:(float)cx1 y1:(float)cy1 {
    if (n < 2 || !isfinite(lw) || lw <= 0.0 || col.w <= 0.001f) return;
    double hw = lw * 0.5;
    int32_t batch = [self beginPolyBatchClipX0:cx0 y0:cy0 x1:cx1 y1:cy1];
    for (int32_t i = 0; i < n; i++) {
        int32_t j = (i + 1) % n;
        double x1 = pts[i * 2], y1 = pts[i * 2 + 1];
        double x2 = pts[j * 2], y2 = pts[j * 2 + 1];
        double dx = x2 - x1, dy = y2 - y1;
        double len = hypot(dx, dy);
        if (len < 1e-5) continue;
        double nx = (-dy / len) * hw, ny = (dx / len) * hw;
        double ax = xf.a * (x1 + nx) + xf.c * (y1 + ny) + xf.tx, ay = xf.b * (x1 + nx) + xf.d * (y1 + ny) + xf.ty;
        double bx = xf.a * (x2 + nx) + xf.c * (y2 + ny) + xf.tx, by = xf.b * (x2 + nx) + xf.d * (y2 + ny) + xf.ty;
        double cx = xf.a * (x2 - nx) + xf.c * (y2 - ny) + xf.tx, cy = xf.b * (x2 - nx) + xf.d * (y2 - ny) + xf.ty;
        double ex = xf.a * (x1 - nx) + xf.c * (y1 - ny) + xf.tx, ey = xf.b * (x1 - nx) + xf.d * (y1 - ny) + xf.ty;
        [self pushPolyTriBatch:batch x0:(float)ax y0:(float)ay c0:col x1:(float)bx y1:(float)by c1:col x2:(float)cx y2:(float)cy c2:col];
        [self pushPolyTriBatch:batch x0:(float)ax y0:(float)ay c0:col x1:(float)cx y1:(float)cy c1:col x2:(float)ex y2:(float)ey c2:col];
        if (hw >= 0.4) {
            const int32_t segs = 6;
            double c0x = xf.a * x1 + xf.c * y1 + xf.tx, c0y = xf.b * x1 + xf.d * y1 + xf.ty;
            double px = xf.a * (x1 + hw) + xf.c * y1 + xf.tx, py = xf.b * (x1 + hw) + xf.d * y1 + xf.ty;
            for (int32_t k = 1; k <= segs; k++) {
                double ang = ((double)k * M_PI * 2.0) / (double)segs;
                double lx = x1 + cos(ang) * hw, ly = y1 + sin(ang) * hw;
                double qx = xf.a * lx + xf.c * ly + xf.tx, qy = xf.b * lx + xf.d * ly + xf.ty;
                [self pushPolyTriBatch:batch x0:(float)c0x y0:(float)c0y c0:col x1:(float)px y1:(float)py c1:col x2:(float)qx y2:(float)qy c2:col];
                px = qx; py = qy;
            }
        }
    }
}

- (BOOL)flushSubPassWithDrawable:(nullable id<CAMetalDrawable>)drawable
                   waitUntilDone:(BOOL)waitDone
                         isFinal:(BOOL)isFinal {
    id<MTLTexture> targetTex = _curTargetTex;
    if (!targetTex) return NO;
    NSUInteger pxW = targetTex.width, pxH = targetTex.height;
    NSUInteger slot = _curSlot;
    double dpr = _curDpr;
    float fDpr = (float)(dpr > 0.0 ? dpr : 1.0);

    if (!_stencilTex || _stencilW != pxW || _stencilH != pxH) {
        MTLTextureDescriptor *std = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatStencil8
                                                                                       width:pxW height:pxH mipmapped:NO];
        std.storageMode = MTLStorageModePrivate;
        std.usage = MTLTextureUsageRenderTarget;
        _stencilTex = [_device newTextureWithDescriptor:std];
        if (!_stencilTex) return NO;
        _stencilW = pxW;
        _stencilH = pxH;
    }

    NSUInteger uberBytes = (NSUInteger)_uberLen * sizeof(CremaUberInst);
    if (uberBytes > 0) {
        if (uberBytes > _uberMetalCaps[slot] || !_uberMetalBufs[slot]) {
            NSUInteger nc = _uberMetalCaps[slot] > 0 ? _uberMetalCaps[slot] : (2048 * sizeof(CremaUberInst));
            while (nc < uberBytes) nc *= 2;
            id<MTLBuffer> buf = [_device newBufferWithLength:nc options:MTLResourceStorageModeShared];
            if (!buf) return NO;
            _uberMetalBufs[slot] = buf;
            _uberMetalCaps[slot] = nc;
        }
        memcpy(_uberMetalBufs[slot].contents, _uberCpu, uberBytes);
    }
    NSUInteger polyBytes = (NSUInteger)_polyLen * sizeof(CremaPolyVert);
    if (polyBytes > 0) {
        if (polyBytes > _polyMetalCaps[slot] || !_polyMetalBufs[slot]) {
            NSUInteger nc = _polyMetalCaps[slot] > 0 ? _polyMetalCaps[slot] : (16384 * sizeof(CremaPolyVert));
            while (nc < polyBytes) nc *= 2;
            id<MTLBuffer> buf = [_device newBufferWithLength:nc options:MTLResourceStorageModeShared];
            if (!buf) return NO;
            _polyMetalBufs[slot] = buf;
            _polyMetalCaps[slot] = nc;
        }
        memcpy(_polyMetalBufs[slot].contents, _polyCpu, polyBytes);
    }

    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = targetTex;
    pass.colorAttachments[0].loadAction = _frameCleared ? MTLLoadActionLoad : MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
    pass.stencilAttachment.texture = _stencilTex;
    pass.stencilAttachment.loadAction = _frameCleared ? MTLLoadActionLoad : MTLLoadActionClear;
    pass.stencilAttachment.storeAction = isFinal ? MTLStoreActionDontCare : MTLStoreActionStore;
    pass.stencilAttachment.clearStencil = 0;

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    if (!cb) return NO;
    if (isFinal) {
        CremaMetalRenderer *rendererRef = self;
        NSUInteger completedSlot = slot;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull buf) {
            if (buf.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "Crema Metal async command buffer error: status=%ld err=%s\n",
                        (long)buf.status, buf.error ? buf.error.localizedDescription.UTF8String : "unknown");
                __sync_fetch_and_add(&rendererRef->_asyncGpuErrors, 1);
            }
            [rendererRef releaseFrameSlot:completedSlot];
        }];
    }

    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    if (!enc) return NO;
    [enc setViewport:(MTLViewport){0.0, 0.0, (double)pxW, (double)pxH, 0.0, 1.0}];
    [enc setCullMode:MTLCullModeNone];
    CremaUniforms u = { simd_make_float2((float)((double)pxW / dpr), (float)((double)pxH / dpr)), fDpr, 0.0f };
    [enc setVertexBytes:&u length:sizeof(u) atIndex:1];
    [enc setFragmentBytes:&u length:sizeof(u) atIndex:1];
    [enc setFragmentTexture:(_atlasPages[0] ?: _dummyTex) atIndex:0];
    [enc setFragmentTexture:(_atlasPages[1] ?: _dummyTex) atIndex:1];
    [enc setFragmentTexture:_dummyTex atIndex:2];
    [enc setFragmentSamplerState:_sampler atIndex:0];

    BOOL clipActive = _frameStencilClipActive;
    if (clipActive) {
        [enc setStencilReferenceValue:0x80u];
        [enc setDepthStencilState:_dsClipTest];
    } else {
        [enc setDepthStencilState:_dsNone];
    }

    int32_t activePso = -1;
    id<MTLTexture> boundImg = _dummyTex;
    BOOL scissorFull = YES;
    MTLScissorRect fullScissor = {0, 0, pxW, pxH};

    for (int32_t ci = 0; ci < _cmdLen; ci++) {
        CremaDrawCmd *cmd = &_cmds[ci];
        if (cmd->kind == 0) {
            if (!scissorFull) { [enc setScissorRect:fullScissor]; scissorFull = YES; }
            if (activePso != 0) {
                [enc setRenderPipelineState:_uberPso];
                [enc setVertexBuffer:_uberMetalBufs[slot] offset:0 atIndex:0];
                activePso = 0;
            }
            id<MTLTexture> wantImg = cmd->imgTex ?: _dummyTex;
            if (wantImg != boundImg) {
                [enc setFragmentTexture:wantImg atIndex:2];
                boundImg = wantImg;
            }
            uint32_t baseInst = (uint32_t)cmd->start;
            [enc setVertexBytes:&baseInst length:sizeof(baseInst) atIndex:2];
            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:(NSUInteger)cmd->count];
        } else if (cmd->kind == 1) {
            if (cmd->count <= 0) continue;
            NSInteger sx = (NSInteger)fmax(0.0, floor((double)cmd->cx0 * dpr));
            NSInteger sy = (NSInteger)fmax(0.0, floor((double)cmd->cy0 * dpr));
            NSInteger ex = (NSInteger)fmin((double)pxW, ceil((double)cmd->cx1 * dpr));
            NSInteger ey = (NSInteger)fmin((double)pxH, ceil((double)cmd->cy1 * dpr));
            if (ex <= sx || ey <= sy) continue;
            [enc setScissorRect:(MTLScissorRect){(NSUInteger)sx, (NSUInteger)sy, (NSUInteger)(ex - sx), (NSUInteger)(ey - sy)}];
            scissorFull = NO;
            if (activePso != 1) {
                [enc setRenderPipelineState:_polyPso];
                [enc setVertexBuffer:_polyMetalBufs[slot] offset:0 atIndex:0];
                activePso = 1;
            }
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:(NSUInteger)cmd->start vertexCount:(NSUInteger)cmd->count];
        } else if (cmd->kind == 2) {
            // 2-bit exact clip mask in bits 7 (active=0x80) and 6 (scratch=0x40), supporting unlimited nesting depth
            NSInteger sx = (NSInteger)fmax(0.0, floor((double)cmd->cx0 * dpr));
            NSInteger sy = (NSInteger)fmax(0.0, floor((double)cmd->cy0 * dpr));
            NSInteger ex = (NSInteger)fmin((double)pxW, ceil((double)cmd->cx1 * dpr));
            NSInteger ey = (NSInteger)fmin((double)pxH, ceil((double)cmd->cy1 * dpr));
            [enc setRenderPipelineState:_stencilOnlyPso];
            [enc setVertexBuffer:_polyMetalBufs[slot] offset:0 atIndex:0];
            activePso = 2;
            if (cmd->isFirst) {
                if (ex > sx && ey > sy) {
                    [enc setScissorRect:(MTLScissorRect){(NSUInteger)sx, (NSUInteger)sy, (NSUInteger)(ex - sx), (NSUInteger)(ey - sy)}];
                    scissorFull = NO;
                    [enc setStencilReferenceValue:0x80u];
                    [enc setDepthStencilState:_dsClipSet];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:(NSUInteger)cmd->start vertexCount:(NSUInteger)cmd->count];
                }
            } else {
                // Pass A: set bit 0x40 where bit 0x80 is set and inside new clip shape
                if (ex > sx && ey > sy) {
                    [enc setScissorRect:(MTLScissorRect){(NSUInteger)sx, (NSUInteger)sy, (NSUInteger)(ex - sx), (NSUInteger)(ey - sy)}];
                    scissorFull = NO;
                    [enc setStencilReferenceValue:0xC0u];
                    [enc setDepthStencilState:_dsClipIntersectA];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:(NSUInteger)cmd->start vertexCount:(NSUInteger)cmd->count];
                }
                // Pass B: move bit 0x40 -> bit 0x80 and clear bit 0x40 across full viewport
                if (!scissorFull) { [enc setScissorRect:fullScissor]; scissorFull = YES; }
                [enc setStencilReferenceValue:0x80u];
                [enc setDepthStencilState:_dsClipIntersectB];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:(NSUInteger)cmd->auxVert vertexCount:6];
            }
            clipActive = YES;
            [enc setStencilReferenceValue:0x80u];
            [enc setDepthStencilState:_dsClipTest];
        } else if (cmd->kind == 3) {
            if (!scissorFull) { [enc setScissorRect:fullScissor]; scissorFull = YES; }
            [enc setRenderPipelineState:_stencilOnlyPso];
            [enc setVertexBuffer:_polyMetalBufs[slot] offset:0 atIndex:0];
            activePso = 2;
            [enc setStencilReferenceValue:0x00u];
            [enc setDepthStencilState:_dsClipClear];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:(NSUInteger)cmd->start vertexCount:(NSUInteger)cmd->count];
            clipActive = NO;
            [enc setDepthStencilState:_dsNone];
        } else if (cmd->kind == 4) {
            // 2-pass exact non-zero winding rule in low 6 stencil bits (0x3F), preserving clip bit 0x80
            NSInteger sx = (NSInteger)fmax(0.0, floor((double)cmd->cx0 * dpr));
            NSInteger sy = (NSInteger)fmax(0.0, floor((double)cmd->cy0 * dpr));
            NSInteger ex = (NSInteger)fmin((double)pxW, ceil((double)cmd->cx1 * dpr));
            NSInteger ey = (NSInteger)fmin((double)pxH, ceil((double)cmd->cy1 * dpr));
            if (ex <= sx || ey <= sy) continue;
            [enc setScissorRect:(MTLScissorRect){(NSUInteger)sx, (NSUInteger)sy, (NSUInteger)(ex - sx), (NSUInteger)(ey - sy)}];
            scissorFull = NO;
            [enc setRenderPipelineState:_stencilOnlyPso];
            [enc setVertexBuffer:_polyMetalBufs[slot] offset:0 atIndex:0];
            [enc setStencilReferenceValue:0x80u];
            [enc setDepthStencilState:(clipActive ? _dsWindCountClipped : _dsWindCountUnclipped)];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:(NSUInteger)cmd->start vertexCount:(NSUInteger)cmd->count];
            [enc setRenderPipelineState:_polyPso];
            [enc setVertexBuffer:_polyMetalBufs[slot] offset:0 atIndex:0];
            activePso = 1;
            [enc setStencilReferenceValue:0x00u];
            [enc setDepthStencilState:_dsWindCover];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:(NSUInteger)cmd->auxVert vertexCount:6];
            if (clipActive) {
                [enc setStencilReferenceValue:0x80u];
                [enc setDepthStencilState:_dsClipTest];
            } else {
                [enc setDepthStencilState:_dsNone];
            }
        }
    }

    [enc endEncoding];
    if (isFinal && drawable) [cb presentDrawable:drawable];
    if (isFinal) _finalCommitted = YES;
    [cb commit];
    _frameCleared = YES;
    _frameStencilClipActive = clipActive;
    _uberLen = 0;
    _polyLen = 0;
    _cmdLen = 0;
    _curUberCmdIdx = -1;
    _curPolyCmdIdx = -1;
    _pageUsedThisFrame[0] = NO;
    _pageUsedThisFrame[1] = NO;
    _polyMaskUsedThisFrame = NO;

    if (waitDone || !isFinal) {
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "Crema Metal command buffer failed: status=%ld err=%s\n",
                    (long)cb.status, cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return NO;
        }
    }
    return YES;
}

- (BOOL)renderToTexture:(id<MTLTexture>)targetTex
           logicalWidth:(double)cssW
          logicalHeight:(double)cssH
                    dpr:(double)dpr
               drawable:(nullable id<CAMetalDrawable>)drawable
          waitUntilDone:(BOOL)waitDone {
    if (!targetTex || !g_words_buf || g_word_len <= 0 || cssW <= 0 || cssH <= 0) return NO;

    NSUInteger slot = [self acquireFrameSlot];

    _curTargetTex = targetTex;
    _curCssW = cssW;
    _curCssH = cssH;
    _curDpr = dpr > 0.0 ? dpr : 1.0;
    _curSlot = slot;
    _frameCleared = NO;
    _frameStencilClipActive = NO;
    _stencilClipLen = 0;
    _gpuStencilClipLen = 0;
    _gpuStencilNeedsClear = NO;
    _frameFailed = NO;
    _finalCommitted = NO;
    _pageUsedThisFrame[0] = NO;
    _pageUsedThisFrame[1] = NO;
    _polyMaskUsedThisFrame = NO;

    _uberLen = 0;
    _polyLen = 0;
    _cmdLen = 0;
    _curUberCmdIdx = -1;
    _curPolyCmdIdx = -1;

    int32_t xfTop = 0;
    _xfStack[0] = (CremaXform){1.0, 0.0, 0.0, 1.0, 0.0, 0.0};

    int32_t clipTop = 0;
    _clipStack[0] = (CremaClip){0.0, 0.0, cssW, cssH, 0};

    const int32_t *i32 = (const int32_t *)g_words_buf;
    const double  *f64 = (const double  *)g_words_buf;
    float fDpr = (float)_curDpr;

    int32_t w = 0;
    while (w < g_word_len) {
        int32_t op = i32[w * 2];
        int32_t aux = i32[w * 2 + 1];
        CremaXform xf = _xfStack[xfTop];
        CremaClip clip = _clipStack[clipTop];
        simd_float4 clipV = simd_make_float4((float)clip.x0, (float)clip.y0, (float)clip.x1, (float)clip.y1);

        switch (op) {
            case 1: { // OP_CLEAR_BG (3 words)
                if (w + 3 > g_word_len) { w = g_word_len; break; }
                uint32_t topU = (uint32_t)i32[(w + 1) * 2]; if (topU == 0) topU = 0xF8FAFCFFu;
                uint32_t midU = (uint32_t)i32[(w + 1) * 2 + 1]; if (midU == 0) midU = topU;
                uint32_t botU = (uint32_t)i32[(w + 2) * 2]; if (botU == 0) botU = midU;
                float r0, g0, b0, a0, r1, g1, b1, a1, r2, g2, b2, a2;
                unpack_rgba_f(topU, &r0, &g0, &b0, &a0);
                unpack_rgba_f(midU, &r1, &g1, &b1, &a1);
                unpack_rgba_f(botU, &r2, &g2, &b2, &a2);
                CremaUberInst ins = {
                    simd_make_float4(0, 0, (float)cssW, 0),
                    simd_make_float4(0, (float)cssH, (float)cssW, (float)cssH),
                    simd_make_float4(r0, g0, b0, a0),
                    simd_make_float4(r1, g1, b1, a1),
                    simd_make_float4(r2, g2, b2, a2),
                    simd_make_float4(0, 0, 0, 1.0f),
                    clipV,
                    simd_make_float4(0, 0, 0, 0),
                };
                [self pushUberInst:ins imgTex:nil];
                w += 3;
                break;
            }
            case 2: { // OP_RECT (11 words) — exact local-space SDF
                if (w + 11 > g_word_len) { w = g_word_len; break; }
                double x = f64[w + 1], y = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4], rad = f64[w + 5];
                uint32_t fillTop = (uint32_t)i32[(w + 6) * 2];
                uint32_t fillBot = (uint32_t)i32[(w + 6) * 2 + 1];
                uint32_t bdCol   = (uint32_t)i32[(w + 7) * 2];
                uint32_t shCol   = (uint32_t)i32[(w + 7) * 2 + 1];
                double lw = f64[w + 8], shY = f64[w + 9], shBlur = f64[w + 10];
                if (rw > 0.0 && rh > 0.0) {
                    double ox = xf.a * x + xf.c * y + xf.tx;
                    double oy = xf.b * x + xf.d * y + xf.ty;
                    double ux = xf.a * rw, uy = xf.b * rw;
                    double vx = xf.c * rh, vy = xf.d * rh;
                    if (shCol != 0 && shBlur > 0.0) {
                        float sr, sg, sb, sa;
                        unpack_rgba_f(shCol, &sr, &sg, &sb, &sa);
                        CremaUberInst sh = {
                            simd_make_float4((float)(ox + xf.c * shY), (float)(oy + xf.d * shY), (float)ux, (float)uy),
                            simd_make_float4((float)vx, (float)vy, (float)rw, (float)rh),
                            simd_make_float4(sr, sg, sb, sa),
                            simd_make_float4(0, 0, 0, 0),
                            simd_make_float4(0, 0, 0, 0),
                            simd_make_float4((float)rad, 0, (float)shBlur, 7.0f),
                            clipV,
                            simd_make_float4(0, 0, 0, 0),
                        };
                        [self pushUberInst:sh imgTex:nil];
                    }
                    uint32_t f1 = fillTop ? fillTop : fillBot;
                    uint32_t f2 = fillBot ? fillBot : fillTop;
                    if (f1 != 0 || (bdCol != 0 && lw > 0.0)) {
                        float r0 = 0, g0 = 0, b0 = 0, a0 = 0;
                        float r1 = 0, g1 = 0, b1 = 0, a1 = 0;
                        float br = 0, bg = 0, bb = 0, ba = 0;
                        if (f1) unpack_rgba_f(f1, &r0, &g0, &b0, &a0);
                        if (f2) unpack_rgba_f(f2, &r1, &g1, &b1, &a1);
                        if (bdCol) unpack_rgba_f(bdCol, &br, &bg, &bb, &ba);
                        CremaUberInst ins = {
                            simd_make_float4((float)ox, (float)oy, (float)ux, (float)uy),
                            simd_make_float4((float)vx, (float)vy, (float)rw, (float)rh),
                            simd_make_float4(r0, g0, b0, a0),
                            simd_make_float4(r1, g1, b1, a1),
                            simd_make_float4(br, bg, bb, ba),
                            simd_make_float4((float)rad, (float)lw, 0, 0.0f),
                            clipV,
                            simd_make_float4(0, 0, 0, 0),
                        };
                        [self pushUberInst:ins imgTex:nil];
                    }
                }
                w += 11;
                break;
            }
            case 3: { // OP_PROGRESS_BAR (10 words)
                if (w + 10 > g_word_len) { w = g_word_len; break; }
                double x = f64[w + 1], y = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4], rad = f64[w + 5];
                double ratio = f64[w + 6], trail = f64[w + 7];
                uint32_t cStart = (uint32_t)i32[(w + 8) * 2];
                uint32_t cEnd   = (uint32_t)i32[(w + 8) * 2 + 1]; if (cEnd == 0) cEnd = cStart;
                uint32_t cTrail = (uint32_t)i32[(w + 9) * 2];
                uint32_t cTrack = (uint32_t)i32[(w + 9) * 2 + 1];
                if (rw > 0.0 && rh > 0.0) {
                    void (^emitBar)(double, uint32_t, uint32_t) = ^(double bw, uint32_t col0, uint32_t col1) {
                        double ox = xf.a * x + xf.c * y + xf.tx;
                        double oy = xf.b * x + xf.d * y + xf.ty;
                        double ux = xf.a * bw, uy = xf.b * bw;
                        double vx = xf.c * rh, vy = xf.d * rh;
                        float r0, g0, b0, a0, r1, g1, b1, a1;
                        unpack_rgba_f(col0, &r0, &g0, &b0, &a0);
                        unpack_rgba_f(col1, &r1, &g1, &b1, &a1);
                        CremaUberInst ins = {
                            simd_make_float4((float)ox, (float)oy, (float)ux, (float)uy),
                            simd_make_float4((float)vx, (float)vy, (float)bw, (float)rh),
                            simd_make_float4(r0, g0, b0, a0),
                            simd_make_float4(r1, g1, b1, a1),
                            simd_make_float4(0, 0, 0, 0),
                            simd_make_float4((float)rad, 0, 0, 0.0f),
                            clipV,
                            simd_make_float4(1.0f, 0, 0, 0),
                        };
                        [self pushUberInst:ins imgTex:nil];
                    };
                    if (cTrack != 0) emitBar(rw, cTrack, cTrack);
                    if (trail > ratio + 0.004 && cTrail != 0) emitBar(rw * trail, cTrail, cTrail);
                    if (ratio > 0.003 && cStart != 0) emitBar(fmax(rh, rw * ratio), cStart, cEnd);
                }
                w += 10;
                break;
            }
            case 4: { // OP_ELLIPSE (7 words) — exact local-space SDF
                if (w + 7 > g_word_len) { w = g_word_len; break; }
                double cx = f64[w + 1], cy = f64[w + 2], rx = f64[w + 3], ry = f64[w + 4];
                uint32_t fillCol = (uint32_t)i32[(w + 5) * 2];
                uint32_t strkCol = (uint32_t)i32[(w + 5) * 2 + 1];
                double lw = f64[w + 6];
                if (rx > 0.0 && ry > 0.0 && (fillCol != 0 || (strkCol != 0 && lw > 0.0))) {
                    double x = cx - rx, y = cy - ry, rw = rx * 2.0, rh = ry * 2.0;
                    double ox = xf.a * x + xf.c * y + xf.tx;
                    double oy = xf.b * x + xf.d * y + xf.ty;
                    double ux = xf.a * rw, uy = xf.b * rw;
                    double vx = xf.c * rh, vy = xf.d * rh;
                    float fr = 0, fg = 0, fb = 0, fa = 0, sr = 0, sg = 0, sb = 0, sa = 0;
                    if (fillCol) unpack_rgba_f(fillCol, &fr, &fg, &fb, &fa);
                    if (strkCol) unpack_rgba_f(strkCol, &sr, &sg, &sb, &sa);
                    CremaUberInst ins = {
                        simd_make_float4((float)ox, (float)oy, (float)ux, (float)uy),
                        simd_make_float4((float)vx, (float)vy, (float)rw, (float)rh),
                        simd_make_float4(fr, fg, fb, fa),
                        simd_make_float4(0, 0, 0, 0),
                        simd_make_float4(sr, sg, sb, sa),
                        simd_make_float4(0, (float)lw, 0, 2.0f),
                        clipV,
                        simd_make_float4(0, 0, 0, 0),
                    };
                    [self pushUberInst:ins imgTex:nil];
                }
                w += 7;
                break;
            }
            case 5: { // OP_LINE (7 words) — split & evaluate in local space, then transform by full 2x2 matrix
                if (w + 7 > g_word_len) { w = g_word_len; break; }
                double x1 = f64[w + 1], y1 = f64[w + 2], x2 = f64[w + 3], y2 = f64[w + 4], lw = f64[w + 5];
                uint32_t col = (uint32_t)i32[(w + 6) * 2];
                if (col != 0 && isfinite(lw) && lw > 0.0 &&
                    isfinite(x1) && isfinite(y1) && isfinite(x2) && isfinite(y2)) {
                    double ldx = x2 - x1, ldy = y2 - y1;
                    double localLen = hypot(ldx, ldy);
                    double dirX = localLen > 1e-5 ? ldx / localLen : 1.0;
                    double dirY = localLen > 1e-5 ? ldy / localLen : 0.0;
                    double normX = -dirY, normY = dirX;
                    double hw = lw * 0.5;
                    float cr, cg, cb, ca;
                    unpack_rgba_f(col, &cr, &cg, &cb, &ca);
                    double uxUnit = xf.a * dirX + xf.c * dirY;
                    double uyUnit = xf.b * dirX + xf.d * dirY;
                    double vxUnit = xf.a * normX + xf.c * normY;
                    double vyUnit = xf.b * normX + xf.d * normY;
                    if (hypot(uxUnit, uyUnit) > 1e-6 || hypot(vxUnit, vyUnit) > 1e-6) {
                        void (^emitLocalSeg)(double, double, float) = ^(double d0, double d1, float dashedFlag) {
                            double sLen = fmax(0.0, d1 - d0);
                            double totalLen = sLen + lw;
                            double lax = x1 + dirX * (d0 - hw) - normX * hw;
                            double lay = y1 + dirY * (d0 - hw) - normY * hw;
                            double ox = xf.a * lax + xf.c * lay + xf.tx;
                            double oy = xf.b * lax + xf.d * lay + xf.ty;
                            CremaUberInst ins = {
                                simd_make_float4((float)ox, (float)oy, (float)(uxUnit * totalLen), (float)(uyUnit * totalLen)),
                                simd_make_float4((float)(vxUnit * lw), (float)(vyUnit * lw), (float)totalLen, (float)lw),
                                simd_make_float4(cr, cg, cb, ca),
                                simd_make_float4(0, 0, 0, 0),
                                simd_make_float4(0, 0, 0, 0),
                                simd_make_float4((float)sLen, (float)lw, dashedFlag, 3.0f),
                                clipV,
                                simd_make_float4(0, 0, 0, 0),
                            };
                            [self pushUberInst:ins imgTex:nil];
                        };
                        float dashedFlag = ((aux & 1) != 0 && localLen > 0.1) ? 1.0f : 0.0f;
                        emitLocalSeg(0.0, localLen, dashedFlag);
                    }
                }
                w += 7;
                break;
            }
            case 6: { // OP_POLYGON (3 + 2*N words)
                int32_t nPts = aux;
                if (nPts < 0 || w + 3 > g_word_len || (int64_t)nPts * 2 > (int64_t)(g_word_len - w - 3)) { w = g_word_len; break; }
                uint32_t fillCol = (uint32_t)i32[(w + 1) * 2];
                uint32_t strkCol = (uint32_t)i32[(w + 1) * 2 + 1];
                double lw = f64[w + 2];
                if (nPts >= 2 && (fillCol != 0 || (strkCol != 0 && lw > 0.0))) {
                    if (nPts > _tmpPolyCap) {
                        while (_tmpPolyCap < nPts) _tmpPolyCap *= 2;
                        _tmpPolyX = (double *)realloc(_tmpPolyX, (size_t)_tmpPolyCap * sizeof(double));
                        _tmpPolyY = (double *)realloc(_tmpPolyY, (size_t)_tmpPolyCap * sizeof(double));
                        _tmpIdx   = (int32_t *)realloc(_tmpIdx, (size_t)_tmpPolyCap * sizeof(int32_t));
                    }
                    for (int32_t i = 0; i < nPts; i++) {
                        double px = f64[w + 3 + i * 2], py = f64[w + 4 + i * 2];
                        _tmpPolyX[i] = xf.a * px + xf.c * py + xf.tx;
                        _tmpPolyY[i] = xf.b * px + xf.d * py + xf.ty;
                    }
                    if (fillCol != 0 && nPts >= 3) {
                        float fr, fg, fb, fa;
                        unpack_rgba_f(fillCol, &fr, &fg, &fb, &fa);
                        [self emitPolygonFillX:_tmpPolyX y:_tmpPolyY n:nPts col:simd_make_float4(fr, fg, fb, fa)
                                        clipX0:clipV.x y0:clipV.y x1:clipV.z y1:clipV.w];
                    }
                    if (strkCol != 0 && lw > 0.0) {
                        float sr, sg, sb, sa;
                        unpack_rgba_f(strkCol, &sr, &sg, &sb, &sa);
                        [self emitPolygonStrokeLocal:&f64[w + 3] n:nPts lw:lw xf:xf
                                                 col:simd_make_float4(sr, sg, sb, sa)
                                              clipX0:clipV.x y0:clipV.y x1:clipV.z y1:clipV.w];
                    }
                }
                w += 3 + nPts * 2;
                break;
            }
            case 7: { // OP_RIBBON (3 + 3*N words)
                int32_t nPts = aux;
                if (nPts < 0 || w + 3 > g_word_len || (int64_t)nPts * 3 > (int64_t)(g_word_len - w - 3)) { w = g_word_len; break; }
                uint32_t rawCol = (uint32_t)i32[(w + 1) * 2];
                double baseAl = f64[w + 2];
                if (nPts >= 2 && rawCol != 0 && baseAl > 0.001) {
                    if (nPts > _tmpRibCap) {
                        while (_tmpRibCap < nPts) _tmpRibCap *= 2;
                        _tmpRibLx = (double *)realloc(_tmpRibLx, (size_t)_tmpRibCap * sizeof(double));
                        _tmpRibLy = (double *)realloc(_tmpRibLy, (size_t)_tmpRibCap * sizeof(double));
                        _tmpRibRx = (double *)realloc(_tmpRibRx, (size_t)_tmpRibCap * sizeof(double));
                        _tmpRibRy = (double *)realloc(_tmpRibRy, (size_t)_tmpRibCap * sizeof(double));
                    }
                    float r, g, b, ca;
                    unpack_rgba_f(rawCol, &r, &g, &b, &ca);
                    double a0 = (double)ca * baseAl;
                    double invNm1 = 1.0 / (double)(nPts - 1);
                    for (int32_t i = 0; i < nPts; i++) {
                        int32_t prev = w + 3 + (i > 0 ? i - 1 : 0) * 3;
                        int32_t curr = w + 3 + i * 3;
                        int32_t next = w + 3 + (i + 1 < nPts ? i + 1 : nPts - 1) * 3;
                        double tx = f64[next] - f64[prev], ty = f64[next + 1] - f64[prev + 1];
                        double len = hypot(tx, ty); if (len < 1e-6) len = 1.0;
                        double nx = -ty / len, ny = tx / len;
                        double taper = 0.18 + 0.82 * ((double)i * invNm1);
                        double hw = fmax(0.4, f64[curr + 2] * 0.5 * taper);
                        double cx = f64[curr], cy = f64[curr + 1];
                        double plx = cx + nx * hw, ply = cy + ny * hw;
                        double prx = cx - nx * hw, pry = cy - ny * hw;
                        _tmpRibLx[i] = xf.a * plx + xf.c * ply + xf.tx;
                        _tmpRibLy[i] = xf.b * plx + xf.d * ply + xf.ty;
                        _tmpRibRx[i] = xf.a * prx + xf.c * pry + xf.tx;
                        _tmpRibRy[i] = xf.b * prx + xf.d * pry + xf.ty;
                    }
                    int32_t batch = [self beginPolyBatchClipX0:clipV.x y0:clipV.y x1:clipV.z y1:clipV.w];
                    for (int32_t i = 0; i < nPts - 1; i++) {
                        double t0 = (double)i * invNm1, t1 = (double)(i + 1) * invNm1;
                        double k0 = t0 < 0.55 ? 0.06 + (0.55 - 0.06) * (t0 / 0.55) : 0.55 + 0.45 * ((t0 - 0.55) / 0.45);
                        double k1 = t1 < 0.55 ? 0.06 + (0.55 - 0.06) * (t1 / 0.55) : 0.55 + 0.45 * ((t1 - 0.55) / 0.45);
                        simd_float4 c0 = simd_make_float4(r, g, b, (float)(a0 * k0));
                        simd_float4 c1 = simd_make_float4(r, g, b, (float)(a0 * k1));
                        [self pushPolyTriBatch:batch
                                            x0:(float)_tmpRibLx[i] y0:(float)_tmpRibLy[i] c0:c0
                                            x1:(float)_tmpRibLx[i + 1] y1:(float)_tmpRibLy[i + 1] c1:c1
                                            x2:(float)_tmpRibRx[i + 1] y2:(float)_tmpRibRy[i + 1] c2:c1];
                        [self pushPolyTriBatch:batch
                                            x0:(float)_tmpRibLx[i] y0:(float)_tmpRibLy[i] c0:c0
                                            x1:(float)_tmpRibRx[i + 1] y1:(float)_tmpRibRy[i + 1] c1:c1
                                            x2:(float)_tmpRibRx[i] y2:(float)_tmpRibRy[i] c2:c0];
                    }
                }
                w += 3 + nPts * 3;
                break;
            }
            case 8: { // OP_TEXT (5 words)
                if (w + 5 > g_word_len) { w = g_word_len; break; }
                NSString *txt = crema_str_at(aux);
                double x = f64[w + 1], y = f64[w + 2], sz = f64[w + 3];
                int32_t styleBits = i32[(w + 4) * 2];
                uint32_t col = (uint32_t)i32[(w + 4) * 2 + 1];
                if (txt.length > 0 && col != 0) {
                    int32_t famCode = (styleBits >> 16) & 0xFF;
                    int32_t alignCode = (styleBits >> 8) & 0xFF;
                    int32_t wtClass = styleBits & 0xFF;
                    [self emitTextRun:txt x:x y:y famCode:famCode wtClass:wtClass sz:sz
                            alignCode:alignCode rgbaCol:col dpr:fDpr xf:xf clipV:clipV];
                }
                w += 5;
                break;
            }
            case 9: { // OP_IMAGE (7 words) — exact local-space rounded corners
                if (w + 7 > g_word_len) { w = g_word_len; break; }
                NSString *key = crema_str_at(aux);
                double x = f64[w + 1], y = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4], rad = f64[w + 5], al = f64[w + 6];
                if (rw > 0.0 && rh > 0.0 && al > 0.001) {
                    double ox = xf.a * x + xf.c * y + xf.tx;
                    double oy = xf.b * x + xf.d * y + xf.ty;
                    double ux = xf.a * rw, uy = xf.b * rw;
                    double vx = xf.c * rh, vy = xf.d * rh;
                    id<MTLTexture> tex = [self imageTextureForKey:key];
                    if (tex) {
                        CremaUberInst ins = {
                            simd_make_float4((float)ox, (float)oy, (float)ux, (float)uy),
                            simd_make_float4((float)vx, (float)vy, (float)rw, (float)rh),
                            simd_make_float4(0, 0, 1, 1),
                            simd_make_float4(1, 1, 1, (float)al),
                            simd_make_float4(0, 0, 0, 0),
                            simd_make_float4((float)rad, 0, 0, 6.0f),
                            clipV,
                            simd_make_float4(0, 0, 0, 0),
                        };
                        [self pushUberInst:ins imgTex:tex];
                    } else {
                        CremaUberInst ins = {
                            simd_make_float4((float)ox, (float)oy, (float)ux, (float)uy),
                            simd_make_float4((float)vx, (float)vy, (float)rw, (float)rh),
                            simd_make_float4(0.5f, 0.5f, 0.5f, (float)(0.14 * al)),
                            simd_make_float4(0.5f, 0.5f, 0.5f, (float)(0.14 * al)),
                            simd_make_float4(0, 0, 0, 0),
                            simd_make_float4((float)rad, 0, 0, 0.0f),
                            clipV,
                            simd_make_float4(0, 0, 0, 0),
                        };
                        [self pushUberInst:ins imgTex:nil];
                    }
                }
                w += 7;
                break;
            }
            case 10: { // OP_PUSH_CLIP (5 words)
                if (w + 5 > g_word_len) { w = g_word_len; break; }
                double rx = f64[w + 1], ry = f64[w + 2], rw = f64[w + 3], rh = f64[w + 4];
                double x0 = xf.a * rx + xf.c * ry + xf.tx,         y0 = xf.b * rx + xf.d * ry + xf.ty;
                double x1 = xf.a * (rx + rw) + xf.c * ry + xf.tx,  y1 = xf.b * (rx + rw) + xf.d * ry + xf.ty;
                double x2 = xf.a * rx + xf.c * (ry + rh) + xf.tx,  y2 = xf.b * rx + xf.d * (ry + rh) + xf.ty;
                double x3 = xf.a * (rx + rw) + xf.c * (ry + rh) + xf.tx, y3 = xf.b * (rx + rw) + xf.d * (ry + rh) + xf.ty;
                double nx0 = fmax(clip.x0, fmin(fmin(x0, x1), fmin(x2, x3)));
                double ny0 = fmax(clip.y0, fmin(fmin(y0, y1), fmin(y2, y3)));
                double nx1 = fmin(clip.x1, fmax(fmax(x0, x1), fmax(x2, x3)));
                double ny1 = fmin(clip.y1, fmax(fmax(y0, y1), fmax(y2, y3)));
                if (clipTop + 1 >= _clipCap) {
                    _clipCap *= 2;
                    _clipStack = (CremaClip *)realloc(_clipStack, (size_t)_clipCap * sizeof(CremaClip));
                }
                BOOL isAxisAligned = (fabs(xf.b) < 1e-6 && fabs(xf.c) < 1e-6) || (fabs(xf.a) < 1e-6 && fabs(xf.d) < 1e-6);
                if (isAxisAligned) {
                    _clipStack[++clipTop] = (CremaClip){nx0, ny0, fmax(nx0, nx1), fmax(ny0, ny1), 0};
                } else {
                    if (_stencilClipLen + 1 > _stencilClipCap) {
                        _stencilClipCap *= 2;
                        _stencilClips = (CremaStencilClipEntry *)realloc(_stencilClips, (size_t)_stencilClipCap * sizeof(CremaStencilClipEntry));
                    }
                    CremaStencilClipEntry entry = { 2, 0, 0, 0, xf, x0, y0, x1, y1, x2, y2, x3, y3, clipV.x, clipV.y, clipV.z, clipV.w };
                    _stencilClips[_stencilClipLen++] = entry;
                    _clipStack[++clipTop] = (CremaClip){nx0, ny0, fmax(nx0, nx1), fmax(ny0, ny1), 2};
                }
                w += 5;
                break;
            }
            case 11: { // OP_POP_CLIP (1 word)
                if (clipTop > 0) {
                    CremaClip popped = _clipStack[clipTop--];
                    if (popped.stencilKind != 0 && _stencilClipLen > 0) {
                        _stencilClipLen--;
                        if (_stencilClipLen < _gpuStencilClipLen) {
                            _gpuStencilClipLen = 0;
                            _gpuStencilNeedsClear = YES;
                        }
                    }
                }
                w += 1;
                break;
            }
            case 12: { // OP_PUSH_TRANSFORM (6 words)
                if (w + 6 > g_word_len) { w = g_word_len; break; }
                double tx = f64[w + 1], ty = f64[w + 2], sx = f64[w + 3], sy = f64[w + 4], rotDeg = f64[w + 5];
                double ma = sx, mb = 0.0, mc = 0.0, md = sy;
                if (rotDeg != 0.0) {
                    double rad = rotDeg * M_PI / 180.0;
                    double cs = cos(rad), sn = sin(rad);
                    ma = cs * sx; mb = sn * sx; mc = -sn * sy; md = cs * sy;
                }
                if (xfTop + 1 >= _xfCap) {
                    _xfCap *= 2;
                    _xfStack = (CremaXform *)realloc(_xfStack, (size_t)_xfCap * sizeof(CremaXform));
                }
                _xfStack[++xfTop] = (CremaXform){
                    xf.a * ma + xf.c * mb,
                    xf.b * ma + xf.d * mb,
                    xf.a * mc + xf.c * md,
                    xf.b * mc + xf.d * md,
                    xf.a * tx + xf.c * ty + xf.tx,
                    xf.b * tx + xf.d * ty + xf.ty,
                };
                w += 6;
                break;
            }
            case 13: { // OP_POP_TRANSFORM (1 word)
                if (xfTop > 0) xfTop--;
                w += 1;
                break;
            }
            case 14: { // OP_IME_INPUT (10 words)
                if (w + 10 > g_word_len) { w = g_word_len; break; }
                NSString *val = crema_str_at(i32[(w + 1) * 2]);
                NSString *ph  = crema_str_at(i32[(w + 1) * 2 + 1]);
                double bx = f64[w + 2], by = f64[w + 3], bw = f64[w + 4], bh = f64[w + 5];
                double padX = f64[w + 6], sz = f64[w + 7];
                int32_t styleBits = i32[(w + 8) * 2];
                uint32_t textCol = (uint32_t)i32[(w + 8) * 2 + 1]; if (textCol == 0) textCol = 0x111827FFu;
                uint32_t phCol   = (uint32_t)i32[(w + 9) * 2];     if (phCol == 0) phCol = 0x94A3B8FFu;
                uint32_t carCol  = (uint32_t)i32[(w + 9) * 2 + 1]; if (carCol == 0) carCol = textCol;
                int32_t famCode = (styleBits >> 16) & 0xFF;
                int32_t wtClass = styleBits & 0xFF;
                double ix = bx + padX;
                double iw = fmax(4.0, bw - padX * 2.0);
                double ty = by + bh * 0.5 + sz * 0.36;
                simd_float4 iclip = simd_make_float4(
                    (float)fmax(clip.x0, ix - 1.0), (float)fmax(clip.y0, by + 2.0),
                    (float)fmin(clip.x1, ix + iw + 1.0), (float)fmin(clip.y1, by + bh - 2.0));

                double prefixW = val.length > 0 ? [self measureTextWidth:val famCode:famCode sz:sz wtClass:wtClass] : 0.0;
                double scrollX = prefixW > (iw - 4.0) ? (prefixW - (iw - 4.0)) : 0.0;
                NSString *disp = val.length == 0 ? ph : val;
                uint32_t dCol = val.length == 0 ? phCol : textCol;
                if (disp.length > 0 && dCol != 0) {
                    double textX = val.length == 0 ? ix : ix - scrollX;
                    CremaXform idXf = {1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
                    [self emitTextRun:disp x:textX y:ty famCode:famCode wtClass:wtClass sz:sz
                            alignCode:0 rgbaCol:dCol dpr:fDpr xf:idXf clipV:iclip];
                }
                if (carCol != 0) {
                    float cr, cg, cb, ca;
                    unpack_rgba_f(carCol, &cr, &cg, &cb, &ca);
                    double ch = sz * 1.18;
                    double cy = by + (bh - ch) * 0.5;
                    CremaUberInst caret = {
                        simd_make_float4((float)(ix + prefixW - scrollX + 1.0), (float)cy, 1.6f, 0),
                        simd_make_float4(0, (float)ch, 1.6f, (float)ch),
                        simd_make_float4(cr, cg, cb, ca),
                        simd_make_float4(cr, cg, cb, ca),
                        simd_make_float4(0, 0, 0, 0),
                        simd_make_float4(0.8f, 0, 0, 0.0f),
                        iclip,
                        simd_make_float4(0, 0, 0, 0),
                    };
                    [self pushUberInst:caret imgTex:nil];
                }
                w += 10;
                break;
            }
            case 15: w += 1; break;
            case 16: { // OP_PUSH_CIRCLE_CLIP (4 words)
                if (w + 4 > g_word_len) { w = g_word_len; break; }
                double cx = f64[w + 1], cy = f64[w + 2], r = fmax(0.0, f64[w + 3]);
                if (clipTop + 1 >= _clipCap) {
                    _clipCap *= 2;
                    _clipStack = (CremaClip *)realloc(_clipStack, (size_t)_clipCap * sizeof(CremaClip));
                }
                if (_stencilClipLen + 1 > _stencilClipCap) {
                    _stencilClipCap *= 2;
                    _stencilClips = (CremaStencilClipEntry *)realloc(_stencilClips, (size_t)_stencilClipCap * sizeof(CremaStencilClipEntry));
                }
                CremaStencilClipEntry entry = { 1, cx, cy, r, xf, 0, 0, 0, 0, 0, 0, 0, 0, clipV.x, clipV.y, clipV.z, clipV.w };
                _stencilClips[_stencilClipLen++] = entry;
                _clipStack[++clipTop] = (CremaClip){clip.x0, clip.y0, clip.x1, clip.y1, 1};
                w += 4;
                break;
            }
            default: w = g_word_len; break;
        }
    }

    BOOL ok = NO;
    if (!_frameFailed) {
        ok = [self flushSubPassWithDrawable:drawable waitUntilDone:waitDone isFinal:YES];
    }
    _curTargetTex = nil;
    if (!_finalCommitted) {
        [self releaseFrameSlot:slot];
    }
    return ok;
}

@end

// ============================================================================
// Fast CoreText + CGContext Fallback Renderer (for no-Metal environments / --renderer=2d)
// ============================================================================

@interface CremaCTLineEntry : NSObject {
@public
    CTLineRef line;
    CGFloat width;
}
@end
@implementation CremaCTLineEntry
- (void)dealloc { if (line) CFRelease(line); }
@end

static CGColorRef crema_cached_cgcolor(uint32_t u, CGColorSpaceRef cs) {
    if (u == 0) return NULL;
    enum { kCap = 1024 };
    static uint32_t keys[kCap];
    static CGColorRef vals[kCap];
    uint32_t h = (u * 2654435761u) & (kCap - 1);
    for (uint32_t probe = 0; probe < 8; probe++) {
        uint32_t idx = (h + probe) & (kCap - 1);
        if (keys[idx] == u && vals[idx] != NULL) return vals[idx];
        if (vals[idx] == NULL) {
            float r, g, b, a;
            unpack_rgba_f(u, &r, &g, &b, &a);
            CGFloat comps[4] = {r, g, b, a};
            CGColorRef c = CGColorCreate(cs, comps);
            keys[idx] = u;
            vals[idx] = c;
            return c;
        }
    }
    // Evict slot h
    uint32_t idx = h;
    if (vals[idx]) CGColorRelease(vals[idx]);
    float r, g, b, a;
    unpack_rgba_f(u, &r, &g, &b, &a);
    CGFloat comps[4] = {r, g, b, a};
    CGColorRef c = CGColorCreate(cs, comps);
    keys[idx] = u;
    vals[idx] = c;
    return c;
}

static CGColorRef crema_retain_cgcolor(uint32_t u, CGColorSpaceRef cs) {
    CGColorRef c = crema_cached_cgcolor(u, cs);
    return c ? CGColorRetain(c) : NULL;
}

static CGColorRef crema_retain_cgcolor_rgba(uint32_t u, CGColorSpaceRef cs) {
    if (u == 0) {
        CGFloat comps[4] = {0.0, 0.0, 0.0, 0.0};
        return CGColorCreate(cs, comps);
    }
    return crema_retain_cgcolor(u, cs);
}

static CGImageRef crema_cached_cgimage(NSString *key) {
    if (key.length == 0) return NULL;
    static NSMutableDictionary<NSString *, id> *cache = nil;
    if (!cache) cache = [[NSMutableDictionary alloc] initWithCapacity:32];
    id hit = cache[key];
    if (hit) return (hit == [NSNull null]) ? NULL : (__bridge CGImageRef)hit;
    NSImage *img = [[NSImage alloc] initWithContentsOfFile:key];
    CGImageRef cgImg = img ? [img CGImageForProposedRect:NULL context:nil hints:nil] : NULL;
    if (cgImg) {
        cache[key] = (__bridge id)cgImg;
        return cgImg;
    }
    cache[key] = [NSNull null];
    return NULL;
}

static CremaCTLineEntry *crema_cached_ctline(NSString *txt, int32_t famCode, int32_t wtClass, double sz, uint32_t rgbaCol, CGColorSpaceRef cs) {
    static NSMutableDictionary<NSNumber *, NSMutableDictionary<NSString *, CremaCTLineEntry *> *> *cache = nil;
    static NSUInteger totalEntries = 0;
    if (!cache) cache = [[NSMutableDictionary alloc] initWithCapacity:64];
    if (totalEntries > 4096) {
        [cache removeAllObjects];
        totalEntries = 0;
    }
    uint32_t szKey = (uint32_t)llround(sz * 10.0);
    uint64_t k = (((uint64_t)(famCode & 7)) << 56) | (((uint64_t)(wtClass & 0xF)) << 52) | (((uint64_t)(szKey & 0xFFFF)) << 32) | (uint64_t)rgbaCol;
    NSNumber *keyObj = @(k);
    NSMutableDictionary<NSString *, CremaCTLineEntry *> *sub = cache[keyObj];
    if (!sub) {
        sub = [[NSMutableDictionary alloc] initWithCapacity:32];
        cache[keyObj] = sub;
    }
    CremaCTLineEntry *hit = sub[txt];
    if (hit) return hit;

    CTFontRef font = crema_ctfont(famCode, sz, wtClass);
    CGColorRef cgCol = crema_cached_cgcolor(rgbaCol ? rgbaCol : 0x000000FFu, cs);
    NSDictionary *attrs = @{
        (id)kCTFontAttributeName: (__bridge id)font,
        (id)kCTForegroundColorAttributeName: (__bridge id)cgCol,
    };
    NSAttributedString *as = [[NSAttributedString alloc] initWithString:txt attributes:attrs];
    CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)as);
    CremaCTLineEntry *e = [[CremaCTLineEntry alloc] init];
    e->line = line;
    e->width = (CGFloat)CTLineGetTypographicBounds(line, NULL, NULL, NULL);
    sub[txt] = e;
    totalEntries++;
    return e;
}

static void cg_add_round_rect(CGContextRef cg, CGRect r, CGFloat rad) {
    CGFloat maxR = fmin(r.size.width, r.size.height) * 0.5;
    CGFloat cr = fmax(0.0, fmin(rad, maxR));
    if (cr <= 0.1) {
        CGContextAddRect(cg, r);
    } else {
        CGPathRef path = CGPathCreateWithRoundedRect(r, cr, cr, NULL);
        CGContextAddPath(cg, path);
        CGPathRelease(path);
    }
}

static void crema_render_quartz2d(CGContextRef cg, CGFloat viewW, CGFloat viewH) {
    (void)viewW;
    if (!cg || !g_words_buf || g_word_len <= 0) return;

    const int32_t *i32 = (const int32_t *)g_words_buf;
    const double  *f64 = (const double  *)g_words_buf;
    static CGColorSpaceRef cs = NULL;
    if (!cs) cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    static double *ribLx = NULL, *ribLy = NULL, *ribRx = NULL, *ribRy = NULL;
    static int32_t ribCap = 0;

    int32_t w = 0;
    while (w < g_word_len) {
        int32_t op  = i32[w * 2];
        int32_t aux = i32[w * 2 + 1];
        switch (op) {
            case 1: { // OP_CLEAR_BG
                if (w + 3 > g_word_len) { w = g_word_len; break; }
                uint32_t c0 = (uint32_t)i32[(w + 1) * 2]; if (c0 == 0) c0 = 0xFFFFFFFFu;
                uint32_t c1 = (uint32_t)i32[(w + 1) * 2 + 1]; if (c1 == 0) c1 = c0;
                uint32_t c2 = (uint32_t)i32[(w + 2) * 2]; if (c2 == 0) c2 = c1;
                if (c0 == c1 && c1 == c2) {
                    CGColorRef gc0 = crema_retain_cgcolor(c0, cs);
                    CGContextSetFillColorWithColor(cg, gc0);
                    CGContextFillRect(cg, CGRectMake(0, 0, viewW, viewH));
                    if (gc0) CGColorRelease(gc0);
                } else {
                    CGColorRef gc0 = crema_retain_cgcolor(c0, cs);
                    CGColorRef gc1 = crema_retain_cgcolor(c1, cs);
                    CGColorRef gc2 = crema_retain_cgcolor(c2, cs);
                    CFTypeRef cols[3] = { gc0, gc1, gc2 };
                    CFArrayRef arr = CFArrayCreate(NULL, cols, 3, &kCFTypeArrayCallBacks);
                    CGFloat locs[3] = {0.0, 0.55, 1.0};
                    CGGradientRef grad = CGGradientCreateWithColors(cs, arr, locs);
                    CGContextDrawLinearGradient(cg, grad, CGPointMake(0, 0), CGPointMake(0, viewH), 0);
                    CGGradientRelease(grad);
                    CFRelease(arr);
                    if (gc0) CGColorRelease(gc0);
                    if (gc1) CGColorRelease(gc1);
                    if (gc2) CGColorRelease(gc2);
                }
                w += 3;
                break;
            }
            case 2: { // OP_RECT
                if (w + 11 > g_word_len) { w = g_word_len; break; }
                CGRect r = CGRectMake(f64[w + 1], f64[w + 2], f64[w + 3], f64[w + 4]);
                CGFloat rad = f64[w + 5];
                uint32_t cTopU = (uint32_t)i32[(w + 6) * 2];
                uint32_t cBotU = (uint32_t)i32[(w + 6) * 2 + 1];
                uint32_t cBdU  = (uint32_t)i32[(w + 7) * 2];
                uint32_t cShU  = (uint32_t)i32[(w + 7) * 2 + 1];
                CGFloat lw = f64[w + 8], shY = f64[w + 9], shBlur = f64[w + 10];
                if (r.size.width > 0 && r.size.height > 0) {
                    BOOL hasSh = (cShU != 0 && shBlur > 0.0);
                    if (hasSh) {
                        CGColorRef gSh = crema_retain_cgcolor(cShU, cs);
                        CGContextSaveGState(cg);
                        CGContextSetShadowWithColor(cg, CGSizeMake(0, -shY), shBlur, gSh);
                        if (gSh) CGColorRelease(gSh);
                    }
                    if (cTopU || cBotU) {
                        uint32_t u1 = cTopU ? cTopU : cBotU;
                        uint32_t u2 = cBotU ? cBotU : cTopU;
                        if (u1 == u2) {
                            CGColorRef g1 = crema_retain_cgcolor(u1, cs);
                            cg_add_round_rect(cg, r, rad);
                            CGContextSetFillColorWithColor(cg, g1);
                            CGContextFillPath(cg);
                            if (g1) CGColorRelease(g1);
                        } else {
                            CGContextSaveGState(cg);
                            cg_add_round_rect(cg, r, rad);
                            CGContextClip(cg);
                            CGColorRef g1 = crema_retain_cgcolor(u1, cs);
                            CGColorRef g2 = crema_retain_cgcolor(u2, cs);
                            CFTypeRef cols[2] = { g1, g2 };
                            CFArrayRef arr = CFArrayCreate(NULL, cols, 2, &kCFTypeArrayCallBacks);
                            CGFloat locs[2] = {0.0, 1.0};
                            CGGradientRef grad = CGGradientCreateWithColors(cs, arr, locs);
                            CGContextDrawLinearGradient(cg, grad, CGPointMake(r.origin.x, r.origin.y), CGPointMake(r.origin.x, CGRectGetMaxY(r)), 0);
                            CGGradientRelease(grad);
                            CFRelease(arr);
                            if (g1) CGColorRelease(g1);
                            if (g2) CGColorRelease(g2);
                            CGContextRestoreGState(cg);
                        }
                    }
                    if (hasSh) CGContextRestoreGState(cg);
                    if (cBdU && lw > 0.0) {
                        CGColorRef gBd = crema_retain_cgcolor(cBdU, cs);
                        cg_add_round_rect(cg, r, rad);
                        CGContextSetStrokeColorWithColor(cg, gBd);
                        CGContextSetLineWidth(cg, lw);
                        CGContextStrokePath(cg);
                        if (gBd) CGColorRelease(gBd);
                    }
                }
                w += 11;
                break;
            }
            case 3: { // OP_PROGRESS_BAR
                if (w + 10 > g_word_len) { w = g_word_len; break; }
                CGRect r = CGRectMake(f64[w + 1], f64[w + 2], f64[w + 3], f64[w + 4]);
                CGFloat rad = f64[w + 5], ratio = f64[w + 6], trail = f64[w + 7];
                uint32_t cStart = (uint32_t)i32[(w + 8) * 2];
                uint32_t cEnd   = (uint32_t)i32[(w + 8) * 2 + 1]; if (cEnd == 0) cEnd = cStart;
                uint32_t cTrail = (uint32_t)i32[(w + 9) * 2];
                uint32_t cTrack = (uint32_t)i32[(w + 9) * 2 + 1];
                if (cTrack) {
                    CGColorRef gTrk = crema_retain_cgcolor(cTrack, cs);
                    cg_add_round_rect(cg, r, rad);
                    CGContextSetFillColorWithColor(cg, gTrk);
                    CGContextFillPath(cg);
                    if (gTrk) CGColorRelease(gTrk);
                }
                if (cTrail && trail > ratio + 0.004) {
                    CGColorRef gTrl = crema_retain_cgcolor(cTrail, cs);
                    cg_add_round_rect(cg, CGRectMake(r.origin.x, r.origin.y, r.size.width * trail, r.size.height), rad);
                    CGContextSetFillColorWithColor(cg, gTrl);
                    CGContextFillPath(cg);
                    if (gTrl) CGColorRelease(gTrl);
                }
                if (cStart && ratio > 0.003) {
                    CGFloat fw = fmax(r.size.height, r.size.width * ratio);
                    CGRect fr = CGRectMake(r.origin.x, r.origin.y, fw, r.size.height);
                    if (cStart == cEnd) {
                        CGColorRef gS = crema_retain_cgcolor(cStart, cs);
                        cg_add_round_rect(cg, fr, rad);
                        CGContextSetFillColorWithColor(cg, gS);
                        CGContextFillPath(cg);
                        if (gS) CGColorRelease(gS);
                    } else {
                        CGContextSaveGState(cg);
                        cg_add_round_rect(cg, fr, rad);
                        CGContextClip(cg);
                        CGColorRef gS = crema_retain_cgcolor(cStart, cs);
                        CGColorRef gE = crema_retain_cgcolor(cEnd, cs);
                        CFTypeRef cols[2] = { gS, gE };
                        CFArrayRef arr = CFArrayCreate(NULL, cols, 2, &kCFTypeArrayCallBacks);
                        CGFloat locs[2] = {0.0, 1.0};
                        CGGradientRef grad = CGGradientCreateWithColors(cs, arr, locs);
                        CGContextDrawLinearGradient(cg, grad, CGPointMake(fr.origin.x, fr.origin.y), CGPointMake(CGRectGetMaxX(fr), fr.origin.y), 0);
                        CGGradientRelease(grad);
                        CFRelease(arr);
                        if (gS) CGColorRelease(gS);
                        if (gE) CGColorRelease(gE);
                        CGContextRestoreGState(cg);
                    }
                }
                w += 10;
                break;
            }
            case 4: { // OP_ELLIPSE
                if (w + 7 > g_word_len) { w = g_word_len; break; }
                CGRect er = CGRectMake(f64[w + 1] - f64[w + 3], f64[w + 2] - f64[w + 4], f64[w + 3] * 2.0, f64[w + 4] * 2.0);
                uint32_t cFill = (uint32_t)i32[(w + 5) * 2];
                uint32_t cStrk = (uint32_t)i32[(w + 5) * 2 + 1];
                if (cFill) { CGColorRef gf = crema_retain_cgcolor(cFill, cs); CGContextSetFillColorWithColor(cg, gf); CGContextFillEllipseInRect(cg, er); if (gf) CGColorRelease(gf); }
                if (cStrk && f64[w + 6] > 0) { CGColorRef gs = crema_retain_cgcolor(cStrk, cs); CGContextSetStrokeColorWithColor(cg, gs); CGContextSetLineWidth(cg, f64[w + 6]); CGContextStrokeEllipseInRect(cg, er); if (gs) CGColorRelease(gs); }
                w += 7;
                break;
            }
            case 5: { // OP_LINE
                if (w + 7 > g_word_len) { w = g_word_len; break; }
                uint32_t col = (uint32_t)i32[(w + 6) * 2];
                if (col && f64[w + 5] > 0) {
                    CGColorRef gc = crema_retain_cgcolor(col, cs);
                    CGContextSaveGState(cg);
                    CGContextSetStrokeColorWithColor(cg, gc);
                    CGContextSetLineWidth(cg, f64[w + 5]);
                    CGContextSetLineCap(cg, kCGLineCapRound);
                    if ((aux & 1) != 0) { CGFloat dash[2] = {5.0, 5.0}; CGContextSetLineDash(cg, 0, dash, 2); }
                    CGContextMoveToPoint(cg, f64[w + 1], f64[w + 2]);
                    CGContextAddLineToPoint(cg, f64[w + 3], f64[w + 4]);
                    CGContextStrokePath(cg);
                    CGContextRestoreGState(cg);
                    if (gc) CGColorRelease(gc);
                }
                w += 7;
                break;
            }
            case 6: { // OP_POLYGON
                int32_t nPts = aux;
                if (nPts < 0 || w + 3 > g_word_len || (int64_t)nPts * 2 > (int64_t)(g_word_len - w - 3)) { w = g_word_len; break; }
                uint32_t cFill = (uint32_t)i32[(w + 1) * 2];
                uint32_t cStrk = (uint32_t)i32[(w + 1) * 2 + 1];
                CGFloat lw = f64[w + 2];
                if (nPts >= 2) {
                    CGContextBeginPath(cg);
                    CGContextMoveToPoint(cg, f64[w + 3], f64[w + 4]);
                    for (int32_t i = 1; i < nPts; i++) CGContextAddLineToPoint(cg, f64[w + 3 + i * 2], f64[w + 4 + i * 2]);
                    CGContextClosePath(cg);
                    if (cFill && cStrk && lw > 0) {
                        CGColorRef gf = crema_retain_cgcolor(cFill, cs);
                        CGColorRef gs = crema_retain_cgcolor(cStrk, cs);
                        CGContextSetFillColorWithColor(cg, gf);
                        CGContextSetStrokeColorWithColor(cg, gs);
                        CGContextSetLineWidth(cg, lw);
                        CGContextDrawPath(cg, kCGPathFillStroke);
                        if (gf) CGColorRelease(gf);
                        if (gs) CGColorRelease(gs);
                    } else if (cFill) {
                        CGColorRef gf = crema_retain_cgcolor(cFill, cs);
                        CGContextSetFillColorWithColor(cg, gf);
                        CGContextFillPath(cg);
                        if (gf) CGColorRelease(gf);
                    } else if (cStrk && lw > 0) {
                        CGColorRef gs = crema_retain_cgcolor(cStrk, cs);
                        CGContextSetStrokeColorWithColor(cg, gs);
                        CGContextSetLineWidth(cg, lw);
                        CGContextStrokePath(cg);
                        if (gs) CGColorRelease(gs);
                    }
                }
                w += 3 + nPts * 2;
                break;
            }
            case 7: { // OP_RIBBON — single-pass tangent/normal compute
                int32_t nPts = aux;
                if (nPts < 0 || w + 3 > g_word_len || (int64_t)nPts * 3 > (int64_t)(g_word_len - w - 3)) { w = g_word_len; break; }
                uint32_t baseCol = (uint32_t)i32[(w + 1) * 2];
                CGFloat baseAl = f64[w + 2];
                if (nPts >= 2 && baseCol && baseAl > 0.001) {
                    if (nPts > ribCap) {
                        ribCap = nPts * 2 + 32;
                        ribLx = (double *)realloc(ribLx, (size_t)ribCap * sizeof(double));
                        ribLy = (double *)realloc(ribLy, (size_t)ribCap * sizeof(double));
                        ribRx = (double *)realloc(ribRx, (size_t)ribCap * sizeof(double));
                        ribRy = (double *)realloc(ribRy, (size_t)ribCap * sizeof(double));
                    }
                    double invNm1 = 1.0 / (double)(nPts - 1);
                    for (int32_t i = 0; i < nPts; i++) {
                        int32_t prev = w + 3 + (i > 0 ? i - 1 : 0) * 3;
                        int32_t curr = w + 3 + i * 3;
                        int32_t next = w + 3 + (i + 1 < nPts ? i + 1 : nPts - 1) * 3;
                        double tx = f64[next] - f64[prev], ty = f64[next + 1] - f64[prev + 1];
                        double len = hypot(tx, ty); if (len < 1e-6) len = 1.0;
                        double nx = -ty / len, ny = tx / len;
                        double taper = 0.18 + 0.82 * ((double)i * invNm1);
                        double hw = fmax(0.4, f64[curr + 2] * 0.5 * taper);
                        ribLx[i] = f64[curr] + nx * hw; ribLy[i] = f64[curr + 1] + ny * hw;
                        ribRx[i] = f64[curr] - nx * hw; ribRy[i] = f64[curr + 1] - ny * hw;
                    }
                    CGContextSaveGState(cg);
                    CGContextBeginPath(cg);
                    CGContextMoveToPoint(cg, ribLx[0], ribLy[0]);
                    for (int32_t i = 1; i < nPts; i++) CGContextAddLineToPoint(cg, ribLx[i], ribLy[i]);
                    for (int32_t i = nPts - 1; i >= 0; i--) CGContextAddLineToPoint(cg, ribRx[i], ribRy[i]);
                    CGContextClosePath(cg);
                    CGContextClip(cg);
                    float r, g, b, ca;
                    unpack_rgba_f(baseCol, &r, &g, &b, &ca);
                    uint32_t a0u = (uint32_t)fmin(255.0, fmax(0.0, round(ca * baseAl * 0.08 * 255.0)));
                    uint32_t a1u = (uint32_t)fmin(255.0, fmax(0.0, round(ca * baseAl * 255.0)));
                    uint32_t c0 = (baseCol & 0xFFFFFF00u) | a0u;
                    uint32_t c1 = (baseCol & 0xFFFFFF00u) | a1u;
                    CGColorRef g0 = crema_retain_cgcolor_rgba(c0, cs);
                    CGColorRef g1 = crema_retain_cgcolor_rgba(c1, cs);
                    CFTypeRef cols[2] = { g0, g1 };
                    CFArrayRef arr = CFArrayCreate(NULL, cols, 2, &kCFTypeArrayCallBacks);
                    CGFloat locs[2] = {0.0, 1.0};
                    CGGradientRef grad = CGGradientCreateWithColors(cs, arr, locs);
                    int32_t pStart = w + 3, pEnd = w + 3 + (nPts - 1) * 3;
                    CGContextDrawLinearGradient(cg, grad, CGPointMake(f64[pStart], f64[pStart + 1]), CGPointMake(f64[pEnd], f64[pEnd + 1]), 0);
                    CGGradientRelease(grad);
                    CFRelease(arr);
                    if (g0) CGColorRelease(g0);
                    if (g1) CGColorRelease(g1);
                    CGContextRestoreGState(cg);
                }
                w += 3 + nPts * 3;
                break;
            }
            case 8: { // OP_TEXT — cached CTLineRef
                if (w + 5 > g_word_len) { w = g_word_len; break; }
                NSString *txt = crema_str_at(aux);
                if (txt.length > 0) {
                    CGFloat x = f64[w + 1], y = f64[w + 2], sz = f64[w + 3];
                    int32_t styleBits = i32[(w + 4) * 2];
                    uint32_t col = (uint32_t)i32[(w + 4) * 2 + 1];
                    int32_t famCode = (styleBits >> 16) & 0xFF;
                    int32_t alignCode = (styleBits >> 8) & 0xFF;
                    int32_t wtClass = styleBits & 0xFF;
                    CremaCTLineEntry *e = crema_cached_ctline(txt, famCode, wtClass, sz, col, cs);
                    CGFloat drawX = alignCode == 1 ? (x - e->width * 0.5) : (alignCode == 2 ? (x - e->width) : x);
                    CGContextSetTextMatrix(cg, CGAffineTransformMakeScale(1.0, -1.0));
                    CGContextSetTextPosition(cg, drawX, y);
                    CTLineDraw(e->line, cg);
                }
                w += 5;
                break;
            }
            case 9: { // OP_IMAGE — local asset CGImageRef with rounded clip + placeholder fallback
                if (w + 7 > g_word_len) { w = g_word_len; break; }
                NSString *key = crema_str_at(aux);
                CGRect r = CGRectMake(f64[w + 1], f64[w + 2], f64[w + 3], f64[w + 4]);
                CGFloat rad = f64[w + 5], al = f64[w + 6];
                if (r.size.width > 0 && r.size.height > 0 && al > 0.001) {
                    CGContextSaveGState(cg);
                    CGContextSetAlpha(cg, al);
                    cg_add_round_rect(cg, r, rad);
                    CGContextClip(cg);
                    CGImageRef cgImg = crema_cached_cgimage(key);
                    if (cgImg) {
                        // Flip vertically inside flipped Cocoa context so image draws upright
                        CGContextTranslateCTM(cg, r.origin.x, r.origin.y + r.size.height);
                        CGContextScaleCTM(cg, 1.0, -1.0);
                        CGContextDrawImage(cg, CGRectMake(0, 0, r.size.width, r.size.height), cgImg);
                    } else {
                        CGColorRef ph = crema_retain_cgcolor(0x80808024u, cs);
                        CGContextSetFillColorWithColor(cg, ph);
                        CGContextFillRect(cg, r);
                        if (ph) CGColorRelease(ph);
                    }
                    CGContextRestoreGState(cg);
                }
                w += 7;
                break;
            }
            case 10: { // OP_PUSH_CLIP
                if (w + 5 > g_word_len) { w = g_word_len; break; }
                CGContextSaveGState(cg);
                CGContextClipToRect(cg, CGRectMake(f64[w + 1], f64[w + 2], f64[w + 3], f64[w + 4]));
                w += 5;
                break;
            }
            case 11: { CGContextRestoreGState(cg); w += 1; break; }
            case 12: { // OP_PUSH_TRANSFORM
                if (w + 6 > g_word_len) { w = g_word_len; break; }
                CGContextSaveGState(cg);
                CGContextTranslateCTM(cg, f64[w + 1], f64[w + 2]);
                if (f64[w + 5] != 0.0) CGContextRotateCTM(cg, f64[w + 5] * M_PI / 180.0);
                CGContextScaleCTM(cg, f64[w + 3], f64[w + 4]);
                w += 6;
                break;
            }
            case 13: { CGContextRestoreGState(cg); w += 1; break; }
            case 14: { // OP_IME_INPUT (10 words)
                if (w + 10 > g_word_len) { w = g_word_len; break; }
                NSString *val = crema_str_at(i32[(w + 1) * 2]);
                NSString *ph  = crema_str_at(i32[(w + 1) * 2 + 1]);
                CGFloat bx = f64[w + 2], by = f64[w + 3], bw = f64[w + 4], bh = f64[w + 5];
                CGFloat padX = f64[w + 6], sz = f64[w + 7];
                int32_t styleBits = i32[(w + 8) * 2];
                uint32_t textCol = (uint32_t)i32[(w + 8) * 2 + 1]; if (textCol == 0) textCol = 0x111827FFu;
                uint32_t phCol   = (uint32_t)i32[(w + 9) * 2];     if (phCol == 0) phCol = 0x94A3B8FFu;
                uint32_t carCol  = (uint32_t)i32[(w + 9) * 2 + 1]; if (carCol == 0) carCol = textCol;
                int32_t famCode = (styleBits >> 16) & 0xFF;
                int32_t wtClass = styleBits & 0xFF;
                CGFloat ix = bx + padX;
                CGFloat iw = fmax(4.0, bw - padX * 2.0);
                CGFloat ty = by + bh * 0.5 + sz * 0.36;
                CGContextSaveGState(cg);
                CGContextClipToRect(cg, CGRectMake(ix - 1.0, by + 2.0, iw + 2.0, bh - 4.0));
                CGFloat prefixW = 0.0;
                CremaCTLineEntry *valLine = nil;
                if (val.length > 0) {
                    valLine = crema_cached_ctline(val, famCode, wtClass, sz, textCol, cs);
                    prefixW = valLine->width;
                }
                CGFloat scrollX = prefixW > (iw - 4.0) ? (prefixW - (iw - 4.0)) : 0.0;
                CGContextSetTextMatrix(cg, CGAffineTransformMakeScale(1.0, -1.0));
                if (val.length == 0 && ph.length > 0) {
                    CremaCTLineEntry *phLine = crema_cached_ctline(ph, famCode, wtClass, sz, phCol, cs);
                    CGContextSetTextPosition(cg, ix, ty);
                    CTLineDraw(phLine->line, cg);
                } else if (valLine) {
                    CGContextSetTextPosition(cg, ix - scrollX, ty);
                    CTLineDraw(valLine->line, cg);
                }
                CGColorRef gCar = crema_retain_cgcolor(carCol, cs);
                CGContextSetFillColorWithColor(cg, gCar);
                CGContextFillRect(cg, CGRectMake(ix + prefixW - scrollX + 1.0, by + (bh - sz * 1.18) * 0.5, 1.6, sz * 1.18));
                if (gCar) CGColorRelease(gCar);
                CGContextRestoreGState(cg);
                w += 10;
                break;
            }
            case 15: w += 1; break;
            case 16: { // OP_PUSH_CIRCLE_CLIP
                if (w + 4 > g_word_len) { w = g_word_len; break; }
                CGFloat cx = f64[w + 1], cy = f64[w + 2], r = f64[w + 3];
                CGContextSaveGState(cg);
                CGContextBeginPath(cg);
                CGContextAddEllipseInRect(cg, CGRectMake(cx - r, cy - r, r * 2.0, r * 2.0));
                CGContextClip(cg);
                w += 4;
                break;
            }
            default: w = g_word_len; break;
        }
    }
}

// ============================================================================
// Cocoa View (CAMetalLayer GPU Primary + Quartz2D Fallback)
// ============================================================================

@interface CremaCanvasView : NSView <CALayerDelegate> {
    BOOL _dragging;
    BOOL _dragMoved;
    NSPoint _startPt;
    NSPoint _lastPt;
    CremaMetalRenderer *_metal;
    CAMetalLayer *_metalLayer;
}
- (void)renderMetalFrame;
@end

@implementation CremaCanvasView

- (instancetype)initWithFrame:(NSRect)frameRect {
    self = [super initWithFrame:frameRect];
    if (self) {
        if (!g_force_2d) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev) {
                _metal = [[CremaMetalRenderer alloc] initWithDevice:dev];
            }
        }
        if (_metal) {
            self.wantsLayer = YES;
            _metalLayer = [CAMetalLayer layer];
            _metalLayer.device = _metal.device;
            _metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            _metalLayer.framebufferOnly = YES;
            _metalLayer.contentsScale = NSScreen.mainScreen ? NSScreen.mainScreen.backingScaleFactor : 2.0;
            _metalLayer.delegate = self;
            self.layer = _metalLayer;
        }
    }
    return self;
}

- (BOOL)isFlipped { return YES; }
- (BOOL)acceptsFirstResponder { return YES; }

- (void)setFrameSize:(NSSize)newSize {
    [super setFrameSize:newSize];
    if (_metalLayer) {
        CGFloat scale = self.window ? self.window.backingScaleFactor : (NSScreen.mainScreen ? NSScreen.mainScreen.backingScaleFactor : 2.0);
        _metalLayer.contentsScale = scale;
        _metalLayer.drawableSize = CGSizeMake(fmax(1.0, round(newSize.width * scale)), fmax(1.0, round(newSize.height * scale)));
    }
}

- (void)viewDidChangeBackingProperties {
    [super viewDidChangeBackingProperties];
    if (_metalLayer) {
        CGFloat scale = self.window ? self.window.backingScaleFactor : 2.0;
        _metalLayer.contentsScale = scale;
        NSSize sz = self.bounds.size;
        _metalLayer.drawableSize = CGSizeMake(fmax(1.0, round(sz.width * scale)), fmax(1.0, round(sz.height * scale)));
    }
}

- (void)displayLayer:(CALayer *)layer {
    (void)layer;
    [self renderMetalFrame];
}

- (void)renderMetalFrame {
    if (!_metal || !_metalLayer || !g_words_buf || g_word_len <= 0) return;
    @autoreleasepool {
        CGFloat scale = self.window ? self.window.backingScaleFactor : (_metalLayer.contentsScale > 0 ? _metalLayer.contentsScale : 2.0);
        NSSize sz = self.bounds.size;
        CGSize want = CGSizeMake(fmax(1.0, round(sz.width * scale)), fmax(1.0, round(sz.height * scale)));
        if (_metalLayer.drawableSize.width != want.width || _metalLayer.drawableSize.height != want.height) {
            _metalLayer.drawableSize = want;
        }
        id<CAMetalDrawable> drawable = [_metalLayer nextDrawable];
        if (!drawable) return;
        [_metal renderToTexture:drawable.texture
                   logicalWidth:sz.width
                  logicalHeight:sz.height
                            dpr:scale
                       drawable:drawable
                  waitUntilDone:NO];
    }
}

- (void)setNeedsDisplay:(BOOL)needsDisplay {
    [super setNeedsDisplay:needsDisplay];
    if (needsDisplay && _metalLayer) {
        [_metalLayer setNeedsDisplay];
    }
}

- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    for (NSTrackingArea *ta in self.trackingAreas) [self removeTrackingArea:ta];
    NSTrackingArea *area = [[NSTrackingArea alloc]
        initWithRect:self.bounds
             options:(NSTrackingMouseMoved | NSTrackingActiveInKeyWindow | NSTrackingInVisibleRect)
               owner:self
            userInfo:nil];
    [self addTrackingArea:area];
}

- (NSPoint)localPt:(NSEvent *)ev {
    return [self convertPoint:ev.locationInWindow fromView:nil];
}

- (void)mouseMoved:(NSEvent *)ev {
    NSPoint p = [self localPt:ev];
    crema_pointer_move(p.x, p.y, NULL);
}

- (void)mouseDown:(NSEvent *)ev {
    NSPoint p = [self localPt:ev];
    _dragging = YES;
    _dragMoved = NO;
    _startPt = p;
    _lastPt = p;
}

- (void)mouseDragged:(NSEvent *)ev {
    if (!_dragging) return;
    NSPoint p = [self localPt:ev];
    if (!_dragMoved && hypot(p.x - _startPt.x, p.y - _startPt.y) > 8.0) {
        _dragMoved = YES;
    }
    if (_dragMoved) {
        double dx = p.x - _lastPt.x;
        double dy = p.y - _lastPt.y;
        _lastPt = p;
        crema_pointer_drag(_startPt.x, _startPt.y, p.x, p.y, dx, dy, NULL);
    }
}

- (void)mouseUp:(NSEvent *)ev {
    BOOL wasTap = _dragging && !_dragMoved;
    _dragging = NO;
    _dragMoved = NO;
    if (wasTap) {
        NSPoint p = [self localPt:ev];
        crema_pointer_click(p.x, p.y, NULL);
    }
}

- (void)scrollWheel:(NSEvent *)ev {
    NSPoint p = [self localPt:ev];
    double dy = ev.hasPreciseScrollingDeltas ? -ev.scrollingDeltaY : -ev.scrollingDeltaY * 12.0;
    crema_scroll_wheel(p.x, p.y, dy, NULL);
}

- (void)keyDown:(NSEvent *)ev {
    NSString *chars = ev.charactersIgnoringModifiers;
    if (chars.length > 0) {
        NSData *utf8 = [chars dataUsingEncoding:NSUTF8StringEncoding];
        if (utf8 && utf8.length > 0) {
            crema_key_down(sdr_dup_bytes((const char *)utf8.bytes, utf8.length), NULL);
        }
    }
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    if (_metal) {
        [self renderMetalFrame];
        return;
    }
    CGContextRef cg = [[NSGraphicsContext currentContext] CGContext];
    crema_render_quartz2d(cg, self.bounds.size.width, self.bounds.size.height);
}

@end

// ============================================================================
// Native Entrypoint (Interactive Window + `--headless-smoke` + `--bench`)
// ============================================================================

int main(int argc, const char *argv[]) {
    uint64_t stack_anchor = 0;
    gc_init_with_stack(131072, &stack_anchor);
    gc_enable_generational();
    __sidra_crema_boot();

    BOOL headlessSmoke = NO;
    BOOL runBench = NO;
    const char *dumpPngPath = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--headless-smoke") == 0) headlessSmoke = YES;
        else if (strcmp(argv[i], "--bench") == 0) runBench = YES;
        else if (strcmp(argv[i], "--renderer=2d") == 0) g_force_2d = YES;
        else if (strncmp(argv[i], "--dump-png=", 11) == 0) dumpPngPath = argv[i] + 11;
    }

    if (headlessSmoke || runBench || dumpPngPath) {
        @autoreleasepool {
            crema_init(1280.0, 800.0, NULL);
            crema_step_frame(16.6, 1280.0, 800.0, NULL);
            crema_pointer_move(200.0, 180.0, NULL);
            crema_pointer_click(200.0, 180.0, NULL);
            crema_step_frame(16.6, 1280.0, 800.0, NULL);
            if (g_present_calls < 2 || g_word_len <= 10 || g_strs.count == 0) {
                fprintf(stderr, "Headless smoke check failed: presents=%d words=%d strs=%lu\n",
                        g_present_calls, g_word_len, (unsigned long)g_strs.count);
                return 1;
            }

            // Exercise Metal GPU offscreen render if a Metal device is present (or Quartz2D offscreen fallback)
            const char *backendName = "CoreText/Quartz2D";
            id<MTLDevice> dev = g_force_2d ? nil : MTLCreateSystemDefaultDevice();
            CremaMetalRenderer *metal = dev ? [[CremaMetalRenderer alloc] initWithDevice:dev] : nil;
            id<MTLTexture> offTex = nil;
            if (metal) {
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                              width:2560 height:1600 mipmapped:NO];
                td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                td.storageMode = dumpPngPath ? MTLStorageModeShared : MTLStorageModePrivate;
                offTex = [dev newTextureWithDescriptor:td];
                if (![metal renderToTexture:offTex logicalWidth:1280.0 logicalHeight:800.0 dpr:2.0 drawable:nil waitUntilDone:YES]) {
                    fprintf(stderr, "Headless Metal offscreen render failed\n");
                    return 1;
                }
                backendName = "Metal+CoreText";
                if (dumpPngPath) {
                    size_t rw = 2560, rh = 1600;
                    uint8_t *buf = (uint8_t *)malloc(rw * rh * 4);
                    if (!buf) { fprintf(stderr, "Failed to allocate PNG readback buffer\n"); return 1; }
                    [offTex getBytes:buf bytesPerRow:rw * 4 fromRegion:MTLRegionMake2D(0, 0, rw, rh) mipmapLevel:0];
                    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                    CGContextRef bm = CGBitmapContextCreate(buf, rw, rh, 8, rw * 4, cs,
                        (CGBitmapInfo)kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
                    CGImageRef img = bm ? CGBitmapContextCreateImage(bm) : NULL;
                    NSBitmapImageRep *rep = img ? [[NSBitmapImageRep alloc] initWithCGImage:img] : nil;
                    NSData *png = rep ? [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] : nil;
                    NSString *outPath = [NSString stringWithUTF8String:dumpPngPath];
                    BOOL wrote = (png && outPath) ? [png writeToFile:outPath atomically:YES] : NO;
                    if (img) CGImageRelease(img);
                    if (bm) CGContextRelease(bm);
                    CGColorSpaceRelease(cs);
                    free(buf);
                    if (!wrote) {
                        fprintf(stderr, "Failed to write PNG to %s\n", dumpPngPath);
                        return 1;
                    }
                }
            } else {
                CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                CGContextRef bm = CGBitmapContextCreate(NULL, 1280, 800, 8, 1280 * 4, cs,
                    (CGBitmapInfo)kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
                CGContextTranslateCTM(bm, 0, 800);
                CGContextScaleCTM(bm, 1.0, -1.0);
                crema_render_quartz2d(bm, 1280.0, 800.0);
                if (dumpPngPath) {
                    CGImageRef img = CGBitmapContextCreateImage(bm);
                    NSBitmapImageRep *rep = img ? [[NSBitmapImageRep alloc] initWithCGImage:img] : nil;
                    NSData *png = rep ? [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] : nil;
                    NSString *outPath = [NSString stringWithUTF8String:dumpPngPath];
                    BOOL wrote = (png && outPath) ? [png writeToFile:outPath atomically:YES] : NO;
                    if (img) CGImageRelease(img);
                    if (!wrote) {
                        CGContextRelease(bm);
                        CGColorSpaceRelease(cs);
                        fprintf(stderr, "Failed to write PNG to %s\n", dumpPngPath);
                        return 1;
                    }
                }
                CGContextRelease(bm);
                CGColorSpaceRelease(cs);
            }

            if (runBench) {
                const int N = 300;
                for (int i = 0; i < 30; i++) crema_step_frame(16.6, 1280.0, 800.0, NULL);
                CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
                for (int i = 0; i < N; i++) {
                    crema_step_frame(16.6, 1280.0, 800.0, NULL);
                }
                CFAbsoluteTime tCore = CFAbsoluteTimeGetCurrent();

                if (metal && offTex) {
                    for (int i = 0; i < 10; i++) {
                        [metal renderToTexture:offTex logicalWidth:1280.0 logicalHeight:800.0 dpr:2.0 drawable:nil waitUntilDone:YES];
                    }
                    CFAbsoluteTime tR0 = CFAbsoluteTimeGetCurrent();
                    for (int i = 0; i < N; i++) {
                        crema_step_frame(16.6, 1280.0, 800.0, NULL);
                        [metal renderToTexture:offTex logicalWidth:1280.0 logicalHeight:800.0 dpr:2.0 drawable:nil waitUntilDone:YES];
                    }
                    CFAbsoluteTime tR1 = CFAbsoluteTimeGetCurrent();
                    printf("Bench [native %s]: core=%.4f ms/f, core+gpu=%.4f ms/f (%.0f fps), steady_sc=%d\n",
                           backendName, ((tCore - t0) * 1000.0) / N, ((tR1 - tR0) * 1000.0) / N,
                           N / (tR1 - tR0), g_last_str_count);
                } else {
                    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                    CGContextRef bm = CGBitmapContextCreate(NULL, 1280, 800, 8, 1280 * 4, cs,
                        (CGBitmapInfo)kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
                    CGContextTranslateCTM(bm, 0, 800);
                    CGContextScaleCTM(bm, 1.0, -1.0);
                    CFAbsoluteTime tR0 = CFAbsoluteTimeGetCurrent();
                    for (int i = 0; i < N; i++) {
                        crema_step_frame(16.6, 1280.0, 800.0, NULL);
                        crema_render_quartz2d(bm, 1280.0, 800.0);
                    }
                    CFAbsoluteTime tR1 = CFAbsoluteTimeGetCurrent();
                    CGContextRelease(bm);
                    CGColorSpaceRelease(cs);
                    printf("Bench [native %s]: core=%.4f ms/f, core+cpu=%.4f ms/f (%.0f fps), steady_sc=%d\n",
                           backendName, ((tCore - t0) * 1000.0) / N, ((tR1 - tR0) * 1000.0) / N,
                           N / (tR1 - tR0), g_last_str_count);
                }
                return 0;
            }

            printf("✓ Crema native macOS %s host smoke passed (presents=%d, words=%d, strs=%lu, last_sc=%d)\n",
                   backendName, g_present_calls, g_word_len, (unsigned long)g_strs.count, g_last_str_count);
            return 0;
        }
    }

    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSRect initRect = NSMakeRect(0, 0, 1280, 800);
        NSWindow *win = [[NSWindow alloc]
            initWithContentRect:initRect
                      styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable)
                        backing:NSBackingStoreBuffered
                          defer:NO];
        [win setTitle:@"Crema — Pure Sidra Native UI & 2D Stage"];
        [win center];

        CremaCanvasView *view = [[CremaCanvasView alloc] initWithFrame:initRect];
        [view setAutoresizingMask:(NSViewWidthSizable | NSViewHeightSizable)];
        win.contentView = view;
        g_active_view = view;

        crema_init(1280.0, 800.0, NULL);
        crema_step_frame(16.6, 1280.0, 800.0, NULL);

        [win makeKeyAndOrderFront:nil];
        [win makeFirstResponder:view];
        [app activate];

        __block CFAbsoluteTime lastTime = CFAbsoluteTimeGetCurrent();
        [NSTimer scheduledTimerWithTimeInterval:(1.0 / 60.0) repeats:YES block:^(NSTimer * _Nonnull timer) {
            (void)timer;
            if (!win.isVisible) { [app terminate:nil]; return; }
            CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
            double dtMs = fmin(100.0, fmax(1.0, (now - lastTime) * 1000.0));
            lastTime = now;
            NSSize sz = view.bounds.size;
            crema_step_frame(dtMs, sz.width, sz.height, NULL);
        }];

        [app run];
    }
    return 0;
}
