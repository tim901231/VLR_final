"""Headless stylised 3D renderer for Overcooked-AI states (moderngl + EGL).

Game logic stays on the grid; this module only draws it, with optional smooth
interpolation between two consecutive grid states.

    r = Renderer3D(mdp, width=128, height=128)
    img = r.render(state)                          # (H, W, 3) uint8
    img = r.render(state, prev_state, alpha=0.5)   # halfway between ticks
    img = r.render(state, hud={"score": 40, "time_left": 87})  # with HUD

Pipeline: shadow map -> geometry pass (colour + normal + depth, rendered at
`ss`x supersampling) -> post pass (SSAO, toon outlines, grading, vignette,
downsample). Geometry is procedural and drawn with instancing: one draw call
per mesh type per pass.
"""

import math
import os

import moderngl
import numpy as np

_SHARED_CTX = {}  # pid -> (device, moderngl context)
_MESA_EGL_VENDOR = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"


def _cpu_context():
    """Mesa llvmpipe (pure software) EGL context. Must be the first EGL use in
    the process: glvnd picks the vendor library when libEGL is first loaded."""
    os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", _MESA_EGL_VENDOR)
    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    for idx in range(8):
        try:
            ctx = moderngl.create_standalone_context(backend="egl", device_index=idx)
        except Exception as e:  # noqa: BLE001  (unusable device / index past the end)
            if "found" in str(e):
                break
            continue
        if "llvmpipe" in ctx.info["GL_RENDERER"]:
            return ctx
        ctx.release()
    raise RuntimeError("no llvmpipe EGL device found (is Mesa installed?)")


def shared_context(device=None):
    """One headless EGL context per process, shared by all renderers in it.

    device: "gpu" (default EGL device, e.g. NVIDIA) or "cpu" (Mesa llvmpipe
    software rendering). Defaults to $OVERCOOKED_RENDER_DEVICE or "gpu".

    moderngl does not switch the current GL context per call, so several
    renderers with their own contexts in one process would write into each
    other's buffers. Keyed by pid so a forked child creates a fresh context
    instead of reusing the parent's (EGL contexts do not survive fork)."""
    device = device or os.environ.get("OVERCOOKED_RENDER_DEVICE", "gpu")
    assert device in ("gpu", "cpu"), device
    pid = os.getpid()
    if pid not in _SHARED_CTX:
        ctx = _cpu_context() if device == "cpu" else moderngl.create_standalone_context(backend="egl")
        _SHARED_CTX[pid] = (device, ctx)
    have, ctx = _SHARED_CTX[pid]
    if have != device:
        raise RuntimeError(f"this process already renders on {have!r}; one device per process")
    return ctx

# ==========================================================================
# Procedural meshes: float32 arrays of (pos.xyz, normal.xyz), unit-sized.
# ==========================================================================


def _box_mesh():
    v = []
    for n, u, w in (((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
                    ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (0, 0, -1), (1, 0, 0)),
                    ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))):
        n, u, w = map(np.array, (n, u, w))
        c = n * 0.5
        q = [c - u / 2 - w / 2, c + u / 2 - w / 2, c + u / 2 + w / 2, c - u / 2 + w / 2]
        for i in (0, 1, 2, 0, 2, 3):
            v.append(np.concatenate([q[i], n]))
    return np.array(v, dtype="f4")


def _frustum_mesh(r_bot=0.5, r_top=0.5, seg=20, caps=True):
    """Unit-height frustum centred at the origin (cylinder / cone / bowl)."""
    v = []
    slope = r_bot - r_top
    for i in range(seg):
        a0, a1 = 2 * math.pi * i / seg, 2 * math.pi * (i + 1) / seg
        d0 = np.array([math.cos(a0), 0, math.sin(a0)])
        d1 = np.array([math.cos(a1), 0, math.sin(a1)])
        n0 = d0 + np.array([0, slope, 0])
        n0 /= np.linalg.norm(n0)
        n1 = d1 + np.array([0, slope, 0])
        n1 /= np.linalg.norm(n1)
        b0, b1 = d0 * r_bot - [0, 0.5, 0], d1 * r_bot - [0, 0.5, 0]
        t0, t1 = d0 * r_top + [0, 0.5, 0], d1 * r_top + [0, 0.5, 0]
        for p, n in ((b0, n0), (t1, n1), (b1, n1), (b0, n0), (t0, n0), (t1, n1)):
            v.append(np.concatenate([p, n]))
        if caps:
            if r_top > 0:
                for p in ((0, 0.5, 0), t1, t0):
                    v.append(np.concatenate([p, [0, 1, 0]]))
            for p in ((0, -0.5, 0), b0, b1):
                v.append(np.concatenate([p, [0, -1, 0]]))
    return np.array(v, dtype="f4")


def _sphere_mesh(seg=18, rings=12):
    def pt(r, s):
        th, ph = math.pi * r / rings, 2 * math.pi * s / seg
        n = np.array([math.sin(th) * math.cos(ph), math.cos(th), math.sin(th) * math.sin(ph)])
        return np.concatenate([n * 0.5, n])

    v = []
    for r in range(rings):
        for s in range(seg):
            a, b, c, d = pt(r, s), pt(r + 1, s), pt(r + 1, s + 1), pt(r, s + 1)
            v += [a, d, c, a, c, b]
    return np.array(v, dtype="f4")


MESH_BUILDERS = {
    "box": _box_mesh,
    "cyl": lambda: _frustum_mesh(0.5, 0.5),
    "cone": lambda: _frustum_mesh(0.5, 0.0),
    "bowl": lambda: _frustum_mesh(0.32, 0.5),
    "sphere": _sphere_mesh,
}
MESHES = tuple(MESH_BUILDERS)

# ==========================================================================
# Matrix helpers (row-major numpy; transposed when sent to GL)
# ==========================================================================


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def _T(t):
    m = np.eye(4)
    m[:3, 3] = t
    return m


def _trs(t=(0, 0, 0), yaw=0.0, s=(1, 1, 1), pitch=0.0, roll=0.0):
    if not isinstance(s, (tuple, list, np.ndarray)):
        s = (s, s, s)
    if pitch == 0.0 and roll == 0.0:  # fast path: yaw + scale + translate
        c, si = math.cos(yaw), math.sin(yaw)
        sx, sy, sz = s
        return np.array([[c * sx, 0.0, si * sz, t[0]], [0.0, sy, 0.0, t[1]],
                         [-si * sx, 0.0, c * sz, t[2]], [0.0, 0.0, 0.0, 1.0]])
    m = _ry(yaw) @ _rx(pitch) @ _rz(roll) @ np.diag([s[0], s[1], s[2], 1.0])
    m[:3, 3] = t
    return m


def _look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = (np.asarray(a, float) for a in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:  # looking straight down (pitch 90): screen-up = -z (away from camera row 0)
        r = np.cross(f, (0.0, 0.0, -1.0))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def _perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(fovy / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def _ortho(half, near, far):
    m = np.eye(4)
    m[0, 0] = m[1, 1] = 1.0 / half
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


def _gl(m):
    return np.ascontiguousarray(m.T, dtype="f4").tobytes()


# ==========================================================================
# Shaders
# ==========================================================================

_GEO_VS = """
#version 330
in vec3 in_pos; in vec3 in_norm;
in vec4 in_m0; in vec4 in_m1; in vec4 in_m2; in vec4 in_m3;
in vec4 in_color;                         // rgb, a = 1 -> unlit
uniform mat4 u_vp; uniform mat4 u_light_vp;
out vec3 v_world; out vec3 v_norm; out vec4 v_color; out vec4 v_lpos;
void main() {
    mat4 model = mat4(in_m0, in_m1, in_m2, in_m3);
    vec4 w = model * vec4(in_pos, 1.0);
    v_world = w.xyz;
    v_norm = normalize(transpose(inverse(mat3(model))) * in_norm);
    v_color = in_color;
    v_lpos = u_light_vp * w;
    gl_Position = u_vp * w;
}
"""

_GEO_FS = """
#version 330
in vec3 v_world; in vec3 v_norm; in vec4 v_color; in vec4 v_lpos;
uniform vec3 u_light_dir; uniform vec3 u_eye;
uniform sampler2D u_shadow; uniform float u_texel;
layout(location = 0) out vec4 f_color;
layout(location = 1) out vec4 f_norm;
const vec2 PD[12] = vec2[12](
    vec2(-0.326, -0.406), vec2(-0.840, -0.074), vec2(-0.696, 0.457), vec2(-0.203, 0.621),
    vec2(0.962, -0.195), vec2(0.473, -0.480), vec2(0.519, 0.767), vec2(0.185, -0.893),
    vec2(0.507, 0.064), vec2(0.896, 0.412), vec2(-0.322, -0.933), vec2(-0.792, -0.598));
float shadow(vec3 n) {
    vec3 p = v_lpos.xyz / v_lpos.w * 0.5 + 0.5;
    if (p.z > 1.0 || p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) return 1.0;
    float bias = 0.0015 + 0.003 * (1.0 - max(dot(n, u_light_dir), 0.0));
    float s = 0.0;
    for (int i = 0; i < 12; ++i)
        s += (p.z - bias > texture(u_shadow, p.xy + PD[i] * 2.2 * u_texel).r) ? 0.0 : 1.0;
    return s / 12.0;
}
void main() {
    vec3 n = normalize(v_norm);
    if (!gl_FrontFacing) n = -n;
    f_norm = vec4(n * 0.5 + 0.5, 1.0);
    vec3 base = v_color.rgb;
    if (v_color.a > 0.5) { f_color = vec4(base, 1.0); return; }
    float ndl = max(dot(n, u_light_dir), 0.0);
    float lit = (smoothstep(0.0, 0.12, ndl) * 0.55 + smoothstep(0.35, 0.6, ndl) * 0.45) * shadow(n);
    vec3 amb = mix(vec3(0.62, 0.52, 0.50), vec3(0.72, 0.82, 1.0), n.y * 0.5 + 0.5);
    vec3 v = normalize(u_eye - v_world);
    float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.18;
    vec3 h = normalize(u_light_dir + v);
    float spec = smoothstep(0.92, 0.97, max(dot(n, h), 0.0)) * 0.12 * lit;
    vec3 col = base * (amb * 0.58 + vec3(1.0, 0.94, 0.84) * 0.66 * lit) + rim + spec;
    f_color = vec4(col, 1.0);
}
"""

_SHADOW_VS = """
#version 330
in vec3 in_pos;
in vec4 in_m0; in vec4 in_m1; in vec4 in_m2; in vec4 in_m3;
uniform mat4 u_light_vp;
void main() { gl_Position = u_light_vp * mat4(in_m0, in_m1, in_m2, in_m3) * vec4(in_pos, 1.0); }
"""

_EMPTY_FS = """
#version 330
void main() {}
"""

_POST_VS = """
#version 330
in vec2 in_pos;
void main() { gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

_POST_FS = """
#version 330
uniform sampler2D u_color; uniform sampler2D u_norm; uniform sampler2D u_depth;
uniform int u_ss; uniform float u_near; uniform float u_far; uniform float u_proj;
uniform float u_ao; uniform float u_outline; uniform vec2 u_out_size;
out vec4 f_color;
const vec2 DISK[12] = vec2[12](
    vec2(-0.326, -0.406), vec2(-0.840, -0.074), vec2(-0.696, 0.457), vec2(-0.203, 0.621),
    vec2(0.962, -0.195), vec2(0.473, -0.480), vec2(0.519, 0.767), vec2(0.185, -0.893),
    vec2(0.507, 0.064), vec2(0.896, 0.412), vec2(-0.322, -0.933), vec2(-0.792, -0.598));
ivec2 SZ;
float lin(ivec2 p) {
    float z = texelFetch(u_depth, clamp(p, ivec2(0), SZ - 1), 0).r * 2.0 - 1.0;
    return 2.0 * u_near * u_far / (u_far + u_near - z * (u_far - u_near));
}
vec3 nrm(ivec2 p) { return texelFetch(u_norm, clamp(p, ivec2(0), SZ - 1), 0).xyz * 2.0 - 1.0; }
vec3 shade(ivec2 p) {
    vec3 col = texelFetch(u_color, p, 0).rgb;
    if (texelFetch(u_depth, p, 0).r >= 1.0) return col;
    float lc = lin(p);
    vec3 nc = nrm(p);
    float edge = 0.0;
    int w = max(u_ss / 2, 1);
    ivec2 off[4] = ivec2[4](ivec2(w, 0), ivec2(-w, 0), ivec2(0, w), ivec2(0, -w));
    for (int k = 0; k < 4; ++k) {
        float lq = lin(p + off[k]);
        if (lq - lc > 0.035 * lc) edge = 1.0;                       // silhouette
        else if (abs(lq - lc) < 0.035 * lc && dot(nc, nrm(p + off[k])) < 0.5)
            edge = max(edge, 0.55);                                  // crease
    }
    float r = 0.28 * u_proj / lc;
    float ang = fract(sin(dot(vec2(p), vec2(12.9898, 78.233))) * 43758.5453) * 6.2831853;
    mat2 rot = mat2(cos(ang), sin(ang), -sin(ang), cos(ang));
    float occ = 0.0;
    for (int k = 0; k < 12; ++k) {
        float d = lc - lin(p + ivec2(rot * DISK[k] * r * (0.35 + 0.65 * float(k + 1) / 12.0)));
        occ += smoothstep(0.02, 0.1, d) * (1.0 - smoothstep(0.25, 0.5, d));
    }
    col *= 1.0 - u_ao * occ / 12.0;
    return mix(col, col * vec3(0.28, 0.22, 0.24), edge * u_outline);
}
void main() {
    SZ = textureSize(u_color, 0);
    ivec2 base = ivec2(gl_FragCoord.xy) * u_ss;
    vec3 acc = vec3(0.0);
    for (int i = 0; i < u_ss; ++i)
        for (int j = 0; j < u_ss; ++j) acc += shade(base + ivec2(i, j));
    vec3 col = acc / float(u_ss * u_ss);
    float l = dot(col, vec3(0.299, 0.587, 0.114));
    col = mix(vec3(l), col, 1.18);                                  // saturation
    col = col * (1.0 + col * 0.12) / (1.0 + col * 0.25);            // soft shoulder
    vec2 uv = gl_FragCoord.xy / u_out_size - 0.5;
    col *= mix(0.72, 1.0, smoothstep(0.85, 0.3, length(uv * vec2(1.0, 0.85))));
    f_color = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

# ==========================================================================
# Palette
# ==========================================================================

C = {
    "sky": (0.55, 0.78, 0.92),
    "grass": (0.47, 0.73, 0.33), "grass2": (0.40, 0.65, 0.29),
    "stone": (0.70, 0.64, 0.60), "stone_dark": (0.55, 0.50, 0.48),
    "tile_a": (0.97, 0.93, 0.83), "tile_b": (0.90, 0.85, 0.74), "grout": (0.62, 0.55, 0.50), "grid_line": (0.33, 0.30, 0.30),
    "cab": (0.27, 0.55, 0.68), "cab_panel": (0.36, 0.66, 0.79), "handle": (0.93, 0.93, 0.95),
    "wood_top": (0.90, 0.63, 0.37), "wood_edge": (0.66, 0.42, 0.24),
    "steel": (0.42, 0.44, 0.49), "burner": (0.16, 0.16, 0.19), "flame": (1.0, 0.50, 0.12),
    "pot": (0.70, 0.73, 0.78), "pot_in": (0.12, 0.12, 0.15),
    "onion": (0.94, 0.72, 0.34), "onion_tip": (0.72, 0.50, 0.22),
    "tomato": (0.92, 0.18, 0.14), "leaf": (0.30, 0.66, 0.24),
    "plate": (0.98, 0.98, 0.99), "plate_rim": (0.62, 0.78, 0.94),
    "crate": (0.78, 0.55, 0.30), "crate_plank": (0.60, 0.40, 0.21),
    "sign": (0.99, 0.98, 0.94),
    "belt": (0.20, 0.21, 0.24), "belt_line": (0.42, 0.43, 0.47), "go": (0.32, 0.90, 0.45),
    "arch": (0.95, 0.55, 0.20),
    "skin": (1.0, 0.84, 0.70), "blush": (1.0, 0.62, 0.60), "hat": (1.0, 1.0, 1.0),
    "eye": (0.10, 0.08, 0.10), "shoe": (0.30, 0.22, 0.20), "apron": (0.98, 0.97, 0.94),
    "steam": (0.96, 0.96, 0.98),
    "bar_frame": (1.0, 1.0, 1.0), "bar_bg": (0.20, 0.20, 0.24), "bar_fg": (0.99, 0.75, 0.22),
    "trunk": (0.55, 0.36, 0.22), "leaf_a": (0.30, 0.62, 0.30), "leaf_b": (0.40, 0.72, 0.32),
    "rock": (0.66, 0.66, 0.70),
    "players": [(0.24, 0.50, 0.96), (0.95, 0.36, 0.34), (0.40, 0.80, 0.36), (0.75, 0.45, 0.92)],
}

COUNTER_H = 0.82


def _smooth(a):
    return a * a * (3 - 2 * a)


def _yaw(orientation):
    dx, dy = orientation
    return math.atan2(dx, dy)


def _soup_color(ingredients):
    if not ingredients:
        return (0.97, 0.68, 0.24)
    k = sum(i == "tomato" for i in ingredients) / len(ingredients)
    on, to = np.array((0.98, 0.70, 0.24)), np.array((0.88, 0.24, 0.14))
    return tuple(on * (1 - k) + to * k)


class Renderer3D:
    def __init__(self, mdp, width=128, height=128, ss=2, shadow_res=None,
                 pitch_deg=60.0, fov_deg=30.0, ao=0.75, outline=1.0,
                 scenery=True, ctx=None, seed=0, device=None, camera="follow", min_zoom=0.6, min_view=(7.0, 5.5),
                 follow_margin=1.8, follow_smooth=0.0, grid_lines=False, facing_marker=False,
                 held_icon=False):
        """camera: "fixed" frames the whole kitchen; "follow" centres on the
        players' midpoint and zooms with their spread (between min_zoom * the
        full-kitchen distance and the full-kitchen distance). follow_smooth in
        [0, 1) adds lag across consecutive render() calls (0 = memoryless, so
        the image depends only on the state(s) passed in); call
        reset_camera() at episode start when using lag.

        Legibility aids for vision models (all off by default, so the default
        look is unchanged): grid_lines draws thin cell borders on the floor;
        facing_marker draws a flat arrow in the chef's colour on the floor in
        front of each chef; held_icon repeats the held item, enlarged, above the
        chef's head. pitch_deg=90 gives a straight top-down view."""
        self.mdp = mdp
        self.width, self.height, self.ss = width, height, ss
        self.ao, self.outline, self.scenery = ao, outline, scenery
        assert camera in ("fixed", "follow")
        self.camera, self.min_zoom, self.min_view = camera, min_zoom, min_view
        self.follow_margin, self.follow_smooth = follow_margin, follow_smooth
        self.grid_lines, self.facing_marker, self.held_icon = grid_lines, facing_marker, held_icon
        self._cam = None
        self.seed = seed
        self.ctx = ctx or shared_context(device)
        ctx = self.ctx

        self.prog = ctx.program(vertex_shader=_GEO_VS, fragment_shader=_GEO_FS)
        self.shadow_prog = ctx.program(vertex_shader=_SHADOW_VS, fragment_shader=_EMPTY_FS)
        self.post_prog = ctx.program(vertex_shader=_POST_VS, fragment_shader=_POST_FS)

        self.max_inst = 8192
        self.inst_buf, self.vao, self.svao = {}, {}, {}
        for name in MESHES:
            vbo = ctx.buffer(MESH_BUILDERS[name]().tobytes())
            ibuf = ctx.buffer(reserve=self.max_inst * 20 * 4, dynamic=True)
            self.vao[name] = ctx.vertex_array(self.prog, [
                (vbo, "3f 3f", "in_pos", "in_norm"),
                (ibuf, "4f 4f 4f 4f 4f/i", "in_m0", "in_m1", "in_m2", "in_m3", "in_color")])
            self.svao[name] = ctx.vertex_array(self.shadow_prog, [
                (vbo, "3f 12x", "in_pos"),
                (ibuf, "4f 4f 4f 4f 16x/i", "in_m0", "in_m1", "in_m2", "in_m3")])
            self.inst_buf[name] = ibuf

        quad = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4").tobytes())
        self.post_vao = ctx.vertex_array(self.post_prog, [(quad, "2f", "in_pos")])

        gw, gh = width * ss, height * ss
        self.tex_color = ctx.texture((gw, gh), 4)
        self.tex_norm = ctx.texture((gw, gh), 4)
        self.tex_depth = ctx.depth_texture((gw, gh))
        for t in (self.tex_color, self.tex_norm, self.tex_depth):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.tex_depth.compare_func = ""
        self.gbuf = ctx.framebuffer([self.tex_color, self.tex_norm], self.tex_depth)
        self.out_fbo = ctx.framebuffer([ctx.renderbuffer((width, height))])

        self.shadow_res = shadow_res or (2048 if max(width, height) > 400 else 1024)
        self.shadow_tex = ctx.depth_texture((self.shadow_res,) * 2)
        self.shadow_tex.compare_func = ""
        self.shadow_tex.repeat_x = self.shadow_tex.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)

        self._setup_camera(pitch_deg, fov_deg)
        self._player_tmpl, self._item_cache = {}, {}
        self._static = {k: (np.concatenate(v) if v else np.zeros((0, 20), "f4"))
                        for k, v in self._build_static().items()}
        for name in MESHES:
            if len(self._static[name]):
                self.inst_buf[name].write(self._static[name].tobytes())

    # ================================================================ camera
    def _setup_camera(self, pitch_deg, fov_deg):
        W, H = self.mdp.width, self.mdp.height
        cx, cz = (W - 1) / 2, (H - 1) / 2 + 0.15
        aspect = self.width / self.height
        self.pitch = pitch = math.radians(pitch_deg)
        fov = math.radians(fov_deg)
        t = math.tan(fov / 2)
        d_w = (W / 2 + 0.45) / (t * aspect)
        d_h = (H * math.sin(pitch) / 2 + 1.15) / t
        dist = max(d_w, d_h)
        target = np.array([cx, 0.4, cz])
        self._fov, self._tan, self._aspect = fov, t, aspect
        self._fit_dist, self._fit_target = dist, target
        self.near, self.far = 0.5, dist * 3
        self.proj = _perspective(fov, aspect, self.near, self.far)

        ld = np.array([-0.5, 1.0, 0.45])
        self.light_dir = ld / np.linalg.norm(ld)
        half = max(W, H) * 0.75 + 2.0
        self.light_vp = _ortho(half, 1.0, 50.0) @ _look_at(target + self.light_dir * 25, target)

        p = self.prog
        p["u_light_vp"].write(_gl(self.light_vp))
        p["u_light_dir"].value = tuple(self.light_dir)
        p["u_texel"].value = 1.0 / self.shadow_res
        p["u_shadow"].value = 0
        self.shadow_prog["u_light_vp"].write(_gl(self.light_vp))
        q = self.post_prog
        q["u_color"].value, q["u_norm"].value, q["u_depth"].value = 1, 2, 3
        q["u_ss"].value = self.ss
        q["u_near"].value, q["u_far"].value = self.near, self.far
        q["u_proj"].value = (1.0 / t) * self.height * self.ss / 2
        q["u_ao"].value = self.ao
        q["u_outline"].value = self.outline
        q["u_out_size"].value = (self.width, self.height)
        self._set_view(target, dist)

    def _set_view(self, target, dist):
        p = self.pitch
        self.eye = np.asarray(target) + dist * np.array([0, math.sin(p), math.cos(p)])
        self.vp = self.proj @ _look_at(self.eye, target)
        self.prog["u_vp"].write(_gl(self.vp))
        self.prog["u_eye"].value = tuple(self.eye)

    def reset_camera(self):
        self._cam = None

    def _follow_goal(self, positions):
        """Target + distance that frame all players, clamped to the kitchen."""
        W, H = self.mdp.width, self.mdp.height
        t, asp, sp = self._tan, self._aspect, math.sin(self.pitch)
        xs = np.array([q[0] for q in positions])
        zs = np.array([q[1] for q in positions])
        m = self.follow_margin
        need_w = ((xs.max() - xs.min()) / 2 + m) / (t * asp)
        need_h = ((zs.max() - zs.min()) * sp / 2 + m * 0.8) / t
        # never show less than min_view (tiles wide, tiles deep) of the kitchen
        floor_d = max(self.min_zoom * self._fit_dist, self.min_view[0] / 2 / (t * asp),
                      self.min_view[1] * sp / 2 / t)
        dist = float(np.clip(max(need_w, need_h), min(floor_d, self._fit_dist), self._fit_dist))
        # visible half-extent on the ground plane at this distance
        hw, hh = dist * t * asp, dist * t / sp
        fx, _, fz = self._fit_target

        def clamp(v, lo, hi, half, centre):
            if hi - lo <= 2 * half:
                return centre
            return float(np.clip(v, lo + half, hi - half))

        tx = clamp(xs.mean(), -1.0, W, hw, fx)
        tz = clamp(zs.mean() + 0.15, -1.8, H + 0.4, hh, fz)  # top margin keeps pots + progress bars in view
        # blend towards the full-kitchen framing as we zoom out
        lo = min(floor_d, self._fit_dist)
        k = (dist - lo) / max(self._fit_dist - lo, 1e-6)
        tx, tz = tx + (fx - tx) * k ** 2, tz + (fz - tz) * k ** 2
        return np.array([tx, 0.4, tz, dist])

    def _update_camera(self, state, prev, alpha):
        a = _smooth(alpha)
        pos = []
        for i, p in enumerate(state.players):
            q = prev.players[i] if prev is not None else p
            pos.append((q.position[0] + (p.position[0] - q.position[0]) * a,
                        q.position[1] + (p.position[1] - q.position[1]) * a))
        goal = self._follow_goal(pos)
        if self._cam is None or self.follow_smooth <= 0:
            self._cam = goal
        else:
            self._cam = self._cam + (1 - self.follow_smooth) * (goal - self._cam)
        self._set_view(self._cam[:3], self._cam[3])

    # ================================================================ helpers
    @staticmethod
    def _add(out, mesh, m, color, unlit=False):
        row = np.empty((1, 20), dtype="f4")
        row[0, :16] = m.T.ravel()
        row[0, 16:19] = color
        row[0, 19] = 1.0 if unlit else 0.0
        out[mesh].append(row)

    @staticmethod
    def _rows(mats, colors, unlit):
        """Batch version of _add: (k,4,4) matrices -> (k,20) instance rows."""
        k = len(mats)
        rows = np.empty((k, 20), dtype="f4")
        rows[:, :16] = mats.transpose(0, 2, 1).reshape(k, 16)
        rows[:, 16:19] = colors
        rows[:, 19] = unlit
        return rows

    def _card(self, center):
        """Frame for a camera-facing card (local x right, y up, +z towards camera)."""
        return _T(center) @ _rx(-self.pitch)

    def _terrain(self, x, y):
        if 0 <= y < self.mdp.height and 0 <= x < self.mdp.width:
            return self.mdp.terrain_mtx[y][x]
        return None

    # ================================================================ static scene
    def _counter(self, out, x, z, kind):
        top = COUNTER_H
        a = self._add
        a(out, "box", _trs((x, (top - 0.07) / 2, z), s=(0.96, top - 0.07, 0.96)), C["cab"])
        # door panels + handles on sides facing walkable floor
        for dx, dz in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            if self._terrain(x + dx, z + dz) != " ":
                continue
            yaw = math.atan2(dx, dz)
            fwd = np.array([dx, 0, dz])
            c = np.array([x, (top - 0.07) / 2, z]) + fwd * 0.485
            a(out, "box", _trs(c, yaw, (0.74, top - 0.26, 0.02)), C["cab_panel"])
            a(out, "box", _trs(c + fwd * 0.02 + [0, 0.18, 0], yaw, (0.26, 0.045, 0.03)), C["handle"])
        if kind in ("P", "S"):
            a(out, "box", _trs((x, top - 0.035, z), s=(1.02, 0.07, 1.02)), C["steel"])
            if kind == "P":
                a(out, "cyl", _trs((x, top + 0.005, z), s=(0.74, 0.02, 0.74)), C["burner"])
        else:
            a(out, "box", _trs((x, top - 0.035, z), s=(1.03, 0.07, 1.03)), C["wood_top"])
            a(out, "box", _trs((x, top - 0.08, z), s=(1.0, 0.025, 1.0)), C["wood_edge"])

    def _onion(self, out, x, y, z, s=1.0, yaw=0.0):
        self._add(out, "sphere", _trs((x, y + 0.12 * s, z), yaw, (0.27 * s, 0.24 * s, 0.27 * s)), C["onion"])
        self._add(out, "cone", _trs((x, y + 0.27 * s, z), yaw, (0.09 * s, 0.1 * s, 0.09 * s)), C["onion_tip"])

    def _tomato(self, out, x, y, z, s=1.0, yaw=0.0):
        self._add(out, "sphere", _trs((x, y + 0.11 * s, z), yaw, (0.28 * s, 0.22 * s, 0.28 * s)), C["tomato"])
        for k in range(3):
            self._add(out, "box", _trs((x, y + 0.215 * s, z), yaw + k * math.pi / 3,
                                       (0.17 * s, 0.015 * s, 0.05 * s)), C["leaf"])
        self._add(out, "cyl", _trs((x, y + 0.25 * s, z), s=(0.03 * s, 0.07 * s, 0.03 * s)), C["leaf"])

    def _ingredient(self, out, name, x, y, z, s=1.0, yaw=0.0):
        (self._onion if name == "onion" else self._tomato)(out, x, y, z, s, yaw)

    def _plate(self, out, x, y, z, s=1.0):
        self._add(out, "cyl", _trs((x, y + 0.02 * s, z), s=(0.5 * s, 0.035 * s, 0.5 * s)), C["plate_rim"])
        self._add(out, "cyl", _trs((x, y + 0.035 * s, z), s=(0.44 * s, 0.035 * s, 0.44 * s)), C["plate"])

    def _build_static(self):
        out = {k: [] for k in MESHES}
        a = self._add
        W, H = self.mdp.width, self.mdp.height
        rng = np.random.RandomState(self.seed)
        top = COUNTER_H
        cx, cz = (W - 1) / 2, (H - 1) / 2

        # ground + kitchen plinth
        a(out, "box", _trs((cx, -0.45, cz), s=(W + 40, 0.1, H + 40)), C["grass"])
        a(out, "box", _trs((cx, -0.2, cz), s=(W + 0.3, 0.42, H + 0.3)), C["stone"])
        a(out, "box", _trs((cx, -0.385, cz), s=(W + 0.5, 0.08, H + 0.5)), C["stone_dark"])
        if self.scenery:
            for _ in range(int(14 + 2 * (W + H))):
                while True:  # scatter outside the kitchen footprint
                    px = rng.uniform(-6, W + 5)
                    pz = rng.uniform(-6, H + 4)
                    if not (-1.3 < px < W + 0.3 and -1.3 < pz < H + 0.3):
                        break
                kind = rng.rand()
                if kind < 0.45:  # tree
                    sc = rng.uniform(0.8, 1.3)
                    a(out, "cyl", _trs((px, -0.4 + 0.35 * sc, pz), s=(0.18 * sc, 0.7 * sc, 0.18 * sc)), C["trunk"])
                    col = C["leaf_a"] if rng.rand() < 0.5 else C["leaf_b"]
                    a(out, "sphere", _trs((px, -0.4 + 1.05 * sc, pz), s=(0.95 * sc, 0.85 * sc, 0.95 * sc)), col)
                    a(out, "sphere", _trs((px + 0.2 * sc, -0.4 + 1.4 * sc, pz - 0.1), s=0.6 * sc), col)
                elif kind < 0.7:  # bush
                    sc = rng.uniform(0.4, 0.7)
                    a(out, "sphere", _trs((px, -0.4 + 0.2 * sc, pz), s=(sc, 0.7 * sc, sc)), C["leaf_b"])
                elif kind < 0.85:  # rock
                    sc = rng.uniform(0.25, 0.5)
                    a(out, "sphere", _trs((px, -0.35, pz), rng.uniform(0, 3), (sc * 1.3, sc * 0.6, sc)), C["rock"])
                else:  # grass tuft
                    for k in range(3):
                        a(out, "cone", _trs((px + 0.08 * k, -0.33, pz + 0.05 * k), 0, (0.08, 0.16, 0.08),
                                            roll=0.3 * (k - 1)), C["grass2"])

        for y, row in enumerate(self.mdp.terrain_mtx):
            for x, t in enumerate(row):
                if t == " ":
                    a(out, "box", _trs((x, -0.01, y), s=(1.0, 0.02, 1.0)), C["grout"])
                    for i in (-0.25, 0.25):
                        for j in (-0.25, 0.25):
                            k = (2 * x + (i > 0) + 2 * y + (j > 0)) % 2
                            jit = rng.uniform(-0.015, 0.015)
                            col = tuple(np.clip(np.array(C["tile_a"] if k else C["tile_b"]) + jit, 0, 1))
                            a(out, "box", _trs((x + i, 0.005, y + j), s=(0.47, 0.02, 0.47)), col)
                    if self.grid_lines:  # one cell = one outlined square (the 2x2 tiles alone read as 4 cells)
                        g = C["grid_line"]
                        for d in (-0.5, 0.5):
                            a(out, "box", _trs((x + d, 0.018, y), s=(0.05, 0.01, 1.0)), g, True)
                            a(out, "box", _trs((x, 0.018, y + d), s=(1.0, 0.01, 0.05)), g, True)
                    continue
                self._counter(out, x, y, t)
                if t == "P":
                    a(out, "cyl", _trs((x, top + 0.2, y), s=(0.68, 0.36, 0.68)), C["pot"])
                    a(out, "cyl", _trs((x, top + 0.37, y), s=(0.74, 0.05, 0.74)), C["pot"])
                    a(out, "cyl", _trs((x, top + 0.397, y), s=(0.62, 0.006, 0.62)), C["pot_in"])
                    for sx in (-1, 1):
                        a(out, "box", _trs((x + sx * 0.41, top + 0.3, y), s=(0.14, 0.05, 0.16)), C["burner"])
                elif t in "OT":
                    a(out, "box", _trs((x, top + 0.15, y), s=(0.84, 0.3, 0.84)), C["crate"])
                    for f in (-1, 1):
                        for h in (0.07, 0.22):
                            a(out, "box", _trs((x, top + h, y + f * 0.425), s=(0.86, 0.07, 0.02)), C["crate_plank"])
                            a(out, "box", _trs((x + f * 0.425, top + h, y), s=(0.02, 0.07, 0.86)), C["crate_plank"])
                    name = "onion" if t == "O" else "tomato"
                    for (ox, oz, oy) in ((-0.2, -0.2, 0), (0.18, -0.18, 0), (-0.18, 0.18, 0), (0.2, 0.17, 0),
                                         (0.0, 0.0, 0.08), (0.0, -0.22, 0.02), (-0.03, 0.2, 0.03)):
                        self._ingredient(out, name, x + ox, top + 0.24 + oy, y + oz, 0.95, rng.uniform(0, 6))
                elif t == "D":
                    for i in range(5):
                        self._plate(out, x + 0.01 * ((i % 2) * 2 - 1), top + i * 0.06, y)
                elif t == "S":
                    a(out, "box", _trs((x, top + 0.004, y), s=(0.9, 0.006, 0.9)), C["belt"])
                    yb = top + 0.016  # arrow pointing "out" (towards -z, the back of the hatch)
                    a(out, "box", _trs((x, yb, y + 0.12), s=(0.12, 0.01, 0.36)), C["go"], unlit=True)
                    for sgn in (-1, 1):
                        a(out, "box", _trs((x + sgn * 0.09, yb, y - 0.1), sgn * math.pi / 4, (0.12, 0.01, 0.3)),
                          C["go"], unlit=True)
                    for sx in (-0.46, 0.46):
                        a(out, "box", _trs((x + sx, top + 0.45, y - 0.42), s=(0.08, 0.9, 0.08)), C["arch"])
                    a(out, "box", _trs((x, top + 0.92, y - 0.42), s=(1.0, 0.12, 0.12)), C["arch"])
        return out

    # ================================================================ dynamic scene
    def _item(self, out, obj, x, y, z, s=1.0):
        if obj.name in ("onion", "tomato"):
            self._ingredient(out, obj.name, x, y, z, s)
        elif obj.name == "dish":
            self._plate(out, x, y, z, s)
        elif obj.name == "soup":
            self._plate(out, x, y, z, s)
            self._add(out, "bowl", _trs((x, y + 0.13 * s, z), s=(0.38 * s, 0.16 * s, 0.38 * s)), C["plate"])
            self._add(out, "cyl", _trs((x, y + 0.2 * s, z), s=(0.34 * s, 0.02 * s, 0.34 * s)),
                      _soup_color(obj.ingredients))
            self._add(out, "sphere", _trs((x + 0.05 * s, y + 0.215 * s, z - 0.03 * s), s=(0.07 * s, 0.03 * s, 0.07 * s)),
                      C["leaf"])

    def _progress_bar(self, out, x, z, progress):
        """Camera-facing cooking bar above a pot (shown only while cooking)."""
        a = self._add
        m = self._card((x, COUNTER_H + 0.95, z - 0.05))
        w, h = 0.7, 0.1
        a(out, "box", m @ _trs((0, 0, 0), s=(w + 0.06, h + 0.06, 0.02)), C["bar_frame"], unlit=True)
        a(out, "box", m @ _trs((0, 0, 0.01), s=(w, h, 0.02)), C["bar_bg"], unlit=True)
        fw = max(w * min(max(progress, 0.0), 1.0), 1e-3)
        a(out, "box", m @ _trs((-w / 2 + fw / 2, 0, 0.02), s=(fw, h, 0.02)), C["bar_fg"], unlit=True)

    def _pot(self, out, soup, x, z, t):
        top = COUNTER_H
        ings = soup.ingredients
        cooking = soup.is_cooking
        if cooking:
            flick = 0.85 + 0.15 * math.sin(t * 23.0 + x * 3)
            for k in range(6):
                ang = k * math.pi / 3 + t * 0.5
                p = (x + 0.3 * math.cos(ang), top + 0.08, z + 0.3 * math.sin(ang))
                self._add(out, "cone", _trs(p, 0, (0.09, 0.14 * flick, 0.09)), C["flame"], unlit=True)
        if soup.is_idle:
            for (ox, oz), ing in zip(((-0.12, -0.06), (0.12, -0.05), (0.0, 0.12)), ings):
                self._ingredient(out, ing, x + ox, top + 0.27, z + oz, 0.75)
        elif ings:
            bub = 0.01 * math.sin(t * 9) if cooking else 0
            self._add(out, "cyl", _trs((x, top + 0.405 + bub, z), s=(0.6, 0.02, 0.6)), _soup_color(ings))
            if cooking:
                self._progress_bar(out, x, z, 1.0 - soup.cook_time_remaining / max(soup.cook_time, 1))
            for i in range(3):
                ph = (t * 0.9 + i / 3) % 1.0
                self._add(out, "sphere",
                          _trs((x + 0.16 * math.sin(6.28 * (i * 0.37 + ph * 0.3)), top + 0.5 + ph * 0.55,
                                z - 0.05), s=0.16 * (1 - ph) + 0.04), C["steam"])

    @staticmethod
    def _player_template(idx):
        """Rigid body parts of a chef in its local frame, grouped by mesh:
        {mesh: (local (k,4,4), colors (k,3), unlit (k,))}."""
        col = C["players"][idx % len(C["players"])]
        parts = [
            ("cyl", (0, 0.27, 0), (0.56, 0.34, 0.5), col, 0),
            ("sphere", (0, 0.45, 0), (0.56, 0.2, 0.5), col, 0),
            ("box", (0, 0.25, 0.245), (0.3, 0.3, 0.02), C["apron"], 0),
            ("sphere", (0, 0.8, 0.0), (0.52, 0.48, 0.48), C["skin"], 0),
            ("cyl", (0, 1.03, -0.01), (0.36, 0.12, 0.36), C["hat"], 0),
        ]
        for sx in (-0.09, 0.09):
            parts.append(("sphere", (sx, 0.83, 0.225), (0.065, 0.1, 0.04), C["eye"], 1))
            parts.append(("sphere", (sx * 1.75, 0.75, 0.2), (0.08, 0.045, 0.03), C["blush"], 1))
        for hx, hy, hs in ((-0.1, 1.15, 0.24), (0.1, 1.15, 0.24), (0.0, 1.2, 0.28)):
            parts.append(("sphere", (hx, hy, -0.02), (hs, hs * 0.9, hs), C["hat"], 0))
        tmpl = {}
        for mesh in MESHES:
            ps = [p for p in parts if p[0] == mesh]
            if ps:
                tmpl[mesh] = (np.stack([_trs(t, s=sc) for _, t, sc, _, _ in ps]),
                              np.array([c for *_, c, _ in ps], dtype="f4"),
                              np.array([u for *_, u in ps], dtype="f4"))
        return tmpl

    def _player(self, out, idx, pos, yaw, held, phase, moving):
        a = self._add
        bob = abs(math.sin(phase * math.pi)) * 0.05 if moving else 0.0
        lean = 0.14 if moving else 0.0
        root = _T((pos[0], bob, pos[1])) @ _ry(yaw) @ _rx(lean)

        def P(t, s, mesh, color, unlit=False):
            a(out, mesh, root @ _trs(t, s=s), color, unlit)

        if idx not in self._player_tmpl:
            self._player_tmpl[idx] = self._player_template(idx)
        for mesh, (local, cols, unlit) in self._player_tmpl[idx].items():
            out[mesh].append(self._rows(root @ local, cols, unlit))

        if self.facing_marker:  # flat arrow just above the hat, pointing where the chef faces
            base = _T((pos[0], 1.4 + bob, pos[1])) @ _ry(yaw)
            col = C["players"][idx % len(C["players"])]
            a(out, "box", base @ _trs((0, 0, 0.22), s=(0.12, 0.03, 0.4)), col, True)
            a(out, "cone", base @ _trs((0, 0, 0.56), s=(0.4, 0.28, 0.03), pitch=math.pi / 2), col, True)
        step = math.sin(phase * math.pi * 2) * 0.12 if moving else 0.0
        for sx, st in ((-0.11, step), (0.11, -step)):
            P((sx, 0.05, st), (0.15, 0.1, 0.22), "sphere", C["shoe"])
        if held is not None:
            for sx in (-0.17, 0.17):
                P((sx, 0.42, 0.3), (0.12, 0.12, 0.12), "sphere", C["skin"])
            w = root @ np.array([0, 0.36, 0.4, 1.0])
            self._item(out, held, w[0], w[1], w[2])
            if self.held_icon:  # enlarged copy floating above the hat
                self._item(out, held, pos[0], (1.6 if self.facing_marker else 1.45) + bob, pos[1],
                           1.6 if self.pitch < math.radians(75) else 1.15)
        else:
            swing = step * 0.6
            for sx, sw in ((-0.3, swing), (0.3, -swing)):
                P((sx, 0.33, sw), (0.12, 0.12, 0.12), "sphere", C["skin"])

    def _dynamic(self, state, prev, alpha, t):
        out = {k: [] for k in MESHES}
        pots = set(self.mdp.get_pot_locations())
        a = _smooth(alpha)
        objs = (prev if (prev is not None and alpha < 0.5) else state).objects
        for (x, y), obj in objs.items():
            if (x, y) in pots and obj.name == "soup":
                self._pot(out, obj, x, y, t)
            else:
                key = (obj.name, tuple(obj.ingredients) if obj.name == "soup" else (), x, y)
                rows = self._item_cache.get(key)
                if rows is None:
                    tmp = {k: [] for k in MESHES}
                    self._item(tmp, obj, x, COUNTER_H, y)
                    rows = {k: np.concatenate(v) for k, v in tmp.items() if v}
                    self._item_cache[key] = rows
                for k, v in rows.items():
                    out[k].append(v)
        # conveyor on serving tiles
        for (x, y) in self.mdp.get_serving_locations():
            for k in range(4):
                off = ((k / 4 + t * 0.6) % 1.0) - 0.5
                self._add(out, "box", _trs((x, COUNTER_H + 0.009, y + off * 0.86), s=(0.86, 0.006, 0.05)),
                          C["belt_line"])
        for i, p in enumerate(state.players):
            q = prev.players[i] if prev is not None else p
            (x0, z0), (x1, z1) = q.position, p.position
            moving = (x0, z0) != (x1, z1)
            pos = (x0 + (x1 - x0) * a, z0 + (z1 - z0) * a)
            y0, y1 = _yaw(q.orientation), _yaw(p.orientation)
            dyaw = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
            yaw = y0 + dyaw * min(1.0, a * 1.8)
            held = (q if alpha < 0.5 else p).held_object
            self._player(out, i, pos, yaw, held, alpha, moving)
        return out

    # ================================================================ draw
    def render(self, state, prev_state=None, alpha=1.0, t=None, hud=None):
        """Return an (H, W, 3) uint8 image. alpha in [0, 1] interpolates from
        prev_state (alpha=0) to state (alpha=1). `t` drives idle animations
        (defaults to the timestep). `hud` = {"score": int, "time_left": sec, "orders": OrderQueue.view(t) (optional)}
        draws a 2D overlay (orders come from state.all_orders)."""
        if t is None:
            t = state.timestep + alpha
        t = t * 0.25
        if self.camera == "follow":
            self._update_camera(state, prev_state, alpha)
        dyn = self._dynamic(state, prev_state, alpha, t)
        ctx = self.ctx
        counts = {}
        for name in MESHES:
            ns = len(self._static[name])
            counts[name] = ns
            if dyn[name]:
                d = np.concatenate(dyn[name])
                counts[name] = ns + len(d)
                if counts[name] > self.max_inst:
                    raise ValueError("too many instances")
                self.inst_buf[name].write(d.tobytes(), offset=ns * 80)

        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        for name in MESHES:
            if counts[name]:
                self.svao[name].render(instances=counts[name])

        self.gbuf.use()
        self.gbuf.clear(*C["sky"], 1.0, depth=1.0)
        self.shadow_tex.use(0)
        for name in MESHES:
            if counts[name]:
                self.vao[name].render(instances=counts[name])

        ctx.disable(moderngl.DEPTH_TEST)
        self.out_fbo.use()
        self.tex_color.use(1)
        self.tex_norm.use(2)
        self.tex_depth.use(3)
        self.post_vao.render(moderngl.TRIANGLE_STRIP)
        img = np.frombuffer(self.out_fbo.read(components=3), dtype=np.uint8)
        img = img.reshape(self.height, self.width, 3)[::-1].copy()
        if hud is not None:
            img = draw_hud(img, state, hud)
        return img

    def render_transition(self, prev_state, state, substeps=4, hud=None):
        """Frames for alpha = 1/substeps ... 1 (last frame == state)."""
        return [self.render(state, prev_state, (k + 1) / substeps, hud=hud) for k in range(substeps)]


# ==========================================================================
# 2D HUD overlay (orders / timer / score), drawn with OpenCV. Demo use only;
# keep it off for training observations unless you want the agent to see it.
# ==========================================================================


def _rrect(img, p0, p1, r, color):
    import cv2

    (x0, y0), (x1, y1) = p0, p1
    r = int(min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1, cv2.LINE_AA)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


def draw_hud(img, state, hud):
    import cv2

    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    s = h / 720.0

    def S(v):
        return int(round(v * s))

    def to255(c):
        return tuple(int(v * 255) for v in c)

    font = cv2.FONT_HERSHEY_DUPLEX
    ink = (40, 34, 38)
    head = to255((0.27, 0.55, 0.68))

    x = S(18)
    # hud["orders"] (timed queue, see mdp/order_queue.py): [{"recipe": [...], "left": 0..1}]
    # draws a draining time bar under each ticket; otherwise the static recipe list is shown.
    timed = hud.get("orders")
    orders = timed if timed is not None else list(getattr(state, "all_orders", []))
    for order in orders[:4]:
        if isinstance(order, dict):
            ings, left = list(order["recipe"]), float(order["left"])
        else:
            ings, left = (list(order.ingredients) if hasattr(order, "ingredients") else list(order)), None
        cw = S(36 + 34 * len(ings))
        _rrect(img, (x + S(3), S(21)), (x + cw + S(3), S(111)), S(14), (0, 0, 0))
        _rrect(img, (x, S(18)), (x + cw, S(108)), S(14), (250, 247, 240))
        _rrect(img, (x, S(18)), (x + cw, S(52)), S(14), head)
        cv2.rectangle(img, (x, S(38)), (x + cw, S(52)), head, -1)
        cv2.circle(img, (x + cw // 2, S(35)), S(11), to255(_soup_color(ings)), -1, cv2.LINE_AA)
        for i, ing in enumerate(ings):
            col = to255(C["onion"] if ing == "onion" else C["tomato"])
            cx = x + S(35 + 34 * i)
            cv2.circle(img, (cx, S(80)), S(13), col, -1, cv2.LINE_AA)
            cv2.circle(img, (cx, S(80)), S(13), ink, max(1, S(2)), cv2.LINE_AA)
        if left is not None:
            col = (82, 196, 106) if left > 0.5 else (245, 184, 61) if left > 0.25 else (255, 90, 79)
            cv2.rectangle(img, (x + S(8), S(96)), (x + cw - S(8), S(103)), (228, 221, 208), -1)
            cv2.rectangle(img, (x + S(8), S(96)), (x + S(8) + int((cw - S(16)) * left), S(103)), col, -1)
        x += cw + S(14)

    if "time_left" in hud:
        tl = max(0, int(hud["time_left"]))
        _rrect(img, (w - S(170), S(18)), (w - S(18), S(78)), S(16), (38, 36, 44))
        cv2.putText(img, f"{tl // 60}:{tl % 60:02d}", (w - S(150), S(64)), font, 1.4 * s,
                    (255, 255, 255), max(1, S(2)), cv2.LINE_AA)

    if "score" in hud:
        _rrect(img, (S(18), h - S(86)), (S(200), h - S(22)), S(18), (38, 36, 44))
        cv2.circle(img, (S(54), h - S(54)), S(22), (250, 196, 40), -1, cv2.LINE_AA)
        cv2.circle(img, (S(54), h - S(54)), S(15), (255, 225, 110), -1, cv2.LINE_AA)
        cv2.putText(img, str(int(hud["score"])), (S(90), h - S(38)), font, 1.4 * s,
                    (255, 255, 255), max(1, S(2)), cv2.LINE_AA)
    return img
