// SPDX-License-Identifier: GPL-3.0-or-later

//! The C3D wgpu backend: turns [`super::dispatch::RenderOp`]s into pixels.
//!
//! `docs/internals/c3d.md` is the device specification this module renders
//! against; where this module and that spec disagree, the spec wins. This
//! is the one part of `src/c3d/` that owns a GPU device (cargo feature
//! `c3d`, on by default -- see `src/c3d/mod.rs`), and it owns its *own*
//! headless `wgpu` device: it never assumes a window or a surface exists,
//! because neither the conformance-trace runner (`src/bin/c3d-trace.rs`)
//! nor a headless capture has one. [`Renderer::new`] blocks (via
//! `pollster`, since there is no async runtime here and none is wanted) on
//! requesting a hardware adapter, falling back to a software one -- CI has
//! no GPU, and that is the expected case there, not a failure.
//!
//! ## M1 scope
//!
//! This milestone ("a native trace runner rendering hand-written traces
//! (clear, triangle, textured quad) to PNG") proves the pipeline end to
//! end, not the full fixed-function feature set (that is M3). Implemented:
//!
//! - [`RenderOp::Clear`] honouring `CLEAR_COLOR`/`CLEAR_DEPTH`, the colour
//!   mask and the scissor -- a full-rect, full-mask clear uses `wgpu`'s
//!   own `LoadOp::Clear`; a scissored or partial-colour-mask clear falls
//!   back to a degenerate scissored draw instead
//!   ([`ClearRectPipelineKey`]), since neither restriction is something
//!   `LoadOp::Clear` alone can express.
//! - [`RenderOp::Draw`] for every **window-space** draw shape
//!   (`DRAW_INLINE_WIN`, `DRAW_ARRAYS_WIN`, `DRAW_ELEMENTS_WIN`),
//!   `POS_COUNT` 4/3/2, `COLOR`, `COLOR_PACKED` and `TEXCOORD0`, correct
//!   `rhw` handling, every primitive type with the spec's normative quad/
//!   polygon triangulation and provoking vertex, flat and smooth shading --
//!   and `DRAW_INLINE` (**GL-space**, `CAP_TRANSFORM`), **position
//!   transform only**: object-space `(x, y, z, w)` transformed by
//!   `modelview` then `projection` ([`Renderer::op_draw_inline_gl`]), then
//!   `VIEWPORT` and `DEPTH_RANGE`, per GL 1.1's fixed-function pipeline
//!   exactly as the spec requires. Colour passes through unlit, same as
//!   the window-space path. `DRAW_ARRAYS`/`DRAW_ELEMENTS` (GL-space),
//!   lighting and `CLIP_PLANE` remain deferred -- see the updated list
//!   below.
//! - [`RenderOp::TexImage`]/[`RenderOp::TexSubImage`] for the conforming
//!   minimum texture formats, `TEXTURE_2D` sampling with the filter and
//!   wrap modes (`CLAMP` behaving as `CLAMP_TO_EDGE`, never a border
//!   colour), `TEXCOORD_SPACE` normalised (texel space is deferred).
//! - [`RenderOp::SurfaceReadback`] resolving the rendered surface into a
//!   CPU buffer in the surface's own pixel format, and
//!   [`RenderOp::SurfaceUpload`], its mirror -- both row by row, each row
//!   at its own `address + (y + row) * stride_bytes + x * bpp` offset in
//!   backing memory, never the rectangle's own tightly-packed offset.
//! - [`RenderOp::ReadPixels`], including the `Depth` format
//!   `SurfaceReadback`/`encode_pixel` do not accept, scaled from wgpu's
//!   own `[0, 1]` depth range to the spec's 32-bit unsigned one, and
//!   `ROWS_BOTTOM_UP`.
//! - [`RenderOp::TexCopyImage`]/[`RenderOp::TexCopySubImage`] as a
//!   GPU-side texture-to-texture copy from the draw surface -- no CPU
//!   round trip, since the surface's internal colour format already
//!   matches every texture object's.
//! - Depth test and mask, blend func/func-separate/equation, polygon
//!   offset, alpha test, cull face and front face (POINTS/LINES-family
//!   primitives are never culled, per GL), scissor, viewport (window-space
//!   draws ignore it, per the spec -- viewport is transform-tier), colour
//!   mask, fog (linear/exp/exp2; per-vertex `FOGCOORD` when the format
//!   carries it, else derived from `1 / rhw`, per the window-space rule).
//! - Two-unit multitexture (`CAP_MULTITEXTURE`, `TEXCOORD1`): unit 0 and
//!   unit 1 are each independently enabled/bound/`TEX_ENV`'d, per the spec
//!   (`TEXTURE_2D` is a per-unit toggle with no rule coupling the units,
//!   matching GL 1.1/`ARB_multitexture`). When both are active, unit 1's
//!   texel cascades onto unit 0's result the way GL 1.1's fixed-function
//!   multitexture does (see [`combine_formula`]'s doc comment); when only
//!   one is active, that unit alone textures the draw, sourced from its
//!   own texcoord (see [`Renderer::pipeline_key_from_state`]'s doc
//!   comment). Units 2 and 3 (`TEXCOORD2`/`3`) remain out of scope:
//!   `MAX_TEXTURE_UNITS` is 2.
//! - `TEXGEN`/`TEXGEN_PLANE` (`CAP_TRANSFORM`), per unit and per
//!   coordinate (`S`/`T` independently enabled -- the first client's own
//!   usage pattern): `OBJECT_LINEAR`, `EYE_LINEAR` and `SPHERE_MAP`,
//!   computed CPU-side in [`Renderer::op_draw_inline_gl`] and folded
//!   straight into the existing `texcoord0`/`texcoord1` fields (no new
//!   WGSL). `NORMAL` -- needed for `EYE_LINEAR`/`SPHERE_MAP`'s eye-space
//!   normal -- is now extracted by [`parse_gl_vertices`] rather than
//!   merely walked-and-discarded, transformed by the modelview's
//!   inverse-transpose ([`state::Mat4::transform_normal3`]), GL 1.1's
//!   correct rule (not the modelview itself, which only agrees under
//!   pure rotation). `DRAW_INLINE` (GL-space) only; the still-deferred
//!   `DRAW_ARRAYS`/`DRAW_ELEMENTS` (GL-space) don't yet extract `NORMAL`
//!   in their own vertex-fetch path either, so texgen there is a
//!   follow-up once that draw shape lands.
//!
//! Deferred to M3: `DRAW_ARRAYS`/`DRAW_ELEMENTS` (GL-space only -- their
//! `_WIN` window-space counterparts are implemented), lighting
//! (`LIGHT`/`LIGHT_MODEL`/`MATERIAL`/`COLOR_MATERIAL`), `CLIP_PLANE` user
//! clipping, texture units beyond 1, texel-space texture coordinates.
//! Every one of these returns
//! [`RenderError::Unimplemented`] rather than panicking.
//! (`TEX_PALETTE` is not in this list: it's spec-optional and Copperline
//! correctly never advertises it, so `ring.rs` rejects it as
//! `E_BAD_OPCODE` before it ever reaches this module -- see `ring.rs`'s
//! own doc comment.)
//!
//! ## Two traps the spec calls out
//!
//! - **Clip-space depth convention.** GL's clip space is `z in [-1, 1]`;
//!   wgpu's is `z in [0, 1]`. Window-space vertices already carry final
//!   `[0, 1]` surface depth (the spec: "`z` is depth in `0..1`"), so no
//!   fixup is needed on that path. [`gl_clip_z_to_wgpu`] is the fixup
//!   [`Renderer::op_draw_inline_gl`] needs (generalised to an arbitrary
//!   `DEPTH_RANGE` right there, rather than adding a second helper --
//!   see that function's own doc comment).
//! - **`CLAMP` has no border colour.** [`tex_wrap_to_address_mode`] maps
//!   both `CLAMP` and `CLAMP_TO_EDGE` to `wgpu::AddressMode::ClampToEdge`
//!   and never to `ClampToBorder`, via [`state::TexWrap::effective`].
//!
//! ## Structure
//!
//! One WGSL shader template ([`SHADER_TEMPLATE`]) specialised by
//! [`PipelineKey`] (texturing, texenv mode, alpha test, shading, fog),
//! with pipelines cached by that key plus the blend/depth/cull state and
//! the target surface format ([`Renderer::pipeline_for`]). Lighting
//! ([`apply_lighting`]) is the one `CAP_TRANSFORM` feature that does
//! *not* live in this shader: GL 1.1 fixed-function lighting is
//! per-vertex, and every GL-space vertex is already fully transformed
//! on the CPU before it ever reaches wgpu (see `GlVertex`'s `to_gpu`
//! closure), so lighting is computed there too, producing a final lit
//! colour the shader treats exactly like an ordinary vertex colour --
//! no shader or `PipelineKey` changes needed for it at all.
//!
//! Vertex parsing, triangulation (including the spec's normative quad/
//! polygon/strip/fan decomposition and provoking-vertex selection),
//! colour unpacking and format/wrap/filter mapping are pure functions with
//! no GPU dependency, tested directly. Anything that needs a live device
//! (pipeline creation, an actual draw) is gated behind
//! [`Renderer::for_testing`] and skips cleanly with no adapter, per
//! `tests/README.md`'s asset-gated pattern.

use super::dispatch::{DrawVertices, QueryResult, RenderOp};
use super::glsl;
use super::proto::{self, Ref, RefSpace, VertexFormat};
use super::state::{
    self, BlendEquation, BlendFactor, ColorMaterialMode, CompareFunc, Face, FogMode, FrontFace,
    Mat4, MatrixMode, Namespace, PolygonMode, PrimitiveType, ShadeModel, ShaderKind, State,
    Surface, SurfaceFormat as WireSurfaceFormat, TexEnvMode, TexFilter, TexFormat, TexGenMode,
    TexWrap, VertexAttribType,
};
use std::collections::HashMap;
use std::fmt;

/// `Renderer`'s GPU-resource maps are keyed by this, not a bare object
/// id: investigating `CAP_SHARED_CONTEXTS` surfaced that they previously
/// were not partitioned by context *at all* -- a single `Renderer`
/// instance already serves every context on the board (`board.rs`'s
/// `C3dBoard` owns one `Renderer` alongside `Vec<ContextSlot>`, each
/// with its own independent `state::State`), yet every one of these
/// maps was keyed purely by id. Two concurrently-live *private*
/// contexts that happened to reuse the same texture/buffer/shader/
/// program/renderbuffer/surface id already silently aliased each
/// other's GPU resources -- a latent cross-context isolation bug this
/// capability's own namespacing fix also happens to correct, since it
/// requires real partitioning to exist before "two partitions collapse
/// into one shared group" is a coherent idea at all. `surfaces` is keyed
/// by `Namespace::Private(state.context_index())` unconditionally
/// (never `state.namespace()`) since surfaces are never shareable, per
/// the spec, regardless of a context's `CTX_SHARE_GROUP`; every other
/// map here uses `state.namespace()` directly, so two contexts in the
/// same share group transparently land on the same key -- no extra
/// lookup/translation needed anywhere else in this file.
type PartKey = (Namespace, u32);

// ---------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------

/// Everything that can go wrong executing a [`RenderOp`] or setting up the
/// renderer itself. Never raised via `panic!`/`unwrap`/`expect` on
/// anything derived from trace or wire data.
#[derive(Debug)]
pub enum RenderError {
    /// No adapter at all -- neither hardware nor software -- was
    /// available. Distinct from a normal "software only" CI run, which is
    /// not an error (see the module doc comment).
    NoAdapter,
    /// `Adapter::request_device` failed.
    DeviceRequest(String),
    /// This op, or this particular shape of it, is not implemented in this
    /// milestone. Carries a short reason so a runner can print something
    /// more useful than "unsupported".
    Unimplemented(&'static str),
    /// A ref or backing location this renderer was asked to read/write
    /// could not be resolved by the caller's [`Memory`] implementation.
    BadMemory(String),
    /// The op referenced a surface or texture id that either does not
    /// exist in `state` or was never defined on the GPU side.
    UnknownObject(&'static str, u32),
    /// A vertex or texel payload was shorter than its format/dimensions
    /// require.
    ShortPayload(&'static str),
    /// A guest-controlled count/size this renderer was asked to honour
    /// exceeds a sane internal bound this milestone enforces -- distinct
    /// from [`RenderError::ShortPayload`] (too little data) and from the
    /// spec's own `E_LIMIT` (a *decode-time* protocol error `ring.rs`
    /// raises when it can check a value against a reported limit; some
    /// values, like `DRAW_ARRAYS_WIN`/`DRAW_ELEMENTS_WIN`'s `count`,
    /// cannot be checked until this module tries to act on them). Exists
    /// so an absurd guest-supplied count (e.g. `count = 0xFFFF_FFFF`)
    /// becomes an ordinary `Err` instead of an allocator abort.
    LimitExceeded(&'static str),
    /// A GPU-side operation (texture/buffer creation, mapping) failed.
    Gpu(String),
    /// A GL-semantic error a dispatched op detected only once it had the
    /// GPU-side state to check (e.g. `UNIFORM`'s `location` against the
    /// program's actual compiled interface) -- `Renderer`'s op functions
    /// have no direct access to any context's `State` to call
    /// `raise_gl_error` on themselves (see this module's architecture
    /// notes), so the caller (`board.rs`) is responsible for applying
    /// this to the submitting context once `execute` returns it here.
    /// Not a protocol error and never logged as one: a perfectly normal,
    /// spec-required outcome for a misused-but-valid object.
    GlError(state::GlError),
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RenderError::NoAdapter => write!(f, "no wgpu adapter available (hardware or software)"),
            RenderError::DeviceRequest(e) => write!(f, "wgpu device request failed: {e}"),
            RenderError::Unimplemented(what) => {
                write!(f, "not implemented in this milestone: {what}")
            }
            RenderError::BadMemory(e) => write!(f, "memory access failed: {e}"),
            RenderError::UnknownObject(kind, id) => write!(f, "unknown {kind} id {id}"),
            RenderError::ShortPayload(what) => write!(f, "payload too short for {what}"),
            RenderError::LimitExceeded(what) => write!(f, "exceeds an internal limit: {what}"),
            RenderError::Gpu(e) => write!(f, "GPU error: {e}"),
            RenderError::GlError(e) => write!(f, "GL error: {e:?}"),
        }
    }
}

impl std::error::Error for RenderError {}

// ---------------------------------------------------------------------
// Memory: how the renderer reaches ref'd and surface-backing bytes
// ---------------------------------------------------------------------

/// Where a byte range named by a [`Ref`] or a [`state::Backing`] actually
/// lives. The renderer never touches the aperture or guest memory model
/// itself (it has none -- that is the board/runner's concern), so every
/// read or write of guest-visible memory goes through this trait, which
/// the caller (the conformance-trace runner, or eventually the board
/// layer) implements over whatever it uses to model those address spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemLoc {
    Aperture(u32),
    Guest(u32),
}

impl MemLoc {
    pub fn from_ref(r: Ref) -> MemLoc {
        match r.space {
            RefSpace::Aperture => MemLoc::Aperture(r.address),
            RefSpace::Guest => MemLoc::Guest(r.address),
        }
    }

    pub fn from_backing(b: state::Backing) -> MemLoc {
        match b {
            state::Backing::Aperture(a) => MemLoc::Aperture(a),
            state::Backing::Guest(a) => MemLoc::Guest(a),
        }
    }
}

/// A surface's backing location, offset by `extra` bytes -- one row of a
/// [`RenderOp::SurfaceReadback`] or [`RenderOp::SurfaceUpload`] rectangle
/// that does not start at the surface's own first row/column, per
/// `def.stride_bytes` and the rectangle's own `x`/`y`.
fn offset_backing(b: state::Backing, extra: u32) -> MemLoc {
    match b {
        state::Backing::Aperture(a) => MemLoc::Aperture(a + extra),
        state::Backing::Guest(a) => MemLoc::Guest(a + extra),
    }
}

/// The same shift as [`offset_backing`], for a [`Ref`] destination
/// instead of a surface's own backing -- [`RenderOp::ReadPixels`]'s
/// `dest` (an arbitrary caller-chosen buffer, not the surface itself),
/// written one row at a time at its own caller-specified `row_bytes`
/// stride, and `DRAW_ARRAYS_WIN`/`DRAW_ELEMENTS_WIN`'s per-vertex
/// array reads, where `extra` is `index * stride_bytes` for a
/// guest-chosen `index` of potentially large magnitude. `None` if
/// `r.address + extra` would overflow `u32` -- a `checked_add` rather
/// than a plain `+` specifically because those array-read callers are the
/// first to feed this helper an `extra` whose size is guest-controlled
/// rather than bounded by an already-validated rectangle/row count.
fn offset_ref(r: Ref, extra: u32) -> Option<MemLoc> {
    let address = r.address.checked_add(extra)?;
    Some(match r.space {
        RefSpace::Aperture => MemLoc::Aperture(address),
        RefSpace::Guest => MemLoc::Guest(address),
    })
}

/// The renderer's view of guest-visible memory: read for texture/array
/// data, write for a surface readback landing back in backing memory.
///
/// `read` takes `&mut self`, not `&self`: a [`MemLoc::Guest`] read
/// (`CAP_GUESTMEM`) has no borrowed home to lend a slice from the way an
/// aperture read does -- the implementation must copy guest bytes into a
/// scratch buffer it owns, which needs `&mut` to fill. Every caller in
/// this module already holds `&mut dyn Memory`, so this costs nothing at
/// the call sites.
pub trait Memory {
    fn read(&mut self, loc: MemLoc, len: usize) -> Option<&[u8]>;
    fn write(&mut self, loc: MemLoc, data: &[u8]) -> bool;
}

// ---------------------------------------------------------------------
// Pure logic: colour, vertex decode, triangulation, format mapping
// ---------------------------------------------------------------------

/// Unpacks `COLOR_PACKED`'s `0xRRGGBBAA` word (unnormalised bytes) to
/// `0..1` floats, per the spec's "the device scales to `0..1`".
pub fn unpack_color(word: u32) -> [f32; 4] {
    let r = ((word >> 24) & 0xFF) as f32 / 255.0;
    let g = ((word >> 16) & 0xFF) as f32 / 255.0;
    let b = ((word >> 8) & 0xFF) as f32 / 255.0;
    let a = (word & 0xFF) as f32 / 255.0;
    [r, g, b, a]
}

/// The fixup a GL-space (`CAP_TRANSFORM`, M3) vertex pipeline needs at the
/// clip-space boundary: GL's `z in [-1, 1]` mapped to wgpu's `z in [0,
/// 1]`, given the clip-space `w` the division still has to happen against.
/// `clip_z_gl` and `clip_w` are pre-perspective-divide clip-space values;
/// the result is the `z` component wgpu expects in the same (still
/// undivided) clip space, i.e. `clip_z_wgpu = (clip_z_gl + clip_w) / 2`,
/// which divides to `(ndc_z_gl + 1) / 2 in [0, 1]` exactly as OpenGL's own
/// `glDepthRange`-less mapping would.
///
/// Window-space draws (this milestone's whole scope) never call this: the
/// spec hands over `z` already in `[0, 1]`, the surface-pixel convention,
/// with no clip-space step at all. It is included and tested now so the
/// GL-space vertex path M3 adds does not have to rediscover it.
pub fn gl_clip_z_to_wgpu(clip_z_gl: f32, clip_w: f32) -> f32 {
    (clip_z_gl + clip_w) * 0.5
}

/// A 3-vector normalised to unit length, or `(0, 0, 1)` for a
/// (degenerate) zero-length input -- an arbitrary but total fallback, the
/// same shape as [`state::Mat4::inverse`]'s singular-matrix substitution:
/// keeps every caller a pure total function instead of propagating `NaN`
/// from a `0/0` division.
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-12 {
        return [0.0, 0.0, 1.0];
    }
    [v[0] / len, v[1] / len, v[2] / len]
}

/// GL 1.1 fixed-function per-vertex lighting (`CAP_TRANSFORM`,
/// `c3d.md`'s "Lighting, clipping and texgen"), section 2.13.1's
/// equation exactly: Blinn-Phong (the halfway vector, not a mirror
/// reflection), per-light ambient/diffuse/specular summed with the
/// scene's global ambient and the material's emission, each light
/// scaled by its own distance/spot attenuation. Returns `vertex_color`
/// unchanged when `LIGHTING` is disabled -- the caller need not branch.
///
/// Everything here operates in **eye space**: `eye_pos`/`eye_normal` are
/// the vertex's already-eye-space position/normal (`modelview`-
/// transformed, the same ones [`apply_texgen`] uses), and
/// `state::Light::position`/`spot_direction` are *already* eye-space
/// too -- `State::set_light` transforms them at `LIGHT` dispatch time,
/// per the spec's "transformed by the current modelview at the time of
/// the command" rule, so there is no further transform to do here.
///
/// Two-sided lighting (`LIGHT_MODEL_TWO_SIDE`) is GL's own per-vertex
/// rule (section 2.13.1), not a per-triangle facing test: if the
/// (eye-space) normal points away from the eye vector, the back
/// material is used with the normal negated. `COLOR_MATERIAL`
/// substitutes `vertex_color` for the tracked component(s) of whichever
/// material (front/back) that resolves to, before any of the above.
fn apply_lighting(
    state: &State,
    eye_pos: [f32; 3],
    eye_normal: [f32; 3],
    vertex_color: [f32; 4],
) -> [f32; 4] {
    if !state.is_enabled(state::Capability::Lighting) {
        return vertex_color;
    }

    // `LIGHT_MODEL_LOCAL_VIEWER`: `false` (GL's default) treats the eye
    // as infinitely far down `+Z`, a fixed view direction for every
    // vertex; `true` is the "correct" per-vertex direction to the actual
    // (eye-space-origin) eye position.
    let eye_dir = if state.light_model.local_viewer {
        normalize3([-eye_pos[0], -eye_pos[1], -eye_pos[2]])
    } else {
        [0.0, 0.0, 1.0]
    };

    let n = normalize3(eye_normal);
    let facing_away = state.light_model.two_side
        && (n[0] * eye_dir[0] + n[1] * eye_dir[1] + n[2] * eye_dir[2]) < 0.0;
    let (face, n) = if facing_away {
        (Face::Back, [-n[0], -n[1], -n[2]])
    } else {
        (Face::Front, n)
    };
    let material = match face {
        Face::Back => &state.material_back,
        _ => &state.material_front,
    };
    // `COLOR_MATERIAL` only overrides a material this draw actually
    // resolved to, per its own `face` -- `FrontAndBack` always applies,
    // `Front`/`Back` only when they match the face lighting just chose.
    let color_material_applies = state.enables.color_material
        && matches!(
            (state.color_material.face, face),
            (Face::FrontAndBack, _) | (Face::Front, Face::Front) | (Face::Back, Face::Back)
        );
    let (ambient, diffuse, specular, emission) = if color_material_applies {
        let a = match state.color_material.mode {
            ColorMaterialMode::Ambient | ColorMaterialMode::AmbientAndDiffuse => vertex_color,
            _ => material.ambient,
        };
        let d = match state.color_material.mode {
            ColorMaterialMode::Diffuse | ColorMaterialMode::AmbientAndDiffuse => vertex_color,
            _ => material.diffuse,
        };
        let s = match state.color_material.mode {
            ColorMaterialMode::Specular => vertex_color,
            _ => material.specular,
        };
        let e = match state.color_material.mode {
            ColorMaterialMode::Emission => vertex_color,
            _ => material.emission,
        };
        (a, d, s, e)
    } else {
        (
            material.ambient,
            material.diffuse,
            material.specular,
            material.emission,
        )
    };

    let mut rgb = [
        emission[0] + ambient[0] * state.light_model.ambient[0],
        emission[1] + ambient[1] * state.light_model.ambient[1],
        emission[2] + ambient[2] * state.light_model.ambient[2],
    ];

    for (i, light) in state.lights.0.iter().enumerate() {
        if !state.enables.light.get(i).copied().unwrap_or(false) {
            continue;
        }
        let directional = light.position[3] == 0.0;
        let (l, attenuation) = if directional {
            (
                normalize3([light.position[0], light.position[1], light.position[2]]),
                1.0,
            )
        } else {
            let d = [
                light.position[0] - eye_pos[0],
                light.position[1] - eye_pos[1],
                light.position[2] - eye_pos[2],
            ];
            let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let atten = 1.0
                / (light.constant_attenuation
                    + light.linear_attenuation * dist
                    + light.quadratic_attenuation * dist * dist)
                    .max(1e-8);
            (normalize3(d), atten)
        };

        // `SPOT_CUTOFF`'s GL default, `180.0`, means "not a spotlight" --
        // every other legal value is `0..=90`.
        let spot = if light.spot_cutoff >= 180.0 {
            1.0
        } else {
            let spot_dir = normalize3(light.spot_direction);
            let cos_angle = -l[0] * spot_dir[0] - l[1] * spot_dir[1] - l[2] * spot_dir[2];
            let cos_cutoff = light.spot_cutoff.to_radians().cos();
            if cos_angle < cos_cutoff {
                0.0
            } else {
                cos_angle.max(0.0).powf(light.spot_exponent)
            }
        };
        let attenuation = attenuation * spot;
        if attenuation <= 0.0 {
            continue;
        }

        let n_dot_l = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
        let half = normalize3([l[0] + eye_dir[0], l[1] + eye_dir[1], l[2] + eye_dir[2]]);
        let n_dot_h = (n[0] * half[0] + n[1] * half[1] + n[2] * half[2]).max(0.0);
        // `0.0.powf(0.0) == 1.0` in IEEE 754 (and GL's own convention),
        // so a zero `SHININESS` still lights correctly at `n_dot_h == 0`.
        let spec_factor = if n_dot_l > 0.0 {
            n_dot_h.powf(material.shininess)
        } else {
            0.0
        };

        for c in 0..3 {
            let ambient_term = ambient[c] * light.ambient[c];
            let diffuse_term = n_dot_l * diffuse[c] * light.diffuse[c];
            let specular_term = spec_factor * specular[c] * light.specular[c];
            rgb[c] += attenuation * (ambient_term + diffuse_term + specular_term);
        }
    }

    [
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
        diffuse[3],
    ]
}

/// `OBJECT_LINEAR`/`EYE_LINEAR` texgen (GL 1.1 section 2.10.4): the
/// generated coordinate is `dot(pos, plane)`, a plain 4-component dot
/// product of the vertex position and the plane equation. The only
/// difference between the two modes is *which* position/plane pair the
/// caller passes in -- object-space vertex with the object plane, or
/// eye-space vertex with the eye plane (already transformed by the
/// inverse modelview at `TEXGEN_PLANE` command time, per
/// `state::State::set_texgen_plane` -- this function does no further
/// transform, it only takes the dot product). `pos`'s `w` is the vertex's
/// own `w` (usually `1.0`), included in the dot product exactly as GL's
/// `p1*x + p2*y + p3*z + p4*w` formula requires.
fn linear_texgen(pos: [f32; 4], plane: [f32; 4]) -> f32 {
    pos[0] * plane[0] + pos[1] * plane[1] + pos[2] * plane[2] + pos[3] * plane[3]
}

/// `SPHERE_MAP` texgen (GL 1.1 section 2.10.4's normative formula): given
/// the eye-space vertex position and the eye-space normal (both
/// normalised internally by this function, regardless of the `NORMALIZE`
/// capability -- the reflection formula below needs unit vectors, and GL
/// specifies the sphere-map derivation independently of that cap), returns
/// `(s, t)`.
///
/// ```text
/// u = normalize(eye_pos)            // vector from the eye (origin in eye
///                                    // space) to the vertex
/// n = normalize(eye_normal)
/// r = u - 2 * n * dot(n, u)         // reflection of u about n
/// m = 2 * sqrt(rx^2 + ry^2 + (rz + 1)^2)
/// s = rx / m + 0.5
/// t = ry / m + 0.5
/// ```
///
/// `m == 0` only when `r == (0, 0, -1)` exactly (the reflection points
/// straight back at the viewer) -- GL leaves this undefined; this
/// function substitutes the map's own centre `(0.5, 0.5)` rather than
/// dividing by zero.
fn sphere_map_texgen(eye_pos: [f32; 3], eye_normal: [f32; 3]) -> (f32, f32) {
    let u = normalize3(eye_pos);
    let n = normalize3(eye_normal);
    let dot_nu = n[0] * u[0] + n[1] * u[1] + n[2] * u[2];
    let r = [
        u[0] - 2.0 * n[0] * dot_nu,
        u[1] - 2.0 * n[1] * dot_nu,
        u[2] - 2.0 * n[2] * dot_nu,
    ];
    let m = 2.0 * (r[0] * r[0] + r[1] * r[1] + (r[2] + 1.0) * (r[2] + 1.0)).sqrt();
    if m < 1e-8 {
        return (0.5, 0.5);
    }
    (r[0] / m + 0.5, r[1] / m + 0.5)
}

/// Applies `unit`'s `TEXGEN`/`TEXGEN_PLANE` state to one texture
/// coordinate pair, overriding whichever of `s`/`t` has `TEXTURE_GEN_S`/
/// `TEXTURE_GEN_T` enabled (the two are independently enabled per the
/// spec -- a vertex can have `S` generated and `T` taken from the vertex
/// data in the same draw). `obj_pos` is the vertex's object-space
/// position (for `OBJECT_LINEAR`); `eye_pos`/`eye_normal` are its
/// eye-space position/normal (for `EYE_LINEAR`/`SPHERE_MAP`). Returns
/// `tc` unchanged, component by component, for any coordinate whose
/// `TEXTURE_GEN_*` is disabled.
#[allow(clippy::too_many_arguments)]
fn apply_texgen(
    tc: [f32; 2],
    gen_s: bool,
    gen_t: bool,
    texgen: &state::TexGenUnit,
    obj_pos: [f32; 4],
    eye_pos: [f32; 4],
    eye_normal: [f32; 3],
) -> [f32; 2] {
    if !gen_s && !gen_t {
        return tc;
    }
    // Computed lazily (not per-coordinate): both `S` and `T` can be
    // `SPHERE_MAP` at once and must agree on the same `u`/`n`/`r`.
    let sphere = if texgen.mode_s == TexGenMode::SphereMap || texgen.mode_t == TexGenMode::SphereMap
    {
        Some(sphere_map_texgen(
            [eye_pos[0], eye_pos[1], eye_pos[2]],
            eye_normal,
        ))
    } else {
        None
    };
    let mut out = tc;
    if gen_s {
        out[0] = match texgen.mode_s {
            TexGenMode::ObjectLinear => linear_texgen(obj_pos, texgen.object_plane_s),
            TexGenMode::EyeLinear => linear_texgen(eye_pos, texgen.eye_plane_s),
            TexGenMode::SphereMap => {
                sphere
                    .expect("computed above when either coord is SphereMap")
                    .0
            }
        };
    }
    if gen_t {
        out[1] = match texgen.mode_t {
            TexGenMode::ObjectLinear => linear_texgen(obj_pos, texgen.object_plane_t),
            TexGenMode::EyeLinear => linear_texgen(eye_pos, texgen.eye_plane_t),
            TexGenMode::SphereMap => {
                sphere
                    .expect("computed above when either coord is SphereMap")
                    .1
            }
        };
    }
    out
}

/// GL 1.1 texture-matrix application: `(s, t)` is extended to the full
/// texture coordinate `(s, t, 0, 1)`, transformed by the unit's texture
/// matrix (the top of its own stack -- see
/// [`state::State::texture_matrix`]), and the transformed `q` divided
/// back out per GL's fixed-function rule. Applied *after* texgen, per GL
/// 1.1's pipeline order (generated coordinates are transformed like
/// supplied ones). The `q` divide happens per **vertex** here, not per
/// fragment -- the wire format has no per-texcoord projective `q` in
/// version 1 (the spec's one-`rhw` rule), so a projective texture matrix
/// gets the same per-vertex approximation period fixed-function hardware
/// gave it; the common translate/scale/rotate texture matrices keep
/// `q == 1` and are exact. A `q` of ~0 (degenerate projective matrix,
/// legal wire input) falls back to the undivided values rather than
/// dividing by zero -- same never-NaN discipline as `sphere_map_texgen`'s
/// `m == 0` guard and the transform path's `safe_w`.
fn apply_texture_matrix(m: &Mat4, tc: [f32; 2]) -> [f32; 2] {
    let out = m.transform_point([tc[0], tc[1], 0.0, 1.0]);
    let q = out[3];
    if q.abs() < 1e-8 {
        [out[0], out[1]]
    } else {
        [out[0] / q, out[1] / q]
    }
}

/// `TEX_ENV(TEXCOORD_SPACE, TEXEL)`: the scale that converts a texel-
/// space `(s, t)` -- "texels of the bound texture's level 0" -- into
/// the `0..1` normalised span every later pipeline stage (texgen,
/// texture matrix, the sampler itself) already assumes, per `c3d.md`'s
/// "Texture coordinates are normalised ... by default ... or texel-
/// space per unit". `[1.0, 1.0]` (a no-op multiply) for `NORMALISED`
/// (the default) and whenever there's no level 0 to scale against yet
/// (no texture bound, or one bound but never `TEX_IMAGE`d) -- undefined
/// per the spec's own "sampling an undefined level yields undefined
/// colour" rule, so a harmless no-op rather than a divide-by-zero is
/// the reasonable device-internal choice. Reads the texture's *current*
/// level-0 size fresh every call (not cached): `TEX_IMAGE` may redefine
/// it between draws, or even earlier `TEX_IMAGE` calls within one
/// level-defining sequence.
fn texcoord_texel_scale(state: &State, unit: usize) -> [f32; 2] {
    let Some(tu) = state.texture_units.get(unit) else {
        return [1.0, 1.0];
    };
    if tu.coord_space != state::TexCoordSpace::Texel {
        return [1.0, 1.0];
    }
    match state
        .texture(tu.bound_texture)
        .and_then(|t| t.levels.get(&(0, 0)).copied())
    {
        Some(level) if level.width > 0 && level.height > 0 => {
            [1.0 / level.width as f32, 1.0 / level.height as f32]
        }
        _ => [1.0, 1.0],
    }
}

/// [`texcoord_texel_scale`] applied to a raw vertex-supplied `(s, t)`.
fn apply_texcoord_space(state: &State, unit: usize, tc: [f32; 2]) -> [f32; 2] {
    let scale = texcoord_texel_scale(state, unit);
    [tc[0] * scale[0], tc[1] * scale[1]]
}

/// `CLAMP`/`CLAMP_TO_EDGE` both map to wgpu's edge clamp; `CLAMP` never
/// gets a border colour (the spec: "this is the behaviour period software
/// expects and a device must not introduce a border").
pub fn tex_wrap_to_address_mode(wrap: TexWrap) -> wgpu::AddressMode {
    match wrap.effective() {
        TexWrap::Repeat => wgpu::AddressMode::Repeat,
        TexWrap::ClampToEdge | TexWrap::Clamp => wgpu::AddressMode::ClampToEdge,
    }
}

/// `TEXTURE_MIN_FILTER`/`TEXTURE_MAG_FILTER`'s base (non-mipmap) filter.
/// The four mipmap modes collapse to their base filter here; the mipmap
/// component itself is [`tex_filter_mipmap_mode`].
pub fn tex_filter_to_wgpu(filter: TexFilter) -> wgpu::FilterMode {
    match filter {
        TexFilter::Nearest | TexFilter::NearestMipmapNearest | TexFilter::NearestMipmapLinear => {
            wgpu::FilterMode::Nearest
        }
        TexFilter::Linear | TexFilter::LinearMipmapNearest | TexFilter::LinearMipmapLinear => {
            wgpu::FilterMode::Linear
        }
    }
}

/// `TEXTURE_MIN_FILTER`'s mip-selection component: `None` for the two
/// plain (non-mipmap) modes, which must sample level 0 only regardless
/// of how many levels the bound texture object has; `Some` otherwise,
/// naming how to blend between the two nearest levels.
pub fn tex_filter_mipmap_mode(filter: TexFilter) -> Option<wgpu::MipmapFilterMode> {
    match filter {
        TexFilter::Nearest | TexFilter::Linear => None,
        TexFilter::NearestMipmapNearest | TexFilter::LinearMipmapNearest => {
            Some(wgpu::MipmapFilterMode::Nearest)
        }
        TexFilter::NearestMipmapLinear | TexFilter::LinearMipmapLinear => {
            Some(wgpu::MipmapFilterMode::Linear)
        }
    }
}

/// `docs/internals/c3d.md`'s "Surface formats" mapped to a wgpu render
/// target format. The device's own chunky formats that aren't a wgpu
/// native format (`R5G6B5` and friends) are not attachment formats here:
/// the renderer's internal render target is always `Rgba8Unorm`, and
/// conversion to/from a surface's declared wire format happens at
/// readback/upload time ([`convert_from_rgba8`]/[`convert_to_rgba8`]),
/// not by trying to render directly into a 16-bit target.
pub const INTERNAL_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// The fallback depth-only format, used when this adapter doesn't
/// support [`INTERNAL_DEPTH_STENCIL_FORMAT`] (see `Renderer::new`'s
/// feature-detection, the same "request only what this adapter actually
/// advertises" pattern `POLYGON_MODE_LINE`/`_POINT` already use) -- on
/// such an adapter the stencil test (`CAP_PROGRAMMABLE`) silently has no
/// effect, exactly like an unsupported polygon mode silently falls back
/// to `Fill`.
pub const INTERNAL_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// The preferred depth/stencil format: combined storage for both, with a
/// `DepthOnly`-aspect copy still yielding the same well-defined 32-bit
/// float layout [`INTERNAL_DEPTH_FORMAT`] alone does (unlike
/// `Depth24PlusStencil8`, whose depth aspect layout is backend-defined
/// and not safely readable), so `READ_PIXELS(DEPTH)` needs no format-
/// dependent decoding beyond picking the right copy aspect.
pub const INTERNAL_DEPTH_STENCIL_FORMAT: wgpu::TextureFormat =
    wgpu::TextureFormat::Depth32FloatStencil8;

/// Converts one RGBA8 (straight, `0..255` per channel) pixel to the bytes
/// of `fmt`, for [`RenderOp::SurfaceReadback`]. `Depth` is not a colour
/// format and has no encoding here, and cannot in practice: a surface
/// can never be *defined* with `format = Depth` (the spec reserves
/// `DEPTH` to `READ_PIXELS`'s own closed format option, never
/// `SURFACE_DEFINE`'s), so `SurfaceReadback`'s `def.format` -- sourced
/// from the live surface's own declared format -- can never be `Depth`
/// either. `READ_PIXELS` reads depth through its own path instead
/// ([`Self::op_read_pixels`]), with no need for this function.
pub fn encode_pixel(fmt: WireSurfaceFormat, rgba: [u8; 4]) -> Result<Vec<u8>, RenderError> {
    let mut buf = [0u8; 4];
    let n = encode_pixel_into(fmt, rgba, &mut buf)?;
    Ok(buf[..n].to_vec())
}

/// [`encode_pixel`] without the allocation: writes the encoded pixel into
/// the front of `out` and returns how many bytes it wrote (2, 3 or 4 --
/// [`surface_format_bytes_per_pixel`] for `fmt`).
///
/// The readback loops call this once per pixel, so the `Vec` the
/// convenience wrapper above returns was one heap allocation *per pixel*:
/// measured at 61% of a 640x480 `SURFACE_READBACK`'s total time, and the
/// reason readback cost four times its mirror-image upload, which was
/// always allocation-free ([`decode_pixel`] returns `[u8; 4]`).
///
/// `out` must have room for the format's bytes per pixel; a short slice is
/// [`RenderError::ShortPayload`] rather than a panic, since the caller
/// derives its row buffer from guest-supplied width and stride.
pub fn encode_pixel_into(
    fmt: WireSurfaceFormat,
    rgba: [u8; 4],
    out: &mut [u8],
) -> Result<usize, RenderError> {
    let [r, g, b, a] = rgba;
    let bytes: [u8; 4];
    let n = match fmt {
        WireSurfaceFormat::A8r8g8b8 => {
            bytes = [a, r, g, b];
            4
        }
        WireSurfaceFormat::B8g8r8a8 => {
            bytes = [b, g, r, a];
            4
        }
        WireSurfaceFormat::R8g8b8a8 => {
            bytes = [r, g, b, a];
            4
        }
        WireSurfaceFormat::R8g8b8 => {
            bytes = [r, g, b, 0];
            3
        }
        WireSurfaceFormat::B8g8r8 => {
            bytes = [b, g, r, 0];
            3
        }
        WireSurfaceFormat::R5g6b5 => {
            let [hi, lo] = pack565(r, g, b).to_be_bytes();
            bytes = [hi, lo, 0, 0];
            2
        }
        WireSurfaceFormat::R5g6b5Le => {
            let [hi, lo] = pack565(r, g, b).to_le_bytes();
            bytes = [hi, lo, 0, 0];
            2
        }
        WireSurfaceFormat::R5g5b5 => {
            let [hi, lo] = pack555(r, g, b, a).to_be_bytes();
            bytes = [hi, lo, 0, 0];
            2
        }
        WireSurfaceFormat::R5g5b5Le => {
            let [hi, lo] = pack555(r, g, b, a).to_le_bytes();
            bytes = [hi, lo, 0, 0];
            2
        }
        WireSurfaceFormat::Depth => {
            return Err(RenderError::Unimplemented("DEPTH surface readback"));
        }
        WireSurfaceFormat::Stencil => {
            return Err(RenderError::Unimplemented("STENCIL surface readback"));
        }
    };
    out.get_mut(..n)
        .ok_or(RenderError::ShortPayload("encode_pixel destination"))?
        .copy_from_slice(&bytes[..n]);
    Ok(n)
}

/// Bytes per pixel of a wire [`WireSurfaceFormat`], mirroring
/// [`proto::SurfaceFormat::bytes_per_pixel`] (that method lives on the
/// wire-level enum this module doesn't use; `state.rs`'s own
/// [`WireSurfaceFormat`] has no equivalent, so this module supplies one).
pub fn surface_format_bytes_per_pixel(fmt: WireSurfaceFormat) -> u32 {
    match fmt {
        WireSurfaceFormat::R5g6b5
        | WireSurfaceFormat::R5g6b5Le
        | WireSurfaceFormat::R5g5b5
        | WireSurfaceFormat::R5g5b5Le => 2,
        WireSurfaceFormat::A8r8g8b8 | WireSurfaceFormat::B8g8r8a8 | WireSurfaceFormat::R8g8b8a8 => {
            4
        }
        WireSurfaceFormat::R8g8b8 | WireSurfaceFormat::B8g8r8 => 3,
        WireSurfaceFormat::Depth => 4,
        WireSurfaceFormat::Stencil => 1,
    }
}

fn pack565(r: u8, g: u8, b: u8) -> u16 {
    let r5 = (r as u16 * 31 + 127) / 255;
    let g6 = (g as u16 * 63 + 127) / 255;
    let b5 = (b as u16 * 31 + 127) / 255;
    (r5 << 11) | (g6 << 5) | b5
}

fn pack555(r: u8, g: u8, b: u8, a: u8) -> u16 {
    let r5 = (r as u16 * 31 + 127) / 255;
    let g5 = (g as u16 * 31 + 127) / 255;
    let b5 = (b as u16 * 31 + 127) / 255;
    let a1 = if a >= 128 { 1u16 } else { 0 };
    (r5 << 10) | (g5 << 5) | b5 | a1
}

fn unpack565(v: u16) -> (u8, u8, u8) {
    let r5 = (v >> 11) & 0x1F;
    let g6 = (v >> 5) & 0x3F;
    let b5 = v & 0x1F;
    let r = ((r5 << 3) | (r5 >> 2)) as u8;
    let g = ((g6 << 2) | (g6 >> 4)) as u8;
    let b = ((b5 << 3) | (b5 >> 2)) as u8;
    (r, g, b)
}

fn unpack555(v: u16) -> (u8, u8, u8, u8) {
    let r5 = (v >> 10) & 0x1F;
    let g5 = (v >> 5) & 0x1F;
    let b5 = v & 0x1F;
    let a1 = v & 0x1;
    let r = ((r5 << 3) | (r5 >> 2)) as u8;
    let g = ((g5 << 3) | (g5 >> 2)) as u8;
    let b = ((b5 << 3) | (b5 >> 2)) as u8;
    let a = if a1 != 0 { 255u8 } else { 0u8 };
    (r, g, b, a)
}

/// The exact inverse of [`encode_pixel`], for [`RenderOp::SurfaceUpload`]:
/// converts one pixel of `fmt` at `src` back to a straight RGBA8 pixel.
/// `None` if `src` is too short for one pixel of `fmt`, or for `Depth`/
/// `Stencil`, neither a colour format `SURFACE_UPLOAD` ever targets
/// (surfaces are colour render targets; both only ever appear as a
/// `READ_PIXELS` output format).
pub fn decode_pixel(fmt: WireSurfaceFormat, src: &[u8]) -> Option<[u8; 4]> {
    Some(match fmt {
        WireSurfaceFormat::A8r8g8b8 => {
            let [a, r, g, b] = *<&[u8; 4]>::try_from(src.get(..4)?).ok()?;
            [r, g, b, a]
        }
        WireSurfaceFormat::B8g8r8a8 => {
            let [b, g, r, a] = *<&[u8; 4]>::try_from(src.get(..4)?).ok()?;
            [r, g, b, a]
        }
        WireSurfaceFormat::R8g8b8a8 => {
            let [r, g, b, a] = *<&[u8; 4]>::try_from(src.get(..4)?).ok()?;
            [r, g, b, a]
        }
        WireSurfaceFormat::R8g8b8 => {
            let [r, g, b] = *<&[u8; 3]>::try_from(src.get(..3)?).ok()?;
            [r, g, b, 255]
        }
        WireSurfaceFormat::B8g8r8 => {
            let [b, g, r] = *<&[u8; 3]>::try_from(src.get(..3)?).ok()?;
            [r, g, b, 255]
        }
        WireSurfaceFormat::R5g6b5 => {
            let v = u16::from_be_bytes(*<&[u8; 2]>::try_from(src.get(..2)?).ok()?);
            let (r, g, b) = unpack565(v);
            [r, g, b, 255]
        }
        WireSurfaceFormat::R5g6b5Le => {
            let v = u16::from_le_bytes(*<&[u8; 2]>::try_from(src.get(..2)?).ok()?);
            let (r, g, b) = unpack565(v);
            [r, g, b, 255]
        }
        WireSurfaceFormat::R5g5b5 => {
            let v = u16::from_be_bytes(*<&[u8; 2]>::try_from(src.get(..2)?).ok()?);
            let (r, g, b, a) = unpack555(v);
            [r, g, b, a]
        }
        WireSurfaceFormat::R5g5b5Le => {
            let v = u16::from_le_bytes(*<&[u8; 2]>::try_from(src.get(..2)?).ok()?);
            let (r, g, b, a) = unpack555(v);
            [r, g, b, a]
        }
        WireSurfaceFormat::Depth | WireSurfaceFormat::Stencil => return None,
    })
}

/// Converts a texel of `fmt` at `src` into a straight RGBA8 pixel, for
/// texture upload into the renderer's always-RGBA8 sampling textures.
/// `None` if `src` is too short for one texel of `fmt`.
pub fn convert_texel_to_rgba8(fmt: TexFormat, src: &[u8]) -> Option<[u8; 4]> {
    Some(match fmt {
        TexFormat::Rgba8 => {
            if src.len() < 4 {
                return None;
            }
            [src[0], src[1], src[2], src[3]]
        }
        TexFormat::Rgb8 => {
            if src.len() < 3 {
                return None;
            }
            [src[0], src[1], src[2], 255]
        }
        TexFormat::Rgb565 => {
            if src.len() < 2 {
                return None;
            }
            let v = u16::from_be_bytes([src[0], src[1]]);
            let r5 = (v >> 11) & 0x1F;
            let g6 = (v >> 5) & 0x3F;
            let b5 = v & 0x1F;
            [expand5(r5), expand6(g6), expand5(b5), 255]
        }
        TexFormat::Rgba4444 => {
            if src.len() < 2 {
                return None;
            }
            let v = u16::from_be_bytes([src[0], src[1]]);
            let r4 = (v >> 12) & 0xF;
            let g4 = (v >> 8) & 0xF;
            let b4 = (v >> 4) & 0xF;
            let a4 = v & 0xF;
            [expand4(r4), expand4(g4), expand4(b4), expand4(a4)]
        }
        TexFormat::Rgba5551 => {
            if src.len() < 2 {
                return None;
            }
            let v = u16::from_be_bytes([src[0], src[1]]);
            let r5 = (v >> 11) & 0x1F;
            let g5 = (v >> 6) & 0x1F;
            let b5 = (v >> 1) & 0x1F;
            let a1 = v & 0x1;
            [
                expand5(r5),
                expand5(g5),
                expand5(b5),
                if a1 != 0 { 255 } else { 0 },
            ]
        }
        TexFormat::L8 => {
            if src.is_empty() {
                return None;
            }
            [src[0], src[0], src[0], 255]
        }
        TexFormat::La8 => {
            if src.len() < 2 {
                return None;
            }
            [src[0], src[0], src[0], src[1]]
        }
        TexFormat::A8 => {
            if src.is_empty() {
                return None;
            }
            [0, 0, 0, src[0]]
        }
        TexFormat::I8 => {
            // Unindexed: I8 is intensity, R=G=B=A=I, per the spec. A
            // palette-indexed I8 upload goes through
            // `convert_texel_to_rgba8_with_palette` instead, which falls
            // back to this exact arm when no palette is bound for the
            // texture.
            if src.is_empty() {
                return None;
            }
            [src[0], src[0], src[0], src[0]]
        }
        TexFormat::Bgra8 => {
            if src.len() < 4 {
                return None;
            }
            [src[2], src[1], src[0], src[3]] // B,G,R,A -> R,G,B,A
        }
        TexFormat::Depth | TexFormat::DepthStencil => unreachable!(
            "a DEPTH/DEPTH_STENCIL-format texture is never normalized through the \
             always-RGBA8 colour pipeline -- op_tex_image/op_tex_subimage \
             route it to their own depth-specific upload path instead"
        ),
        TexFormat::Rgba32F
        | TexFormat::Rgb32F
        | TexFormat::La32F
        | TexFormat::L32F
        | TexFormat::A32F
        | TexFormat::Rgba16F
        | TexFormat::Rgb16F
        | TexFormat::La16F
        | TexFormat::L16F
        | TexFormat::A16F => unreachable!(
            "a float/half-float-format texture (G8) is never normalized through the \
             always-RGBA8 colour pipeline -- op_tex_image/op_tex_subimage route it to \
             decode_wire_rgba_float instead"
        ),
        TexFormat::Bc1 | TexFormat::Bc2 | TexFormat::Bc3 => unreachable!(
            "a BC1/BC2/BC3-format texture (G9) is never decoded at all -- it stays \
             GPU-natively compressed end to end, op_tex_image/op_tex_subimage route it \
             to their own raw block-copy path instead of any per-texel decode"
        ),
    })
}

/// As [`convert_texel_to_rgba8`], except `TEX_PALETTE`'s contract
/// overrides `I8`'s plain intensity meaning with palette lookup
/// whenever a non-empty `palette` is bound: "with a palette bound, an
/// I8 image is interpreted as indices into it". An index past the end
/// of a shorter-than-256-entry palette has no guest-visible meaning
/// (the spec leaves it undefined) and is not a reason to fail the whole
/// upload, so it decodes to transparent black rather than erroring.
/// Every other format ignores `palette` entirely, matching the spec's
/// "an I8 image" wording -- no other format is ever indexed.
fn convert_texel_to_rgba8_with_palette(
    fmt: TexFormat,
    src: &[u8],
    palette: &[[u8; 4]],
) -> Option<[u8; 4]> {
    if fmt == TexFormat::I8 && !palette.is_empty() {
        let index = *src.first()?;
        return Some(palette.get(index as usize).copied().unwrap_or([0, 0, 0, 0]));
    }
    convert_texel_to_rgba8(fmt, src)
}

fn expand5(v: u16) -> u8 {
    ((v * 255 + 15) / 31) as u8
}
fn expand6(v: u16) -> u8 {
    ((v * 255 + 31) / 63) as u8
}
fn expand4(v: u16) -> u8 {
    ((v * 255 + 7) / 15) as u8
}

/// Bytes per texel of `fmt`, matching [`convert_texel_to_rgba8`]'s reads
/// (for the 8-bit formats) or [`convert_texel_to_rgba_f32`]'s (for the
/// ten G8 float/half-float formats) -- this is the WIRE layout's own
/// per-texel size, independent of how many bytes the GPU texture this
/// renderer stores the decoded result in actually uses (see
/// [`gpu_bytes_per_texel`] for that).
pub fn tex_format_bytes_per_pixel(fmt: TexFormat) -> usize {
    match fmt {
        TexFormat::Rgba8 | TexFormat::Bgra8 | TexFormat::Depth | TexFormat::DepthStencil => 4,
        TexFormat::Rgb8 => 3,
        TexFormat::Rgb565 | TexFormat::Rgba4444 | TexFormat::Rgba5551 | TexFormat::La8 => 2,
        TexFormat::L8 | TexFormat::A8 | TexFormat::I8 => 1,
        TexFormat::Rgba32F => 16,
        TexFormat::Rgb32F => 12,
        TexFormat::La32F | TexFormat::Rgba16F => 8,
        TexFormat::Rgb16F => 6,
        TexFormat::L32F | TexFormat::A32F | TexFormat::La16F => 4,
        TexFormat::L16F | TexFormat::A16F => 2,
        TexFormat::Bc1 | TexFormat::Bc2 | TexFormat::Bc3 => unreachable!(
            "BC1/BC2/BC3 (G9) have no per-texel byte size at all -- the wire unit is a \
             4x4 block (see tex_format_block_bytes), not a texel; callers must branch on \
             TexFormat::is_compressed before ever reaching this function"
        ),
    }
}

/// Bytes per 4x4 block of `fmt` -- `BC1`'s 8 bytes, or `BC2`/`BC3`'s 16
/// (G9, "Compressed textures"). The wire's own unit for these three
/// formats, parallel to [`tex_format_bytes_per_pixel`]'s per-texel one
/// for every other format; `TEX_IMAGE`/`TEX_SUBIMAGE`'s `row_bytes` is
/// `ceil(width/4) * tex_format_block_bytes(fmt)` for a compressed
/// format (c3d.md's own "Compressed textures" paragraph).
pub fn tex_format_block_bytes(fmt: TexFormat) -> usize {
    match fmt {
        TexFormat::Bc1 => 8,
        TexFormat::Bc2 | TexFormat::Bc3 => 16,
        _ => unreachable!("tex_format_block_bytes called with a non-compressed format"),
    }
}

/// The `wgpu` texture format a [`TexFormat`] is stored in on the GPU
/// (G8): every 8-bit format normalizes to [`INTERNAL_COLOR_FORMAT`]
/// (`Rgba8Unorm`), same as before this draft; a 32-bit float format
/// (`RGBA32F`/`RGB32F`/`LA32F`/`L32F`/`A32F`) is `Rgba32Float`; a
/// 16-bit half-float format (`RGBA16F`/`RGB16F`/`LA16F`/`L16F`/`A16F`)
/// is `Rgba16Float`. Narrower channel layouts (`RGB`/`LA`/`L`/`A`) are
/// still stored 4-channel on the GPU, same as `L8`/`LA8`/`A8` already
/// are -- [`convert_texel_to_rgba_f32`] expands them at decode time.
/// `Depth` never reaches this: its own storage
/// ([`INTERNAL_DEPTH_STENCIL_FORMAT`]) is handled entirely outside this
/// always-RGBA-shaped colour-texture path.
pub fn texture_wgpu_format(fmt: TexFormat) -> wgpu::TextureFormat {
    match fmt {
        TexFormat::Rgba32F
        | TexFormat::Rgb32F
        | TexFormat::La32F
        | TexFormat::L32F
        | TexFormat::A32F => wgpu::TextureFormat::Rgba32Float,
        TexFormat::Rgba16F
        | TexFormat::Rgb16F
        | TexFormat::La16F
        | TexFormat::L16F
        | TexFormat::A16F => wgpu::TextureFormat::Rgba16Float,
        TexFormat::Bc1 => wgpu::TextureFormat::Bc1RgbaUnorm,
        TexFormat::Bc2 => wgpu::TextureFormat::Bc2RgbaUnorm,
        TexFormat::Bc3 => wgpu::TextureFormat::Bc3RgbaUnorm,
        TexFormat::Depth | TexFormat::DepthStencil => unreachable!(
            "a DEPTH/DEPTH_STENCIL-format texture never reaches texture_wgpu_format -- it has \
             its own separate storage, texture_depth, outside this always-RGBA colour-texture \
             path"
        ),
        _ => INTERNAL_COLOR_FORMAT,
    }
}

/// GPU-side bytes per texel for `gpu_format` -- `4` for
/// [`INTERNAL_COLOR_FORMAT`] (`Rgba8Unorm`), `8` for `Rgba16Float`, `16`
/// for `Rgba32Float`. The only three formats [`texture_wgpu_format`]
/// ever returns, so this covers every ordinary (non-depth) texture
/// this renderer creates.
fn gpu_bytes_per_texel(gpu_format: wgpu::TextureFormat) -> u32 {
    match gpu_format {
        wgpu::TextureFormat::Rgba16Float => 8,
        wgpu::TextureFormat::Rgba32Float => 16,
        _ => 4,
    }
}

/// Decodes one texel of a `GL_OES_texture_float`/`GL_OES_texture_half_
/// float` format (G8) at `src` to `[r, g, b, a]`, widening a half-float
/// channel to `f32` and expanding a narrower channel layout to RGBA the
/// same way [`convert_texel_to_rgba8`] already does for the 8-bit
/// formats (`RGB` -> `a = 1.0`; `LA` -> `r = g = b = l`; `L` -> `r = g =
/// b = l, a = 1.0`; `A` -> `r = g = b = 0.0`). `None` if `src` is too
/// short for one texel of `fmt`. Every multi-byte field is big-endian,
/// matching this wire's universal packing rule.
fn convert_texel_to_rgba_f32(fmt: TexFormat, src: &[u8]) -> Option<[f32; 4]> {
    fn f32_be(b: &[u8]) -> f32 {
        f32::from_be_bytes([b[0], b[1], b[2], b[3]])
    }
    fn f16_be(b: &[u8]) -> f32 {
        half::f16::from_bits(u16::from_be_bytes([b[0], b[1]])).to_f32()
    }
    Some(match fmt {
        TexFormat::Rgba32F => {
            if src.len() < 16 {
                return None;
            }
            [
                f32_be(&src[0..4]),
                f32_be(&src[4..8]),
                f32_be(&src[8..12]),
                f32_be(&src[12..16]),
            ]
        }
        TexFormat::Rgb32F => {
            if src.len() < 12 {
                return None;
            }
            [
                f32_be(&src[0..4]),
                f32_be(&src[4..8]),
                f32_be(&src[8..12]),
                1.0,
            ]
        }
        TexFormat::La32F => {
            if src.len() < 8 {
                return None;
            }
            let l = f32_be(&src[0..4]);
            [l, l, l, f32_be(&src[4..8])]
        }
        TexFormat::L32F => {
            if src.len() < 4 {
                return None;
            }
            let l = f32_be(&src[0..4]);
            [l, l, l, 1.0]
        }
        TexFormat::A32F => {
            if src.len() < 4 {
                return None;
            }
            [0.0, 0.0, 0.0, f32_be(&src[0..4])]
        }
        TexFormat::Rgba16F => {
            if src.len() < 8 {
                return None;
            }
            [
                f16_be(&src[0..2]),
                f16_be(&src[2..4]),
                f16_be(&src[4..6]),
                f16_be(&src[6..8]),
            ]
        }
        TexFormat::Rgb16F => {
            if src.len() < 6 {
                return None;
            }
            [
                f16_be(&src[0..2]),
                f16_be(&src[2..4]),
                f16_be(&src[4..6]),
                1.0,
            ]
        }
        TexFormat::La16F => {
            if src.len() < 4 {
                return None;
            }
            let l = f16_be(&src[0..2]);
            [l, l, l, f16_be(&src[2..4])]
        }
        TexFormat::L16F => {
            if src.len() < 2 {
                return None;
            }
            let l = f16_be(&src[0..2]);
            [l, l, l, 1.0]
        }
        TexFormat::A16F => {
            if src.len() < 2 {
                return None;
            }
            [0.0, 0.0, 0.0, f16_be(&src[0..2])]
        }
        _ => unreachable!("convert_texel_to_rgba_f32 called with a non-float format"),
    })
}

/// Packs `[r, g, b, a]` into `gpu_format`'s own native little-endian
/// byte layout -- `Rgba32Float`'s 16 bytes (4x`f32`) or `Rgba16Float`'s
/// 8 bytes (4x`f16`, rounding each channel via [`half::f16::from_f32`]).
/// The inverse of reading a texel back off one of this renderer's own
/// float/half-float GPU textures.
fn rgba_f32_to_gpu_bytes(px: [f32; 4], gpu_format: wgpu::TextureFormat, out: &mut Vec<u8>) {
    match gpu_format {
        wgpu::TextureFormat::Rgba32Float => {
            for v in px {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        wgpu::TextureFormat::Rgba16Float => {
            for v in px {
                out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
        }
        _ => unreachable!("rgba_f32_to_gpu_bytes called with a non-float gpu_format"),
    }
}

/// The inverse of [`rgba_f32_to_gpu_bytes`]: decodes one texel's worth
/// of `gpu_format`'s native bytes back to `[r, g, b, a]` `f32`. Used to
/// read a float/half-float texture's existing content back to CPU
/// memory for [`Renderer::generate_mips_for_face`]'s box filter and
/// [`Renderer::define_texture_level_generic`]'s level/face carry-
/// forward, mirroring [`convert_texel_to_rgba8`]'s role for the 8-bit
/// path.
fn gpu_bytes_to_rgba_f32(gpu_format: wgpu::TextureFormat, src: &[u8]) -> [f32; 4] {
    match gpu_format {
        wgpu::TextureFormat::Rgba32Float => [
            f32::from_le_bytes(src[0..4].try_into().expect("4 bytes")),
            f32::from_le_bytes(src[4..8].try_into().expect("4 bytes")),
            f32::from_le_bytes(src[8..12].try_into().expect("4 bytes")),
            f32::from_le_bytes(src[12..16].try_into().expect("4 bytes")),
        ],
        wgpu::TextureFormat::Rgba16Float => {
            let half_at = |b: &[u8]| {
                half::f16::from_bits(u16::from_le_bytes(b.try_into().expect("2 bytes"))).to_f32()
            };
            [
                half_at(&src[0..2]),
                half_at(&src[2..4]),
                half_at(&src[4..6]),
                half_at(&src[6..8]),
            ]
        }
        _ => unreachable!("gpu_bytes_to_rgba_f32 called with a non-float gpu_format"),
    }
}

/// As [`decode_wire_rgba8`], but for one of the ten `GL_OES_texture_
/// float`/`GL_OES_texture_half_float` formats (G8): decodes a `TEX_
/// IMAGE`/`TEX_SUBIMAGE` wire payload straight to a tightly-packed
/// `width`x`height` buffer in [`texture_wgpu_format`]'s own native byte
/// layout -- ready for an unmodified `queue.write_texture`, with no
/// separate "decode to RGBA, then re-encode to the GPU's byte width"
/// pass needed, since [`convert_texel_to_rgba_f32`]/[`rgba_f32_to_gpu_bytes`]
/// already do both steps per texel in one pass here.
fn decode_wire_rgba_float(
    format: TexFormat,
    width: u32,
    height: u32,
    row_bytes: u32,
    data: Ref,
    mem: &mut dyn Memory,
    op_name: &'static str,
) -> Result<Vec<u8>, RenderError> {
    let wire_bpp = tex_format_bytes_per_pixel(format) as u32;
    let needed = (row_bytes.max(wire_bpp * width) as usize) * height as usize;
    let loc = MemLoc::from_ref(data);
    let src = mem
        .read(loc, needed)
        .ok_or_else(|| RenderError::BadMemory(format!("{op_name} ref at {loc:?}")))?;

    let gpu_format = texture_wgpu_format(format);
    let out_bpp = gpu_bytes_per_texel(gpu_format) as usize;
    let mut out = Vec::with_capacity((width * height) as usize * out_bpp);
    for row in 0..height {
        let row_start = row as usize * row_bytes as usize;
        for col in 0..width {
            let texel_start = row_start + col as usize * wire_bpp as usize;
            let texel = src
                .get(texel_start..)
                .and_then(|s| convert_texel_to_rgba_f32(format, s))
                .ok_or(RenderError::ShortPayload(op_name))?;
            rgba_f32_to_gpu_bytes(texel, gpu_format, &mut out);
        }
    }
    Ok(out)
}

/// One parsed window-space vertex: everything a fragment might need,
/// already carrying its `rhw` in the position's fourth component exactly
/// as the wire does, so the vertex shader (not this code) performs the
/// perspective-correct interpolation setup. `x`/`y` are surface pixels,
/// `z` is `0..1`, `w` is `rhw`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WinVertex {
    pub pos: [f32; 4], // x, y, z, rhw
    pub color: [f32; 4],
    pub texcoord0: [f32; 2],
    /// Unit 1's texture coordinate (`CAP_MULTITEXTURE`, `TEXCOORD1`) --
    /// `TEXCOORD0`'s per-unit `CURRENT_TEXCOORD` fallback rule applies here
    /// too, just against unit 1's current value.
    pub texcoord1: [f32; 2],
    /// `FOGCOORD` if the format carries it, else `CURRENT_FOGCOORD` --
    /// the ordinary "omitted component takes the current value" rule.
    /// Whether this or `1 / rhw` is what actually drives the fog
    /// equation is decided by the caller, per the spec's window-space
    /// rule ("fog distance is `FOGCOORD` if present, else derived from
    /// `rhw`") -- a *format-level* decision, not a per-vertex one, so it
    /// isn't made here.
    pub fogcoord: f32,
}

fn read_f32(bytes: &[u8], at: usize) -> Option<f32> {
    let w: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
    Some(f32::from_be_bytes(w))
}

fn read_u32_be(bytes: &[u8], at: usize) -> Option<u32> {
    let w: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
    Some(u32::from_be_bytes(w))
}

/// The byte layout `DRAW_INLINE` (GL-space) and `DRAW_INLINE_WIN`
/// (window-space) share exactly, per `docs/internals/c3d.md`'s "Vertex
/// format" table: only `POS`'s four components' *semantics* differ
/// between the two opcodes (object-space to be transformed vs. window
/// pixels + `rhw`), which is entirely a matter of how a caller
/// interprets `pos`, not how the bytes are walked. [`parse_window_vertices`]
/// and [`parse_gl_vertices`] are both thin wrappers over this shared
/// walk, returning [`WinVertex`]/[`GlVertex`] respectively -- the two
/// structs are structurally identical, but kept distinct types so a
/// caller can never accidentally feed one draw kind's vertices into the
/// other's transform path.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RawVertex {
    pos: [f32; 4],
    color: [f32; 4],
    texcoord0: [f32; 2],
    /// Unit 1's texture coordinate (`CAP_MULTITEXTURE`). `TEXCOORD2`/`3`
    /// (units 2/3) are still out of this milestone's scope -- their bytes
    /// are walked and discarded, same as every optional component was
    /// before multitexture existed at all.
    texcoord1: [f32; 2],
    fogcoord: f32,
    /// Object-space normal (`NORMAL`), or [`state::CurrentVertex::normal`]
    /// when the format omits it. Ignored by [`WinVertex`] (illegal in a
    /// window-space draw), used by [`GlVertex`] for `SPHERE_MAP`/
    /// `EYE_LINEAR` texgen, which need the eye-space normal.
    normal: [f32; 3],
}

/// Parses `count` vertices out of `data`, `format`-interleaved, exactly
/// as `DRAW_INLINE`/`DRAW_INLINE_WIN` lay them out. Every optional
/// component in the format is walked and its words consumed --
/// including ones this milestone doesn't render for every draw kind
/// (`TEXCOORD2`-`3`) -- so a later vertex in the same command parses at
/// the right offset even though this milestone only *uses*
/// `COLOR`/`COLOR_PACKED`/`TEXCOORD0`/`TEXCOORD1`/`FOGCOORD`/`NORMAL`.
/// `NORMAL`'s "illegal in a window-space draw" rule is enforced at the
/// dispatch/decode layer (`ring.rs`'s `check_window_space_format`), not
/// here: both draw kinds still walk its bytes (and this function now
/// extracts its value, since [`GlVertex`] uses it for texgen) to keep
/// later components at the right offset; [`WinVertex`] simply never
/// copies the resulting field out. `current` supplies the value for any
/// component the format omits. `Err` if `data` runs out before `count`
/// vertices are read.
fn parse_vertices_raw(
    data: &[u8],
    format: VertexFormat,
    count: u32,
    current: &state::CurrentVertex,
) -> Result<Vec<RawVertex>, RenderError> {
    let Some(pos_words) = format.pos_words() else {
        return Err(RenderError::ShortPayload("POS_COUNT"));
    };
    let mut out = Vec::with_capacity(count as usize);
    let mut at = 0usize;
    let bad = || RenderError::ShortPayload("vertex");

    for _ in 0..count {
        let mut pos = [0.0f32, 0.0, 0.0, 1.0];
        for (i, slot) in pos.iter_mut().enumerate().take(pos_words as usize) {
            *slot = read_f32(data, at).ok_or_else(bad)?;
            at += 4;
            let _ = i;
        }

        let mut color = current.color;
        if format.has(VertexFormat::COLOR) {
            for c in color.iter_mut() {
                *c = read_f32(data, at).ok_or_else(bad)?;
                at += 4;
            }
        } else if format.has(VertexFormat::COLOR_PACKED) {
            let word = read_u32_be(data, at).ok_or_else(bad)?;
            at += 4;
            color = unpack_color(word);
        }

        let mut normal = current.normal;
        if format.has(VertexFormat::NORMAL) {
            // Illegal in a window-space draw per the spec (E_BAD_ARG); the
            // decode layer is expected to have rejected this already, but
            // this parser still has to consume the words if asked to keep
            // decoding, so it treats it as an ordinary component -- used by
            // GL-space texgen ([`GlVertex`]), ignored by [`WinVertex`].
            normal = [
                read_f32(data, at).ok_or_else(bad)?,
                read_f32(data, at + 4).ok_or_else(bad)?,
                read_f32(data, at + 8).ok_or_else(bad)?,
            ];
            at += 4 * 3;
        }

        let mut texcoord0 = current.texcoord.first().copied().unwrap_or((0.0, 0.0));
        if format.has(VertexFormat::TEXCOORD0) {
            let s = read_f32(data, at).ok_or_else(bad)?;
            let t = read_f32(data, at + 4).ok_or_else(bad)?;
            at += 8;
            texcoord0 = (s, t);
        }
        let mut texcoord1 = current.texcoord.get(1).copied().unwrap_or((0.0, 0.0));
        if format.has(VertexFormat::TEXCOORD1) {
            let s = read_f32(data, at).ok_or_else(bad)?;
            let t = read_f32(data, at + 4).ok_or_else(bad)?;
            at += 8;
            texcoord1 = (s, t);
        }
        for bit in [VertexFormat::TEXCOORD2, VertexFormat::TEXCOORD3] {
            if format.has(bit) {
                at += 8;
                if at > data.len() {
                    return Err(bad());
                }
            }
        }
        let mut fogcoord = current.fogcoord;
        if format.has(VertexFormat::FOGCOORD) {
            fogcoord = read_f32(data, at).ok_or_else(bad)?;
            at += 4;
        }

        out.push(RawVertex {
            pos,
            color,
            texcoord0: [texcoord0.0, texcoord0.1],
            texcoord1: [texcoord1.0, texcoord1.1],
            fogcoord,
            normal,
        });
    }
    Ok(out)
}

/// Parses `count` window-space vertices out of `data`, `format`-
/// interleaved, exactly as `DRAW_INLINE_WIN` lays them out -- see
/// [`parse_vertices_raw`], which this wraps.
pub fn parse_window_vertices(
    data: &[u8],
    format: VertexFormat,
    count: u32,
    current: &state::CurrentVertex,
) -> Result<Vec<WinVertex>, RenderError> {
    Ok(parse_vertices_raw(data, format, count, current)?
        .into_iter()
        .map(|r| WinVertex {
            pos: r.pos,
            color: r.color,
            texcoord0: r.texcoord0,
            texcoord1: r.texcoord1,
            fogcoord: r.fogcoord,
        })
        .collect())
}

/// One parsed GL-space (object-space, `CAP_TRANSFORM`) vertex: `pos` is
/// `(x, y, z, w)` in object space, to be transformed by the current
/// modelview and projection matrices, then mapped through `VIEWPORT` and
/// `DEPTH_RANGE` -- unlike [`WinVertex::pos`], which already carries
/// final window pixels and `rhw`. `color`/`texcoord0`/`fogcoord` are the
/// same wire semantics as [`WinVertex`]'s (this milestone applies no
/// lighting or texgen, so they pass through exactly as parsed, same as
/// the window-space path).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlVertex {
    pub pos: [f32; 4], // object-space x, y, z, w
    pub color: [f32; 4],
    pub texcoord0: [f32; 2],
    pub texcoord1: [f32; 2],
    pub fogcoord: f32,
    /// Object-space normal (`NORMAL`, or [`state::CurrentVertex::normal`]
    /// when the format omits it) -- used by `SPHERE_MAP`/`EYE_LINEAR`
    /// texgen and by [`apply_lighting`], both of which need it
    /// transformed into eye space ([`Mat4::transform_normal3`]).
    pub normal: [f32; 3],
}

/// Parses `count` GL-space vertices out of `data`, `format`-interleaved,
/// exactly as `DRAW_INLINE` lays them out -- see [`parse_vertices_raw`],
/// which this wraps. `NORMAL` is legal in this format (unlike
/// [`parse_window_vertices`]'s draw kind) and feeds both texgen
/// (`SPHERE_MAP`/`EYE_LINEAR`) and [`apply_lighting`].
pub fn parse_gl_vertices(
    data: &[u8],
    format: VertexFormat,
    count: u32,
    current: &state::CurrentVertex,
) -> Result<Vec<GlVertex>, RenderError> {
    Ok(parse_vertices_raw(data, format, count, current)?
        .into_iter()
        .map(|r| GlVertex {
            pos: r.pos,
            color: r.color,
            texcoord0: r.texcoord0,
            texcoord1: r.texcoord1,
            fogcoord: r.fogcoord,
            normal: r.normal,
        })
        .collect())
}

// ---------------------------------------------------------------------
// DRAW_ARRAYS_WIN / DRAW_ELEMENTS_WIN vertex fetch
// ---------------------------------------------------------------------
//
// Unlike `parse_window_vertices`'s single interleaved byte run, each array
// descriptor names its *own* base address and stride, independent of every
// other descriptor's -- so, unlike the inline path, there is no running
// "at" offset to keep in step across attributes: a vertex's position and
// colour (say) may not even share a buffer. That independence is what
// makes a direct per-index fetch (rather than batch-materialising a whole
// array range up front) both correct and simple, and is also why
// `DRAW_ELEMENTS_WIN`'s `min_index`/`max_index` -- including the spec's
// `0xFFFF_FFFF`/`0xFFFF_FFFF` "device scans the indices itself" sentinel --
// are never consulted below: they exist so a device that *does* batch
// (typically a `CAP_TRANSFORM` device amortising the transform/lighting
// cost per unique vertex) knows the working set's size in advance. A
// baseline window-space fetch has no transform to amortise, so it simply
// dereferences whatever index the guest supplies, one vertex at a time,
// which handles every value of `min_index`/`max_index` -- sentinel
// included -- without special-casing any of them.

// GL 1.1 array element type enumerants (`c3d-cmd-draw`'s "Array `type` is
// a GL enumerant" clause: `FLOAT`, `SHORT`, `UNSIGNED_BYTE`, `INT`; the
// same four values double as `DRAW_ELEMENTS*`'s `index_type`, restricted
// to the unsigned ones).
const GL_UNSIGNED_BYTE: u32 = 0x1401;
const GL_SHORT: u32 = 0x1402;
const GL_UNSIGNED_SHORT: u32 = 0x1403;
const GL_INT: u32 = 0x1404;
const GL_UNSIGNED_INT: u32 = 0x1405;
const GL_FLOAT: u32 = 0x1406;

/// Byte size of one array-element component of `elem_type`. `None` for any
/// value outside the spec's accepted four.
fn array_elem_size(elem_type: u32) -> Option<usize> {
    match elem_type {
        GL_UNSIGNED_BYTE => Some(1),
        GL_SHORT => Some(2),
        GL_INT | GL_FLOAT => Some(4),
        _ => None,
    }
}

/// Byte size of one `DRAW_ELEMENTS*` index of `index_type`. `None` for
/// anything but the spec's three unsigned types.
fn index_elem_size(index_type: u32) -> Option<usize> {
    match index_type {
        GL_UNSIGNED_BYTE => Some(1),
        GL_UNSIGNED_SHORT => Some(2),
        GL_UNSIGNED_INT => Some(4),
        _ => None,
    }
}

/// Reads one array index of `index_type` at byte offset `at`, per
/// `DRAW_ELEMENTS*`'s tightly-packed (no stride field) index buffer.
fn read_index(bytes: &[u8], at: usize, index_type: u32) -> Option<u32> {
    match index_type {
        GL_UNSIGNED_BYTE => bytes.get(at).map(|b| *b as u32),
        GL_UNSIGNED_SHORT => {
            let w: [u8; 2] = bytes.get(at..at + 2)?.try_into().ok()?;
            Some(u16::from_be_bytes(w) as u32)
        }
        GL_UNSIGNED_INT => {
            let w: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
            Some(u32::from_be_bytes(w))
        }
        _ => None,
    }
}

/// Reads one array component at byte offset `at`, applying the spec's GL
/// array conversion rules: `FLOAT` straight through, `SHORT`/`INT` as
/// plain (unnormalised) integer values ("`SHORT` positions and texcoords
/// as integers"), `UNSIGNED_BYTE` normalised `0..1` ("`UNSIGNED_BYTE`
/// colours normalised to `0..1`" -- applied uniformly here since the wire
/// format gives no other signal for a non-colour attribute using it).
fn read_array_scalar(bytes: &[u8], at: usize, elem_type: u32) -> Option<f32> {
    match elem_type {
        GL_FLOAT => read_f32(bytes, at),
        GL_SHORT => {
            let w: [u8; 2] = bytes.get(at..at + 2)?.try_into().ok()?;
            Some(i16::from_be_bytes(w) as f32)
        }
        GL_INT => {
            let w: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
            Some(i32::from_be_bytes(w) as f32)
        }
        GL_UNSIGNED_BYTE => bytes.get(at).map(|b| *b as f32 / 255.0),
        _ => None,
    }
}

/// A non-position array descriptor's actual component count: the wire's
/// bits `31:28` override the vertex-format table's default ("`0` meaning
/// the table's default"), matching real GL's per-pointer `size` parameter
/// (`glColorPointer`'s `3`/`4`, `glTexCoordPointer`'s `1`-`4`). `Err` if
/// the result isn't a legal component count (`1..=4`). **Not** for `POS`
/// -- see [`pos_component_count`], which the spec restricts to a
/// narrower range.
fn descriptor_component_count(array_type: u32, table_default: u32) -> Result<u32, RenderError> {
    let n = (array_type >> 28) & 0xF;
    let n = if n == 0 { table_default } else { n };
    if (1..=4).contains(&n) {
        Ok(n)
    } else {
        Err(RenderError::ShortPayload("array component count"))
    }
}

/// The position array descriptor's component count -- same override rule
/// as [`descriptor_component_count`], but validated against the spec's own
/// narrower range for `POS` specifically: `c3d-cmd-draw`'s "positions may
/// be `2`, `3` or `4` components" (unlike every other attribute, `1` is
/// not a legal position component count -- there is no `glVertex1f`).
fn pos_component_count(array_type: u32, table_default: u32) -> Result<u32, RenderError> {
    let n = (array_type >> 28) & 0xF;
    let n = if n == 0 { table_default } else { n };
    if (2..=4).contains(&n) {
        Ok(n)
    } else {
        Err(RenderError::ShortPayload("position array component count"))
    }
}

/// Reads `ncomp` components of one vertex's worth of `desc`'s array at
/// `index`, resolving `desc`'s own `ref` (base address) and `stride_bytes`
/// (`0` meaning tightly packed: `ncomp * element size`). Padded to `[f32;
/// 4]`; only the first `ncomp` entries are meaningful.
fn read_array_attribute(
    desc: &proto::ArrayDescriptor,
    ncomp: u32,
    index: u32,
    mem: &mut dyn Memory,
) -> Result<[f32; 4], RenderError> {
    let elem_type = desc.array_type & 0xFFFF;
    let elem_size =
        array_elem_size(elem_type).ok_or(RenderError::ShortPayload("array element type"))?;
    let stride = if desc.stride_bytes == 0 {
        ncomp * elem_size as u32
    } else {
        desc.stride_bytes
    };
    let extra = u32::try_from(u64::from(index) * u64::from(stride))
        .map_err(|_| RenderError::BadMemory("array offset overflowed 32-bit addressing".into()))?;
    let loc = offset_ref(desc.data, extra)
        .ok_or_else(|| RenderError::BadMemory("array ref address overflowed 32 bits".into()))?;
    let need = ncomp as usize * elem_size;
    let bytes = mem
        .read(loc, need)
        .ok_or_else(|| RenderError::BadMemory(format!("array data at {loc:?}")))?;
    let mut out = [0.0f32; 4];
    for (i, slot) in out.iter_mut().enumerate().take(ncomp as usize) {
        *slot = read_array_scalar(bytes, i * elem_size, elem_type)
            .ok_or(RenderError::ShortPayload("array component"))?;
    }
    Ok(out)
}

/// `COLOR_PACKED`'s array form: one `0xRRGGBBAA` word per vertex (never
/// GL-type-converted, unlike every other attribute -- it is always exactly
/// one packed word, per the vertex-format table's fixed 1-word contribution
/// for this bit).
fn read_packed_color(
    desc: &proto::ArrayDescriptor,
    index: u32,
    mem: &mut dyn Memory,
) -> Result<[f32; 4], RenderError> {
    let stride = if desc.stride_bytes == 0 {
        4
    } else {
        desc.stride_bytes
    };
    let extra = u32::try_from(u64::from(index) * u64::from(stride))
        .map_err(|_| RenderError::BadMemory("array offset overflowed 32-bit addressing".into()))?;
    let loc = offset_ref(desc.data, extra)
        .ok_or_else(|| RenderError::BadMemory("array ref address overflowed 32 bits".into()))?;
    let bytes = mem
        .read(loc, 4)
        .ok_or_else(|| RenderError::BadMemory(format!("array data at {loc:?}")))?;
    let word = read_u32_be(bytes, 0).ok_or(RenderError::ShortPayload("packed color"))?;
    Ok(unpack_color(word))
}

/// Decodes `descriptors` into one [`proto::ArrayDescriptor`] per set
/// `format` bit -- the position descriptor (tagged `None`) always first,
/// then each optional bit in [`VertexFormat::OPTIONAL_BITS`] order --
/// exactly the layout `DrawVertices::Arrays`'s doc comment describes and
/// `ring.rs` has already confirmed the byte count for (via
/// `format.descriptor_count()`); this rechecks the slice actually handed
/// to this call, since that length check lives one layer up.
fn decode_array_descriptors(
    format: VertexFormat,
    descriptors: &[u8],
) -> Option<Vec<(Option<u32>, proto::ArrayDescriptor)>> {
    fn read_one(descriptors: &[u8], at: usize) -> Option<proto::ArrayDescriptor> {
        let bytes: &[u8; 16] = descriptors.get(at..at + 16)?.try_into().ok()?;
        Some(proto::ArrayDescriptor::decode(bytes))
    }
    let mut out = Vec::new();
    let mut at = 0usize;
    out.push((None, read_one(descriptors, at)?));
    at += 16;
    for bit in VertexFormat::OPTIONAL_BITS {
        if format.has(bit) {
            out.push((Some(bit), read_one(descriptors, at)?));
            at += 16;
        }
    }
    Some(out)
}

/// Fetches one window-space vertex (`index`) from `descriptors`, the
/// [`decode_array_descriptors`] output for a `DRAW_ARRAYS_WIN`/
/// `DRAW_ELEMENTS_WIN` command. Only the components this milestone renders
/// (`POS`, `COLOR`/`COLOR_PACKED`, `TEXCOORD0`, `TEXCOORD1`, `FOGCOORD`) are
/// actually read from memory; `NORMAL` (illegal here, rejected upstream) and
/// `TEXCOORD2`-`3` (units 2/3, out of scope) are present in
/// `descriptors` -- needed so later descriptors in the same command decode
/// at the right byte offset -- but are never dereferenced, matching
/// `parse_window_vertices`'s "consumed, unused" treatment of the same
/// components on the inline path.
fn fetch_array_vertex(
    descriptors: &[(Option<u32>, proto::ArrayDescriptor)],
    pos_words: u32,
    index: u32,
    current: &state::CurrentVertex,
    mem: &mut dyn Memory,
) -> Result<WinVertex, RenderError> {
    let mut pos = [0.0f32, 0.0, 0.0, 1.0];
    let mut color = current.color;
    let mut texcoord0 = current.texcoord.first().copied().unwrap_or((0.0, 0.0));
    let mut texcoord1 = current.texcoord.get(1).copied().unwrap_or((0.0, 0.0));
    let mut fogcoord = current.fogcoord;

    for (bit, desc) in descriptors {
        match *bit {
            None => {
                let ncomp = pos_component_count(desc.array_type, pos_words)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                pos[..ncomp as usize].copy_from_slice(&v[..ncomp as usize]);
            }
            Some(b) if b == VertexFormat::COLOR => {
                let ncomp = descriptor_component_count(desc.array_type, 4)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                color = [v[0], v[1], v[2], if ncomp >= 4 { v[3] } else { 1.0 }];
            }
            Some(b) if b == VertexFormat::COLOR_PACKED => {
                color = read_packed_color(desc, index, mem)?;
            }
            Some(b) if b == VertexFormat::TEXCOORD0 => {
                let ncomp = descriptor_component_count(desc.array_type, 2)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                texcoord0 = (v[0], if ncomp >= 2 { v[1] } else { 0.0 });
            }
            Some(b) if b == VertexFormat::TEXCOORD1 => {
                let ncomp = descriptor_component_count(desc.array_type, 2)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                texcoord1 = (v[0], if ncomp >= 2 { v[1] } else { 0.0 });
            }
            Some(b) if b == VertexFormat::FOGCOORD => {
                let ncomp = descriptor_component_count(desc.array_type, 1)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                fogcoord = v[0];
            }
            _ => {} // NORMAL / TEXCOORD2-3: see this function's doc comment
        }
    }

    Ok(WinVertex {
        pos,
        color,
        texcoord0: [texcoord0.0, texcoord0.1],
        texcoord1: [texcoord1.0, texcoord1.1],
        fogcoord,
    })
}

/// Fetches one GL-space (object-space, `CAP_TRANSFORM`) vertex (`index`)
/// from `descriptors`, the [`decode_array_descriptors`] output for a
/// `DRAW_ARRAYS`/`DRAW_ELEMENTS` command. The GL-space counterpart of
/// [`fetch_array_vertex`] -- same per-descriptor addressing, same
/// `POS`/`COLOR`/`COLOR_PACKED`/`NORMAL`/`TEXCOORD0`/`TEXCOORD1`/
/// `FOGCOORD` component set, same object-space position default (`w =
/// 1.0` for a 2- or 3-component `POS`, matching `parse_vertices_raw`'s
/// GL-space inline default). `NORMAL` is legal in this format (unlike
/// the window-space fetch's, where `ring.rs` rejects it outright before
/// this module ever sees it) and feeds both texgen
/// (`SPHERE_MAP`/`EYE_LINEAR`) and lighting, exactly like
/// [`parse_gl_vertices`]'s inline path. `TEXCOORD2`-`3`'s descriptor is
/// present (needed so later descriptors in the same command decode at
/// the right index-independent slot) but still never dereferenced --
/// there is no third/fourth texture unit for them to feed.
fn fetch_array_vertex_gl(
    descriptors: &[(Option<u32>, proto::ArrayDescriptor)],
    pos_words: u32,
    index: u32,
    current: &state::CurrentVertex,
    mem: &mut dyn Memory,
) -> Result<GlVertex, RenderError> {
    let mut pos = [0.0f32, 0.0, 0.0, 1.0];
    let mut color = current.color;
    let mut texcoord0 = current.texcoord.first().copied().unwrap_or((0.0, 0.0));
    let mut texcoord1 = current.texcoord.get(1).copied().unwrap_or((0.0, 0.0));
    let mut fogcoord = current.fogcoord;
    let mut normal = current.normal;

    for (bit, desc) in descriptors {
        match *bit {
            None => {
                let ncomp = pos_component_count(desc.array_type, pos_words)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                pos[..ncomp as usize].copy_from_slice(&v[..ncomp as usize]);
            }
            Some(b) if b == VertexFormat::NORMAL => {
                let ncomp = descriptor_component_count(desc.array_type, 3)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                normal = [v[0], v[1], v[2]];
            }
            Some(b) if b == VertexFormat::COLOR => {
                let ncomp = descriptor_component_count(desc.array_type, 4)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                color = [v[0], v[1], v[2], if ncomp >= 4 { v[3] } else { 1.0 }];
            }
            Some(b) if b == VertexFormat::COLOR_PACKED => {
                color = read_packed_color(desc, index, mem)?;
            }
            Some(b) if b == VertexFormat::TEXCOORD0 => {
                let ncomp = descriptor_component_count(desc.array_type, 2)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                texcoord0 = (v[0], if ncomp >= 2 { v[1] } else { 0.0 });
            }
            Some(b) if b == VertexFormat::TEXCOORD1 => {
                let ncomp = descriptor_component_count(desc.array_type, 2)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                texcoord1 = (v[0], if ncomp >= 2 { v[1] } else { 0.0 });
            }
            Some(b) if b == VertexFormat::FOGCOORD => {
                let ncomp = descriptor_component_count(desc.array_type, 1)?;
                let v = read_array_attribute(desc, ncomp, index, mem)?;
                fogcoord = v[0];
            }
            _ => {} // TEXCOORD2-3: see this function's doc comment
        }
    }

    Ok(GlVertex {
        pos,
        color,
        texcoord0: [texcoord0.0, texcoord0.1],
        texcoord1: [texcoord1.0, texcoord1.1],
        fogcoord,
        normal,
    })
}

/// A generous but finite cap on `DRAW_ARRAYS_WIN`/`DRAW_ELEMENTS_WIN`'s
/// `count`, checked before any count-sized allocation or arithmetic.
/// Unlike `DRAW_INLINE_WIN` (where `ring.rs` ties `length_words` to
/// `count * vertex_words`, so a huge `count` implies a ring submission at
/// least as huge -- itself bounded by `RING_SIZE_LIMIT` -- before it can
/// ever reach this module), an array/indexed-array draw's ring command is
/// a small, `count`-independent fixed size (just the array descriptors,
/// which reference memory rather than carrying it): `count` alone says
/// nothing about how much ring space the guest actually spent, so nothing
/// upstream bounds it. Without this check, an ordinary (not necessarily
/// adversarial -- an uninitialised or miscomputed `count` is enough)
/// guest could set `count = 0xFFFF_FFFF` and drive `Vec::with_capacity`
/// to request roughly 189 GB (`size_of::<WinVertex>()` is 44 bytes);
/// Rust's global allocator aborts the *whole process* on an allocation
/// failure that large (`handle_alloc_error`), not a catchable panic, so
/// this must be rejected as an ordinary `Err` before any such allocation
/// is attempted. One million vertices is already far beyond anything a
/// `CAP_TRANSFORM`-less baseline device is a plausible target for.
const MAX_ARRAY_DRAW_VERTICES: u32 = 1_000_000;

/// Rejects a `DRAW_ARRAYS_WIN`/`DRAW_ELEMENTS_WIN` `count` above
/// [`MAX_ARRAY_DRAW_VERTICES`] -- see that constant's doc comment. Called
/// before any allocation or `count`-scaled arithmetic in both
/// [`parse_array_window_vertices`] and [`parse_elements_window_vertices`].
fn check_draw_vertex_count(count: u32) -> Result<(), RenderError> {
    if count > MAX_ARRAY_DRAW_VERTICES {
        Err(RenderError::LimitExceeded(
            "DRAW_ARRAYS_WIN/DRAW_ELEMENTS_WIN vertex count",
        ))
    } else {
        Ok(())
    }
}

/// `DRAW_ARRAYS_WIN`: fetches `count` window-space vertices, one per array
/// index `0..count`, per [`fetch_array_vertex`].
pub fn parse_array_window_vertices(
    format: VertexFormat,
    count: u32,
    descriptors_bytes: &[u8],
    current: &state::CurrentVertex,
    mem: &mut dyn Memory,
) -> Result<Vec<WinVertex>, RenderError> {
    check_draw_vertex_count(count)?;
    let pos_words = format
        .pos_words()
        .ok_or(RenderError::ShortPayload("POS_COUNT"))?;
    let descriptors = decode_array_descriptors(format, descriptors_bytes)
        .ok_or(RenderError::ShortPayload("array descriptors"))?;
    let mut out = Vec::with_capacity(count as usize);
    for index in 0..count {
        out.push(fetch_array_vertex(
            &descriptors,
            pos_words,
            index,
            current,
            mem,
        )?);
    }
    Ok(out)
}

/// `DRAW_ELEMENTS_WIN`: reads `count` indices of `index_type` from
/// `index_ref`, then fetches one window-space vertex per index, per
/// [`fetch_array_vertex`]. `min_index`/`max_index` are deliberately not
/// parameters here -- see this section's module doc comment on why a
/// direct per-index fetch never needs them, sentinel included.
#[allow(clippy::too_many_arguments)]
pub fn parse_elements_window_vertices(
    format: VertexFormat,
    count: u32,
    index_type: u32,
    index_ref: Ref,
    descriptors_bytes: &[u8],
    current: &state::CurrentVertex,
    mem: &mut dyn Memory,
) -> Result<Vec<WinVertex>, RenderError> {
    check_draw_vertex_count(count)?;
    let pos_words = format
        .pos_words()
        .ok_or(RenderError::ShortPayload("POS_COUNT"))?;
    let descriptors = decode_array_descriptors(format, descriptors_bytes)
        .ok_or(RenderError::ShortPayload("array descriptors"))?;
    let elem_size = index_elem_size(index_type).ok_or(RenderError::ShortPayload("index type"))?;
    let need = elem_size * count as usize;
    let loc = MemLoc::from_ref(index_ref);
    // Copied out (not borrowed) so the loop below is free to reborrow
    // `mem` mutably for each vertex's own array reads without this slice's
    // lifetime standing in the way.
    let index_bytes = mem
        .read(loc, need)
        .ok_or_else(|| RenderError::BadMemory(format!("index buffer at {loc:?}")))?
        .to_vec();
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let index = read_index(&index_bytes, i * elem_size, index_type)
            .ok_or(RenderError::ShortPayload("index"))?;
        out.push(fetch_array_vertex(
            &descriptors,
            pos_words,
            index,
            current,
            mem,
        )?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------
// DRAW_ARRAYS / DRAW_ELEMENTS (GL-space) vertex fetch
// ---------------------------------------------------------------------
//
// The GL-space counterpart of the `_WIN` section above -- same per-
// descriptor independent addressing, same reasoning for why
// `min_index`/`max_index` (sentinel included) are never consulted by a
// direct per-index fetch, same [`MAX_ARRAY_DRAW_VERTICES`] cap. The only
// real difference is the vertex type -- [`GlVertex`], fetched via
// [`fetch_array_vertex_gl`] -- and that `NORMAL` is a legal format bit
// here (walked but not dereferenced; see that function's doc comment).

/// `DRAW_ARRAYS`: fetches `count` GL-space vertices, one per array index
/// `0..count`, per [`fetch_array_vertex_gl`].
pub fn parse_array_gl_vertices(
    format: VertexFormat,
    count: u32,
    descriptors_bytes: &[u8],
    current: &state::CurrentVertex,
    mem: &mut dyn Memory,
) -> Result<Vec<GlVertex>, RenderError> {
    check_draw_vertex_count(count)?;
    let pos_words = format
        .pos_words()
        .ok_or(RenderError::ShortPayload("POS_COUNT"))?;
    let descriptors = decode_array_descriptors(format, descriptors_bytes)
        .ok_or(RenderError::ShortPayload("array descriptors"))?;
    let mut out = Vec::with_capacity(count as usize);
    for index in 0..count {
        out.push(fetch_array_vertex_gl(
            &descriptors,
            pos_words,
            index,
            current,
            mem,
        )?);
    }
    Ok(out)
}

/// `DRAW_ELEMENTS`: reads `count` indices of `index_type` from
/// `index_ref`, then fetches one GL-space vertex per index, per
/// [`fetch_array_vertex_gl`]. `min_index`/`max_index` are deliberately not
/// parameters here -- see this section's module doc comment.
#[allow(clippy::too_many_arguments)]
pub fn parse_elements_gl_vertices(
    format: VertexFormat,
    count: u32,
    index_type: u32,
    index_ref: Ref,
    descriptors_bytes: &[u8],
    current: &state::CurrentVertex,
    mem: &mut dyn Memory,
) -> Result<Vec<GlVertex>, RenderError> {
    check_draw_vertex_count(count)?;
    let pos_words = format
        .pos_words()
        .ok_or(RenderError::ShortPayload("POS_COUNT"))?;
    let descriptors = decode_array_descriptors(format, descriptors_bytes)
        .ok_or(RenderError::ShortPayload("array descriptors"))?;
    let elem_size = index_elem_size(index_type).ok_or(RenderError::ShortPayload("index type"))?;
    let need = elem_size * count as usize;
    let loc = MemLoc::from_ref(index_ref);
    // Copied out (not borrowed) so the loop below is free to reborrow
    // `mem` mutably for each vertex's own array reads without this slice's
    // lifetime standing in the way.
    let index_bytes = mem
        .read(loc, need)
        .ok_or_else(|| RenderError::BadMemory(format!("index buffer at {loc:?}")))?
        .to_vec();
    let mut out = Vec::with_capacity(count as usize);
    for i in 0..count as usize {
        let index = read_index(&index_bytes, i * elem_size, index_type)
            .ok_or(RenderError::ShortPayload("index"))?;
        out.push(fetch_array_vertex_gl(
            &descriptors,
            pos_words,
            index,
            current,
            mem,
        )?);
    }
    Ok(out)
}

/// One triangle's three vertex indices into the vertex list a draw
/// produced, already **cyclically rotated so the provoking vertex is
/// first**. A cyclic rotation (not a swap) preserves winding, which is
/// what lets flat shading (wgpu/WGSL's `@interpolate(flat)`, which always
/// takes the *first* vertex of the primitive) line up with the spec's GL
/// provoking-vertex rule (the *last* vertex of each generated triangle,
/// except `TRIANGLES` itself, whose provoking vertex is the third) without
/// perturbing [`Capability::CullFace`]/[`state::FrontFace`] results, which
/// depend only on the cyclic order, not on which vertex is listed first.
pub type Triangle = [usize; 3];

/// Implements `docs/internals/c3d.md`'s "Primitive types" triangulation
/// table exactly, including the quad/quad-strip/polygon decomposition
/// order the spec calls **normative**. `POINTS`/`LINES`/`LINE_LOOP`/
/// `LINE_STRIP` have no triangle form and return
/// `Err(RenderError::Unimplemented)` -- assembling those primitives is
/// [`primitive_index_order`]'s job, which never calls this function for
/// them.
pub fn triangulate(prim: PrimitiveType, vertex_count: usize) -> Result<Vec<Triangle>, RenderError> {
    let n = vertex_count;
    match prim {
        PrimitiveType::Points
        | PrimitiveType::Lines
        | PrimitiveType::LineLoop
        | PrimitiveType::LineStrip => Err(RenderError::Unimplemented("point/line primitives")),
        PrimitiveType::Triangles => {
            let mut tris = Vec::new();
            let mut i = 0;
            while i + 3 <= n {
                // TRIANGLES: provoking vertex is the third; already first
                // in the sense that no rotation is needed relative to
                // itself -- rotate so v2 leads: (v2, v0, v1).
                tris.push([i + 2, i, i + 1]);
                i += 3;
            }
            Ok(tris)
        }
        PrimitiveType::TriangleStrip => {
            let mut tris = Vec::new();
            let mut i = 0;
            while i + 3 <= n {
                // Alternating winding; provoking vertex is the last of
                // each generated triangle (v(i+2)), so rotate it first.
                if (i % 2) == 0 {
                    tris.push([i + 2, i, i + 1]);
                } else {
                    tris.push([i + 2, i + 1, i]);
                }
                i += 1;
            }
            Ok(tris)
        }
        PrimitiveType::TriangleFan => {
            let mut tris = Vec::new();
            for i in 1..n.saturating_sub(1) {
                // Fan from v0; provoking vertex is the last (v(i+1)).
                tris.push([i + 1, 0, i]);
            }
            Ok(tris)
        }
        PrimitiveType::Quads => {
            let mut tris = Vec::new();
            let mut i = 0;
            while i + 4 <= n {
                let (v0, v1, v2, v3) = (i, i + 1, i + 2, i + 3);
                // (v0 v1 v2), (v0 v2 v3); flat colour of both is v3's.
                tris.push([v3, v0, v1]); // rotate v0,v1,v2 so v3... wait: provoking is v3, not in this tri.
                tris.push([v3, v0, v2]);
                i += 4;
            }
            Ok(tris)
        }
        PrimitiveType::QuadStrip => {
            let mut tris = Vec::new();
            let mut i = 0;
            while i + 4 <= n {
                let (v0, v1, v2, v3) = (i, i + 1, i + 2, i + 3);
                // (v0 v1 v3), (v0 v3 v2) per quad; flat colour from v3.
                tris.push([v3, v0, v1]);
                tris.push([v3, v0, v2]);
                i += 2;
            }
            Ok(tris)
        }
        PrimitiveType::Polygon => {
            let mut tris = Vec::new();
            for i in 1..n.saturating_sub(1) {
                // Fan from v0; flat colour from vn (the last vertex of the
                // whole polygon, not of each generated triangle).
                tris.push([n - 1, 0, i]);
            }
            Ok(tris)
        }
    }
}

/// Top-level primitive assembly: dispatches `TRIANGLES`-family primitives
/// to [`triangulate`], and expands `POINTS`/`LINES`/`LINE_LOOP`/
/// `LINE_STRIP` into the flat, already-duplicated vertex-index order the
/// chosen `wgpu` *List* topology draws directly -- no primitive-restart
/// index buffer, matching [`PrimTopologyKey`]'s doc comment. `LINE_STRIP`/
/// `LINE_LOOP` decompose into `LineList` segments the same normative way
/// `triangulate` decomposes quads/fans (`LINE_LOOP` additionally closes
/// with a segment back to vertex 0); `POINTS` maps to `PointList`
/// one-for-one. Each line segment's two indices are emitted **second
/// vertex first**, so `wgpu`/WGSL's `@interpolate(flat)` (which always
/// takes the primitive's first vertex) lines up with GL's provoking-
/// vertex rule for line primitives (the second vertex of each segment) --
/// the same reasoning [`Triangle`]'s own doc comment gives for triangles.
/// A count that does not complete the last primitive drops the
/// incomplete one, per GL (matching `triangulate`'s own rule).
pub fn primitive_index_order(
    prim: PrimitiveType,
    vertex_count: usize,
) -> Result<(PrimTopologyKey, Vec<usize>), RenderError> {
    let n = vertex_count;
    match prim {
        PrimitiveType::Points => Ok((PrimTopologyKey::Points, (0..n).collect())),
        PrimitiveType::Lines => {
            let mut idx = Vec::new();
            let mut i = 0;
            while i + 2 <= n {
                idx.push(i + 1);
                idx.push(i);
                i += 2;
            }
            Ok((PrimTopologyKey::Lines, idx))
        }
        PrimitiveType::LineStrip => {
            let mut idx = Vec::new();
            for i in 0..n.saturating_sub(1) {
                idx.push(i + 1);
                idx.push(i);
            }
            Ok((PrimTopologyKey::Lines, idx))
        }
        PrimitiveType::LineLoop => {
            let mut idx = Vec::new();
            for i in 0..n.saturating_sub(1) {
                idx.push(i + 1);
                idx.push(i);
            }
            if n >= 2 {
                idx.push(0);
                idx.push(n - 1);
            }
            Ok((PrimTopologyKey::Lines, idx))
        }
        _ => Ok((
            PrimTopologyKey::Triangles,
            triangulate(prim, n)?.into_iter().flatten().collect(),
        )),
    }
}

// ---------------------------------------------------------------------
// Pipeline specialisation
// ---------------------------------------------------------------------

/// The state a render pipeline is specialised over. Two draws with
/// identical keys share a pipeline; [`Renderer::pipeline_for`] builds and
/// caches one lazily per distinct key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    /// Whether the *primary* texturing stage samples at all -- unit 0 when
    /// it is active, or unit 1 acting as the sole active stage when unit 0
    /// is not (see `Renderer::pipeline_key_from_state`'s doc comment).
    /// Normalised to `false` (with `tex_env`/`tex0_source` at their
    /// defaults) whenever neither unit is active, so the pipeline cache
    /// never fragments over state that has no effect on the generated
    /// shader.
    pub textured: bool,
    pub tex_env: TexEnvModeKey,
    /// Which vertex varying the primary stage samples: `Texcoord0` when
    /// unit 0 is the primary stage, `Texcoord1` when unit 1 is standing in
    /// for it alone. Meaningless (and normalised to its default) when
    /// `textured` is `false`.
    pub tex0_source: TexCoordSourceKey,
    /// `TEX_PARAMF`'s `TEXTURE_LOD_BIAS`, the primary stage's bound
    /// texture object's own value, `f32::to_bits()` (same `Hash`/`Eq`-
    /// via-bit-pattern idiom `FogKey`'s `density_bits`/etc. already use
    /// -- a plain `f32` field isn't `Eq`). `0` (bias `0.0`, the
    /// no-op value) whenever `textured` is `false`, so an untextured
    /// draw's pipeline never fragments over a bias that has nothing to
    /// apply to.
    pub tex0_lod_bias_bits: u32,
    /// The *second* texturing stage -- unit 1's own contribution cascaded
    /// onto the primary stage's result. Only ever `true` when *both* units
    /// are active simultaneously (unit 1 acting alone is the `tex0_source`
    /// case above, not this one) -- see
    /// `Renderer::pipeline_key_from_state`'s doc comment.
    pub textured1: bool,
    pub tex_env1: TexEnvModeKey,
    /// As `tex0_lod_bias_bits`, for unit 1's own bound texture object.
    /// `0` whenever `textured1` is `false`.
    pub tex1_lod_bias_bits: u32,
    pub flat_shading: bool,
    pub alpha_test: Option<CompareFuncKey>,
    pub depth_test: Option<CompareFuncKey>,
    pub depth_write: bool,
    /// `STENCIL_TEST`, `CAP_PROGRAMMABLE`. `None` when disabled -- an
    /// always-pass, never-write `wgpu::StencilState::default()`, not
    /// merely an unenforced test, since a disabled stencil test must not
    /// write either (`glEnable(GL_STENCIL_TEST)` gates both halves at
    /// once in GLES2, unlike depth where `DEPTH_TEST` and `DEPTH_MASK`
    /// are independent).
    pub stencil: Option<StencilKey>,
    pub blend: bool,
    pub blend_src: BlendFactorKey,
    pub blend_dst: BlendFactorKey,
    pub blend_src_alpha: BlendFactorKey,
    pub blend_dst_alpha: BlendFactorKey,
    pub blend_equation: BlendEquationKey,
    /// `BLEND_EQUATION_SEPARATE`'s `mode_a` (spec draft 0.19, opcode
    /// `0x021F`); `blend_equation` above is `mode_rgb`.
    pub blend_equation_alpha: BlendEquationKey,
    pub cull: Option<FaceKey>,
    pub front_face_ccw: bool,
    /// `POLYGON_MODE`, gated to `Fill` at pipeline-build time for any
    /// non-`Triangles` topology (see `build_pipeline`'s doc comment on
    /// `polygon_mode`): meaningless for POINTS/LINES-family primitives,
    /// same reasoning as `cull`. Front/back is approximated to a single
    /// value here -- see `Renderer::pipeline_key_from_state`.
    pub polygon_mode: PolygonModeKey,
    pub color_write: (bool, bool, bool, bool),
    pub surface_format: TextureFormatKey,
    pub polygon_offset: Option<PolygonOffsetKey>,
    pub topology: PrimTopologyKey,
    pub fog: Option<FogKey>,
    /// `CLIP_PLANE0..5`, `CAP_TRANSFORM`: which of up to 6 planes are
    /// enabled for this draw. Always all-`false` for a window-space
    /// draw (see `Renderer::pipeline_key_from_state`'s `window_space`
    /// parameter) -- user clip planes are an eye-space concept a
    /// window-space vertex, already fully transformed, has no
    /// equivalent of. Only *which* planes are active is baked into the
    /// pipeline (which `discard` checks the fragment shader emits at
    /// all); the equations themselves are draw-time data carried per
    /// vertex (`GpuVertex::clip_dist0`/`clip_dist1`), the same split
    /// `alpha_test`'s operator/threshold divide already uses.
    pub clip_planes: [bool; 6],
}

// wgpu's own enums don't implement `Hash`/`Eq` in a way this module wants
// to depend on staying stable, and `state.rs`'s typed enums are `Copy` but
// not `Hash`; small local mirrors keep `PipelineKey` cheaply hashable
// without either dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TexEnvModeKey {
    Modulate,
    Replace,
    Decal,
    Blend,
    Add,
}
impl From<TexEnvMode> for TexEnvModeKey {
    fn from(m: TexEnvMode) -> Self {
        match m {
            TexEnvMode::Modulate => Self::Modulate,
            TexEnvMode::Replace => Self::Replace,
            TexEnvMode::Decal => Self::Decal,
            TexEnvMode::Blend => Self::Blend,
            TexEnvMode::Add => Self::Add,
        }
    }
}

/// Which vertex varying [`PipelineKey`]'s primary texturing stage samples.
/// Unit 0 and unit 1 share the same single-stage WGSL/bind-group shape
/// (`tex`/`samp` at bindings 0/1) when only one of them is active -- this
/// is the one thing that differs between "unit 0 is the sole active unit"
/// and "unit 1 is the sole active unit" in that shape, so it has to be
/// part of the pipeline key rather than implied by which unit happens to
/// be bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TexCoordSourceKey {
    #[default]
    Texcoord0,
    Texcoord1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompareFuncKey {
    Never,
    Less,
    Equal,
    Lequal,
    Greater,
    Notequal,
    Gequal,
    Always,
}
impl From<CompareFunc> for CompareFuncKey {
    fn from(f: CompareFunc) -> Self {
        match f {
            CompareFunc::Never => Self::Never,
            CompareFunc::Less => Self::Less,
            CompareFunc::Equal => Self::Equal,
            CompareFunc::Lequal => Self::Lequal,
            CompareFunc::Greater => Self::Greater,
            CompareFunc::Notequal => Self::Notequal,
            CompareFunc::Gequal => Self::Gequal,
            CompareFunc::Always => Self::Always,
        }
    }
}
impl CompareFuncKey {
    fn to_wgpu(self) -> wgpu::CompareFunction {
        match self {
            Self::Never => wgpu::CompareFunction::Never,
            Self::Less => wgpu::CompareFunction::Less,
            Self::Equal => wgpu::CompareFunction::Equal,
            Self::Lequal => wgpu::CompareFunction::LessEqual,
            Self::Greater => wgpu::CompareFunction::Greater,
            Self::Notequal => wgpu::CompareFunction::NotEqual,
            Self::Gequal => wgpu::CompareFunction::GreaterEqual,
            Self::Always => wgpu::CompareFunction::Always,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StencilOpKey {
    Zero,
    Keep,
    Replace,
    Incr,
    Decr,
    Invert,
    IncrWrap,
    DecrWrap,
}
impl From<state::StencilOp> for StencilOpKey {
    fn from(op: state::StencilOp) -> Self {
        match op {
            state::StencilOp::Zero => Self::Zero,
            state::StencilOp::Keep => Self::Keep,
            state::StencilOp::Replace => Self::Replace,
            state::StencilOp::Incr => Self::Incr,
            state::StencilOp::Decr => Self::Decr,
            state::StencilOp::Invert => Self::Invert,
            state::StencilOp::IncrWrap => Self::IncrWrap,
            state::StencilOp::DecrWrap => Self::DecrWrap,
        }
    }
}
impl StencilOpKey {
    fn to_wgpu(self) -> wgpu::StencilOperation {
        match self {
            Self::Zero => wgpu::StencilOperation::Zero,
            Self::Keep => wgpu::StencilOperation::Keep,
            Self::Replace => wgpu::StencilOperation::Replace,
            Self::Incr => wgpu::StencilOperation::IncrementClamp,
            Self::Decr => wgpu::StencilOperation::DecrementClamp,
            Self::Invert => wgpu::StencilOperation::Invert,
            Self::IncrWrap => wgpu::StencilOperation::IncrementWrap,
            Self::DecrWrap => wgpu::StencilOperation::DecrementWrap,
        }
    }
}

/// One face's `STENCIL_OP_SEPARATE`/`STENCIL_FUNC_SEPARATE` pipeline-fixed
/// state (spec draft 0.19, opcodes `0x0220`/`0x0222`) -- the reference
/// value stays draw-time state (`set_stencil_reference`), same as before
/// this split.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StencilFaceKey {
    func: CompareFuncKey,
    fail: StencilOpKey,
    zfail: StencilOpKey,
    zpass: StencilOpKey,
}
impl StencilFaceKey {
    fn to_wgpu(self) -> wgpu::StencilFaceState {
        wgpu::StencilFaceState {
            compare: self.func.to_wgpu(),
            fail_op: self.fail.to_wgpu(),
            depth_fail_op: self.zfail.to_wgpu(),
            pass_op: self.zpass.to_wgpu(),
        }
    }
}

/// A pipeline's full stencil-test configuration (`STENCIL_FUNC`/
/// `STENCIL_OP`/`STENCIL_MASK`'s *pipeline-fixed* half -- the reference
/// value is draw-time state instead, set via `set_stencil_reference`,
/// since `wgpu` allows that without rebuilding the pipeline). `front`/
/// `back` are genuinely independent since `STENCIL_FUNC_SEPARATE`/
/// `STENCIL_OP_SEPARATE` (spec draft 0.19, opcodes `0x0220`/`0x0222`):
/// `wgpu::StencilState` has a real per-face `StencilFaceState` slot for
/// exactly this. `read_mask`/`write_mask` stay ONE shared value, though
/// -- a genuine `wgpu` limitation (`wgpu::StencilState` has one
/// `read_mask`/`write_mask`, not per-face ones, unlike real GL's
/// `GL_STENCIL_(BACK_)VALUE_MASK`/`GL_STENCIL_(BACK_)WRITEMASK`), so a
/// draw whose front/back masks genuinely differ uses the front-face
/// value for both at render time; `glGet(GL_STENCIL_BACK_*)` on the
/// guest side still answers correctly either way (`state.rs`'s
/// `RasterState::stencil_*_back` fields), since that only needs the
/// shadow, not the render.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StencilKey {
    front: StencilFaceKey,
    back: StencilFaceKey,
    read_mask: u8,
    write_mask: u8,
}
impl StencilKey {
    fn to_wgpu(self) -> wgpu::StencilState {
        wgpu::StencilState {
            front: self.front.to_wgpu(),
            back: self.back.to_wgpu(),
            read_mask: self.read_mask as u32,
            write_mask: self.write_mask as u32,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendFactorKey {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    DstColor,
    OneMinusDstColor,
    SrcAlphaSaturate,
    // Constant-colour factors, added alongside BLEND_COLOR (spec draft
    // 0.19, opcode 0x021E): wgpu::BlendFactor::Constant/OneMinusConstant
    // read whatever RenderPass::set_blend_constant was last called with,
    // which pipeline_key_from_state's caller sets from
    // RasterState::blend_color each draw -- see build_pipeline/the draw
    // path for the set_blend_constant call.
    ConstantColor,
    OneMinusConstantColor,
    ConstantAlpha,
    OneMinusConstantAlpha,
}
impl From<BlendFactor> for BlendFactorKey {
    fn from(f: BlendFactor) -> Self {
        match f {
            BlendFactor::Zero => Self::Zero,
            BlendFactor::One => Self::One,
            BlendFactor::SrcColor => Self::SrcColor,
            BlendFactor::OneMinusSrcColor => Self::OneMinusSrcColor,
            BlendFactor::SrcAlpha => Self::SrcAlpha,
            BlendFactor::OneMinusSrcAlpha => Self::OneMinusSrcAlpha,
            BlendFactor::DstAlpha => Self::DstAlpha,
            BlendFactor::OneMinusDstAlpha => Self::OneMinusDstAlpha,
            BlendFactor::DstColor => Self::DstColor,
            BlendFactor::OneMinusDstColor => Self::OneMinusDstColor,
            BlendFactor::SrcAlphaSaturate => Self::SrcAlphaSaturate,
            BlendFactor::ConstantColor => Self::ConstantColor,
            BlendFactor::OneMinusConstantColor => Self::OneMinusConstantColor,
            BlendFactor::ConstantAlpha => Self::ConstantAlpha,
            BlendFactor::OneMinusConstantAlpha => Self::OneMinusConstantAlpha,
        }
    }
}
impl BlendFactorKey {
    fn to_wgpu(self) -> wgpu::BlendFactor {
        match self {
            Self::Zero => wgpu::BlendFactor::Zero,
            Self::One => wgpu::BlendFactor::One,
            Self::SrcColor => wgpu::BlendFactor::Src,
            Self::OneMinusSrcColor => wgpu::BlendFactor::OneMinusSrc,
            Self::SrcAlpha => wgpu::BlendFactor::SrcAlpha,
            Self::OneMinusSrcAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
            Self::DstAlpha => wgpu::BlendFactor::DstAlpha,
            Self::OneMinusDstAlpha => wgpu::BlendFactor::OneMinusDstAlpha,
            Self::DstColor => wgpu::BlendFactor::Dst,
            Self::OneMinusDstColor => wgpu::BlendFactor::OneMinusDst,
            Self::SrcAlphaSaturate => wgpu::BlendFactor::SrcAlphaSaturated,
            Self::ConstantColor => wgpu::BlendFactor::Constant,
            Self::OneMinusConstantColor => wgpu::BlendFactor::OneMinusConstant,
            // wgpu has one Constant/OneMinusConstant pair, not separate
            // colour/alpha constants (unlike GL's four distinct
            // enumerants) -- RenderPass::set_blend_constant sets all four
            // wgpu::Color channels from BLEND_COLOR's r/g/b/a together, so
            // the alpha-only constant factors read the same underlying
            // value as their colour counterparts, which is correct: GL's
            // CONSTANT_ALPHA is BLEND_COLOR's alpha channel, exactly what
            // wgpu's Color.a already carries.
            Self::ConstantAlpha => wgpu::BlendFactor::Constant,
            Self::OneMinusConstantAlpha => wgpu::BlendFactor::OneMinusConstant,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendEquationKey {
    FuncAdd,
    Min,
    Max,
    FuncSubtract,
    FuncReverseSubtract,
}
impl From<BlendEquation> for BlendEquationKey {
    fn from(e: BlendEquation) -> Self {
        match e {
            BlendEquation::FuncAdd => Self::FuncAdd,
            BlendEquation::Min => Self::Min,
            BlendEquation::Max => Self::Max,
            BlendEquation::FuncSubtract => Self::FuncSubtract,
            BlendEquation::FuncReverseSubtract => Self::FuncReverseSubtract,
        }
    }
}
impl BlendEquationKey {
    fn to_wgpu(self) -> wgpu::BlendOperation {
        match self {
            Self::FuncAdd => wgpu::BlendOperation::Add,
            Self::Min => wgpu::BlendOperation::Min,
            Self::Max => wgpu::BlendOperation::Max,
            Self::FuncSubtract => wgpu::BlendOperation::Subtract,
            Self::FuncReverseSubtract => wgpu::BlendOperation::ReverseSubtract,
        }
    }
}

/// Builds a `wgpu::BlendComponent`, silently substituting `One`/`One`
/// for `Min`/`Max` regardless of the guest's own `BLEND_FUNC` factors
/// (G10, `GL_EXT_blend_minmax`): GL's own spec is explicit that the
/// blend factors are ignored entirely for `MIN`/`MAX` ("the particular
/// S and D selected have no effect"), but `wgpu`'s own validator is
/// stricter than merely *ignoring* them -- it hard-rejects any `Min`/
/// `Max` pipeline whose factors are not literally both `One`
/// ("Blend factor must be `one` when using min/max blend operations"),
/// confirmed the hard way: `BLEND_FUNC`'s own GL default (`ONE, ZERO`)
/// already violates it, so a guest enabling `GL_MAX_EXT`/`GL_MIN_EXT`
/// without ALSO happening to set `glBlendFunc(GL_ONE, GL_ONE)` would
/// otherwise crash pipeline creation outright. Substituting here keeps
/// every other pipeline-building call site ignorant of this `wgpu`-
/// specific requirement, matching the spec's own "factors have no
/// effect" rule by forcing them to the one value that can never change
/// the result either (`src*1 + dst*1` passed through `min`/`max`
/// ignores the addition entirely).
fn blend_component_for(
    operation: wgpu::BlendOperation,
    src_factor: wgpu::BlendFactor,
    dst_factor: wgpu::BlendFactor,
) -> wgpu::BlendComponent {
    match operation {
        wgpu::BlendOperation::Min | wgpu::BlendOperation::Max => wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation,
        },
        _ => wgpu::BlendComponent {
            src_factor,
            dst_factor,
            operation,
        },
    }
}

/// `POLYGON_OFFSET`'s (factor, units), stored as bit patterns so the key
/// stays `Eq`/`Hash` without pulling in an ordered-float dependency --
/// these values are only ever compared for exact pipeline-cache identity,
/// never ordered or arithmetic-compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PolygonOffsetKey {
    factor_bits: u32,
    units_bits: u32,
}
impl PolygonOffsetKey {
    fn new(factor: f32, units: f32) -> Self {
        Self {
            factor_bits: factor.to_bits(),
            units_bits: units.to_bits(),
        }
    }
    /// The direct GL -> wgpu mapping every GL-on-Vulkan/D3D layer uses:
    /// `factor` becomes the slope-scaled term, `units` becomes the
    /// constant term in depth-format basic units. GL leaves the constant
    /// term's absolute scale implementation-defined, so this is a
    /// reasonable rendering of the spec's intent, not an exact formula.
    fn to_wgpu(self) -> wgpu::DepthBiasState {
        wgpu::DepthBiasState {
            constant: f32::from_bits(self.units_bits).round() as i32,
            slope_scale: f32::from_bits(self.factor_bits),
            clamp: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FogModeKey {
    Linear,
    Exp,
    Exp2,
}
impl From<FogMode> for FogModeKey {
    fn from(m: FogMode) -> Self {
        match m {
            FogMode::Linear => Self::Linear,
            FogMode::Exp => Self::Exp,
            FogMode::Exp2 => Self::Exp2,
        }
    }
}

/// `FOG_MODE`/`FOG_PARAMS`/`FOG_COLOR`, baked as WGSL literals (see
/// [`VERTEX_SHADER`]'s doc comment for why) -- every field is stored as a
/// bit pattern purely so this stays `Eq`/`Hash` for the pipeline cache
/// key, the same reason [`PolygonOffsetKey`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FogKey {
    mode: FogModeKey,
    density_bits: u32,
    start_bits: u32,
    end_bits: u32,
    color_bits: [u32; 3], // r, g, b only -- fog never touches alpha
}
impl FogKey {
    fn new(mode: FogModeKey, density: f32, start: f32, end: f32, color: [f32; 4]) -> Self {
        Self {
            mode,
            density_bits: density.to_bits(),
            start_bits: start.to_bits(),
            end_bits: end.to_bits(),
            color_bits: [color[0].to_bits(), color[1].to_bits(), color[2].to_bits()],
        }
    }
}

/// The three `wgpu` "list" topologies this module ever draws with --
/// strip/loop primitives are decomposed to one of these (the same
/// normative-decomposition approach [`triangulate`] already takes for
/// quads/fans) rather than using `wgpu`'s native strip topologies, so no
/// primitive-restart index buffer is ever needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PrimTopologyKey {
    #[default]
    Triangles,
    Lines,
    Points,
}
impl PrimTopologyKey {
    fn to_wgpu(self) -> wgpu::PrimitiveTopology {
        match self {
            Self::Triangles => wgpu::PrimitiveTopology::TriangleList,
            Self::Lines => wgpu::PrimitiveTopology::LineList,
            Self::Points => wgpu::PrimitiveTopology::PointList,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FaceKey {
    Front,
    Back,
    FrontAndBack,
}
impl From<Face> for FaceKey {
    fn from(f: Face) -> Self {
        match f {
            Face::Front => Self::Front,
            Face::Back => Self::Back,
            Face::FrontAndBack => Self::FrontAndBack,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PolygonModeKey {
    Point,
    Line,
    Fill,
}
impl From<PolygonMode> for PolygonModeKey {
    fn from(m: PolygonMode) -> Self {
        match m {
            PolygonMode::Point => Self::Point,
            PolygonMode::Line => Self::Line,
            PolygonMode::Fill => Self::Fill,
        }
    }
}

/// Maps a decoded `POLYGON_MODE` to the closest `wgpu::PolygonMode` this
/// device can actually build a pipeline with. `Fill` is universal.
/// `Line`/`Point` are each gated on the wgpu feature the current adapter
/// advertised support for (`Renderer::polygon_mode_line_supported`/
/// `polygon_mode_point_supported`, computed once in `Renderer::new` from
/// the adapter's own feature set, never blindly requested) -- notably,
/// Metal has no native "polygon mode point" at all (only fill/line), so
/// requesting `wgpu::Features::POLYGON_MODE_POINT` unconditionally would
/// make device creation itself fail on that backend. A guest asking for
/// `GL_POINT` on such a backend falls back to `Line` (still strictly more
/// faithful than silently filling); asking for `GL_LINE` where even that
/// is unsupported falls all the way back to `Fill`.
fn polygon_mode_to_wgpu(
    mode: PolygonModeKey,
    line_supported: bool,
    point_supported: bool,
) -> wgpu::PolygonMode {
    match mode {
        PolygonModeKey::Fill => wgpu::PolygonMode::Fill,
        PolygonModeKey::Line => {
            if line_supported {
                wgpu::PolygonMode::Line
            } else {
                wgpu::PolygonMode::Fill
            }
        }
        PolygonModeKey::Point => {
            if point_supported {
                wgpu::PolygonMode::Point
            } else if line_supported {
                wgpu::PolygonMode::Line
            } else {
                wgpu::PolygonMode::Fill
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureFormatKey(pub u32);
impl From<wgpu::TextureFormat> for TextureFormatKey {
    fn from(f: wgpu::TextureFormat) -> Self {
        // A textual discriminant is enough to key a cache; wgpu's format
        // enum doesn't implement `Hash`.
        TextureFormatKey(format!("{f:?}").len() as u32 ^ format_tag(f))
    }
}
fn format_tag(f: wgpu::TextureFormat) -> u32 {
    // Cheap, stable-enough-for-a-cache-key fold of the debug string.
    format!("{f:?}")
        .bytes()
        .fold(0u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32))
}

/// `FRONT_FACE`'s window-space meaning: the spec evaluates winding "in
/// window space with y down", and this maps across **unchanged**.
///
/// It is tempting to invert it, because the vertex stage does flip y when
/// it maps y-down window space to wgpu's y-up NDC. But WebGPU decides
/// facing from the signed area of the triangle in **framebuffer** space,
/// not in NDC, and the viewport transform flips y a second time on the
/// way there (`fb_y = (1 - ndc_y) / 2 * height`). The two flips cancel:
/// a window-space pixel coordinate lands at the identical framebuffer
/// coordinate, so a triangle's winding in the spec's y-down window space
/// *is* its winding in framebuffer space. An inverted mapping culls
/// exactly the faces it should keep, and does so silently -- nothing
/// renders differently until something enables culling.
///
/// `a_front_facing_triangle_survives_back_face_culling` pins this down
/// on a real device rather than by argument, because the reasoning above
/// is easy to get wrong in either direction.
fn front_face_to_wgpu(f: FrontFace) -> wgpu::FrontFace {
    match f {
        FrontFace::Ccw => wgpu::FrontFace::Ccw,
        FrontFace::Cw => wgpu::FrontFace::Cw,
    }
}

fn cull_to_wgpu(face: Option<FaceKey>) -> Option<wgpu::Face> {
    match face? {
        FaceKey::Front => Some(wgpu::Face::Front),
        FaceKey::Back => Some(wgpu::Face::Back),
        // wgpu has no "cull both"; the caller (draw submission) skips the
        // draw entirely in that case instead of relying on this mapping.
        FaceKey::FrontAndBack => None,
    }
}

// ---------------------------------------------------------------------
// WGSL shader template
// ---------------------------------------------------------------------

/// The shared shader source every [`PipelineKey`] specialises via string
/// substitution of `__FLAT__` (either empty or `@interpolate(flat)`) and
/// `__FRAGMENT_BODY__` (the texenv/alpha-test/fog combination). Lighting
/// is computed CPU-side, not here -- see the module doc comment's
/// "Structure" section. Fog's own parameters
/// (mode, density, start, end, colour) are baked as WGSL literals per
/// [`FogKey`] rather than passed through a uniform, the same way
/// `alpha_test`'s comparison *operator* is baked while only its
/// threshold value gets a uniform -- unlike the threshold, a guest
/// changing fog parameters mid-scene is rare enough that the resulting
/// pipeline-cache churn is an acceptable simplification for now.
/// `BLIT_FRAMEBUFFER`'s multisample depth resolve
/// ([`Renderer::resolve_multisample_depth`]): a procedural full-screen
/// triangle (no vertex buffer -- three hard-coded clip-space corners
/// comfortably covering the viewport) whose fragment shader forwards
/// sample index `0` of the source's depth aspect, per GL's own "never
/// averaged" resolve rule for depth/stencil.
const DEPTH_RESOLVE_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_depth_multisampled_2d;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(corners[idx], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    let coord = vec2<i32>(i32(pos.x), i32(pos.y));
    return textureLoad(src, coord, 0);
}
"#;

/// `TEX_IMAGE`/`TEX_SUBIMAGE` against a `DEPTH`-format texture (G8): a
/// full-screen-triangle pass writing `@builtin(frag_depth)` from an
/// ordinary (non-depth-format) `R32Float` source texture -- see
/// [`Renderer::write_depth_texture_level`]'s doc comment for why
/// `queue.write_texture` cannot write a depth-format texture directly
/// on an adapter using the combined `Depth32FloatStencil8` format
/// (`wgpu` forbids a `DepthOnly`-aspect write to it outright; only
/// reads are unrestricted). Modelled directly on [`DEPTH_RESOLVE_WGSL`]
/// above -- same fullscreen-triangle vertex stage, same frag_depth
/// output -- but `textureLoad`s a plain, non-multisampled `texture_2d`
/// instead of a multisampled depth one, since the source here is a
/// throwaway upload buffer this module itself just wrote the guest's
/// depth values into via an ordinary `write_texture` call.
const DEPTH_UPLOAD_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(corners[idx], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    let coord = vec2<i32>(i32(pos.x), i32(pos.y));
    return textureLoad(src, coord, 0).r;
}
"#;

const VERTEX_SHADER: &str = r#"
struct VsIn {
    @location(0) clip_pos: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) texcoord0: vec2<f32>,
    @location(3) fog_distance: f32,
    @location(4) texcoord1: vec2<f32>,
    @location(5) clip_dist0: vec4<f32>,
    @location(6) clip_dist1: vec2<f32>,
};
struct VsOut {
    @builtin(position) position: vec4<f32>,
    __FLAT__ @location(0) color: vec4<f32>,
    @location(1) texcoord0: vec2<f32>,
    @location(2) fog_distance: f32,
    @location(3) texcoord1: vec2<f32>,
    @location(4) clip_dist0: vec4<f32>,
    @location(5) clip_dist1: vec2<f32>,
};
@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.position = in.clip_pos;
    out.color = in.color;
    out.texcoord0 = in.texcoord0;
    out.fog_distance = in.fog_distance;
    out.texcoord1 = in.texcoord1;
    out.clip_dist0 = in.clip_dist0;
    out.clip_dist1 = in.clip_dist1;
    return out;
}
"#;

/// Just the `VsOut` half of [`VERTEX_SHADER`] -- the fragment shader is a
/// *separate* WGSL module (`build_pipeline` compiles `vs_src`/`fs_src` as
/// two independent `create_shader_module` calls), so this struct must be
/// hand-kept in lockstep with `VERTEX_SHADER`'s own copy: same fields, same
/// `@location`s, same `__FLAT__` placement. There is no single source of
/// truth to derive both from -- see the module doc comment's landmine note.
const FRAGMENT_SHADER_HEADER: &str = r#"
struct VsOut {
    @builtin(position) position: vec4<f32>,
    __FLAT__ @location(0) color: vec4<f32>,
    @location(1) texcoord0: vec2<f32>,
    @location(2) fog_distance: f32,
    @location(3) texcoord1: vec2<f32>,
    @location(4) clip_dist0: vec4<f32>,
    @location(5) clip_dist1: vec2<f32>,
};
"#;

/// Builds one texture-env combine step's WGSL expression: `prev` is the
/// running fragment colour going in (unit 0's is `in.color`, unit 1's is
/// unit 0's own result -- the GL 1.1 fixed-function multitexture cascade:
/// each active unit combines *the previous unit's output*, not the
/// original vertex colour, with its own sampled texel), `texel` is this
/// unit's sampled colour. Deliberately uses `prev` rather than the unit's
/// own `TEX_ENV_COLOR` for `Blend`'s `Cc` term -- matching this module's
/// pre-existing unit-0 `Blend` approximation (`docs/internals/c3d.md`'s
/// `TEX_ENV_COLOR` is read by `state.rs` but never consulted here for
/// either unit; see the module doc comment).
fn combine_formula(mode: TexEnvModeKey, prev: &str, texel: &str) -> String {
    match mode {
        TexEnvModeKey::Replace => texel.to_string(),
        TexEnvModeKey::Decal => {
            format!("vec4<f32>(mix({prev}.rgb, {texel}.rgb, {texel}.a), {prev}.a)")
        }
        TexEnvModeKey::Blend => {
            format!("vec4<f32>({prev}.rgb * (1.0 - {texel}.rgb), {prev}.a * {texel}.a)")
        }
        TexEnvModeKey::Add => format!("vec4<f32>({prev}.rgb + {texel}.rgb, {prev}.a * {texel}.a)"),
        TexEnvModeKey::Modulate => format!("{prev} * {texel}"),
    }
}

/// Builds the fragment shader body for one [`PipelineKey`]: samples the
/// primary texturing stage's bound texture (if `textured`) at
/// `tex0_source` (unit 0's `texcoord0`, or unit 1's `texcoord1` when unit
/// 1 is standing in as the sole active stage) and combines it with the
/// interpolated vertex colour per `tex_env`, then -- if the second stage
/// is also active (`textured1`, which only ever happens alongside the
/// primary stage being unit 0 -- see `Renderer::pipeline_key_from_state`'s
/// doc comment) -- samples unit 1's own texture at unit 1's own
/// `texcoord1` and combines *that* with the primary stage's result per
/// `tex_env1`, the GL 1.1 multitexture cascade (`combine_formula`'s doc
/// comment). Finally applies the alpha test (if any) via `discard`.
/// Declares `tex`/`samp` (the primary stage) and, only when `textured1`,
/// `tex1`/`samp1` (the second stage) -- respectively bindings 0/1 and 2/3
/// of `@group(0)`, matching `Renderer`'s
/// `bind_group_layout_textured*`/`bind_group_layout_textured2*` pairs
/// exactly.
/// `let {var} = textureSample({tex}, {samp}, {texcoord});`, or, when
/// `lod_bias_bits` decodes to a nonzero `f32` (`TEX_PARAMF`'s
/// `TEXTURE_LOD_BIAS`, real support as of this closure -- `PipelineKey`'s
/// `tex0_lod_bias_bits`/`tex1_lod_bias_bits` doc comments), WGSL's own
/// `textureSampleBias`, which adds `bias` to the level the implicit
/// derivatives would otherwise select before mip selection -- exactly
/// `TEXTURE_LOD_BIAS`'s own definition (c3d.md's `TEX_PARAMF` row:
/// "added to the level this texture's sampling would otherwise select,
/// before clamping to the defined mip range"). Only valid in a fragment
/// shader against a non-multisampled, non-depth 2D/2D-array/cube
/// texture (WGSL spec) -- exactly what every caller here already is:
/// this function is fragment-shader-only, and `tex`/`tex1` are always
/// `texture_2d<f32>` (this file's own texture-binding declarations,
/// just below). The `0.0` (no bias) case keeps emitting plain
/// `textureSample` rather than `textureSampleBias(..., 0.0)` --
/// behaviourally identical, but leaves the overwhelmingly common
/// untextured-or-unbiased case's generated WGSL text exactly as it was
/// before this bias support existed.
fn texture_sample_expr_named(
    var: &str,
    tex: &str,
    samp: &str,
    texcoord: &str,
    lod_bias_bits: u32,
) -> String {
    let bias = f32::from_bits(lod_bias_bits);
    if bias == 0.0 {
        format!("let {var} = textureSample({tex}, {samp}, {texcoord});")
    } else {
        format!("let {var} = textureSampleBias({tex}, {samp}, {texcoord}, {bias:?});")
    }
}

fn fragment_shader_source(key: &PipelineKey) -> String {
    let sample = if key.textured {
        let texcoord = match key.tex0_source {
            TexCoordSourceKey::Texcoord0 => "in.texcoord0",
            TexCoordSourceKey::Texcoord1 => "in.texcoord1",
        };
        texture_sample_expr_named("texel", "tex", "samp", texcoord, key.tex0_lod_bias_bits)
    } else {
        "let texel = vec4<f32>(1.0, 1.0, 1.0, 1.0);".to_string()
    };
    let combine = if !key.textured {
        "var outc = in.color;"
    } else {
        match key.tex_env {
            TexEnvModeKey::Replace => "var outc = texel;",
            TexEnvModeKey::Decal => {
                "var outc = vec4<f32>(mix(in.color.rgb, texel.rgb, texel.a), in.color.a);"
            }
            TexEnvModeKey::Blend => {
                "var outc = vec4<f32>(in.color.rgb * (1.0 - texel.rgb), in.color.a * texel.a);"
            }
            TexEnvModeKey::Add => {
                "var outc = vec4<f32>(in.color.rgb + texel.rgb, in.color.a * texel.a);"
            }
            TexEnvModeKey::Modulate => "var outc = in.color * texel;",
        }
    };
    // Unit 1 (`CAP_MULTITEXTURE`): only ever emitted when `textured1` is
    // set, which `pipeline_key_from_state` only ever sets alongside
    // `textured` -- so `outc` (declared above, unconditionally, by
    // `combine`) always exists by the time this reassigns it. This is the
    // GL 1.1 multitexture cascade: unit 1's own env mode combines its own
    // sampled texel with unit 0's *result*, not with the raw vertex
    // colour.
    let unit1 = if key.textured1 {
        format!(
            "{}\n    outc = {};\n",
            texture_sample_expr_named(
                "texel1",
                "tex1",
                "samp1",
                "in.texcoord1",
                key.tex1_lod_bias_bits
            ),
            combine_formula(key.tex_env1, "outc", "texel1")
        )
    } else {
        String::new()
    };
    let alpha_test = match key.alpha_test {
        None => String::new(),
        Some(func) => {
            let op = match func {
                CompareFuncKey::Never => "false",
                CompareFuncKey::Less => "outc.a < alpha_ref",
                CompareFuncKey::Equal => "outc.a == alpha_ref",
                CompareFuncKey::Lequal => "outc.a <= alpha_ref",
                CompareFuncKey::Greater => "outc.a > alpha_ref",
                CompareFuncKey::Notequal => "outc.a != alpha_ref",
                CompareFuncKey::Gequal => "outc.a >= alpha_ref",
                CompareFuncKey::Always => "true",
            };
            format!("if (!({op})) {{ discard; }}\n",)
        }
    };
    let alpha_ref_decl = match (key.alpha_test.is_some(), key.textured1, key.textured) {
        (false, _, _) => "",
        // Unit 1's own layout (`bind_group_layout_textured2_alpha`) puts
        // `tex1`/`samp1` at bindings 2/3, so the alpha-ref uniform moves
        // to binding 4; the single-unit textured layout keeps it at
        // binding 2, unchanged from before multitexture existed.
        // `ALPHA_TEST` is independent of texturing (GL allows alpha-
        // testing an untextured, vertex-coloured draw), and `textured1`
        // implies `textured` (`pipeline_key_from_state`'s doc comment),
        // so an untextured draw can only land in the third arm:
        // `bind_group_layout_alpha_only` has nothing else, so binding 0
        // is free for the uniform alone.
        (true, true, _) => "@group(0) @binding(4) var<uniform> alpha_ref: f32;\n",
        (true, false, true) => "@group(0) @binding(2) var<uniform> alpha_ref: f32;\n",
        (true, false, false) => "@group(0) @binding(0) var<uniform> alpha_ref: f32;\n",
    };
    // GL's real fixed-function order (texturing, then alpha test, then
    // fog) is followed here too, though it's only a correctness
    // difference for a discarded fragment -- fog never touches alpha, so
    // it can't change the alpha test's own outcome either way.
    let fog = match key.fog {
        None => String::new(),
        Some(fk) => {
            let density = f32::from_bits(fk.density_bits);
            let start = f32::from_bits(fk.start_bits);
            let end = f32::from_bits(fk.end_bits);
            let [r, g, b] = fk.color_bits.map(f32::from_bits);
            let factor = match fk.mode {
                FogModeKey::Linear => {
                    format!("clamp(({end:?} - dist) / ({end:?} - {start:?}), 0.0, 1.0)")
                }
                FogModeKey::Exp => format!("clamp(exp(-{density:?} * dist), 0.0, 1.0)"),
                FogModeKey::Exp2 => {
                    format!("clamp(exp(-pow({density:?} * dist, 2.0)), 0.0, 1.0)")
                }
            };
            format!(
                "let dist = in.fog_distance;\n    let fog_f = {factor};\n    outc = vec4<f32>(mix(vec3<f32>({r:?}, {g:?}, {b:?}), outc.rgb, fog_f), outc.a);\n"
            )
        }
    };
    let flat = if key.flat_shading {
        "@interpolate(flat)"
    } else {
        ""
    };
    // `CLIP_PLANE0..5`: discard first, before any texturing/shading work
    // -- GL's own pipeline order (clipping happens upstream of
    // rasterisation entirely; a fragment-shader discard is this
    // module's software stand-in for it, see `PipelineKey::clip_planes`'
    // doc comment) runs well before fragment shading. Only an *enabled*
    // plane gets a check emitted at all -- an unused `clip_dist0`/
    // `clip_dist1` component is simply never read, matching
    // `alpha_test`'s "no check at all when disabled" shape.
    let clip_test: String = key
        .clip_planes
        .iter()
        .enumerate()
        .filter(|&(_, &enabled)| enabled)
        .map(|(i, _)| {
            let component = ["x", "y", "z", "w"][i % 4];
            let field = if i < 4 { "clip_dist0" } else { "clip_dist1" };
            format!("if (in.{field}.{component} < 0.0) {{ discard; }}\n    ")
        })
        .collect();
    let mut header = FRAGMENT_SHADER_HEADER.replace("__FLAT__", flat);
    if key.textured {
        header.push_str("@group(0) @binding(0) var tex: texture_2d<f32>;\n@group(0) @binding(1) var samp: sampler;\n");
    }
    if key.textured1 {
        header.push_str("@group(0) @binding(2) var tex1: texture_2d<f32>;\n@group(0) @binding(3) var samp1: sampler;\n");
    }
    format!(
        "{header}\n{alpha_ref_decl}@fragment\nfn fs_main(in: VsOut) -> @location(0) vec4<f32> {{\n    {clip_test}{sample}\n    {combine}\n    {unit1}    {alpha_test}    {fog}    return outc;\n}}\n",
    )
}

fn vertex_shader_source(flat: bool) -> String {
    VERTEX_SHADER.replace("__FLAT__", if flat { "@interpolate(flat)" } else { "" })
}

// ---------------------------------------------------------------------
// GPU-side objects
// ---------------------------------------------------------------------

struct GpuSurface {
    def: Surface,
    color: wgpu::Texture,
    color_view: wgpu::TextureView,
    // Kept alive for `depth_view`'s sake (a `TextureView` borrows its
    // texture at the API level even though wgpu's handle is `Clone`);
    // never read directly, since every depth op goes through the view.
    #[allow(dead_code)]
    depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

/// How many faces a `GpuTexture` holds -- `1` (an ordinary `D2` texture)
/// or `6` (a cube, stored as a `6`-layer `D2` array with a `Cube` view
/// for sampling; `wgpu` is unconditionally seamless across a `Cube`
/// view's faces, satisfying the spec's mandatory seamless filtering for
/// free). Mirrors [`state::TextureKind`] rather than reusing it directly,
/// since this module otherwise has no reason to depend on `state`'s
/// representation choices for its own GPU-side bookkeeping.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TexKind {
    Flat,
    Cube,
}

impl TexKind {
    fn face_count(self) -> u32 {
        match self {
            TexKind::Flat => 1,
            TexKind::Cube => 6,
        }
    }
}

struct GpuTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    kind: TexKind,
    /// Level 0's shape -- every other level's shape is derived from this
    /// with [`mip_extent`], since that is exactly the formula `texture`
    /// was created with ([`Renderer::define_texture_level`]).
    width: u32,
    height: u32,
    mip_level_count: u32,
    /// `INTERNAL_COLOR_FORMAT` (`Rgba8Unorm`) for every ordinary 8-bit
    /// format (the historical case, and still every format before G8);
    /// `Rgba16Float`/`Rgba32Float` for one of the ten `GL_OES_texture_
    /// float`/`GL_OES_texture_half_float` formats (G8) -- see
    /// [`texture_wgpu_format`]. Read back by the sampling bind-group
    /// code to pick `TextureSampleType::Float { filterable }` correctly
    /// (`Rgba32Float` is `wgpu`'s own unfilterable-by-default float
    /// format, matching the real `ladislawv/ogles2` driver's own
    /// "32-bit float formats are sampled with nearest filtering"
    /// documented deviation) and by [`Renderer::resolve_color_attachment`]
    /// so a render-to-`RGBA16F`-texture pass declares the right
    /// `wgpu::ColorTargetState` format.
    format: wgpu::TextureFormat,
}

/// `TEXTURE_MIN_FILTER`/wrap/base-filter plus the mip-selection mode
/// ([`tex_filter_mipmap_mode`]) and `TEXTURE_MAX_ANISOTROPY_EXT`
/// (rounded to `wgpu::SamplerDescriptor::anisotropy_clamp`'s own `u16`,
/// already clamped to `1..=16` by `state::State::set_tex_param_f`) a
/// sampler was built from -- the cache key for [`Renderer::sampler`].
type SamplerKey = (
    wgpu::AddressMode,
    wgpu::AddressMode,
    wgpu::FilterMode,
    Option<wgpu::MipmapFilterMode>,
    u16,
);

/// `BLIT_FRAMEBUFFER`'s colour-copy destination(s):
/// [`Renderer::resolve_blit_color_destinations`]'s return shape.
type BlitColorDestinations = Option<(u32, u32, Vec<(wgpu::Texture, wgpu::TextureView)>)>;

/// A mip level's extent given its base (level 0) extent, per the
/// standard `max(1, base >> level)` chain -- what wgpu itself computes
/// for every level of a texture created with a given base size, so this
/// must agree with it exactly for a `write_texture` at `level` to land
/// in bounds. `checked_shr` rather than `>>` because `level` is
/// guest-controlled and a shift amount at or past the type's bit width
/// panics.
fn mip_extent(base: u32, level: u32) -> u32 {
    base.checked_shr(level).unwrap_or(0).max(1)
}

/// `TEX_GENERATE_MIPS`'s per-axis source taps (source index, weight) for
/// output index `i` of `next_n` outputs downsampling an axis of length
/// `n`, matching [`mip_extent`]'s floor-based `next_n`. Normally each
/// output is the disjoint pair `(2i, 2i+1)` -- that always covers every
/// source index exactly once when `n` is even, since `next_n == n / 2`.
///
/// When `n` is odd, `next_n` (floor) is one short of tiling all of `n`:
/// the plain pair scheme would silently never read the last (edge)
/// index. The spec's "edge texel repeated" rule is literally that --
/// the last output's pair gains a third, distinct tap at the true edge
/// `n - 1`, counted twice (weight 2) so every source index is used and
/// the edge contributes double, while every other output keeps its
/// normal disjoint pair. `n == 1` has no pairing at all; its lone index
/// is simply weighted 2 so it combines with the other axis the same way
/// a normal 2-weight pair would.
fn axis_taps(n: u32, next_n: u32, i: u32) -> Vec<(u32, u32)> {
    if n == 1 {
        return vec![(0, 2)];
    }
    if i == next_n - 1 && n % 2 == 1 {
        vec![(2 * i, 1), (2 * i + 1, 1), (n - 1, 2)]
    } else {
        vec![(2 * i, 1), (2 * i + 1, 1)]
    }
}

/// Decodes a `TEX_IMAGE`/`TEX_SUBIMAGE` wire payload (`format`, packed at
/// `row_bytes` per guest row) to a tightly-packed `width`x`height` RGBA8
/// buffer. `op_name` tags the error on a short memory read or a short
/// per-texel decode. `palette` is the texture id's currently-bound
/// `TEX_PALETTE` table (empty if none): expansion through it happens
/// here, at upload time, once -- the spec's "nothing indexed ever
/// stored" contract, matching the first client's own
/// `GL_EXT_color_table` behaviour. A later palette rebind does not
/// retroactively change pixels already uploaded this way.
fn decode_wire_rgba8(
    format: TexFormat,
    width: u32,
    height: u32,
    row_bytes: u32,
    data: Ref,
    mem: &mut dyn Memory,
    op_name: &'static str,
    palette: &[[u8; 4]],
) -> Result<Vec<u8>, RenderError> {
    let bpp = tex_format_bytes_per_pixel(format) as u32;
    let needed = (row_bytes.max(bpp * width) as usize) * height as usize;
    let loc = MemLoc::from_ref(data);
    let src = mem
        .read(loc, needed)
        .ok_or_else(|| RenderError::BadMemory(format!("{op_name} ref at {loc:?}")))?;

    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for row in 0..height {
        let row_start = row as usize * row_bytes as usize;
        for col in 0..width {
            let texel_start = row_start + col as usize * bpp as usize;
            let texel = src
                .get(texel_start..)
                .and_then(|s| convert_texel_to_rgba8_with_palette(format, s, palette))
                .ok_or(RenderError::ShortPayload(op_name))?;
            let out = ((row * width + col) * 4) as usize;
            rgba[out..out + 4].copy_from_slice(&texel);
        }
    }
    Ok(rgba)
}

/// `TEX_IMAGE`/`TEX_SUBIMAGE` against a `BC1`/`BC2`/`BC3`-format texture
/// (G9): unlike every other wire format, there is no per-texel decode at
/// all -- the payload is already the exact GPU-native compressed bytes,
/// `c3d.md`'s "Compressed textures" having defined the wire layout to be
/// that format's own block layout directly. The only work this does is
/// strip `row_bytes`' optional block-row padding (the same "rows may
/// carry padding" latitude the uncompressed formats have, just in block
/// units: `row_bytes` is at least `ceil(width/4) * block_bytes`) down to
/// the tightly-packed buffer [`define_bc_texture_level_generic`]/
/// [`write_blocks_face`] expect.
fn decode_wire_compressed(
    fmt: TexFormat,
    width: u32,
    height: u32,
    row_bytes: u32,
    data: Ref,
    mem: &mut dyn Memory,
    op_name: &'static str,
) -> Result<Vec<u8>, RenderError> {
    let block_bytes = tex_format_block_bytes(fmt) as u32;
    let blocks_w = width.div_ceil(4);
    let blocks_h = height.div_ceil(4);
    let tight_row = blocks_w * block_bytes;
    let row_bytes = row_bytes.max(tight_row);
    let needed = (row_bytes as usize) * blocks_h as usize;
    let loc = MemLoc::from_ref(data);
    let src = mem
        .read(loc, needed)
        .ok_or_else(|| RenderError::BadMemory(format!("{op_name} ref at {loc:?}")))?;

    if row_bytes == tight_row {
        return Ok(src[..needed].to_vec());
    }
    let mut out = Vec::with_capacity((tight_row * blocks_h) as usize);
    for row in 0..blocks_h {
        let start = (row * row_bytes) as usize;
        out.extend_from_slice(&src[start..start + tight_row as usize]);
    }
    Ok(out)
}

/// `TEX_IMAGE`/`TEX_SUBIMAGE` against a `DEPTH`-format texture (G8): the
/// wire's `DEPTH` layout is 32-bit unsigned big-endian, `0` = near,
/// `0xFFFF_FFFF` = far -- identical to `READ_PIXELS`'s own `DEPTH`
/// destination format (`op_read_pixels`'s `encode_at` closure does the
/// exact inverse of the scaling below). Normalized to `[0.0, 1.0]` `f32`
/// here, the layout [`INTERNAL_DEPTH_FORMAT`] (`Depth32Float`) itself
/// expects, so the result writes straight into a depth texture with no
/// further conversion. Deliberately NOT routed through
/// `convert_texel_to_rgba8`/the always-RGBA8 colour pipeline every other
/// format uses: depth values are not colour, and `Depth32Float` is not
/// a format that pipeline's internal textures are ever created with.
fn decode_wire_depth(
    width: u32,
    height: u32,
    row_bytes: u32,
    data: Ref,
    mem: &mut dyn Memory,
    op_name: &'static str,
) -> Result<Vec<f32>, RenderError> {
    let bpp = 4u32;
    let needed = (row_bytes.max(bpp * width) as usize) * height as usize;
    let loc = MemLoc::from_ref(data);
    let src = mem
        .read(loc, needed)
        .ok_or_else(|| RenderError::BadMemory(format!("{op_name} ref at {loc:?}")))?;

    let mut out = vec![0f32; (width * height) as usize];
    for row in 0..height {
        let row_start = row as usize * row_bytes as usize;
        for col in 0..width {
            let texel_start = row_start + col as usize * bpp as usize;
            let bits = src
                .get(texel_start..texel_start + 4)
                .map(|s| u32::from_be_bytes(*<&[u8; 4]>::try_from(s).expect("4-byte slice")))
                .ok_or(RenderError::ShortPayload(op_name))?;
            out[(row * width + col) as usize] = (bits as f64 / u32::MAX as f64) as f32;
        }
    }
    Ok(out)
}

/// [`decode_wire_depth`]'s sibling for `DEPTH_STENCIL` (`TEXFMT_SUPPORTED`
/// bit 26): splits each big-endian 32-bit texel word into its 24-bit depth
/// and 8-bit stencil, `DDDDDDDD DDDDDDDD DDDDDDDD SSSSSSSS` --
/// `GL_UNSIGNED_INT_24_8_OES`'s own packing, so a guest's client buffer
/// arrives unconverted.
///
/// Returns `(depths, stencils)`, both `width * height` long and in the
/// same row-major order. Depth is normalised by `0xFF_FFFF` (the largest
/// 24-bit value), not `u32::MAX`: dividing by the 32-bit maximum would
/// leave a full-scale depth at 1/256th short of far.
fn decode_wire_depth_stencil(
    width: u32,
    height: u32,
    row_bytes: u32,
    data: Ref,
    mem: &mut dyn Memory,
    op_name: &'static str,
) -> Result<(Vec<f32>, Vec<u8>), RenderError> {
    let bpp = 4u32;
    let needed = (row_bytes.max(bpp * width) as usize) * height as usize;
    let loc = MemLoc::from_ref(data);
    let src = mem
        .read(loc, needed)
        .ok_or_else(|| RenderError::BadMemory(format!("{op_name} ref at {loc:?}")))?;

    let texels = (width * height) as usize;
    let mut depths = vec![0f32; texels];
    let mut stencils = vec![0u8; texels];
    for row in 0..height {
        let row_start = row as usize * row_bytes as usize;
        for col in 0..width {
            let texel_start = row_start + col as usize * bpp as usize;
            let word = src
                .get(texel_start..texel_start + 4)
                .map(|s| u32::from_be_bytes(*<&[u8; 4]>::try_from(s).expect("4-byte slice")))
                .ok_or(RenderError::ShortPayload(op_name))?;
            let at = (row * width + col) as usize;
            depths[at] = ((word >> 8) as f64 / 16_777_215.0) as f32;
            stencils[at] = (word & 0xFF) as u8;
        }
    }
    Ok((depths, stencils))
}

/// Writes `data` (tightly packed at `bytes_per_texel` -- `4` for
/// `Rgba8Unorm`, `8`/`16` for a G8 float/half-float texture, see
/// [`gpu_bytes_per_texel`] -- `w`x`h`) into `texture` at `level`, array
/// layer `face` (always `0` for a `Flat` object; `0..5` for a `Cube`
/// object's independent per-face uploads). Clamped to that
/// level's actual extent (`mip_extent` of the texture's own base size,
/// read back off `texture` itself rather than threaded through as a
/// parameter) -- the defensive boundary against a guest-supplied
/// level/shape mismatch that would otherwise ask wgpu to write outside
/// the mip's bounds; a zero-sized `w`/`h` or a clamp down to a smaller
/// rectangle both become a safe no-op/crop instead of a validation
/// failure. Crops from `data`'s own top-left corner and repacks rows,
/// since a narrower output width changes the tightly-packed row stride.
fn write_level_rect_face(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    face: u32,
    level: u32,
    w: u32,
    h: u32,
    data: &[u8],
    bytes_per_texel: u32,
) {
    if w == 0 || h == 0 {
        return;
    }
    let out_w = w.min(mip_extent(texture.width(), level));
    let out_h = h.min(mip_extent(texture.height(), level));
    if out_w == 0 || out_h == 0 {
        return;
    }
    let mut packed = vec![0u8; (out_w * out_h * bytes_per_texel) as usize];
    for row in 0..out_h {
        let src = (row * w * bytes_per_texel) as usize;
        let dst = (row * out_w * bytes_per_texel) as usize;
        packed[dst..dst + (out_w * bytes_per_texel) as usize]
            .copy_from_slice(&data[src..src + (out_w * bytes_per_texel) as usize]);
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d {
                x: 0,
                y: 0,
                z: face,
            },
            aspect: wgpu::TextureAspect::All,
        },
        &packed,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(out_w * bytes_per_texel),
            rows_per_image: Some(out_h),
        },
        wgpu::Extent3d {
            width: out_w,
            height: out_h,
            depth_or_array_layers: 1,
        },
    );
}

/// [`write_level_rect_face`]'s BC-compressed sibling (G9): block-row
/// granularity instead of texel-row, since a block covers a 4x4 texel
/// area, not one texel -- `bytes_per_row`/`rows_per_image` are in
/// block units for a compressed destination format (`wgpu`'s own
/// contract for `Queue::write_texture`, which, unlike `CommandEncoder`'s
/// copy methods, has no `COPY_BYTES_PER_ROW_ALIGNMENT` requirement on
/// `bytes_per_row` either -- confirmed directly against `wgpu`'s own
/// docs, not assumed). `data` is tightly packed at `w`'s own block-row
/// stride (`w.div_ceil(4) * block_bytes`); cropped the same way
/// `write_level_rect_face` crops texel rows, just one block-row at a
/// time, for the same "this texture shrank since `data` was captured"
/// defensive case (never actually exercised by this module's own call
/// sites, which always write back exactly what they just read).
///
/// `x`/`y` place the write within the level (`TEX_IMAGE`/carry-forward
/// always pass `0, 0` -- a whole-level write; `TEX_SUBIMAGE`'s
/// sub-rectangle passes its own offset). Both are texel coordinates, not
/// block ones -- `wgpu`'s own `origin` field for a compressed texture is
/// still texel-addressed, just required to land on a block boundary,
/// which `dispatch.rs`'s alignment validation (`x`/`y` a multiple of `4`)
/// has already guaranteed by the time this runs.
#[allow(clippy::too_many_arguments)]
fn write_blocks_face(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    face: u32,
    level: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    data: &[u8],
    block_bytes: u32,
) {
    if w == 0 || h == 0 {
        return;
    }
    let out_w = w.min(mip_extent(texture.width(), level).saturating_sub(x));
    let out_h = h.min(mip_extent(texture.height(), level).saturating_sub(y));
    if out_w == 0 || out_h == 0 {
        return;
    }
    let src_row = w.div_ceil(4) * block_bytes;
    let out_blocks_h = out_h.div_ceil(4);
    let out_row = out_w.div_ceil(4) * block_bytes;
    let mut packed = vec![0u8; (out_row * out_blocks_h) as usize];
    for row in 0..out_blocks_h {
        let src = (row * src_row) as usize;
        let dst = (row * out_row) as usize;
        packed[dst..dst + out_row as usize].copy_from_slice(&data[src..src + out_row as usize]);
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d { x, y, z: face },
            aspect: wgpu::TextureAspect::All,
        },
        &packed,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(out_row),
            rows_per_image: Some(out_blocks_h),
        },
        wgpu::Extent3d {
            width: out_w,
            height: out_h,
            depth_or_array_layers: 1,
        },
    );
}

/// The wgpu renderer. Owns its own headless device -- never a window's.
pub struct Renderer {
    _instance: wgpu::Instance,
    adapter_info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    sampler_cache: HashMap<SamplerKey, wgpu::Sampler>,
    pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,
    bind_group_layout_textured: wgpu::BindGroupLayout,
    bind_group_layout_textured_alpha: wgpu::BindGroupLayout,
    /// `ALPHA_TEST` is independent of texturing (GL lets a client alpha-
    /// test an untextured, vertex-coloured draw), so this is the shape
    /// for that combination: the alpha-ref uniform alone, at binding 0,
    /// with no texture/sampler at all.
    bind_group_layout_alpha_only: wgpu::BindGroupLayout,
    /// Two-unit multitexture (`CAP_MULTITEXTURE`): unit 0's texture+sampler
    /// at bindings 0/1, unit 1's at bindings 2/3 -- used only when both
    /// units are active (`PipelineKey::textured1`); a single active unit
    /// still uses `bind_group_layout_textured`/`_alpha` above unchanged.
    bind_group_layout_textured2: wgpu::BindGroupLayout,
    /// As `bind_group_layout_textured2`, plus the alpha-test uniform at
    /// binding 4 (bindings 0-3 are the same two units' texture/sampler
    /// pairs).
    bind_group_layout_textured2_alpha: wgpu::BindGroupLayout,
    /// One uniform (the clear colour + depth) -- see
    /// [`ClearRectPipelineKey`] and [`Renderer::op_clear`].
    bind_group_layout_clear_rect: wgpu::BindGroupLayout,
    /// `BLIT_FRAMEBUFFER`'s multisample depth resolve -- see
    /// [`Renderer::resolve_multisample_depth`].
    bind_group_layout_depth_resolve: wgpu::BindGroupLayout,
    depth_resolve_pipeline: wgpu::RenderPipeline,
    /// `TEX_IMAGE`/`TEX_SUBIMAGE` against a `DEPTH`-format texture (G8)
    /// -- see [`DEPTH_UPLOAD_WGSL`]'s doc comment and [`Renderer::
    /// write_depth_texture_level`].
    bind_group_layout_depth_upload: wgpu::BindGroupLayout,
    depth_upload_pipeline: wgpu::RenderPipeline,
    surfaces: HashMap<PartKey, GpuSurface>,
    textures: HashMap<PartKey, GpuTexture>,
    /// `TEX_PALETTE`'s bound RGBA8 colour tables, by texture id --
    /// independent of `textures` (a palette can be bound before the
    /// texture object itself exists on the GPU side, i.e. before its
    /// first `TEX_IMAGE`) and outlives any single GPU texture recreate.
    /// Consulted only when expanding an `I8` upload
    /// ([`decode_wire_rgba8`]); a missing or empty entry means I8 keeps
    /// its plain intensity meaning.
    palettes: HashMap<PartKey, Vec<[u8; 4]>>,
    /// `DEPTH`-format texture objects' own real depth-capable storage
    /// (G8, depth textures), by id -- a second representation alongside
    /// their ordinary `textures` entry (an RGBA8 copy, `R=G=B=depth`
    /// quantized to 8 bits, `A=255`, per `OES_depth_texture`'s sampling
    /// rule: see [`Self::refresh_depth_sample_copy`]). Two
    /// representations because `wgpu`'s own sampling rules force it:
    /// a true depth-format texture binding needs `TextureSampleType
    /// ::Depth`, but GLSL ES's plain `sampler2D` -- the only sampler
    /// type it has, with no separate depth-sampler syntax -- always
    /// naga-reflects to an ordinary `Float`-sampled binding, so the
    /// genuinely depth-formatted texture here is usable ONLY as a
    /// render target (`resolve_draw_target`'s `FramebufferAttachment
    /// ::Texture` arm for `DEPTH_STENCIL_ATTACHMENT`), never bound
    /// directly into a sampler's bind group. `(texture, width, height)`.
    texture_depth: HashMap<PartKey, (wgpu::Texture, u32, u32)>,
    clear_rect_pipelines: HashMap<ClearRectPipelineKey, wgpu::RenderPipeline>,
    /// Whether this device's adapter advertised `POLYGON_MODE_LINE`/
    /// `POLYGON_MODE_POINT` -- computed once from the adapter's own
    /// feature set (never blindly requested; see `polygon_mode_to_wgpu`'s
    /// doc comment for why, e.g. Metal has no native polygon-mode point).
    polygon_mode_line_supported: bool,
    polygon_mode_point_supported: bool,
    /// [`INTERNAL_DEPTH_STENCIL_FORMAT`] if this adapter supports it,
    /// else the depth-only [`INTERNAL_DEPTH_FORMAT`] fallback -- computed
    /// once, the same way as `polygon_mode_line_supported` above. Every
    /// internal depth/depth-stencil texture and every pipeline's
    /// `DepthStencilState::format` must agree with this exact value.
    depth_format: wgpu::TextureFormat,
    /// Whether this adapter supports `wgpu::Features::TEXTURE_BINDING_ARRAY`
    /// -- see `Renderer::new`'s feature-detection and `draw_prog`'s
    /// sampler-array handling.
    texture_binding_array_supported: bool,
    /// Whether this adapter supports `wgpu::Features::
    /// TEXTURE_COMPRESSION_BC` (G9) -- see `Renderer::new`'s feature
    /// detection and `board.rs`'s `probe_bc_compression_supported`,
    /// which answers the same question eagerly, before this `Renderer`
    /// itself may even exist yet, so `TEXFMT_SUPPORTED` stays honest.
    bc_compression_supported: bool,
    /// `CAP_PROGRAMMABLE`'s compiled shader state, by shader id -- the
    /// renderer-side counterpart to `state::ShaderObject`'s metadata-only
    /// record, exactly as `textures` holds pixel data `state::
    /// TextureObject` never does. See [`ShaderSlot`].
    shaders: HashMap<PartKey, ShaderSlot>,
    /// `CAP_PROGRAMMABLE`'s link/validate results and bound attribute
    /// locations, by program id. See [`ProgramSlot`].
    programs: HashMap<PartKey, ProgramSlot>,
    /// `CAP_PROGRAMMABLE`'s buffer objects, by id: the raw wire bytes
    /// `BUFFER_DATA`/`BUFFER_SUBDATA` last wrote, exactly as received
    /// (big-endian, per the wire format's own convention). `state.rs`
    /// tracks only a buffer's existence (see its module doc comment);
    /// the bytes live only here, exactly as a texture's pixel data does.
    ///
    /// Not a `wgpu::Buffer`: a buffer's bytes have no fixed type until a
    /// `VERTEX_ATTRIB_POINTER` interprets a region of them, and that
    /// interpretation determines the per-element byte-swap needed to
    /// turn big-endian wire floats/shorts into something the (host-
    /// native, little-endian on every real target) GPU can read
    /// directly -- so the actual GPU-ready buffer is built fresh at
    /// draw time from this CPU-side copy, per attribute, rather than
    /// once at upload time when the type isn't known yet.
    buffers: HashMap<PartKey, Vec<u8>>,
    /// `CAP_PROGRAMMABLE`'s colour renderbuffers, by id: a persistent
    /// GPU colour texture, resized on demand like [`GpuSurface`]'s own
    /// colour texture -- unlike a texture object's pixels (sampled
    /// through a shader), a renderbuffer is never read back by this
    /// tier, so there is no separate "shape" struct the way
    /// [`GpuTexture`] needs for its mip chain.
    renderbuffers: HashMap<PartKey, (wgpu::Texture, wgpu::TextureView, u32, u32, u32)>,
    /// `CAP_PROGRAMMABLE`'s depth/stencil renderbuffers, by id: the same
    /// shape as `renderbuffers` above, but [`INTERNAL_DEPTH_FORMAT`]
    /// instead of [`INTERNAL_COLOR_FORMAT`]. Only ever populated for a
    /// framebuffer that actually has a `DEPTH_STENCIL_ATTACHMENT`
    /// renderbuffer bound -- see [`Renderer::resolve_draw_target`] for
    /// the transient scratch buffer a framebuffer without one gets
    /// instead.
    renderbuffer_depth: HashMap<PartKey, (wgpu::Texture, wgpu::TextureView, u32, u32, u32)>,
}

/// One shader object's renderer-owned state (`docs/internals/c3d.md`'s
/// "Shaders and programs"). `source`/`compiled` are `None` until the
/// corresponding command actually runs -- a shader with no source has
/// never compiled, and `SHADER_SOURCE` clears any previous compile
/// result, per the spec.
#[derive(Default)]
struct ShaderSlot {
    source: Option<String>,
    compiled: Option<glsl::CompileResult>,
}

/// One program object's renderer-owned state. `bound_attrib_locations` is
/// populated by `PROGRAM_BIND_ATTRIB_LOCATION` and consulted (but not
/// enforced beyond existence -- this milestone does not yet build a GPU
/// pipeline from a linked program) at the next `PROGRAM_LINK`.
#[derive(Default)]
struct ProgramSlot {
    bound_attrib_locations: std::collections::BTreeMap<String, u32>,
    link_status: bool,
    validate_status: bool,
    info_log: String,
    /// The shader ids a successful link was built from (`None` on
    /// failure, or before the first link). A programmable draw looks
    /// these up again in `Renderer::shaders` rather than caching their
    /// compiled modules here, so a shader destroyed after a successful
    /// link correctly makes the program undrawable rather than drawing
    /// from a stale copy.
    linked_vertex: Option<u32>,
    linked_fragment: Option<u32>,
    /// `PROGRAM_INTERFACE`'s report, computed once at a successful link:
    /// active attributes first (`attrib_count` of them), then active
    /// uniforms, in wire order. Empty when `!link_status`.
    interface: Vec<InterfaceEntry>,
    attrib_count: u32,
    /// Parallel to `interface`'s uniform portion (index `i` here matches
    /// `interface[attrib_count as usize + i]`): each active uniform's
    /// naga-side binding(s). A uniform declared in both stages (the
    /// common GLSL ES pattern -- the language has no shared interface
    /// blocks) has both set, since each stage compiled independently
    /// into its own naga module with its own binding number in that
    /// stage's disjoint range (see `glsl.rs`'s `VERTEX_BINDING_BASE`/
    /// `FRAGMENT_BINDING_BASE`).
    uniform_bindings: Vec<UniformBinding>,
    /// Uniform location -> its current value, already converted from
    /// wire big-endian to native byte order (`UNIFORM`'s own concern,
    /// not deferred to draw time the way vertex-attribute byte-swapping
    /// is -- a uniform's value is a small, self-contained array with no
    /// "unknown type until later" ambiguity the way a shared vertex
    /// buffer region has). Cleared on every (re)link, per GLES2's "a
    /// new link invalidates uniform values" semantics.
    uniform_values: HashMap<u32, Vec<u8>>,
    /// Uniform location -> bound texture unit (`UNIFORM_SAMPLER`).
    /// Applied at draw time by `draw_prog`: a location missing here
    /// defaults to unit 0, matching GLES2's own "a sampler uniform's
    /// initial value is 0" rule.
    sampler_bindings: HashMap<u32, u32>,
    /// Present only for a program successfully loaded via `PROGRAM_BINARY`
    /// rather than linked via `PROGRAM_LINK`: the compiled modules
    /// themselves, owned directly rather than looked up by shader id --
    /// a program binary is independent of any shader object's lifetime
    /// (real GL's `glProgramBinary` does not require, or even consult,
    /// attached shaders). `draw_prog` prefers this over `linked_vertex`/
    /// `linked_fragment` when present. Always `None` for a normally
    /// linked program, and cleared by `PROGRAM_LINK` -- "a future
    /// PROGRAM_LINK re-links from [attached shaders], discarding the
    /// loaded binary's effect", per the spec.
    binary_modules: Option<(Box<naga::Module>, Box<naga::Module>)>,
    /// The exact bytes `PROGRAM_GET_BINARY` writes for this program right
    /// now: `Some` iff `link_status` and the device supports program
    /// binaries at all, `None` otherwise (including immediately after
    /// any failed link/binary load). Populated once -- at a successful
    /// `PROGRAM_LINK` (freshly serialized) or `PROGRAM_BINARY` (the
    /// loaded bytes themselves, verbatim, so a get-then-load round trip
    /// is byte-identical) -- rather than re-serialized on every
    /// `PROGRAM_STATUS`/`PROGRAM_GET_BINARY` query.
    cached_binary: Option<Vec<u8>>,
}

/// One entry in `PROGRAM_INTERFACE`'s report (`c3d-cmd-programmable-
/// queries`): either an active attribute or an active uniform depending
/// on its position in `ProgramSlot::interface` (`attrib_count` says
/// where the split is). `location` is the shader's own naga-assigned
/// location for an attribute, or this renderer's own sequential
/// numbering (this uniform's index among the program's uniforms) for a
/// uniform -- there is no naga-exposed "location" concept for uniforms
/// the way there is for vertex attributes, so the device invents one,
/// exactly as a real GLES2 `glGetUniformLocation` implementation would.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct InterfaceEntry {
    location: u32,
    gl_type: u32,
    array_size: u32,
    name: String,
}

/// One active uniform's naga-side binding(s) within group `0` (see
/// `ProgramSlot::uniform_bindings`'s doc comment).
///
/// For a plain value uniform, `vertex_binding`/`fragment_binding` are the
/// naga binding of the uniform buffer itself and the `*_sampler_binding`
/// fields are unused. For a sampler uniform (`is_sampler`), `glsl.rs`'s
/// rewrite has already split the single GLES2 `uniform sampler2D`/
/// `samplerCube` declaration into a `textureND` global (bound at
/// `vertex_binding`/`fragment_binding`, reused rather than duplicated --
/// it is still "the texture half's binding") and a paired `sampler`
/// global (bound at `vertex_sampler_binding`/`fragment_sampler_binding`);
/// `draw_prog` binds both halves to the same `GpuTexture`/cached
/// `wgpu::Sampler` the fixed-function path already uses for the GLES2
/// `UNIFORM_SAMPLER`-selected texture unit.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
struct UniformBinding {
    vertex_binding: Option<u32>,
    fragment_binding: Option<u32>,
    is_sampler: bool,
    vertex_sampler_binding: Option<u32>,
    fragment_sampler_binding: Option<u32>,
}

/// This device's `PROGRAM_BINARY_FORMAT` register value (`c3d-cmd-
/// shaders-and-programs`/`c3d-cmd-programmable-queries`): nonzero,
/// identifying both [`ProgramBinaryBlob`]'s serialization shape (this
/// module) and the pinned `naga` version its `Module`s were serialized
/// by -- `Cargo.toml` pins `naga` to exactly `"=29.0.4"` for this reason,
/// since a `naga::Module`'s derived `Serialize`/`Deserialize` impls are
/// not guaranteed wire-stable across versions. Bump this (and `ring.rs`'s
/// `DeviceConfig::program_binary_format`/`state.rs`'s `Limits::
/// program_binary_format`, which must match exactly) whenever either
/// changes, so a blob captured under a different build is rejected
/// outright -- treated as a bad link, never deserialized into something
/// subtly wrong -- rather than silently misbehaving.
const PROGRAM_BINARY_FORMAT: u32 = 0x4350_3031; // ASCII "CP01"

/// `PROGRAM_BINARY`/`PROGRAM_GET_BINARY`'s opaque blob. Deliberately does
/// NOT include `uniform_values`/`sampler_bindings`/`validate_status`/
/// `info_log`/`bound_attrib_locations`: real GL defines a successful
/// `glProgramBinary` load as leaving the program in the same state as a
/// freshly linked one, which already resets uniform values/sampler
/// bindings to their GLES2 defaults (see `ProgramSlot::uniform_values`'s
/// doc comment) -- there is nothing stage-specific to preserve beyond
/// the compiled modules and the interface reflected from them.
#[derive(serde::Serialize, serde::Deserialize)]
struct ProgramBinaryBlob {
    vertex_module: naga::Module,
    fragment_module: naga::Module,
    interface: Vec<InterfaceEntry>,
    attrib_count: u32,
    uniform_bindings: Vec<UniformBinding>,
}

fn shader_stage(kind: ShaderKind) -> naga::ShaderStage {
    match kind {
        ShaderKind::Vertex => naga::ShaderStage::Vertex,
        ShaderKind::Fragment => naga::ShaderStage::Fragment,
    }
}

// GL enumerants PROGRAM_INTERFACE/UNIFORM's `type` field can report, for
// the set `naga_type_to_gl_enum` recognises. Mirrors ring.rs's
// uniform_type_components (kept file-local there too, same reasoning).
const GL_FLOAT_VEC2: u32 = 0x8B50;
const GL_FLOAT_VEC3: u32 = 0x8B51;
const GL_FLOAT_VEC4: u32 = 0x8B52;
const GL_INT_VEC2: u32 = 0x8B53;
const GL_INT_VEC3: u32 = 0x8B54;
const GL_INT_VEC4: u32 = 0x8B55;
const GL_FLOAT_MAT2: u32 = 0x8B5A;
const GL_FLOAT_MAT3: u32 = 0x8B5B;
const GL_FLOAT_MAT4: u32 = 0x8B5C;
const GL_SAMPLER_2D: u32 = 0x8B5E;
const GL_SAMPLER_CUBE: u32 = 0x8B60;

/// Bytes a `PROGRAM_INTERFACE`/`UNIFORM` GL type enumerant occupies
/// (component count times 4, every component here being either an
/// `f32` or an `i32`). `None` for anything `naga_type_to_gl_enum`
/// wouldn't produce.
fn gl_type_byte_size(gl_type: u32) -> Option<usize> {
    match gl_type {
        GL_FLOAT | GL_INT => Some(4),
        GL_FLOAT_VEC2 | GL_INT_VEC2 => Some(8),
        GL_FLOAT_VEC3 | GL_INT_VEC3 => Some(12),
        GL_FLOAT_VEC4 | GL_INT_VEC4 => Some(16),
        GL_FLOAT_MAT2 => Some(16),
        GL_FLOAT_MAT3 => Some(36),
        GL_FLOAT_MAT4 => Some(64),
        _ => None,
    }
}

/// A naga type's GL enumerant, for `PROGRAM_INTERFACE`'s `type` field.
/// Covers exactly `UNIFORM`'s accepted set (`FLOAT`/`FLOAT_VECn`,
/// `INT`/`INT_VECn`, square `FLOAT_MATn`) plus plain scalar/vector/
/// matrix attribute types. Sampler/texture types are *not* handled here
/// -- `glsl.rs`'s rewrite splits a `sampler2D`/`samplerCube` uniform into
/// a `textureND` + `sampler` global pair with no single naga type to
/// match against this function's signature, so [`module_samplers`]
/// recognises them separately and reports `GL_SAMPLER_2D`/
/// `GL_SAMPLER_CUBE` directly from the split `Image`'s dimension.
/// Anything else this function doesn't cover (bool vectors, non-square
/// matrices, arrays/structs) is `None`.
fn naga_type_to_gl_enum(module: &naga::Module, ty: naga::Handle<naga::Type>) -> Option<u32> {
    use naga::{ScalarKind, VectorSize};
    match &module.types[ty].inner {
        naga::TypeInner::Scalar(s) if s.kind == ScalarKind::Float => Some(GL_FLOAT),
        naga::TypeInner::Scalar(s) if s.kind == ScalarKind::Sint => Some(GL_INT),
        naga::TypeInner::Vector { size, scalar } if scalar.kind == ScalarKind::Float => {
            Some(match size {
                VectorSize::Bi => GL_FLOAT_VEC2,
                VectorSize::Tri => GL_FLOAT_VEC3,
                VectorSize::Quad => GL_FLOAT_VEC4,
            })
        }
        naga::TypeInner::Vector { size, scalar } if scalar.kind == ScalarKind::Sint => {
            Some(match size {
                VectorSize::Bi => GL_INT_VEC2,
                VectorSize::Tri => GL_INT_VEC3,
                VectorSize::Quad => GL_INT_VEC4,
            })
        }
        naga::TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } if scalar.kind == ScalarKind::Float && columns == rows => Some(match columns {
            VectorSize::Bi => GL_FLOAT_MAT2,
            VectorSize::Tri => GL_FLOAT_MAT3,
            VectorSize::Quad => GL_FLOAT_MAT4,
        }),
        _ => None,
    }
}

/// A compiled vertex shader's location-bound inputs, `(name, location,
/// GL type)`, in declaration order. The location is used to map
/// `VERTEX_ATTRIB_POINTER`'s guest-chosen index onto the location the
/// shader (or `PROGRAM_BIND_ATTRIB_LOCATION`) actually expects --
/// confirmed directly against naga's GLSL front end that an unbound
/// `attribute` gets a location assigned by declaration order starting
/// at 0, matching what a guest library that never calls `PROGRAM_BIND_
/// ATTRIB_LOCATION` (and so cannot have requested a specific one) would
/// have to assume. The GL type feeds both `PROGRAM_INTERFACE`'s
/// attribute entries and, in [`Renderer::draw_prog`], a disabled
/// attribute slot's constant-value buffer (`constant_attrib_wgpu_
/// format`), which has no `VERTEX_ATTRIB_POINTER` to read a type from.
fn vertex_shader_inputs_typed(module: &naga::Module) -> Vec<(String, u32, u32)> {
    let Some(ep) = module
        .entry_points
        .iter()
        .find(|e| e.stage == naga::ShaderStage::Vertex)
    else {
        return Vec::new();
    };
    ep.function
        .arguments
        .iter()
        .filter_map(|arg| {
            let name = arg.name.clone()?;
            let naga::Binding::Location { location, .. } = arg.binding.clone()? else {
                return None;
            };
            let gl_type = naga_type_to_gl_enum(module, arg.ty)?;
            Some((name, location, gl_type))
        })
        .collect()
}

/// A compiled fragment module's output locations, in declaration order --
/// `gl_FragData[n]`'s (or a single `gl_FragColor`'s) wire equivalent to
/// `DRAW_BUFFERS`' slot numbering. Confirmed directly: naga's GLSL front
/// end always represents a fragment result as a `Struct`, one member per
/// `out` variable, each carrying its own `Binding::Location` -- even the
/// single-`gl_FragColor` case -- so this one path handles both without
/// special-casing (see `glsl.rs`'s `rewrite_to_core_profile` doc comment).
/// Empty for a fragment shader with no result (shouldn't happen for valid
/// GLSL ES, but this never panics on it).
fn fragment_output_locations(module: &naga::Module) -> Vec<u32> {
    let Some(ep) = module
        .entry_points
        .iter()
        .find(|e| e.stage == naga::ShaderStage::Fragment)
    else {
        return Vec::new();
    };
    let Some(result) = &ep.function.result else {
        return Vec::new();
    };
    let naga::TypeInner::Struct { members, .. } = &module.types[result.ty].inner else {
        // A single, directly-bound result (shouldn't occur in practice --
        // naga's GLSL front end always produces a one-member struct, per
        // this function's doc comment -- but handled rather than assumed).
        return match &result.binding {
            Some(naga::Binding::Location { location, .. }) => vec![*location],
            _ => Vec::new(),
        };
    };
    members
        .iter()
        .filter_map(|m| match &m.binding {
            Some(naga::Binding::Location { location, .. }) => Some(*location),
            _ => None,
        })
        .collect()
}

/// A compiled module's plain-value `uniform` globals (`AddressSpace::
/// Uniform` -- excludes samplers/textures, which live in `AddressSpace::
/// Handle` instead and are picked up separately by [`module_samplers`]),
/// as `(name, naga binding, GL type)`.
fn module_uniforms(module: &naga::Module) -> Vec<(String, u32, u32)> {
    module
        .global_variables
        .iter()
        .filter(|(_, gv)| gv.space == naga::AddressSpace::Uniform)
        .filter_map(|(_, gv)| {
            let name = gv.name.clone()?;
            let binding = gv.binding.as_ref()?.binding;
            let gl_type = naga_type_to_gl_enum(module, gv.ty)?;
            Some((name, binding, gl_type))
        })
        .collect()
}

/// A compiled module's sampler-uniform globals, paired back up from the
/// `<name>_tex`/`<name>_samp` split `glsl.rs`'s rewrite produces (see
/// [`rewrite_to_core_profile`]'s doc comment on `uniform sampler2D`), as
/// `(name, texture naga binding, sampler naga binding, GL type)`. Only
/// `GL_SAMPLER_2D`/`GL_SAMPLER_CUBE` dimensions are recognised, matching
/// `glsl.rs`'s rewrite (which only splits `sampler2D`/`samplerCube`).
/// `(name, tex_binding, samp_binding, gl_type, array_len)` per sampler
/// uniform. `array_len` is `1` for an ordinary scalar `sampler2D`/
/// `samplerCube`, or `N` for `uniform sampler2D tex[N];` -- see the
/// `Array`-unwrap below. `PROGRAM_INTERFACE`'s `array_size` for a plain
/// (non-sampler) uniform remains a separate, pre-existing, wider gap:
/// every non-sampler uniform still reports `1` regardless of its real
/// GLSL array length; see `compute_uniform_interface`.
fn module_samplers(module: &naga::Module) -> Vec<(String, u32, u32, u32, u32)> {
    module
        .global_variables
        .iter()
        .filter_map(|(_, gv)| {
            let name = gv.name.as_ref()?;
            let base = name.strip_suffix("_tex")?;
            let tex_binding = gv.binding.as_ref()?.binding;
            // A sampler *array* uniform (`uniform sampler2D tex[4];`)
            // compiles to one `Array`-typed global wrapping the image
            // type, not the bare `Image` type itself -- see `glsl.rs`'s
            // `inject_uniform_bindings` doc comment. Unwrap one level so
            // an array-of-samplers is still reflected as one uniform,
            // and read its length off the same `Array` type.
            let (image_ty, array_len) = match module.types[gv.ty].inner {
                naga::TypeInner::Array {
                    base,
                    size: naga::ArraySize::Constant(n),
                    ..
                }
                | naga::TypeInner::BindingArray {
                    base,
                    size: naga::ArraySize::Constant(n),
                } => (&module.types[base].inner, n.get()),
                ref inner => (inner, 1),
            };
            let gl_type = match *image_ty {
                naga::TypeInner::Image {
                    dim: naga::ImageDimension::D2,
                    ..
                } => GL_SAMPLER_2D,
                naga::TypeInner::Image {
                    dim: naga::ImageDimension::Cube,
                    ..
                } => GL_SAMPLER_CUBE,
                _ => return None,
            };
            let samp_name = format!("{base}_samp");
            let samp_binding = module
                .global_variables
                .iter()
                .find(|(_, g)| g.name.as_deref() == Some(samp_name.as_str()))?
                .1
                .binding
                .as_ref()?
                .binding;
            Some((
                base.to_string(),
                tex_binding,
                samp_binding,
                gl_type,
                array_len,
            ))
        })
        .collect()
}

/// Merges `vs`/`fs`'s uniform globals by name into one program-level
/// uniform interface, assigning each a sequential location (this
/// renderer's own numbering -- see [`InterfaceEntry`]'s doc comment).
/// Returns the interface entries and, parallel to them, each uniform's
/// naga binding(s) in whichever stage(s) declare it.
fn compute_uniform_interface(
    vs: &naga::Module,
    fs: &naga::Module,
) -> (Vec<InterfaceEntry>, Vec<UniformBinding>) {
    struct Merged {
        name: String,
        gl_type: u32,
        array_len: u32,
        binding: UniformBinding,
    }
    let mut merged: Vec<Merged> = Vec::new();
    for (name, binding, gl_type) in module_uniforms(vs) {
        merged.push(Merged {
            name,
            gl_type,
            array_len: 1,
            binding: UniformBinding {
                vertex_binding: Some(binding),
                fragment_binding: None,
                ..Default::default()
            },
        });
    }
    for (name, binding, gl_type) in module_uniforms(fs) {
        if let Some(existing) = merged.iter_mut().find(|m| m.name == name) {
            // A uniform declared in both stages: trust the GLSL source
            // to agree on its type (not cross-validated) and just add
            // this stage's own binding.
            existing.binding.fragment_binding = Some(binding);
        } else {
            merged.push(Merged {
                name,
                gl_type,
                array_len: 1,
                binding: UniformBinding {
                    vertex_binding: None,
                    fragment_binding: Some(binding),
                    ..Default::default()
                },
            });
        }
    }
    for (name, tex_binding, samp_binding, gl_type, array_len) in module_samplers(vs) {
        merged.push(Merged {
            name,
            gl_type,
            array_len,
            binding: UniformBinding {
                vertex_binding: Some(tex_binding),
                vertex_sampler_binding: Some(samp_binding),
                is_sampler: true,
                ..Default::default()
            },
        });
    }
    for (name, tex_binding, samp_binding, gl_type, array_len) in module_samplers(fs) {
        if let Some(existing) = merged.iter_mut().find(|m| m.name == name) {
            existing.binding.fragment_binding = Some(tex_binding);
            existing.binding.fragment_sampler_binding = Some(samp_binding);
            existing.array_len = existing.array_len.max(array_len);
        } else {
            merged.push(Merged {
                name,
                gl_type,
                array_len,
                binding: UniformBinding {
                    fragment_binding: Some(tex_binding),
                    fragment_sampler_binding: Some(samp_binding),
                    is_sampler: true,
                    ..Default::default()
                },
            });
        }
    }
    merged
        .into_iter()
        .enumerate()
        .map(|(i, m)| {
            (
                InterfaceEntry {
                    location: i as u32,
                    gl_type: m.gl_type,
                    array_size: m.array_len,
                    name: m.name,
                },
                m.binding,
            )
        })
        .unzip()
}

/// `VERTEX_ATTRIB_POINTER`'s `type`/`size`/`normalized` as a `wgpu`
/// vertex format, plus that format's natural (tightly-packed) byte
/// stride -- used when `stride_bytes` is `0`. `None` for a legal GLES2
/// combination `wgpu` simply has no matching format for (there is no
/// `Unorm8x1`/`x3`, for example): a real gap for a fully general
/// implementation, acceptable for this first slice where only `size`
/// `2`/`4` combinations and `FLOAT` at any size are exercised.
/// Bytes per component of a `VERTEX_ATTRIB_POINTER` `type`, for computing
/// a tightly-packed stride and for the byte-swap `draw_prog` does per
/// element (a 1-byte type's "swap" is a no-op, which falls out of this
/// naturally rather than needing a special case).
fn component_byte_size(type_: VertexAttribType) -> usize {
    match type_ {
        VertexAttribType::Byte | VertexAttribType::UnsignedByte => 1,
        VertexAttribType::Short | VertexAttribType::UnsignedShort => 2,
        VertexAttribType::Float => 4,
    }
}

fn vertex_attrib_wgpu_format(
    type_: VertexAttribType,
    size: u32,
    normalized: bool,
) -> Option<wgpu::VertexFormat> {
    use wgpu::VertexFormat as F;
    match (type_, size, normalized) {
        (VertexAttribType::Float, 1, _) => Some(F::Float32),
        (VertexAttribType::Float, 2, _) => Some(F::Float32x2),
        (VertexAttribType::Float, 3, _) => Some(F::Float32x3),
        (VertexAttribType::Float, 4, _) => Some(F::Float32x4),
        (VertexAttribType::UnsignedByte, 2, true) => Some(F::Unorm8x2),
        (VertexAttribType::UnsignedByte, 4, true) => Some(F::Unorm8x4),
        (VertexAttribType::UnsignedByte, 2, false) => Some(F::Uint8x2),
        (VertexAttribType::UnsignedByte, 4, false) => Some(F::Uint8x4),
        (VertexAttribType::Byte, 2, true) => Some(F::Snorm8x2),
        (VertexAttribType::Byte, 4, true) => Some(F::Snorm8x4),
        (VertexAttribType::Byte, 2, false) => Some(F::Sint8x2),
        (VertexAttribType::Byte, 4, false) => Some(F::Sint8x4),
        (VertexAttribType::UnsignedShort, 2, true) => Some(F::Unorm16x2),
        (VertexAttribType::UnsignedShort, 4, true) => Some(F::Unorm16x4),
        (VertexAttribType::UnsignedShort, 2, false) => Some(F::Uint16x2),
        (VertexAttribType::UnsignedShort, 4, false) => Some(F::Uint16x4),
        (VertexAttribType::Short, 2, true) => Some(F::Snorm16x2),
        (VertexAttribType::Short, 4, true) => Some(F::Snorm16x4),
        (VertexAttribType::Short, 2, false) => Some(F::Sint16x2),
        (VertexAttribType::Short, 4, false) => Some(F::Sint16x4),
        _ => None,
    }
}

/// The wgpu vertex format and component count used to fill a constant
/// buffer for a disabled vertex-attribute slot (`VERTEX_ATTRIB_CONSTANT`),
/// keyed by the shader input's own declared type (`naga_type_to_gl_enum`'s
/// `gl_type`) rather than a `VERTEX_ATTRIB_POINTER` type/size/normalized
/// triple -- there is no pointer for a disabled slot, so the shader's own
/// declaration is the only source of truth for how many components to
/// supply. GLSL ES 1.00 only allows `float`/`vec2`/`vec3`/`vec4` (never an
/// integer type, never a matrix) for an `attribute` declaration, so those
/// are the only cases this needs to cover; anything else is `None`, the
/// same "no direct wgpu format" outcome an unrepresentable
/// `VERTEX_ATTRIB_POINTER` combination already produces for the enabled
/// path.
fn constant_attrib_wgpu_format(gl_type: u32) -> Option<(wgpu::VertexFormat, usize)> {
    match gl_type {
        GL_FLOAT => Some((wgpu::VertexFormat::Float32, 1)),
        GL_FLOAT_VEC2 => Some((wgpu::VertexFormat::Float32x2, 2)),
        GL_FLOAT_VEC3 => Some((wgpu::VertexFormat::Float32x3, 3)),
        GL_FLOAT_VEC4 => Some((wgpu::VertexFormat::Float32x4, 4)),
        _ => None,
    }
}

/// Ranks a [`wgpu::AdapterInfo`]'s device type for adapter selection:
/// lower is preferred. Hardware first, software (CI's normal case) last
/// but still accepted -- never treated as a failure.
fn adapter_rank(info: &wgpu::AdapterInfo) -> u8 {
    match info.device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 4,
    }
}

/// A scissored/partial-colour-mask `CLEAR` is done as a degenerate draw
/// (a full-viewport triangle, clipped by the render pass's own scissor
/// rect) rather than `wgpu`'s pass-wide `LoadOp::Clear`, which always
/// covers the whole attachment and cannot be masked per channel either.
/// This is a separate, much smaller pipeline family from [`PipelineKey`]'s
/// -- no texturing, no vertex buffer, no blending, a fixed depth compare
/// -- specialised only over what a clear actually varies: which colour
/// channels land, whether depth is written, and the surface's format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ClearRectPipelineKey {
    color_write: (bool, bool, bool, bool),
    depth_write: bool,
    /// `0` when this clear doesn't touch stencil at all (the common
    /// case, and functionally identical to a nonzero mask that happens
    /// to write nothing -- no distinct "disabled" representation is
    /// needed). Otherwise `STENCIL_MASK`'s low 8 bits: the test always
    /// passes and every op is `REPLACE`, so this is the only thing that
    /// varies the generated pipeline (the reference value -- the actual
    /// clear value -- is draw-time state via `set_stencil_reference`,
    /// like `PipelineKey`'s own stencil handling).
    stencil_write_mask: u8,
    surface_format: TextureFormatKey,
}

/// Uniform bytes for the clear-rect shader: the clear colour and the
/// clear depth, packed to a 16-byte-aligned 32-byte struct matching
/// `CLEAR_RECT_SHADER`'s `ClearUniforms` exactly (`vec4<f32>` colour,
/// `f32` depth, 12 bytes of tail padding -- a uniform buffer's total size
/// must be a multiple of its largest member's alignment, 16 here).
fn clear_rect_uniform_bytes(color: [f32; 4], depth: f32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, c) in color.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&c.to_le_bytes());
    }
    out[16..20].copy_from_slice(&depth.to_le_bytes());
    out
}

/// A full-viewport triangle from `@builtin(vertex_index)` alone (no
/// vertex buffer needed), the same construction
/// `src/video/window/rtg_texture.rs`'s own fullscreen pass uses. The
/// render pass's scissor rect (set by the caller to either the whole
/// surface or the active `SCISSOR` rectangle) is what actually restricts
/// which pixels this touches; the triangle itself always covers the
/// whole clip-space square. `u.depth` is written as clip-space `z` with
/// `w = 1`, so it lands unchanged as the fragment's depth -- this shader
/// works entirely in wgpu's own `[0, 1]` depth convention, unlike the
/// GL-space (M3 transform tier) path, which has an extra `[-1, 1]` fixup
/// to do first (see [`gl_clip_z_to_wgpu`]).
const CLEAR_RECT_SHADER: &str = r#"
struct ClearUniforms {
    color: vec4<f32>,
    depth: f32,
};
@group(0) @binding(0) var<uniform> u: ClearUniforms;

struct VOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VOut {
    let tc = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
    var out: VOut;
    let ndc = tc * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    out.pos = vec4<f32>(ndc, u.depth, 1.0);
    return out;
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return u.color;
}
"#;

/// Picks the same adapter [`Renderer::new`] would (hardware preferred,
/// software fallback accepted, never a failure on its own) without
/// creating a `Device`/`Queue` -- used both by [`Renderer::new`] itself
/// and by [`probe_bc_compression_supported`], which only needs
/// `adapter.features()` and would otherwise pay for a full device/
/// pipeline-cache construction just to answer one capability bit.
fn select_adapter() -> Result<(wgpu::Instance, wgpu::Adapter), RenderError> {
    let instance = wgpu::Instance::default();
    let mut adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    adapters.sort_by_key(|a| adapter_rank(&a.get_info()));
    if let Some(a) = adapters.into_iter().next() {
        return Ok((instance, a));
    }
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::None,
        force_fallback_adapter: true,
        compatible_surface: None,
    }))
    .map_err(|_| RenderError::NoAdapter)?;
    Ok((instance, adapter))
}

/// G9: whether this host's real adapter supports `wgpu::Features::
/// TEXTURE_COMPRESSION_BC` -- `board.rs`'s `C3dBoard::with_masked_caps`
/// calls this once, eagerly, at construction time (not deferred to the
/// first doorbell the way the full `Renderer` is), so `TEXFMT_SUPPORTED`
/// reflects this adapter's real capability from the very first register
/// read a guest makes, the same honesty every other `TEXFMT_SUPPORTED`
/// bit already has -- unlike every format before it, BC compression is
/// the first one genuinely gated on optional *hardware* support rather
/// than "a software path always exists". Any failure to find an
/// adapter at all degrades to `false` (BC unsupported), matching
/// `Renderer::new`'s own "no renderer available" degrade-gracefully
/// path -- a board with no GPU at all obviously has no BC-capable GPU
/// either.
pub fn probe_bc_compression_supported() -> bool {
    select_adapter()
        .map(|(_, a)| a.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC))
        .unwrap_or(false)
}

/// `GL_OES_packed_depth_stencil`'s texture half: whether this host's real
/// adapter supports `wgpu::Features::DEPTH32FLOAT_STENCIL8`, i.e. has a
/// combined depth/stencil format with a stencil aspect at all.
/// `board.rs` calls this once, eagerly, for the same reason
/// [`probe_bc_compression_supported`] is -- `TEXFMT_SUPPORTED` bit 26 must
/// be honest from a guest's very first register read.
///
/// Like BC, and unlike every other optional texture format, this depends
/// on the host ADAPTER rather than on this implementation: where the
/// feature is missing [`Renderer::new`] falls back to a depth-only format
/// (`depth_format`), which has no stencil aspect for a `DEPTH_STENCIL`
/// texture to carry. Advertising the format there would be a promise the
/// device cannot keep, so the bit is simply not set and the guest never
/// advertises the extension. Any failure to find an adapter degrades to
/// `false`, matching [`probe_bc_compression_supported`].
pub fn probe_depth_stencil_supported() -> bool {
    select_adapter()
        .map(|(_, a)| a.features().contains(wgpu::Features::DEPTH32FLOAT_STENCIL8))
        .unwrap_or(false)
}

impl Renderer {
    /// Creates a headless renderer: no window, no surface. Prefers a
    /// hardware adapter, falls back to software (lavapipe on Linux, WARP
    /// on Windows) -- the expected case in CI, never an error on its own.
    /// Only [`RenderError::NoAdapter`]/[`RenderError::DeviceRequest`] fail
    /// this, never a panic.
    pub fn new() -> Result<Renderer, RenderError> {
        let (instance, adapter) = select_adapter()?;
        let adapter_info = adapter.get_info();

        // POLYGON_MODE_LINE/_POINT are optional wgpu features (not every
        // backend supports non-fill rasterisation -- notably Metal has
        // no native polygon-mode point at all). Request only what this
        // adapter actually advertises, intersected against what this
        // module ever wants, rather than requesting them unconditionally
        // and failing device creation outright on a backend that lacks
        // one. See `polygon_mode_to_wgpu`'s doc comment for the runtime
        // fallback this enables.
        let wanted_polygon_mode_features =
            wgpu::Features::POLYGON_MODE_LINE | wgpu::Features::POLYGON_MODE_POINT;
        // `MAX_SAMPLES` (2, per `state::Limits::max_samples`'s doc
        // comment) needs real `sample_count: 2` multisample textures to
        // work -- the WebGPU baseline only guarantees `{1, 4}` for a
        // colour format; `2` additionally needs this feature, which
        // every backend tested so far (including the plain WebGPU
        // software fallback) advertises, but is requested the same
        // optional, degrade-if-absent way as every other feature here.
        // G9: BC1/BC2/BC3 (`TEXTURE_COMPRESSION_BC`) -- `board.rs`'s
        // `probe_bc_compression_supported` already decided whether
        // `TEXFMT_SUPPORTED` advertises these bits at all, using this
        // exact same adapter-selection path; requesting the feature
        // here too (when present) is what actually lets this renderer
        // create a `Bc1RgbaUnorm`/`Bc2RgbaUnorm`/`Bc3RgbaUnorm`
        // texture later, not just answer the register honestly.
        let wanted_features = wanted_polygon_mode_features
            | wgpu::Features::DEPTH32FLOAT_STENCIL8
            | wgpu::Features::TEXTURE_BINDING_ARRAY
            | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            | wgpu::Features::TEXTURE_COMPRESSION_BC;
        let requested_features = adapter.features() & wanted_features;

        // `downlevel_defaults()` leaves every binding-array element limit
        // at `0` -- harmless for every other feature here, but it would
        // make `TEXTURE_BINDING_ARRAY` itself useless (any non-trivial
        // bind group layout entry's `count` would be rejected outright).
        // Request exactly what this adapter advertises, no more.
        let mut required_limits = wgpu::Limits::downlevel_defaults();
        if requested_features.contains(wgpu::Features::TEXTURE_BINDING_ARRAY) {
            let adapter_limits = adapter.limits();
            required_limits.max_binding_array_elements_per_shader_stage =
                adapter_limits.max_binding_array_elements_per_shader_stage;
            required_limits.max_binding_array_sampler_elements_per_shader_stage =
                adapter_limits.max_binding_array_sampler_elements_per_shader_stage;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("c3d headless device"),
            required_features: requested_features,
            required_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            ..Default::default()
        }))
        .map_err(|e| RenderError::DeviceRequest(e.to_string()))?;

        let polygon_mode_line_supported = device
            .features()
            .contains(wgpu::Features::POLYGON_MODE_LINE);
        let polygon_mode_point_supported = device
            .features()
            .contains(wgpu::Features::POLYGON_MODE_POINT);
        let depth_format = if device
            .features()
            .contains(wgpu::Features::DEPTH32FLOAT_STENCIL8)
        {
            INTERNAL_DEPTH_STENCIL_FORMAT
        } else {
            INTERNAL_DEPTH_FORMAT
        };

        // `BLIT_FRAMEBUFFER`'s multisample depth resolve ([`Renderer::
        // resolve_multisample_depth`]): a full-screen-triangle pass
        // reading the source's depth aspect via `textureLoad` at sample
        // index 0 and writing it out through `@builtin(frag_depth)`.
        // Stencil cannot be forwarded this way -- there is no WGSL
        // fragment-shader builtin to write a stencil value, so a
        // multisample *stencil* source is rejected at dispatch time
        // instead (see `dispatch.rs`'s `Command::BlitFramebuffer` arm).
        let bind_group_layout_depth_resolve =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("c3d depth-resolve bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: true,
                    },
                    count: None,
                }],
            });
        let depth_resolve_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("c3d depth-resolve pipeline layout"),
                bind_group_layouts: &[Some(&bind_group_layout_depth_resolve)],
                immediate_size: 0,
            });
        let depth_resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("c3d depth-resolve shader"),
            source: wgpu::ShaderSource::Wgsl(DEPTH_RESOLVE_WGSL.into()),
        });
        let depth_resolve_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("c3d depth-resolve pipeline"),
                layout: Some(&depth_resolve_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &depth_resolve_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &depth_resolve_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            });
        // `TEX_IMAGE`/`TEX_SUBIMAGE` against a `DEPTH`-format texture
        // (G8) -- see [`DEPTH_UPLOAD_WGSL`]'s doc comment.
        // `filterable: false`: `R32Float` (the throwaway upload
        // buffer's own format) is `wgpu`'s own unfilterable-by-default
        // float format, and this pass only ever `textureLoad`s it
        // (no `Sampler` binding at all), so declaring it non-filterable
        // here is both correct and required for the layout to validate.
        let bind_group_layout_depth_upload =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("c3d depth-upload bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let depth_upload_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("c3d depth-upload pipeline layout"),
                bind_group_layouts: &[Some(&bind_group_layout_depth_upload)],
                immediate_size: 0,
            });
        let depth_upload_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("c3d depth-upload shader"),
            source: wgpu::ShaderSource::Wgsl(DEPTH_UPLOAD_WGSL.into()),
        });
        let depth_upload_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("c3d depth-upload pipeline"),
                layout: Some(&depth_upload_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &depth_upload_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &depth_upload_shader,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            });
        // A `uniform sampler2D tex[N]` uniform (`glsl.rs`'s array-sampler
        // rewrite) compiles to a `wgpu` texture/sampler *binding array*,
        // an optional feature not every backend advertises. Same
        // request-only-if-available, degrade-at-use-time pattern as
        // `POLYGON_MODE_LINE`/`DEPTH32FLOAT_STENCIL8` above -- see
        // `draw_prog`'s sampler-array handling for the fallback.
        let texture_binding_array_supported = device
            .features()
            .contains(wgpu::Features::TEXTURE_BINDING_ARRAY)
            && device.limits().max_binding_array_elements_per_shader_stage > 0
            && device
                .limits()
                .max_binding_array_sampler_elements_per_shader_stage
                > 0;
        let bc_compression_supported = device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);

        let bind_group_layout_textured =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("c3d textured bind group layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let bind_group_layout_textured_alpha =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("c3d textured+alpha-test bind group layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let bind_group_layout_alpha_only =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("c3d alpha-test-only bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        // Two-unit multitexture: unit 0's texture+sampler at bindings 0/1
        // (same shape as `bind_group_layout_textured` above), unit 1's at
        // bindings 2/3.
        fn tex_sampler_entries(base_binding: u32) -> [wgpu::BindGroupLayoutEntry; 2] {
            [
                wgpu::BindGroupLayoutEntry {
                    binding: base_binding,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: base_binding + 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ]
        }
        let unit0_entries = tex_sampler_entries(0);
        let unit1_entries = tex_sampler_entries(2);
        let alpha_ref_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_group_layout_textured2 =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("c3d two-unit textured bind group layout"),
                entries: &[
                    unit0_entries[0],
                    unit0_entries[1],
                    unit1_entries[0],
                    unit1_entries[1],
                ],
            });
        let bind_group_layout_textured2_alpha =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("c3d two-unit textured+alpha-test bind group layout"),
                entries: &[
                    unit0_entries[0],
                    unit0_entries[1],
                    unit1_entries[0],
                    unit1_entries[1],
                    alpha_ref_entry(4),
                ],
            });

        let bind_group_layout_clear_rect =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("c3d clear-rect bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        Ok(Renderer {
            _instance: instance,
            adapter_info,
            device,
            queue,
            sampler_cache: HashMap::new(),
            pipelines: HashMap::new(),
            bind_group_layout_textured,
            bind_group_layout_textured_alpha,
            bind_group_layout_alpha_only,
            bind_group_layout_textured2,
            bind_group_layout_textured2_alpha,
            bind_group_layout_clear_rect,
            bind_group_layout_depth_resolve,
            depth_resolve_pipeline,
            bind_group_layout_depth_upload,
            depth_upload_pipeline,
            surfaces: HashMap::new(),
            textures: HashMap::new(),
            palettes: HashMap::new(),
            texture_depth: HashMap::new(),
            clear_rect_pipelines: HashMap::new(),
            polygon_mode_line_supported,
            polygon_mode_point_supported,
            depth_format,
            texture_binding_array_supported,
            bc_compression_supported,
            shaders: HashMap::new(),
            programs: HashMap::new(),
            buffers: HashMap::new(),
            renderbuffers: HashMap::new(),
            renderbuffer_depth: HashMap::new(),
        })
    }

    /// A one-line description of the adapter this renderer picked --
    /// name, backend and whether it is hardware or software -- for the
    /// trace runner to print.
    pub fn describe(&self) -> String {
        let kind = match self.adapter_info.device_type {
            wgpu::DeviceType::Cpu => "software",
            wgpu::DeviceType::Other => "unknown",
            _ => "hardware",
        };
        format!(
            "{} ({:?} backend, {}, {:?})",
            self.adapter_info.name, self.adapter_info.backend, kind, self.adapter_info.device_type
        )
    }

    /// Whether the selected adapter is a software one (WARP, lavapipe,
    /// `llvmpipe`, ...). Purely informative.
    pub fn is_software(&self) -> bool {
        self.adapter_info.device_type == wgpu::DeviceType::Cpu
    }

    /// `part` is always `Namespace::Private(state.context_index())` at
    /// every call site -- surfaces are never shareable (see
    /// [`PartKey`]'s doc comment) -- but taking it explicitly rather
    /// than a `&State` keeps this (and the two `ensure_renderbuffer_*`
    /// functions below, which *are* genuinely shareable) to one
    /// consistent shape.
    fn ensure_surface(
        &mut self,
        part: Namespace,
        id: u32,
        def: &Surface,
    ) -> Result<&mut GpuSurface, RenderError> {
        let key = (part, id);
        let needs_create = match self.surfaces.get(&key) {
            Some(existing) => existing.def.width != def.width || existing.def.height != def.height,
            None => true,
        };
        if needs_create {
            let size = wgpu::Extent3d {
                width: def.width.max(1),
                height: def.height.max(1),
                depth_or_array_layers: 1,
            };
            let color = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("c3d surface color"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: INTERNAL_COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
            let depth = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("c3d surface depth"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.depth_format,
                // COPY_SRC: READ_PIXELS(DEPTH) reads this back via
                // copy_texture_to_cpu, exactly like the colour texture's
                // own COPY_SRC above.
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
            self.surfaces.insert(
                key,
                GpuSurface {
                    def: *def,
                    color,
                    color_view,
                    depth,
                    depth_view,
                },
            );
        } else if let Some(existing) = self.surfaces.get_mut(&key) {
            existing.def = *def;
        }
        Ok(self
            .surfaces
            .get_mut(&key)
            .expect("just inserted or present"))
    }

    /// A colour renderbuffer's GPU storage, created or resized to
    /// `width` x `height` on demand -- the same pattern as
    /// [`Self::ensure_surface`]'s colour half, without a paired depth
    /// texture (a renderbuffer's own depth/stencil counterpart, if any,
    /// is a separate renderbuffer object entirely, unlike a surface's
    /// always-present internal depth buffer).
    fn ensure_renderbuffer_color(
        &mut self,
        part: Namespace,
        id: u32,
        width: u32,
        height: u32,
        samples: u32,
    ) -> wgpu::TextureView {
        let key = (part, id);
        let needs_create = !matches!(self.renderbuffers.get(&key), Some((_, _, w, h, s)) if *w == width && *h == height && *s == samples);
        if needs_create {
            let size = wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            };
            // A multisampled texture cannot carry `TEXTURE_BINDING` with
            // ordinary filtered sampling (`textureSample`); it is only
            // ever read here via `textureLoad` in `op_blit_framebuffer`'s
            // resolve shader, which needs `TEXTURE_BINDING` all the same
            // (a multisampled binding type, not a plain one) -- `wgpu`
            // itself only forbids combining `multisampled: true` texture
            // *bindings* with a `filterable` sampler, not the usage flag.
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("c3d renderbuffer color"),
                size,
                mip_level_count: 1,
                sample_count: samples.max(1),
                dimension: wgpu::TextureDimension::D2,
                format: INTERNAL_COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.renderbuffers
                .insert(key, (texture, view, width, height, samples));
        }
        self.renderbuffers
            .get(&key)
            .expect("just inserted or present")
            .1
            .clone()
    }

    /// A depth/stencil renderbuffer's GPU storage. See
    /// [`Self::ensure_renderbuffer_color`]'s doc comment; `stencil_ops`
    /// in the render pass stays `None` regardless (the stencil test
    /// itself is not implemented yet -- see `proto::CAP_PROGRAMMABLE`'s
    /// doc comment), so this exists only to give depth testing against
    /// an attached depth/stencil renderbuffer somewhere persistent to
    /// write to, unlike the transient scratch buffer
    /// [`Self::resolve_draw_target`] uses when none is attached.
    fn ensure_renderbuffer_depth(
        &mut self,
        part: Namespace,
        id: u32,
        width: u32,
        height: u32,
        samples: u32,
    ) -> wgpu::TextureView {
        let key = (part, id);
        let needs_create = !matches!(self.renderbuffer_depth.get(&key), Some((_, _, w, h, s)) if *w == width && *h == height && *s == samples);
        if needs_create {
            let size = wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            };
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("c3d renderbuffer depth/stencil"),
                size,
                mip_level_count: 1,
                sample_count: samples.max(1),
                dimension: wgpu::TextureDimension::D2,
                format: self.depth_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.renderbuffer_depth
                .insert(key, (texture, view, width, height, samples));
        }
        self.renderbuffer_depth
            .get(&key)
            .expect("just inserted or present")
            .1
            .clone()
    }

    /// A `DEPTH`-format texture object's own real depth-capable storage
    /// (G8, depth textures) -- same shape and `self.depth_format` as
    /// [`Self::ensure_renderbuffer_depth`], plus `COPY_SRC`/`COPY_DST`:
    /// a depth texture, unlike a depth/stencil renderbuffer, is written
    /// directly by `TEX_IMAGE`/`TEX_SUBIMAGE` (`COPY_DST`) and read back
    /// by [`Self::refresh_depth_sample_copy`] after being rendered into
    /// (`COPY_SRC`). Never multisampled (G8 explicitly excludes it).
    fn ensure_texture_depth(
        &mut self,
        part: Namespace,
        id: u32,
        width: u32,
        height: u32,
    ) -> &wgpu::Texture {
        let key = (part, id);
        let needs_create =
            !matches!(self.texture_depth.get(&key), Some((_, w, h)) if *w == width && *h == height);
        if needs_create {
            let size = wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            };
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("c3d depth texture"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.depth_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            self.texture_depth.insert(key, (texture, width, height));
        }
        &self.texture_depth[&key].0
    }

    /// After a draw pass renders into a `DEPTH`-format texture's real
    /// depth attachment ([`Self::ensure_texture_depth`]), its ordinary
    /// `textures` entry (the RGBA8 copy a `sampler2D` actually reads --
    /// see [`Self::texture_depth`]'s doc comment for why two
    /// representations exist at all) is stale until this refreshes it:
    /// a `DepthOnly`-aspect CPU round trip, quantized to 8 bits and
    /// replicated `R=G=B=depth, A=255` per `OES_depth_texture`'s
    /// sampling rule, then uploaded through the exact same
    /// [`Self::define_texture_level`] every ordinary texture upload
    /// already goes through. Always refreshes unconditionally (no dirty
    /// tracking) -- correctness over the avoided-round-trip cost, same
    /// choice this module already makes for mip generation and
    /// render-to-texture readback elsewhere.
    fn refresh_depth_sample_copy(
        &mut self,
        namespace: Namespace,
        id: u32,
    ) -> Result<(), RenderError> {
        let Some((depth_tex, width, height)) = self.texture_depth.get(&(namespace, id)).cloned()
        else {
            return Ok(());
        };
        let raw = self.copy_texture_rect_to_cpu_aspect(
            &depth_tex,
            0,
            0,
            0,
            width,
            height,
            wgpu::TextureAspect::DepthOnly,
            4,
        )?;
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        for i in 0..(width * height) as usize {
            let bits = u32::from_le_bytes(
                *<&[u8; 4]>::try_from(&raw[i * 4..i * 4 + 4]).expect("4-byte slice"),
            );
            let depth = f32::from_bits(bits).clamp(0.0, 1.0);
            let v = (depth * 255.0).round() as u8;
            rgba[i * 4..i * 4 + 4].copy_from_slice(&[v, v, v, 255]);
        }
        self.define_texture_level(namespace, id, 0, width, height, &rgba)
    }

    /// Resolves the current draw target -- shared by a programmable draw
    /// and `CLEAR` alike, both of which the spec defines as acting on
    /// the bound draw framebuffer: the default framebuffer (the current
    /// draw surface, exactly as the fixed-function path already does)
    /// when no framebuffer object is bound, or the bound draw
    /// framebuffer's attachments otherwise. Returns `Ok(None)` for a
    /// bound-but-incomplete framebuffer -- per the spec, that is not a
    /// protocol error and the operation simply has no effect, which
    /// [`Self::draw_prog`]/[`Self::op_clear`] each turn into an early
    /// `Ok(())`.
    ///
    /// A framebuffer with no `DEPTH_STENCIL_ATTACHMENT` renderbuffer
    /// still gets a depth/stencil buffer to satisfy `wgpu`'s pipeline
    /// requirements, but a *transient* one, cleared fresh every draw
    /// rather than persisted across them: there is no renderbuffer
    /// object backing it for a later draw to find again, so there is
    /// nothing correct to load from. The returned `bool` reflects that
    /// distinction -- `true` (load existing contents) wherever a
    /// persistent depth/stencil buffer exists (the default framebuffer's
    /// internal one, or a real attached renderbuffer), `false` (clear
    /// fresh) for the transient scratch case; the caller turns it into
    /// each aspect's own `wgpu::LoadOp`.
    #[allow(clippy::type_complexity)]
    fn resolve_draw_target(
        &mut self,
        state: &State,
    ) -> Result<
        Option<(
            u32,
            u32,
            Vec<Option<(wgpu::TextureView, wgpu::TextureFormat)>>,
            wgpu::TextureView,
            bool,
            u32,
            Option<(Namespace, u32)>,
        )>,
        RenderError,
    > {
        let fb_id = state.draw_framebuffer();
        if fb_id == 0 {
            let surf_id = state.draw_surface();
            let def = *state
                .surface(surf_id)
                .ok_or(RenderError::UnknownObject("surface", surf_id))?;
            let gpu =
                self.ensure_surface(Namespace::Private(state.context_index()), surf_id, &def)?;
            return Ok(Some((
                def.width,
                def.height,
                vec![Some((gpu.color_view.clone(), INTERNAL_COLOR_FORMAT))],
                gpu.depth_view.clone(),
                true,
                0,
                None,
            )));
        }
        if state.framebuffer_status(state::FramebufferTarget::Draw)
            != state::GL_FRAMEBUFFER_COMPLETE
        {
            return Ok(None);
        }
        let fb = state
            .framebuffer(fb_id)
            .expect("FRAMEBUFFER_COMPLETE implies the framebuffer exists")
            .clone();

        // Every attached colour resolved once, indexed by attachment
        // slot -- not just the ones `DRAW_BUFFERS` currently names, so
        // width/height come out right even when the active draw buffers
        // and the attached colours don't fully overlap (e.g. a
        // depth-only draw with every slot `NONE`). `FRAMEBUFFER_COMPLETE`
        // already guarantees every attached colour (and depth/stencil,
        // if attached) agrees in size. The format travels alongside each
        // view from G8 onward -- `RGBA16F` colour-render-to-texture
        // means not every attachment is `INTERNAL_COLOR_FORMAT` any
        // more (see `resolve_color_attachment`'s `Texture` arm).
        let mut resolved: Vec<Option<(u32, u32, wgpu::TextureView, u32, wgpu::TextureFormat)>> =
            Vec::with_capacity(fb.colors.len());
        let mut width = 0;
        let mut height = 0;
        let mut color_samples = 0;
        for color in &fb.colors {
            resolved.push(match color {
                Some(attachment) => {
                    let (w, h, view, samples, format) =
                        self.resolve_color_attachment(state, *attachment)?;
                    width = w;
                    height = h;
                    color_samples = samples;
                    Some((w, h, view, samples, format))
                }
                None => None,
            });
        }
        let color_views: Vec<Option<(wgpu::TextureView, wgpu::TextureFormat)>> = fb
            .draw_buffers
            .iter()
            .map(|slot| {
                slot.and_then(|i| resolved.get(i))
                    .and_then(|v| v.as_ref())
                    .map(|(_, _, view, _, format)| (view.clone(), *format))
            })
            .collect();

        let mut depth_texture_target = None;
        let (depth_view, persistent_depth) = match fb.depth_stencil {
            Some(state::FramebufferAttachment::Renderbuffer(rb_id)) => {
                let samples = match state.renderbuffer(rb_id).and_then(|r| r.storage) {
                    Some(state::RenderbufferStorage::DepthStencil { samples, .. }) => samples,
                    _ => 0,
                };
                (
                    self.ensure_renderbuffer_depth(
                        state.namespace(),
                        rb_id,
                        width,
                        height,
                        samples,
                    ),
                    true,
                )
            }
            // G8, depth textures: a `DEPTH`-format texture attached at
            // `DEPTH_STENCIL_ATTACHMENT` (`state::State::
            // framebuffer_attach_texture` already refused any other
            // format or attachment point there). Its ordinary `textures`
            // entry (the RGBA8 sampling copy) goes stale the moment this
            // draw actually writes depth, so the caller refreshes it
            // ([`Self::refresh_depth_sample_copy`]) once this draw/clear
            // finishes -- `depth_texture_target` is how it's told to.
            Some(state::FramebufferAttachment::Texture { id: tex_id, .. }) => {
                depth_texture_target = Some((state.namespace(), tex_id));
                let texture = self
                    .ensure_texture_depth(state.namespace(), tex_id, width, height)
                    .clone();
                (
                    texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    true,
                )
            }
            _ => {
                // Must match every colour attachment's sample count --
                // `wgpu` requires every attachment in one render pass to
                // agree, and `FRAMEBUFFER_COMPLETE` (via `FRAMEBUFFER_
                // INCOMPLETE_MULTISAMPLE`) already guarantees every
                // attached colour shares one value, so any one of them
                // (here, the last one resolved above) is representative.
                let size = wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                };
                let depth = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("c3d framebuffer scratch depth"),
                    size,
                    mip_level_count: 1,
                    sample_count: color_samples.max(1),
                    dimension: wgpu::TextureDimension::D2,
                    format: self.depth_format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                (
                    depth.create_view(&wgpu::TextureViewDescriptor::default()),
                    false,
                )
            }
        };
        Ok(Some((
            width,
            height,
            color_views,
            depth_view,
            persistent_depth,
            color_samples,
            depth_texture_target,
        )))
    }

    /// One colour attachment's resolved GPU view and declared size,
    /// shared across every attachment index by [`Self::resolve_draw_target`]
    /// (previously inlined for `color0` alone).
    /// A throwaway colour attachment, `INTERNAL_COLOR_FORMAT`, nothing
    /// ever reads back -- stands in wherever a pipeline structurally
    /// needs a colour target (one per fragment-shader output location)
    /// but `DRAW_BUFFERS` doesn't currently route that location to any
    /// real attachment. GL's own rule for this case is "the write is
    /// simply discarded"; this is how that is represented on `wgpu`,
    /// which has no "discard, no attachment at all" option for a target
    /// slot the pipeline declares `Some` for.
    fn scratch_color_view(&self, width: u32, height: u32) -> wgpu::TextureView {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("c3d scratch colour (discarded fragment output)"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: INTERNAL_COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        tex.create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn resolve_color_attachment(
        &mut self,
        state: &State,
        attachment: state::FramebufferAttachment,
    ) -> Result<(u32, u32, wgpu::TextureView, u32, wgpu::TextureFormat), RenderError> {
        match attachment {
            state::FramebufferAttachment::Renderbuffer(rb_id) => {
                let Some(state::RenderbufferStorage::Color {
                    width,
                    height,
                    samples,
                    ..
                }) = state.renderbuffer(rb_id).and_then(|r| r.storage)
                else {
                    unreachable!("FRAMEBUFFER_COMPLETE already checked the colour storage kind");
                };
                Ok((
                    width,
                    height,
                    self.ensure_renderbuffer_color(
                        state.namespace(),
                        rb_id,
                        width,
                        height,
                        samples,
                    ),
                    samples,
                    // A colour renderbuffer's storage format is a
                    // SURFACE format, never one of G8's float/half-float
                    // TEXTURE formats -- always `INTERNAL_COLOR_FORMAT`.
                    INTERNAL_COLOR_FORMAT,
                ))
            }
            state::FramebufferAttachment::Texture { id, level } => {
                let tex = self
                    .textures
                    .get(&(state.namespace(), id))
                    .ok_or(RenderError::UnknownObject("texture", id))?;
                let width = mip_extent(tex.width, level);
                let height = mip_extent(tex.height, level);
                let view = tex.texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                });
                // G8: `RGBA16F` is colour-renderable (`state.rs`'s
                // `framebuffer_attach_texture` already refused every
                // other float/half-float format at this point), so
                // `tex.format` may genuinely be `Rgba16Float` here, not
                // just `INTERNAL_COLOR_FORMAT`.
                Ok((width, height, view, 0, tex.format))
            }
            state::FramebufferAttachment::TextureFace { id, face, level } => {
                let tex = self
                    .textures
                    .get(&(state.namespace(), id))
                    .ok_or(RenderError::UnknownObject("texture", id))?;
                let width = mip_extent(tex.width, level);
                let height = mip_extent(tex.height, level);
                // One face, one level, as a plain `D2` slice -- a render
                // attachment targets a single 2D surface regardless of
                // the texture object's own `Cube` sampling view.
                let view = tex.texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: face,
                    array_layer_count: Some(1),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                });
                // G8: every float/half-float format is refused at this
                // attachment point unconditionally, even `RGBA16F`
                // (`state.rs`'s `framebuffer_attach_texture_face`), so
                // `tex.format` here is always `INTERNAL_COLOR_FORMAT` --
                // asserted, not just assumed, since a mismatch here
                // would mean that guard regressed.
                debug_assert_eq!(tex.format, INTERNAL_COLOR_FORMAT);
                Ok((width, height, view, 0, INTERNAL_COLOR_FORMAT))
            }
        }
    }

    /// Resolves `READ_PIXELS`/the copy-to-texture commands' colour
    /// source: the draw surface (baseline, and with `CAP_PROGRAMMABLE`
    /// whenever the default framebuffer is bound as read), or otherwise
    /// the bound read framebuffer's `READ_BUFFER`-selected attachment.
    /// `Ok(None)` for an incomplete read framebuffer or a `READ_BUFFER`
    /// of `NONE` (or one naming an attachment point with nothing
    /// attached) -- the caller turns that into a no-op, the same rule an
    /// incomplete *draw* framebuffer already follows for a draw/`CLEAR`.
    /// Returns the underlying `wgpu::Texture` (not a view): the
    /// zero-copy GPU-to-GPU path in [`Self::op_tex_copy_image`] needs the
    /// real texture object, not a view of it, to call
    /// `copy_texture_to_texture`. The final `u32` is the array-layer
    /// (`z`) origin every caller must read/copy at: always `0` except
    /// for `TextureFace`, whose cube face IS that array layer -- a plain
    /// `Texture`/`Renderbuffer` attachment is a non-array texture, where
    /// any `z` but `0` is meaningless.
    ///
    /// Also returns the attachment's real `wgpu::TextureFormat` (G8):
    /// `Rgba16Float` for a render-to-float-texture colour attachment,
    /// else always [`INTERNAL_COLOR_FORMAT`] (always the latter for
    /// `TextureFace`: `state.rs`'s `framebuffer_attach_texture_face`
    /// already refuses every float/half-float format at that attachment
    /// point unconditionally). Only [`Self::op_read_pixels`]
    /// reads that format back correctly today ("Float and half-float
    /// textures"'s own `READ_PIXELS` guarantee); `TEX_COPY_IMAGE`/
    /// `TEX_COPY_SUBIMAGE` sourcing from an `RGBA16F` read-framebuffer
    /// attachment into an ordinary destination format is a real,
    /// deliberately deferred gap this draft does not close (same class
    /// as `BLIT_FRAMEBUFFER` to/from a depth TEXTURE already is) -- a
    /// `wgpu` format-mismatch validation error, not silent data
    /// corruption, so left for a later pass rather than blocked here.
    #[allow(clippy::type_complexity)]
    fn resolve_read_source(
        &mut self,
        state: &State,
    ) -> Result<Option<(u32, u32, wgpu::Texture, u32, wgpu::TextureFormat, u32)>, RenderError> {
        let fb_id = state.read_framebuffer();
        if fb_id == 0 {
            let surf_id = state.draw_surface();
            let def = *state
                .surface(surf_id)
                .ok_or(RenderError::UnknownObject("surface", surf_id))?;
            let color = self
                .ensure_surface(Namespace::Private(state.context_index()), surf_id, &def)?
                .color
                .clone();
            return Ok(Some((
                def.width,
                def.height,
                color,
                0,
                INTERNAL_COLOR_FORMAT,
                0,
            )));
        }
        if state.framebuffer_status(state::FramebufferTarget::Read)
            != state::GL_FRAMEBUFFER_COMPLETE
        {
            // Required detection (c3d.md's GL errors section), distinct
            // from the READ_BUFFER == NONE / empty-slot cases just below,
            // which are GL_INVALID_OPERATION, not this -- see "Reading
            // from an incomplete or buffer-less framebuffer".
            return Err(RenderError::GlError(
                state::GlError::InvalidFramebufferOperation,
            ));
        }
        let fb = state
            .framebuffer(fb_id)
            .expect("FRAMEBUFFER_COMPLETE implies the framebuffer exists");
        let Some(color_idx) = fb.read_buffer else {
            return Ok(None);
        };
        let Some(Some(attachment)) = fb.colors.get(color_idx) else {
            return Ok(None);
        };
        match *attachment {
            state::FramebufferAttachment::Renderbuffer(rb_id) => {
                let Some(state::RenderbufferStorage::Color {
                    width,
                    height,
                    samples,
                    ..
                }) = state.renderbuffer(rb_id).and_then(|r| r.storage)
                else {
                    unreachable!("FRAMEBUFFER_COMPLETE already checked the colour storage kind");
                };
                self.ensure_renderbuffer_color(state.namespace(), rb_id, width, height, samples);
                let texture = self
                    .renderbuffers
                    .get(&(state.namespace(), rb_id))
                    .expect("just ensured")
                    .0
                    .clone();
                Ok(Some((width, height, texture, 0, INTERNAL_COLOR_FORMAT, 0)))
            }
            state::FramebufferAttachment::Texture { id, level } => {
                let tex = self
                    .textures
                    .get(&(state.namespace(), id))
                    .ok_or(RenderError::UnknownObject("texture", id))?;
                let width = mip_extent(tex.width, level);
                let height = mip_extent(tex.height, level);
                Ok(Some((
                    width,
                    height,
                    tex.texture.clone(),
                    level,
                    tex.format,
                    0,
                )))
            }
            state::FramebufferAttachment::TextureFace { id, face, level } => {
                let tex = self
                    .textures
                    .get(&(state.namespace(), id))
                    .ok_or(RenderError::UnknownObject("texture", id))?;
                let width = mip_extent(tex.width, level);
                let height = mip_extent(tex.height, level);
                // G8's float/half-float formats are refused at this
                // attachment point unconditionally (`state.rs`'s
                // `framebuffer_attach_texture_face`), so `tex.format`
                // here is always `INTERNAL_COLOR_FORMAT` -- asserted,
                // not just assumed, mirroring `resolve_color_attachment_
                // texture`'s own `debug_assert_eq!` for the identical
                // draw-side case.
                debug_assert_eq!(tex.format, INTERNAL_COLOR_FORMAT);
                Ok(Some((
                    width,
                    height,
                    tex.texture.clone(),
                    level,
                    INTERNAL_COLOR_FORMAT,
                    face,
                )))
            }
        }
    }

    /// `mipmap` is the mip-selection half of `TEXTURE_MIN_FILTER`
    /// ([`tex_filter_mipmap_mode`]): `None` for the two non-mipmap modes,
    /// which must sample level 0 only even when the bound texture object
    /// has more levels -- wgpu has no "ignore the mips" switch, so this
    /// pairs a `None` with `lod_max_clamp: 0.0` to get the same effect.
    fn sampler(
        &mut self,
        wrap_s: wgpu::AddressMode,
        wrap_t: wgpu::AddressMode,
        filter: wgpu::FilterMode,
        mipmap: Option<wgpu::MipmapFilterMode>,
        anisotropy: u16,
    ) -> &wgpu::Sampler {
        // wgpu requires every filter mode `Linear` for `anisotropy_clamp`
        // to take effect at all (`wgpu::SamplerDescriptor::
        // anisotropy_clamp`'s own doc: "If this is not 1, all filter
        // modes must be linear"); silently clamping to `1` on a `Nearest`
        // texture, rather than passing the guest's requested value
        // through to a descriptor wgpu would otherwise reject, matches
        // `TEX_PARAMF`'s own "accepted, but may be a no-op" spec contract
        // -- `TEXTURE_MAX_ANISOTROPY_EXT` has never been an error to set
        // on a `NEAREST`-filtered texture in real GL either, it simply
        // has nothing to anisotropically filter between.
        let anisotropy = if filter == wgpu::FilterMode::Linear {
            anisotropy
        } else {
            1
        };
        let key = (wrap_s, wrap_t, filter, mipmap, anisotropy);
        self.sampler_cache.entry(key).or_insert_with(|| {
            self.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("c3d sampler"),
                address_mode_u: wrap_s,
                address_mode_v: wrap_t,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: mipmap.unwrap_or(wgpu::MipmapFilterMode::Nearest),
                lod_min_clamp: 0.0,
                lod_max_clamp: if mipmap.is_some() { 32.0 } else { 0.0 },
                anisotropy_clamp: anisotropy,
                ..Default::default()
            })
        })
    }

    fn pipeline_for(&mut self, key: &PipelineKey) -> &wgpu::RenderPipeline {
        if !self.pipelines.contains_key(key) {
            let pipeline = self.build_pipeline(key);
            self.pipelines.insert(key.clone(), pipeline);
        }
        self.pipelines.get(key).expect("just inserted")
    }

    fn build_pipeline(&self, key: &PipelineKey) -> wgpu::RenderPipeline {
        let vs_src = vertex_shader_source(key.flat_shading);
        let fs_src = fragment_shader_source(key);
        let vs_module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("c3d vertex shader"),
                source: wgpu::ShaderSource::Wgsl(vs_src.into()),
            });
        let fs_module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("c3d fragment shader"),
                source: wgpu::ShaderSource::Wgsl(fs_src.into()),
            });

        let layout = if key.textured1 && key.alpha_test.is_some() {
            Some(&self.bind_group_layout_textured2_alpha)
        } else if key.textured1 {
            Some(&self.bind_group_layout_textured2)
        } else if key.textured && key.alpha_test.is_some() {
            Some(&self.bind_group_layout_textured_alpha)
        } else if key.textured {
            Some(&self.bind_group_layout_textured)
        } else if key.alpha_test.is_some() {
            // Untextured but still alpha-tested (GL allows this: the
            // test runs against the vertex colour's alpha) -- the
            // alpha-ref uniform alone, no texture/sampler.
            Some(&self.bind_group_layout_alpha_only)
        } else {
            None
        };
        let layouts: &[Option<&wgpu::BindGroupLayout>] = match layout {
            Some(l) => &[Some(l)],
            None => &[],
        };
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("c3d pipeline layout"),
                bind_group_layouts: layouts,
                immediate_size: 0,
            });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 16,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 32,
                    shader_location: 2,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32,
                    offset: 40,
                    shader_location: 3,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 44,
                    shader_location: 4,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 52,
                    shader_location: 5,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 68,
                    shader_location: 6,
                },
            ],
        };

        let color_write = {
            let (r, g, b, a) = key.color_write;
            let mut mask = wgpu::ColorWrites::empty();
            if r {
                mask |= wgpu::ColorWrites::RED;
            }
            if g {
                mask |= wgpu::ColorWrites::GREEN;
            }
            if b {
                mask |= wgpu::ColorWrites::BLUE;
            }
            if a {
                mask |= wgpu::ColorWrites::ALPHA;
            }
            mask
        };
        let blend = if key.blend {
            Some(wgpu::BlendState {
                color: blend_component_for(
                    key.blend_equation.to_wgpu(),
                    key.blend_src.to_wgpu(),
                    key.blend_dst.to_wgpu(),
                ),
                alpha: blend_component_for(
                    key.blend_equation_alpha.to_wgpu(),
                    key.blend_src_alpha.to_wgpu(),
                    key.blend_dst_alpha.to_wgpu(),
                ),
            })
        } else {
            None
        };

        let surface_format = wgpu::TextureFormat::Rgba8Unorm; // internal target format
        let _ = key.surface_format; // reserved: keyed for a future non-uniform internal format

        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("c3d pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &vs_module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[vertex_layout],
                },
                primitive: wgpu::PrimitiveState {
                    topology: key.topology.to_wgpu(),
                    strip_index_format: None,
                    front_face: front_face_to_wgpu(if key.front_face_ccw {
                        FrontFace::Ccw
                    } else {
                        FrontFace::Cw
                    }),
                    // GL only culls polygons: face culling never applies
                    // to POINTS/LINES-family primitives, whose two (or
                    // one) vertices don't have a meaningful winding.
                    cull_mode: if key.topology == PrimTopologyKey::Triangles {
                        cull_to_wgpu(key.cull)
                    } else {
                        None
                    },
                    unclipped_depth: false,
                    // GL's POLYGON_MODE, like face culling just above,
                    // only ever applies to actual polygons: a
                    // POINTS/LINES-family draw is already just points or
                    // lines, nothing to "fill" or "outline".
                    polygon_mode: if key.topology == PrimTopologyKey::Triangles {
                        polygon_mode_to_wgpu(
                            key.polygon_mode,
                            self.polygon_mode_line_supported,
                            self.polygon_mode_point_supported,
                        )
                    } else {
                        wgpu::PolygonMode::Fill
                    },
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: self.depth_format,
                    depth_write_enabled: Some(key.depth_write),
                    depth_compare: Some(
                        key.depth_test
                            .map(CompareFuncKey::to_wgpu)
                            .unwrap_or(wgpu::CompareFunction::Always),
                    ),
                    stencil: key.stencil.map(StencilKey::to_wgpu).unwrap_or_default(),
                    bias: key
                        .polygon_offset
                        .map(PolygonOffsetKey::to_wgpu)
                        .unwrap_or_default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &fs_module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend,
                        write_mask: color_write,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    fn clear_rect_pipeline_for(
        &mut self,
        key: &ClearRectPipelineKey,
        surface_format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        if !self.clear_rect_pipelines.contains_key(key) {
            let pipeline = self.build_clear_rect_pipeline(key, surface_format);
            self.clear_rect_pipelines.insert(*key, pipeline);
        }
        self.clear_rect_pipelines.get(key).expect("just inserted")
    }

    fn build_clear_rect_pipeline(
        &self,
        key: &ClearRectPipelineKey,
        surface_format: wgpu::TextureFormat,
    ) -> wgpu::RenderPipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("c3d clear-rect shader"),
                source: wgpu::ShaderSource::Wgsl(CLEAR_RECT_SHADER.into()),
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("c3d clear-rect pipeline layout"),
                bind_group_layouts: &[Some(&self.bind_group_layout_clear_rect)],
                immediate_size: 0,
            });

        let color_write = {
            let (r, g, b, a) = key.color_write;
            let mut mask = wgpu::ColorWrites::empty();
            if r {
                mask |= wgpu::ColorWrites::RED;
            }
            if g {
                mask |= wgpu::ColorWrites::GREEN;
            }
            if b {
                mask |= wgpu::ColorWrites::BLUE;
            }
            if a {
                mask |= wgpu::ColorWrites::ALPHA;
            }
            mask
        };
        // `surface_format` is this call's own parameter (G8: the real
        // resolved colour attachment's format, `Rgba8Unorm` or
        // `Rgba16Float`) -- `key.surface_format` itself is only the
        // hashed `TextureFormatKey` twin that fragments the pipeline
        // cache when it changes, not reconstructible back to a real
        // `wgpu::TextureFormat`.

        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("c3d clear-rect pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[], // no vertex buffer -- see CLEAR_RECT_SHADER's doc comment
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: self.depth_format,
                    depth_write_enabled: Some(key.depth_write),
                    // Always: a clear unconditionally overwrites whatever
                    // depth is already there within the scissor rect,
                    // never depth-tested against it.
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: if key.stencil_write_mask != 0 {
                        let face = wgpu::StencilFaceState {
                            compare: wgpu::CompareFunction::Always,
                            fail_op: wgpu::StencilOperation::Replace,
                            depth_fail_op: wgpu::StencilOperation::Replace,
                            pass_op: wgpu::StencilOperation::Replace,
                        };
                        wgpu::StencilState {
                            front: face,
                            back: face,
                            read_mask: 0,
                            write_mask: key.stencil_write_mask as u32,
                        }
                    } else {
                        wgpu::StencilState::default()
                    },
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_main"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: None,
                        write_mask: color_write,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
    }

    /// `unit0_active`/`unit1_active` are each unit's own independent
    /// "enabled and has a real bound texture" state (`docs/internals/
    /// c3d.md`: `TEXTURE_2D` is toggled per unit with no rule coupling
    /// unit 1 to unit 0, matching GL 1.1/`ARB_multitexture`) -- a guest
    /// may legally enable only unit 1. Rather than needing a distinct
    /// "unit 1 alone" bind-group-layout shape for that case, unit 1 is
    /// treated as the *primary* texturing stage (`textured`/`tex_env`/
    /// `tex0_source`) whenever it is the only active unit -- it reuses
    /// exactly the same single-stage layout/shader shape unit 0 alone
    /// uses, just sourced from `texcoord1` instead of `texcoord0`
    /// (`tex0_source`) and bound to unit 1's own texture/sampler. The
    /// *second* stage (`textured1`/`tex_env1`, unit 1 cascaded onto the
    /// primary stage's result per `combine_formula`'s doc comment) is only
    /// ever active when *both* units are active simultaneously, in which
    /// case unit 0 is always the primary stage and unit 1 is always the
    /// second -- this is the only case that needs the two-unit
    /// `bind_group_layout_textured2`/`_alpha` shapes. `tex_env`/
    /// `tex0_source`/`tex_env1` are all normalised to their defaults
    /// whenever the stage they belong to is inactive, so the pipeline
    /// cache never fragments over `TEX_ENV`/`ACTIVE_UNIT` state that has
    /// no effect on the generated shader.
    fn pipeline_key_from_state(
        &self,
        state: &State,
        unit0_active: bool,
        unit1_active: bool,
        surface_format: wgpu::TextureFormat,
        topology: PrimTopologyKey,
        window_space: bool,
    ) -> PipelineKey {
        let raster = &state.raster;
        let alpha_test = if state.is_enabled(state::Capability::AlphaTest) {
            Some(raster.alpha_func.into())
        } else {
            None
        };
        let depth_test = if state.is_enabled(state::Capability::DepthTest) {
            Some(raster.depth_func.into())
        } else {
            None
        };
        let cull = if state.is_enabled(state::Capability::CullFace) {
            Some(raster.cull_face_mode.into())
        } else {
            None
        };
        let stencil = if state.is_enabled(state::Capability::StencilTest) {
            Some(StencilKey {
                front: StencilFaceKey {
                    func: raster.stencil_func.into(),
                    fail: raster.stencil_fail_op.into(),
                    zfail: raster.stencil_zfail_op.into(),
                    zpass: raster.stencil_zpass_op.into(),
                },
                back: StencilFaceKey {
                    func: raster.stencil_func_back.into(),
                    fail: raster.stencil_fail_op_back.into(),
                    zfail: raster.stencil_zfail_op_back.into(),
                    zpass: raster.stencil_zpass_op_back.into(),
                },
                // Front-face masks for both, per StencilKey's own doc
                // comment above (wgpu has one shared read_mask/
                // write_mask, not per-face).
                read_mask: (raster.stencil_read_mask & 0xFF) as u8,
                write_mask: (raster.stencil_write_mask & 0xFF) as u8,
            })
        } else {
            None
        };
        let env0 = state
            .texture_units
            .first()
            .map(|u| u.env_mode.into())
            .unwrap_or(TexEnvModeKey::Modulate);
        let env1 = state
            .texture_units
            .get(1)
            .map(|u| u.env_mode.into())
            .unwrap_or(TexEnvModeKey::Modulate);
        // `TEXTURE_LOD_BIAS`'s own value lives on the bound texture
        // OBJECT, not the unit (c3d.md's `TEX_PARAMF`) -- read through
        // `bound_texture`, same as `env_mode` above reads a per-unit
        // field. `0.0` for an unbound unit (nothing to bias).
        let lod_bias0 = state
            .texture_units
            .first()
            .and_then(|u| state.texture(u.bound_texture))
            .map(|t| t.lod_bias)
            .unwrap_or(0.0);
        let lod_bias1 = state
            .texture_units
            .get(1)
            .and_then(|u| state.texture(u.bound_texture))
            .map(|t| t.lod_bias)
            .unwrap_or(0.0);
        // The primary stage is unit 0 when it's active; otherwise unit 1
        // standing in alone (see this function's doc comment). Neither
        // active normalises to the untextured default.
        let (textured, tex_env, tex0_source, tex0_lod_bias_bits) = if unit0_active {
            (true, env0, TexCoordSourceKey::Texcoord0, lod_bias0.to_bits())
        } else if unit1_active {
            (true, env1, TexCoordSourceKey::Texcoord1, lod_bias1.to_bits())
        } else {
            (
                false,
                TexEnvModeKey::Modulate,
                TexCoordSourceKey::default(),
                0.0f32.to_bits(),
            )
        };
        // The second stage only exists when both units are active at
        // once -- unit 1 alone is the primary-stage case above, not this
        // one.
        let textured1 = unit0_active && unit1_active;
        let tex1_lod_bias_bits = if textured1 { lod_bias1.to_bits() } else { 0.0f32.to_bits() };
        let tex_env1 = if textured1 {
            env1
        } else {
            TexEnvModeKey::Modulate
        };
        PipelineKey {
            textured,
            tex_env,
            tex0_source,
            tex0_lod_bias_bits,
            textured1,
            tex1_lod_bias_bits,
            tex_env1,
            flat_shading: raster.shade_model == ShadeModel::Flat,
            alpha_test,
            depth_test,
            depth_write: raster.depth_mask,
            stencil,
            blend: state.is_enabled(state::Capability::Blend),
            blend_src: raster.blend_src_rgb.into(),
            blend_dst: raster.blend_dst_rgb.into(),
            blend_src_alpha: raster.blend_src_alpha.into(),
            blend_dst_alpha: raster.blend_dst_alpha.into(),
            blend_equation: raster.blend_equation.into(),
            blend_equation_alpha: raster.blend_equation_alpha.into(),
            cull,
            front_face_ccw: raster.front_face == FrontFace::Ccw,
            // wgpu has no per-face POLYGON_MODE (unlike cull_mode/
            // front_face, which discard a whole face; polygon mode
            // changes *how* a face draws, and both can be visible at
            // once with culling disabled) -- approximated as a single
            // pipeline-wide mode taken from the front face, which is
            // exact whenever front and back agree (by far the common
            // case: `glPolygonMode(GL_FRONT_AND_BACK, ...)` is what
            // almost every real client calls) and a documented
            // approximation when they genuinely differ. See
            // docs/internals/c3d.md's POLYGON_MODE bullet.
            polygon_mode: raster.polygon_mode_front.into(),
            color_write: (
                raster.color_mask.r,
                raster.color_mask.g,
                raster.color_mask.b,
                raster.color_mask.a,
            ),
            surface_format: surface_format.into(),
            polygon_offset: if state.is_enabled(state::Capability::PolygonOffsetFill) {
                Some(PolygonOffsetKey::new(
                    raster.polygon_offset_factor,
                    raster.polygon_offset_units,
                ))
            } else {
                None
            },
            topology,
            fog: if state.is_enabled(state::Capability::Fog) {
                Some(FogKey::new(
                    raster.fog_mode.into(),
                    raster.fog_density,
                    raster.fog_start,
                    raster.fog_end,
                    raster.fog_color,
                ))
            } else {
                None
            },
            // User clip planes never apply to a window-space draw --
            // see this field's own doc comment -- regardless of how
            // many are enabled.
            clip_planes: if window_space {
                [false; 6]
            } else {
                std::array::from_fn(|i| state.enables.clip_plane.get(i).copied().unwrap_or(false))
            },
        }
    }

    // -- Op execution -------------------------------------------------

    /// Executes every op in `ops` in order, using `mem` to resolve refs
    /// and surface backing memory. Returns the errors any individual op
    /// raised (an unimplemented op, a bad ref, ...); execution continues
    /// past an error exactly like the spec's "skip" error actions, since
    /// a conformance run wants to see every failure in one pass rather
    /// than stopping at the first.
    ///
    /// Takes no `state: &State` of its own: every op that needs one
    /// carries its own snapshot (see [`RenderOp`]'s doc comment on why a
    /// single state shared across the whole batch would be wrong, not
    /// just redundant).
    pub fn execute(&mut self, ops: &[RenderOp<'_>], mem: &mut dyn Memory) -> Vec<RenderError> {
        let mut errors = Vec::new();
        for op in ops {
            if let Err(e) = self.execute_op(op, mem) {
                errors.push(e);
            }
        }
        errors
    }

    fn execute_op(&mut self, op: &RenderOp<'_>, mem: &mut dyn Memory) -> Result<(), RenderError> {
        match op {
            RenderOp::Fence { .. } => Ok(()), // no GPU work; the caller tracks completion
            RenderOp::Clear { mask, state } => self.op_clear(*mask, state),
            RenderOp::Draw {
                window_space,
                prim,
                format,
                count,
                vertices,
                state,
            } => match (window_space, vertices) {
                (true, DrawVertices::Inline(bytes)) => {
                    self.op_draw_inline_win(*prim, *format, *count, bytes, state)
                }
                (true, DrawVertices::Arrays(descriptors)) => {
                    self.op_draw_arrays_win(*prim, *format, *count, descriptors, state, mem)
                }
                (
                    true,
                    DrawVertices::Elements {
                        index_type,
                        min_index: _,
                        max_index: _,
                        index_ref,
                        descriptors,
                    },
                ) => self.op_draw_elements_win(
                    *prim,
                    *format,
                    *count,
                    *index_type,
                    *index_ref,
                    descriptors,
                    state,
                    mem,
                ),
                (false, DrawVertices::Inline(bytes)) => {
                    self.op_draw_inline_gl(*prim, *format, *count, bytes, state)
                }
                (false, DrawVertices::Arrays(descriptors)) => {
                    self.op_draw_arrays_gl(*prim, *format, *count, descriptors, state, mem)
                }
                (
                    false,
                    DrawVertices::Elements {
                        index_type,
                        min_index: _,
                        max_index: _,
                        index_ref,
                        descriptors,
                    },
                ) => self.op_draw_elements_gl(
                    *prim,
                    *format,
                    *count,
                    *index_type,
                    *index_ref,
                    descriptors,
                    state,
                    mem,
                ),
            },
            RenderOp::TexImage {
                id,
                level,
                format,
                width,
                height,
                row_bytes,
                data,
                namespace,
            } => self.op_tex_image(
                *id, *level, *format, *width, *height, *row_bytes, *data, *namespace, mem,
            ),
            RenderOp::TexSubImage {
                id,
                level,
                x,
                y,
                width,
                height,
                format,
                row_bytes,
                data,
                namespace,
            } => self.op_tex_subimage(
                *id, *level, *x, *y, *width, *height, *format, *row_bytes, *data, *namespace, mem,
            ),
            RenderOp::SurfaceReadback { x, y, w, h, state } => {
                self.op_surface_readback(*x, *y, *w, *h, state, mem)
            }
            RenderOp::SurfaceUpload { x, y, w, h, state } => {
                self.op_surface_upload(*x, *y, *w, *h, state, mem)
            }
            RenderOp::TexCopyImage {
                id,
                level,
                format: _,
                x,
                y,
                width,
                height,
                state,
            } => self.op_tex_copy_image(*id, *level, *x, *y, *width, *height, state),
            RenderOp::TexCopySubImage {
                id,
                level,
                xoff,
                yoff,
                x,
                y,
                width,
                height,
                state,
            } => {
                self.op_tex_copy_subimage(*id, *level, *xoff, *yoff, *x, *y, *width, *height, state)
            }
            RenderOp::TexPalette {
                id,
                entries,
                data,
                namespace,
            } => self.op_tex_palette(*id, *entries, *data, *namespace, mem),
            RenderOp::TexGenerateMips { id, namespace } => {
                self.op_tex_generate_mips(*id, *namespace)
            }
            RenderOp::TexImageFace {
                id,
                face,
                level,
                format,
                width,
                height,
                row_bytes,
                data,
                namespace,
            } => self.op_tex_image_face(
                *id, *face, *level, *format, *width, *height, *row_bytes, *data, *namespace, mem,
            ),
            RenderOp::TexSubImageFace {
                id,
                face,
                level,
                x,
                y,
                width,
                height,
                format,
                row_bytes,
                data,
                namespace,
            } => self.op_tex_subimage_face(
                *id, *face, *level, *x, *y, *width, *height, *format, *row_bytes, *data,
                *namespace, mem,
            ),
            RenderOp::TexCopyImageFace {
                id,
                face,
                level,
                format: _,
                x,
                y,
                width,
                height,
                state,
            } => self.op_tex_copy_image_face(*id, *face, *level, *x, *y, *width, *height, state),
            RenderOp::TexCopySubImageFace {
                id,
                face,
                level,
                xoff,
                yoff,
                x,
                y,
                width,
                height,
                state,
            } => self.op_tex_copy_subimage_face(
                *id, *face, *level, *xoff, *yoff, *x, *y, *width, *height, state,
            ),
            RenderOp::ReadPixels {
                x,
                y,
                w,
                h,
                format,
                row_bytes,
                flags,
                dest,
                state,
            } => self.op_read_pixels(
                *x, *y, *w, *h, *format, *row_bytes, *flags, *dest, state, mem,
            ),
            RenderOp::Query { dest, result } => self.op_query(*dest, *result, mem),

            RenderOp::ShaderSource {
                id,
                source,
                namespace,
            } => self.op_shader_source(*id, *source, *namespace, mem),
            RenderOp::ShaderCompile {
                id,
                kind,
                namespace,
            } => self.op_shader_compile(*id, *kind, *namespace),
            RenderOp::ProgramBindAttribLocation {
                program,
                index,
                name,
                namespace,
            } => self.op_program_bind_attrib_location(*program, *index, *name, *namespace, mem),
            RenderOp::ProgramLink {
                program,
                vertex,
                fragment,
                namespace,
            } => self.op_program_link(*program, *vertex, *fragment, *namespace),
            RenderOp::ProgramValidate { program, namespace } => {
                self.op_program_validate(*program, *namespace)
            }
            RenderOp::ShaderStatus {
                shader,
                dest,
                namespace,
            } => self.op_shader_status(*shader, *dest, *namespace, mem),
            RenderOp::ProgramStatus {
                program,
                dest,
                namespace,
            } => self.op_program_status(*program, *dest, *namespace, mem),
            RenderOp::ProgramBinary {
                program,
                format,
                data,
                namespace,
            } => self.op_program_binary(*program, *format, *data, *namespace, mem),
            RenderOp::ProgramGetBinary {
                program,
                dest,
                namespace,
            } => self.op_program_get_binary(*program, *dest, *namespace, mem),
            RenderOp::BufferData {
                id,
                size,
                usage: _,
                data,
                namespace,
            } => self.op_buffer_data(*id, *size, *data, *namespace, mem),
            RenderOp::BufferSubData {
                id,
                offset,
                size,
                data,
                namespace,
            } => self.op_buffer_subdata(*id, *offset, *size, *data, *namespace, mem),
            RenderOp::DrawArraysProg {
                prim,
                first,
                count,
                state,
            } => self.op_draw_arrays_prog(*prim, *first, *count, state),
            RenderOp::DrawElementsProg {
                prim,
                count,
                index_type,
                base_vertex,
                index_ref,
                state,
            } => self.op_draw_elements_prog(
                *prim,
                *count,
                *index_type,
                *base_vertex,
                *index_ref,
                state,
                mem,
            ),
            RenderOp::Uniform {
                program,
                location,
                type_,
                count,
                values,
                namespace,
            } => self.op_uniform(*program, *location, *type_, *count, values, *namespace),
            RenderOp::UniformSampler {
                program,
                location,
                unit,
                namespace,
            } => self.op_uniform_sampler(*program, *location, *unit, *namespace),
            RenderOp::ProgramInterface {
                program,
                dest,
                namespace,
            } => self.op_program_interface(*program, *dest, *namespace, mem),
            RenderOp::FramebufferStatus { dest, status } => {
                self.op_framebuffer_status(*dest, *status, mem)
            }
            RenderOp::SyncStatus {
                id: _,
                dest,
                status,
            } => self.op_sync_status(*dest, *status, mem),
            RenderOp::BlitFramebuffer {
                src_x0,
                src_y0,
                src_x1,
                src_y1,
                dst_x0,
                dst_y0,
                dst_x1,
                dst_y1,
                mask,
                filter,
                state,
            } => self.op_blit_framebuffer(
                *src_x0, *src_y0, *src_x1, *src_y1, *dst_x0, *dst_y0, *dst_x1, *dst_y1, *mask,
                *filter, state,
            ),
        }
    }

    fn op_clear(&mut self, mask: u32, state: &State) -> Result<(), RenderError> {
        // GL requires a depth clear to honour DEPTH_MASK -- glDepthMask(
        // GL_FALSE) makes CLEAR's depth bit a no-op for the depth buffer,
        // the same way the colour mask already restricts the colour bit
        // below. Masking the bit out here, before anything else reads
        // `mask`, means every downstream branch (load-op selection, the
        // scissored-draw fallback) naturally treats a disabled depth
        // clear as "not requested" with no separate check needed.
        let mask = if state.raster.depth_mask {
            mask
        } else {
            mask & !proto::CLEAR_MASK_DEPTH
        };
        let Some((
            width,
            height,
            color_views,
            depth_view,
            _persistent_depth,
            _color_samples,
            depth_texture_target,
        )) = self.resolve_draw_target(state)?
        else {
            // A CLEAR against an incomplete bound framebuffer is not a
            // protocol error, but it has no effect AND sets
            // GL_INVALID_FRAMEBUFFER_OPERATION -- required detection, per
            // c3d.md's GL errors section, the same rule
            // DRAW_ARRAYS_PROG/DRAW_ELEMENTS_PROG already follow.
            return Err(RenderError::GlError(
                state::GlError::InvalidFramebufferOperation,
            ));
        };

        let mask_full = state.raster.color_mask.r
            && state.raster.color_mask.g
            && state.raster.color_mask.b
            && state.raster.color_mask.a;
        // Real GL only lets SCISSOR restrict a clear when GL_SCISSOR_TEST
        // is enabled, and only within the surface's own bounds --
        // `clamped_scissor_rect` returns `None` for exactly the cases
        // that need no restriction (test off, or a rect that already
        // covers everything -- `set_draw_surface` resets scissor to the
        // whole surface, so an untouched scissor is "full" too).
        let scissor_rect = Self::clamped_scissor_rect(state, width, height);

        // `wgpu::LoadOp::Clear` covers the whole attachment and cannot be
        // masked per colour channel, so anything a scissor or a partial
        // colour mask would need to *not* touch is instead handled by a
        // second, scissored draw pass below (`ClearRectPipelineKey`) --
        // colour and depth independently, since a scissor without a
        // colour mask still wants the cheap whole-attachment depth clear
        // whenever there is no scissor to restrict it by.
        // `STENCIL_MASK` can restrict a stencil clear to a subset of bits
        // the same way a partial `COLOR_MASK` restricts a colour clear --
        // `wgpu::LoadOp::Clear` has no per-bit masking either, so that
        // case also needs the draw path, not just a scissor.
        let stencil_mask_full = state.raster.stencil_write_mask & 0xFF == 0xFF;
        let color_needs_draw =
            mask & proto::CLEAR_MASK_COLOR != 0 && (scissor_rect.is_some() || !mask_full);
        let depth_needs_draw = mask & proto::CLEAR_MASK_DEPTH != 0 && scissor_rect.is_some();
        let stencil_needs_draw =
            mask & proto::CLEAR_MASK_STENCIL != 0 && (scissor_rect.is_some() || !stencil_mask_full);

        let [r, g, b, a] = state.raster.clear_color;
        let load_color = if mask & proto::CLEAR_MASK_COLOR != 0 && !color_needs_draw {
            wgpu::LoadOp::Clear(wgpu::Color {
                r: r as f64,
                g: g as f64,
                b: b as f64,
                a: a as f64,
            })
        } else {
            wgpu::LoadOp::Load
        };
        let load_depth = if mask & proto::CLEAR_MASK_DEPTH != 0 && !depth_needs_draw {
            wgpu::LoadOp::Clear(state.raster.clear_depth)
        } else {
            wgpu::LoadOp::Load
        };
        let load_stencil = if mask & proto::CLEAR_MASK_STENCIL != 0 && !stencil_needs_draw {
            wgpu::LoadOp::Clear(state.raster.clear_stencil & state.raster.stencil_write_mask & 0xFF)
        } else {
            wgpu::LoadOp::Load
        };

        // Bit 0 (`CLEAR_MASK_COLOR`) clears **every** colour attachment
        // `DRAW_BUFFERS` currently names, all to the same `CLEAR_COLOR`,
        // per the spec -- not just attachment 0. `wgpu` has no single
        // multi-target "clear all of these" pass shape distinct from an
        // ordinary draw's colour-attachment array sized to the pipeline,
        // so this loops one pass per active attachment instead; depth/
        // stencil (shared, not per-attachment) rides along on the first
        // pass only; a depth/stencil-only clear (`active_colors` empty)
        // still gets its own pass.
        let active_colors: Vec<&wgpu::TextureView> =
            color_views.iter().flatten().map(|(v, _)| v).collect();
        // G8: the scissored/partial-mask draw path below needs ONE real
        // `wgpu::ColorTargetState` format for its cached pipeline --
        // the first active attachment's own format stands in for all of
        // them, the same "any one is representative" simplification
        // this function's depth/sample-count handling above already
        // makes, on the same `FRAMEBUFFER_COMPLETE` guarantee. Falls
        // back to `INTERNAL_COLOR_FORMAT` when there is no active
        // colour attachment at all (a depth/stencil-only clear, where
        // this format is never actually read against a real view).
        let active_color_format = color_views
            .iter()
            .flatten()
            .next()
            .map(|(_, f)| *f)
            .unwrap_or(INTERNAL_COLOR_FORMAT);
        {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("c3d clear"),
                });
            if active_colors.is_empty() {
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("c3d clear pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: load_depth,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: Some(wgpu::Operations {
                            load: load_stencil,
                            store: wgpu::StoreOp::Store,
                        }),
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            } else {
                for (i, view) in active_colors.iter().enumerate() {
                    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("c3d clear pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: load_color,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: if i == 0 {
                            Some(wgpu::RenderPassDepthStencilAttachment {
                                view: &depth_view,
                                depth_ops: Some(wgpu::Operations {
                                    load: load_depth,
                                    store: wgpu::StoreOp::Store,
                                }),
                                stencil_ops: Some(wgpu::Operations {
                                    load: load_stencil,
                                    store: wgpu::StoreOp::Store,
                                }),
                            })
                        } else {
                            None
                        },
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                }
            }
            self.queue.submit(Some(encoder.finish()));
        }

        if color_needs_draw || depth_needs_draw || stencil_needs_draw {
            let key = ClearRectPipelineKey {
                color_write: if color_needs_draw {
                    (
                        state.raster.color_mask.r,
                        state.raster.color_mask.g,
                        state.raster.color_mask.b,
                        state.raster.color_mask.a,
                    )
                } else {
                    (false, false, false, false)
                },
                depth_write: depth_needs_draw,
                stencil_write_mask: if stencil_needs_draw {
                    (state.raster.stencil_write_mask & 0xFF) as u8
                } else {
                    0
                },
                surface_format: active_color_format.into(),
            };
            self.clear_rect_pipeline_for(&key, active_color_format);
            let pipeline = self.clear_rect_pipelines.get(&key).expect("just ensured");

            let uniform_bytes = clear_rect_uniform_bytes(
                [r, g, b, a],
                if depth_needs_draw {
                    state.raster.clear_depth
                } else {
                    0.0
                },
            );
            let uniform_buffer =
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("c3d clear-rect uniforms"),
                        contents: &uniform_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("c3d clear-rect bind group"),
                layout: &self.bind_group_layout_clear_rect,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

            // As the plain clear pass above: one pass per active colour
            // attachment (the pipeline's fragment stage always declares
            // exactly one colour target, so each needs its own pass),
            // depth/stencil riding along on every pass -- harmless to
            // reapply identically more than once, and `wgpu` requires a
            // depth/stencil attachment on every pass this pipeline runs
            // in (its depth/stencil state is fixed by `ClearRectPipelineKey`,
            // not optional per pass). With no active colour attachment at
            // all (every `DRAW_BUFFERS` slot `NONE`, or none selected),
            // a scratch colour view stands in just to satisfy the
            // pipeline's structural shape; nothing reads it back.
            let scratch_color = active_colors
                .is_empty()
                .then(|| self.scratch_color_view(width, height));
            let views_to_draw: Vec<&wgpu::TextureView> = match &scratch_color {
                Some(view) => vec![view],
                None => active_colors.clone(),
            };

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("c3d clear-rect"),
                });
            for view in views_to_draw {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("c3d clear-rect pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(pipeline);
                if stencil_needs_draw {
                    pass.set_stencil_reference(state.raster.clear_stencil & 0xFF);
                }
                if let Some((x, y, sw, sh)) = scissor_rect {
                    pass.set_scissor_rect(x, y, sw, sh);
                }
                pass.set_bind_group(0, &bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            self.queue.submit(Some(encoder.finish()));
        }

        // G8, depth textures: the depth bit just cleared a DEPTH-format
        // texture's real storage, so its RGBA8 sampling copy needs
        // refreshing -- see `resolve_draw_target`'s `depth_texture_
        // target` doc comment. Only when the depth bit was actually
        // part of this clear (`mask`, already adjusted for `DEPTH_MASK`
        // above) -- a colour-only clear leaves depth storage untouched.
        if mask & proto::CLEAR_MASK_DEPTH != 0 {
            if let Some((ns, id)) = depth_texture_target {
                self.refresh_depth_sample_copy(ns, id)?;
            }
        }

        Ok(())
    }

    /// `BLIT_FRAMEBUFFER`. Every GL-error case (`LINEAR` with depth/
    /// stencil, a multisample scale/flip/sample-count mismatch) is
    /// already rejected at dispatch time ([`dispatch::Context::apply`]'s
    /// `Command::BlitFramebuffer` arm) from pure protocol state, so by
    /// the time an op reaches here it is always a combination this
    /// function can actually perform -- no validation left to do, only
    /// the copy itself. An incomplete read/draw framebuffer, or a `NONE`
    /// `READ_BUFFER`, resolve to `Ok(None)`/an empty destination list
    /// respectively and are silently skipped, the same no-op precedent
    /// `READ_PIXELS`/a programmable draw already follow for an incomplete
    /// framebuffer.
    #[allow(clippy::too_many_arguments)]
    fn op_blit_framebuffer(
        &mut self,
        src_x0: i32,
        src_y0: i32,
        src_x1: i32,
        src_y1: i32,
        dst_x0: i32,
        dst_y0: i32,
        dst_x1: i32,
        dst_y1: i32,
        mask: u32,
        filter: u32,
        state: &State,
    ) -> Result<(), RenderError> {
        if mask & proto::CLEAR_MASK_COLOR != 0 {
            self.blit_color(
                src_x0, src_y0, src_x1, src_y1, dst_x0, dst_y0, dst_x1, dst_y1, filter, state,
            )?;
        }
        if mask & (proto::CLEAR_MASK_DEPTH | proto::CLEAR_MASK_STENCIL) != 0 {
            self.blit_depth_stencil(
                src_x0, src_y0, src_x1, src_y1, dst_x0, dst_y0, dst_x1, dst_y1, mask, state,
            )?;
        }
        Ok(())
    }

    /// `BLIT_FRAMEBUFFER`'s colour plane. Three distinct copy mechanisms,
    /// chosen by the source's real `sample_count()` (never assumed --
    /// read straight off the `wgpu::Texture`, the one place this module
    /// trusts the GPU resource over its own bookkeeping, since it is
    /// exactly the value `wgpu` itself will enforce):
    ///
    /// - non-multisample source: a CPU round-trip ([`Self::cpu_blit_color`])
    ///   -- the only path that needs to scale or flip, which `wgpu` has
    ///   no single built-in op for; pushing this to the CPU costs nothing
    ///   the guest cares about (see this module's design-principle doc
    ///   comment on minimising 68k work -- the copy itself already runs
    ///   entirely on the device side either way).
    /// - multisample source, non-multisample (or differently-less-sampled)
    ///   destination: `wgpu`'s own hardware resolve, triggered by an
    ///   empty render pass naming the destination as `resolve_target`
    ///   ([`Self::resolve_multisample_color`]) -- real MSAA resolve
    ///   quality from the backend itself, not a hand-rolled average.
    /// - multisample source, equal-sample-count multisample destination:
    ///   `copy_texture_to_texture`, `wgpu`'s own direct same-sample-count
    ///   copy.
    ///
    /// Dispatch-time validation already guarantees a multisample source
    /// is always same-size and unflipped against every destination here,
    /// so neither multisample path needs to handle scale/flip itself.
    #[allow(clippy::too_many_arguments)]
    fn blit_color(
        &mut self,
        src_x0: i32,
        src_y0: i32,
        src_x1: i32,
        src_y1: i32,
        dst_x0: i32,
        dst_y0: i32,
        dst_x1: i32,
        dst_y1: i32,
        filter: u32,
        state: &State,
    ) -> Result<(), RenderError> {
        // `resolve_read_source` itself now raises GL_INVALID_FRAMEBUFFER_
        // OPERATION for a bound-but-incomplete read framebuffer (required
        // detection, c3d.md's GL errors section); its remaining `None`
        // here means only "READ_BUFFER is NONE/an empty slot", unchanged
        // from before. The draw side's incompleteness follows the same
        // rule every other draw-shaped op does.
        let Some((src_w, src_h, src_tex, src_level, src_format, src_z)) =
            self.resolve_read_source(state)?
        else {
            return Ok(());
        };
        let Some((_, _, dests)) = self.resolve_blit_color_destinations(state)? else {
            return Err(RenderError::GlError(
                state::GlError::InvalidFramebufferOperation,
            ));
        };
        if dests.is_empty() {
            return Ok(());
        }

        let src_samples = src_tex.sample_count();
        let sx = src_x0.min(src_x1).clamp(0, src_w as i32) as u32;
        let sy = src_y0.min(src_y1).clamp(0, src_h as i32) as u32;
        let sw = (src_x0.max(src_x1).clamp(0, src_w as i32) as u32).saturating_sub(sx);
        let sh = (src_y0.max(src_y1).clamp(0, src_h as i32) as u32).saturating_sub(sy);
        let flip_x = (src_x1 >= src_x0) != (dst_x1 >= dst_x0);
        let flip_y = (src_y1 >= src_y0) != (dst_y1 >= dst_y0);

        for (dst_tex, dst_view) in &dests {
            let dw = dst_tex.size().width;
            let dh = dst_tex.size().height;
            let dx = dst_x0.min(dst_x1).clamp(0, dw as i32) as u32;
            let dy = dst_y0.min(dst_y1).clamp(0, dh as i32) as u32;
            let dst_w = (dst_x0.max(dst_x1).clamp(0, dw as i32) as u32).saturating_sub(dx);
            let dst_h = (dst_y0.max(dst_y1).clamp(0, dh as i32) as u32).saturating_sub(dy);
            if sw == 0 || sh == 0 || dst_w == 0 || dst_h == 0 {
                continue;
            }
            if src_samples > 1 {
                if dst_tex.sample_count() == src_samples {
                    self.copy_texture_region(
                        &src_tex, src_level, sx, sy, src_z, dst_tex, 0, dx, dy, sw, sh,
                    );
                } else {
                    // Dispatch-time validation already guarantees this is
                    // the exact same-size, unflipped case a hardware
                    // resolve needs -- see this function's doc comment.
                    self.resolve_multisample_color(&src_tex, dst_view);
                }
            } else {
                self.cpu_blit_color(
                    &src_tex, src_format, src_level, src_z, sx, sy, sw, sh, dst_tex, dx, dy,
                    dst_w, dst_h, flip_x, flip_y, filter,
                )?;
            }
        }
        Ok(())
    }

    /// `BLIT_FRAMEBUFFER`'s colour-copy destination(s): one `(Texture,
    /// View)` pair per colour attachment the bound draw framebuffer's
    /// `DRAW_BUFFERS` currently names (the single draw surface, for the
    /// default framebuffer) -- renderbuffer/surface-backed only. A
    /// texture or cube-face colour attachment as a blit destination is
    /// out of scope for this draft (`Err(Unimplemented)`) -- unlike a
    /// cube-face *source*, which [`Self::resolve_read_source`] does
    /// support. `Ok(None)` for an incomplete bound draw
    /// framebuffer; an empty `Vec` (not `None`) when there is simply
    /// nowhere to write (every `DRAW_BUFFERS` slot `NONE`).
    fn resolve_blit_color_destinations(
        &mut self,
        state: &State,
    ) -> Result<BlitColorDestinations, RenderError> {
        let fb_id = state.draw_framebuffer();
        if fb_id == 0 {
            let surf_id = state.draw_surface();
            let def = *state
                .surface(surf_id)
                .ok_or(RenderError::UnknownObject("surface", surf_id))?;
            let gpu =
                self.ensure_surface(Namespace::Private(state.context_index()), surf_id, &def)?;
            return Ok(Some((
                def.width,
                def.height,
                vec![(gpu.color.clone(), gpu.color_view.clone())],
            )));
        }
        if state.framebuffer_status(state::FramebufferTarget::Draw)
            != state::GL_FRAMEBUFFER_COMPLETE
        {
            return Ok(None);
        }
        let fb = state
            .framebuffer(fb_id)
            .expect("FRAMEBUFFER_COMPLETE implies the framebuffer exists")
            .clone();
        let mut width = 0;
        let mut height = 0;
        let mut resolved: Vec<Option<(u32, u32, wgpu::Texture, wgpu::TextureView)>> =
            Vec::with_capacity(fb.colors.len());
        for color in &fb.colors {
            resolved.push(match color {
                Some(attachment) => {
                    let (w, h, tex, view) =
                        self.resolve_color_attachment_texture(state, *attachment)?;
                    width = w;
                    height = h;
                    Some((w, h, tex, view))
                }
                None => None,
            });
        }
        let mut out = Vec::new();
        for slot in &fb.draw_buffers {
            let Some(idx) = slot else { continue };
            if let Some(Some((_, _, tex, view))) = resolved.get(*idx) {
                out.push((tex.clone(), view.clone()));
            }
        }
        Ok(Some((width, height, out)))
    }

    /// [`Self::resolve_color_attachment`], but also returning the
    /// underlying `wgpu::Texture` -- [`Self::resolve_blit_color_destinations`]
    /// needs both the view (a hardware resolve's `resolve_target`) and
    /// the texture itself (`copy_texture_to_texture`'s destination,
    /// which `wgpu` addresses by texture, not view).
    fn resolve_color_attachment_texture(
        &mut self,
        state: &State,
        attachment: state::FramebufferAttachment,
    ) -> Result<(u32, u32, wgpu::Texture, wgpu::TextureView), RenderError> {
        match attachment {
            state::FramebufferAttachment::Renderbuffer(rb_id) => {
                let Some(state::RenderbufferStorage::Color {
                    width,
                    height,
                    samples,
                    ..
                }) = state.renderbuffer(rb_id).and_then(|r| r.storage)
                else {
                    unreachable!("FRAMEBUFFER_COMPLETE already checked the colour storage kind");
                };
                let view = self.ensure_renderbuffer_color(
                    state.namespace(),
                    rb_id,
                    width,
                    height,
                    samples,
                );
                let tex = self
                    .renderbuffers
                    .get(&(state.namespace(), rb_id))
                    .expect("just ensured")
                    .0
                    .clone();
                Ok((width, height, tex, view))
            }
            // Mirrors `resolve_color_attachment`'s identical arms below
            // (the draw path's own render-to-texture lookup) -- a
            // texture-backed colour attachment is just as valid a
            // BLIT_FRAMEBUFFER source or destination as a renderbuffer
            // one (spec draws no distinction; `FRAMEBUFFER_ATTACH_TEXTURE`/
            // `FRAMEBUFFER_ATTACH_RENDERBUFFER` are two ways to populate
            // the same colour attachment point). Previously
            // `Unimplemented` here while the draw path already supported
            // it -- a real gap, not a deliberate restriction: nothing in
            // the spec or this file's own blit validation singles out a
            // texture destination, and MSAA-resolve-into-a-sampled-texture
            // is an entirely ordinary GLES2 usage pattern.
            state::FramebufferAttachment::Texture { id, level } => {
                let tex = self
                    .textures
                    .get(&(state.namespace(), id))
                    .ok_or(RenderError::UnknownObject("texture", id))?;
                let width = mip_extent(tex.width, level);
                let height = mip_extent(tex.height, level);
                let view = tex.texture.create_view(&wgpu::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                });
                let texture = tex.texture.clone();
                Ok((width, height, texture, view))
            }
            state::FramebufferAttachment::TextureFace { id, face, level } => {
                let tex = self
                    .textures
                    .get(&(state.namespace(), id))
                    .ok_or(RenderError::UnknownObject("texture", id))?;
                let width = mip_extent(tex.width, level);
                let height = mip_extent(tex.height, level);
                // One face, one level, as a plain `D2` slice -- same
                // convention as `resolve_color_attachment`'s identical
                // arm: a render/copy attachment targets a single 2D
                // surface regardless of the texture object's own `Cube`
                // sampling view.
                let view = tex.texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: face,
                    array_layer_count: Some(1),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                });
                let texture = tex.texture.clone();
                Ok((width, height, texture, view))
            }
        }
    }

    /// A same-size, same-sample-count region copy -- `wgpu`'s own
    /// `copy_texture_to_texture`, used for a plain renderbuffer-to-
    /// renderbuffer colour copy sharing one multisample count (including
    /// the non-multisample case elsewhere, where `src_samples <= 1`
    /// instead goes through [`Self::cpu_blit_color`] for its scale/flip
    /// ability -- this helper is multisample-to-multisample's own path,
    /// where scale/flip are already forbidden by dispatch-time
    /// validation).
    #[allow(clippy::too_many_arguments)]
    fn copy_texture_region(
        &mut self,
        src: &wgpu::Texture,
        src_level: u32,
        sx: u32,
        sy: u32,
        src_z: u32,
        dst: &wgpu::Texture,
        dst_level: u32,
        dx: u32,
        dy: u32,
        w: u32,
        h: u32,
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("c3d blit same-sample copy"),
            });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: src,
                mip_level: src_level,
                origin: wgpu::Origin3d {
                    x: sx,
                    y: sy,
                    z: src_z,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: dst,
                mip_level: dst_level,
                origin: wgpu::Origin3d { x: dx, y: dy, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
    }

    /// `BLIT_FRAMEBUFFER`'s multisample-resolve path: an empty render
    /// pass (`LoadOp::Load`, no draw calls) naming `dst` as the colour
    /// attachment's `resolve_target` -- `wgpu` performs the hardware
    /// resolve at pass end regardless of whether anything was drawn in
    /// it, which is exactly the "resolve an already-rendered multisample
    /// texture, not a fresh draw" shape `BLIT_FRAMEBUFFER` needs. Always
    /// resolves the *entire* source/destination extent, not just the
    /// requested rectangle -- dispatch-time validation already requires
    /// the rectangle to be the same size and unflipped as the whole
    /// multisample source for this path to be reached at all, so in
    /// every case this function is actually called for, the two coincide
    /// with "the whole texture" in practice for this draft's test
    /// coverage; a sub-rect multisample resolve that leaves the rest of
    /// the destination's prior contents untouched is not implemented.
    fn resolve_multisample_color(&mut self, src: &wgpu::Texture, dst: &wgpu::TextureView) {
        let src_view = src.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("c3d msaa resolve"),
            });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("c3d msaa resolve pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &src_view,
                    depth_slice: None,
                    resolve_target: Some(dst),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        self.queue.submit(Some(encoder.finish()));
    }

    /// `BLIT_FRAMEBUFFER`'s non-multisample colour copy: the only path
    /// that can scale or flip, via a CPU round-trip -- read the source
    /// rectangle back as RGBA8, resample it in plain Rust (nearest or
    /// bilinear, `filter`), and `queue.write_texture` the result into the
    /// destination rectangle. `wgpu` has no single built-in op that
    /// scales *and* flips an arbitrary rectangle between two textures in
    /// one call; this mirrors the same CPU-round-trip strategy
    /// [`Self::generate_mips_for_face`] already uses for its own
    /// per-texel filtering, for the same reason.
    #[allow(clippy::too_many_arguments)]
    fn cpu_blit_color(
        &mut self,
        src: &wgpu::Texture,
        src_format: wgpu::TextureFormat,
        src_level: u32,
        src_z: u32,
        sx: u32,
        sy: u32,
        sw: u32,
        sh: u32,
        dst: &wgpu::Texture,
        dx: u32,
        dy: u32,
        dw: u32,
        dh: u32,
        flip_x: bool,
        flip_y: bool,
        filter: u32,
    ) -> Result<(), RenderError> {
        // `src_z` is the cube-face array layer when the blit source is a
        // `TextureFace` colour attachment (`resolve_read_source`), `0`
        // otherwise -- `copy_texture_rect_to_cpu_face` is just `copy_
        // texture_rect_to_cpu` with that layer named explicitly.
        // `copy_texture_rect_to_cpu_rgba8` additionally handles an
        // `Rgba16Float` source (G8's `RGBA16F` colour attachment),
        // quantizing it to `u8` RGBA8 exactly as `READ_PIXELS` does for
        // the same source format.
        let src_rgba = self.copy_texture_rect_to_cpu_rgba8(
            src, src_format, src_z, src_level, sx, sy, sw, sh,
        )?;
        let mut out = vec![0u8; (dw * dh * 4) as usize];
        let bilinear = filter == proto::BLIT_FILTER_LINEAR;
        for oy in 0..dh {
            // Sample position in source space, before the flip: a flip
            // just reverses which edge `0` maps to, so it's applied by
            // inverting the sampled axis coordinate, not by reversing
            // the output loop order (equivalent, but keeps the output
            // buffer's own row/column order the ordinary one `queue.
            // write_texture` expects).
            let v = (oy as f32 + 0.5) / dh as f32;
            let v = if flip_y { 1.0 - v } else { v };
            for ox in 0..dw {
                let u = (ox as f32 + 0.5) / dw as f32;
                let u = if flip_x { 1.0 - u } else { u };
                let out_idx = ((oy * dw + ox) * 4) as usize;
                if bilinear {
                    let fx = (u * sw as f32 - 0.5).max(0.0);
                    let fy = (v * sh as f32 - 0.5).max(0.0);
                    let x0 = fx.floor() as u32;
                    let y0 = fy.floor() as u32;
                    let x1 = (x0 + 1).min(sw.saturating_sub(1));
                    let y1 = (y0 + 1).min(sh.saturating_sub(1));
                    let tx = fx - x0 as f32;
                    let ty = fy - y0 as f32;
                    let texel = |x: u32, y: u32, c: usize| -> f32 {
                        src_rgba[((y.min(sh.saturating_sub(1)) * sw + x.min(sw.saturating_sub(1)))
                            * 4) as usize
                            + c] as f32
                    };
                    for c in 0..4 {
                        let top = texel(x0, y0, c) * (1.0 - tx) + texel(x1, y0, c) * tx;
                        let bot = texel(x0, y1, c) * (1.0 - tx) + texel(x1, y1, c) * tx;
                        out[out_idx + c] =
                            (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
                    }
                } else {
                    let sx_px = ((u * sw as f32) as u32).min(sw.saturating_sub(1));
                    let sy_px = ((v * sh as f32) as u32).min(sh.saturating_sub(1));
                    let src_idx = ((sy_px * sw + sx_px) * 4) as usize;
                    out[out_idx..out_idx + 4].copy_from_slice(&src_rgba[src_idx..src_idx + 4]);
                }
            }
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: dst,
                mip_level: 0,
                origin: wgpu::Origin3d { x: dx, y: dy, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &out,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(dw * 4),
                rows_per_image: Some(dh),
            },
            wgpu::Extent3d {
                width: dw,
                height: dh,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// `BLIT_FRAMEBUFFER`'s depth/stencil plane. Two mechanisms:
    ///
    /// - non-multisample source: a same-size `copy_texture_to_texture`
    ///   (no filter applies to depth/stencil, and dispatch-time
    ///   validation already requires same-size/unflipped whenever either
    ///   side is multisample, which a non-multisample source need not be,
    ///   but this draft doesn't implement a scaled/flipped depth/stencil
    ///   resample either -- silently skipped if the rect doesn't match).
    /// - multisample source: [`Self::resolve_multisample_depth`] forwards
    ///   sample index `0`'s *depth* value (GL's own "never averaged"
    ///   resolve rule) via a dedicated pass, writing only the depth
    ///   aspect (`stencil_ops: None` in the render pass -- the
    ///   destination's existing stencil content is left untouched).
    ///   Stencil cannot be forwarded this way (no WGSL fragment-shader
    ///   builtin writes a stencil value); dispatch-time validation
    ///   already rejects `STENCIL_BUFFER_BIT` against a multisample
    ///   source outright (`GL_INVALID_OPERATION`, whole call aborted), so
    ///   `mask`'s stencil bit is never actually set here when
    ///   `src_samples > 1` -- `depth_requested` is the only bit this
    ///   branch needs to check.
    #[allow(clippy::too_many_arguments)]
    fn blit_depth_stencil(
        &mut self,
        src_x0: i32,
        src_y0: i32,
        src_x1: i32,
        src_y1: i32,
        dst_x0: i32,
        dst_y0: i32,
        dst_x1: i32,
        dst_y1: i32,
        mask: u32,
        state: &State,
    ) -> Result<(), RenderError> {
        // Incompleteness is signalled as `Err` by these two (not folded
        // into the `None` below, which also covers the legitimate "this
        // framebuffer is complete but simply has no depth/stencil to
        // copy" case -- real GL silently drops the mask bit for a
        // buffer that doesn't exist, rather than erroring).
        let Some((src_w, src_h, src_tex, src_samples)) =
            self.resolve_depth_stencil_source(state)?
        else {
            return Ok(());
        };
        let Some((dst_w, dst_h, dst_tex, dst_samples)) =
            self.resolve_depth_stencil_destination(state)?
        else {
            return Ok(());
        };
        let same_rect =
            (src_x1 - src_x0) == (dst_x1 - dst_x0) && (src_y1 - src_y0) == (dst_y1 - dst_y0);
        if !same_rect {
            // A scaled/flipped depth/stencil blit is not implemented in
            // this draft; dispatch-time validation already requires
            // same-size/unflipped whenever either side is multisample,
            // so this is only reached for two non-multisample sides,
            // where a scale/flip is otherwise legal GL but unimplemented
            // here -- silently skipped.
            return Ok(());
        }
        let sx = src_x0.min(src_x1).clamp(0, src_w as i32) as u32;
        let sy = src_y0.min(src_y1).clamp(0, src_h as i32) as u32;
        let w = (src_x0.max(src_x1).clamp(0, src_w as i32) as u32).saturating_sub(sx);
        let h = (src_y0.max(src_y1).clamp(0, src_h as i32) as u32).saturating_sub(sy);
        let dx = dst_x0.min(dst_x1).clamp(0, dst_w as i32) as u32;
        let dy = dst_y0.min(dst_y1).clamp(0, dst_h as i32) as u32;
        if w == 0 || h == 0 {
            return Ok(());
        }
        if src_samples > 1 {
            if mask & proto::CLEAR_MASK_DEPTH != 0 {
                self.resolve_multisample_depth(&src_tex, &dst_tex)?;
            }
            return Ok(());
        }
        if dst_samples > 1 {
            // Dispatch-time validation already rejects a non-multisample
            // source into a multisample destination; reached only if
            // that invariant is ever violated -- defensively a no-op
            // rather than attempting an incorrect copy.
            return Ok(());
        }
        self.copy_texture_region(&src_tex, 0, sx, sy, 0, &dst_tex, 0, dx, dy, w, h);
        Ok(())
    }

    /// `BLIT_FRAMEBUFFER`'s multisample depth resolve: a full-screen-
    /// triangle pass over the *entire* destination texture (like
    /// [`Self::resolve_multisample_color`]'s native hardware resolve,
    /// this draft's multisample resolve paths cover the whole texture,
    /// not just the requested rectangle -- see that function's doc
    /// comment for why), forwarding sample index `0` of `src`'s depth
    /// aspect via [`DEPTH_RESOLVE_WGSL`]. `stencil_ops: None` leaves
    /// `dst`'s stencil content exactly as it was.
    fn resolve_multisample_depth(
        &mut self,
        src: &wgpu::Texture,
        dst: &wgpu::Texture,
    ) -> Result<(), RenderError> {
        let src_view = src.create_view(&wgpu::TextureViewDescriptor {
            aspect: wgpu::TextureAspect::DepthOnly,
            ..Default::default()
        });
        let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c3d depth-resolve bind group"),
            layout: &self.bind_group_layout_depth_resolve,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&src_view),
            }],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("c3d depth resolve"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("c3d depth resolve pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dst_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.depth_resolve_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// `BLIT_FRAMEBUFFER`'s depth/stencil source: the bound read
    /// framebuffer's `DEPTH_STENCIL_ATTACHMENT` renderbuffer, or the
    /// draw surface's own internal depth/stencil buffer when the default
    /// framebuffer is bound as read -- renderbuffer-only. **Deliberate
    /// G8 gap**: a `DEPTH`-format texture at `DEPTH_STENCIL_ATTACHMENT`
    /// (depth textures) falls through the `let Some(Renderbuffer(..))
    /// = ... else { return Ok(None) }` below exactly like "nothing
    /// attached" -- safe (`blit_depth_stencil` already treats `None` as
    /// "silently drop the mask bit, real GL's own rule for a buffer
    /// that doesn't exist"), but not actually correct: a depth texture
    /// attachment does exist, it simply isn't copied. Extending this
    /// to resolve a texture-backed depth attachment (mirroring
    /// `resolve_draw_target`'s own `FramebufferAttachment::Texture` arm)
    /// is real, undone work, deferred to keep G8's depth-texture scope
    /// bounded -- not attempted blind in the same pass that added
    /// render-target/sampling support. `Err(GlError(
    /// InvalidFramebufferOperation))` for an incomplete read framebuffer
    /// (required detection, c3d.md's GL errors section); `Ok(None)`,
    /// not an error, for a *complete* framebuffer that simply has no
    /// depth/stencil attached -- real GL silently drops a mask bit for
    /// a buffer that doesn't exist, rather than erroring.
    fn resolve_depth_stencil_source(
        &mut self,
        state: &State,
    ) -> Result<Option<(u32, u32, wgpu::Texture, u32)>, RenderError> {
        let fb_id = state.read_framebuffer();
        if fb_id == 0 {
            let surf_id = state.draw_surface();
            let def = *state
                .surface(surf_id)
                .ok_or(RenderError::UnknownObject("surface", surf_id))?;
            let gpu =
                self.ensure_surface(Namespace::Private(state.context_index()), surf_id, &def)?;
            return Ok(Some((def.width, def.height, gpu.depth.clone(), 0)));
        }
        if state.framebuffer_status(state::FramebufferTarget::Read)
            != state::GL_FRAMEBUFFER_COMPLETE
        {
            return Err(RenderError::GlError(
                state::GlError::InvalidFramebufferOperation,
            ));
        }
        let fb = state
            .framebuffer(fb_id)
            .expect("FRAMEBUFFER_COMPLETE implies the framebuffer exists");
        let Some(state::FramebufferAttachment::Renderbuffer(rb_id)) = fb.depth_stencil else {
            return Ok(None);
        };
        let Some(state::RenderbufferStorage::DepthStencil {
            width,
            height,
            samples,
        }) = state.renderbuffer(rb_id).and_then(|r| r.storage)
        else {
            return Ok(None);
        };
        self.ensure_renderbuffer_depth(state.namespace(), rb_id, width, height, samples);
        let tex = self
            .renderbuffer_depth
            .get(&(state.namespace(), rb_id))
            .expect("just ensured")
            .0
            .clone();
        Ok(Some((width, height, tex, samples)))
    }

    /// [`Self::resolve_depth_stencil_source`], for the bound **draw**
    /// framebuffer instead.
    fn resolve_depth_stencil_destination(
        &mut self,
        state: &State,
    ) -> Result<Option<(u32, u32, wgpu::Texture, u32)>, RenderError> {
        let fb_id = state.draw_framebuffer();
        if fb_id == 0 {
            let surf_id = state.draw_surface();
            let def = *state
                .surface(surf_id)
                .ok_or(RenderError::UnknownObject("surface", surf_id))?;
            let gpu =
                self.ensure_surface(Namespace::Private(state.context_index()), surf_id, &def)?;
            return Ok(Some((def.width, def.height, gpu.depth.clone(), 0)));
        }
        if state.framebuffer_status(state::FramebufferTarget::Draw)
            != state::GL_FRAMEBUFFER_COMPLETE
        {
            return Err(RenderError::GlError(
                state::GlError::InvalidFramebufferOperation,
            ));
        }
        let fb = state
            .framebuffer(fb_id)
            .expect("FRAMEBUFFER_COMPLETE implies the framebuffer exists");
        let Some(state::FramebufferAttachment::Renderbuffer(rb_id)) = fb.depth_stencil else {
            return Ok(None);
        };
        let Some(state::RenderbufferStorage::DepthStencil {
            width,
            height,
            samples,
        }) = state.renderbuffer(rb_id).and_then(|r| r.storage)
        else {
            return Ok(None);
        };
        self.ensure_renderbuffer_depth(state.namespace(), rb_id, width, height, samples);
        let tex = self
            .renderbuffer_depth
            .get(&(state.namespace(), rb_id))
            .expect("just ensured")
            .0
            .clone();
        Ok(Some((width, height, tex, samples)))
    }

    #[allow(clippy::too_many_arguments)]
    /// The active `SCISSOR` rect, clamped to the surface and to
    /// non-negative device coordinates, or `None` when `SCISSOR_TEST` is
    /// off or the rect is empty -- in either case nothing should be
    /// scissored, i.e. the caller draws (or clears) unrestricted. Shared
    /// by ordinary scissor-tested draws and [`Renderer::op_clear`]'s
    /// scissored-clear path, so the two can never clamp differently.
    fn clamped_scissor_rect(
        state: &State,
        width: u32,
        height: u32,
    ) -> Option<(u32, u32, u32, u32)> {
        let scissor = state.raster.scissor;
        if scissor.w == 0 || scissor.h == 0 || !state.is_enabled(state::Capability::ScissorTest) {
            return None;
        }
        let x = scissor.x.max(0) as u32;
        let y = scissor.y.max(0) as u32;
        let sw = scissor.w.min(width.saturating_sub(x));
        let sh = scissor.h.min(height.saturating_sub(y));
        (sw > 0 && sh > 0).then_some((x, y, sw, sh))
    }

    /// `BLEND_COLOR`'s current value (spec draft 0.19, opcode `0x021E`)
    /// as `wgpu::Color`, for `RenderPass::set_blend_constant` -- draw-time
    /// state, same shape as `stencil_ref`'s `set_stencil_reference` right
    /// next to every call site below, since `wgpu` lets the blend
    /// constant change without rebuilding the pipeline, same as the
    /// stencil reference.
    fn blend_constant(state: &State) -> wgpu::Color {
        let [r, g, b, a] = state.raster.blend_color;
        wgpu::Color {
            r: r as f64,
            g: g as f64,
            b: b as f64,
            a: a as f64,
        }
    }

    /// `VIEWPORT`/`DEPTH_RANGE` for a programmable draw (spec commit
    /// `a5f8f04`: both are reachable under `CAP_PROGRAMMABLE` now, not
    /// just `CAP_TRANSFORM`). Unlike the fixed-function GL-space path
    /// (`op_draw_gl`'s `to_gpu` closure), which bakes the viewport/depth-
    /// range remap into each vertex's position on the CPU specifically so
    /// it never has to call `set_viewport` (see that function's doc
    /// comment), a programmable draw's `gl_Position` is computed by
    /// compiled GLSL running on the GPU -- there is no CPU-side vertex
    /// position to rewrite, so this is the one draw path that actually
    /// needs `wgpu`'s own hardware viewport state. `wgpu::RenderPass::
    /// set_viewport`'s `x, y, width, height` are already origin-top-left
    /// (`wgpu`'s own convention), matching this spec's `VIEWPORT` exactly
    /// with no flip needed. Returns `None` (caller skips the call,
    /// leaving `wgpu`'s own full-target/`[0,1]` default) only for a
    /// degenerate zero-area viewport after clamping -- `set_viewport`
    /// itself rejects a zero width/height.
    fn clamped_viewport_for_programmable_draw(
        state: &State,
        width: u32,
        height: u32,
    ) -> Option<(f32, f32, f32, f32, f32, f32)> {
        let vp = state.raster.viewport;
        let (near, far) = state.raster.depth_range;
        let x = vp.x.max(0) as u32;
        let y = vp.y.max(0) as u32;
        let w = vp.w.min(width.saturating_sub(x));
        let h = vp.h.min(height.saturating_sub(y));
        (w > 0 && h > 0).then_some((
            x as f32,
            y as f32,
            w as f32,
            h as f32,
            near.clamp(0.0, 1.0),
            far.clamp(0.0, 1.0),
        ))
    }

    /// `DRAW_INLINE_WIN`: parses `bytes` per `format` into a `Vec<WinVertex>`
    /// and hands it to [`Self::op_draw_win`], the shared post-parse
    /// pipeline `DRAW_ARRAYS_WIN`/`DRAW_ELEMENTS_WIN` also use.
    fn op_draw_inline_win(
        &mut self,
        prim: PrimitiveType,
        format: VertexFormat,
        count: u32,
        bytes: &[u8],
        state: &State,
    ) -> Result<(), RenderError> {
        let verts = parse_window_vertices(bytes, format, count, &state.current)?;
        self.op_draw_win(prim, format, verts, state)
    }

    /// `DRAW_ARRAYS_WIN`: fetches `count` vertices from `descriptors`'s
    /// array data (see [`parse_array_window_vertices`]) and hands them to
    /// the same [`Self::op_draw_win`] pipeline `DRAW_INLINE_WIN` uses.
    fn op_draw_arrays_win(
        &mut self,
        prim: PrimitiveType,
        format: VertexFormat,
        count: u32,
        descriptors: &[u8],
        state: &State,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let verts = parse_array_window_vertices(format, count, descriptors, &state.current, mem)?;
        self.op_draw_win(prim, format, verts, state)
    }

    /// `DRAW_ELEMENTS_WIN`: fetches `count` indexed vertices (see
    /// [`parse_elements_window_vertices`]) and hands them to the same
    /// [`Self::op_draw_win`] pipeline `DRAW_INLINE_WIN` uses.
    #[allow(clippy::too_many_arguments)]
    fn op_draw_elements_win(
        &mut self,
        prim: PrimitiveType,
        format: VertexFormat,
        count: u32,
        index_type: u32,
        index_ref: Ref,
        descriptors: &[u8],
        state: &State,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let verts = parse_elements_window_vertices(
            format,
            count,
            index_type,
            index_ref,
            descriptors,
            &state.current,
            mem,
        )?;
        self.op_draw_win(prim, format, verts, state)
    }

    /// The post-parse draw pipeline shared by `DRAW_INLINE_WIN`,
    /// `DRAW_ARRAYS_WIN` and `DRAW_ELEMENTS_WIN` -- everything from
    /// triangulation/primitive assembly onward, identical regardless of
    /// where `verts` came from.
    fn op_draw_win(
        &mut self,
        prim: PrimitiveType,
        format: VertexFormat,
        verts: Vec<WinVertex>,
        state: &State,
    ) -> Result<(), RenderError> {
        let id = state.draw_surface();
        let def = *state
            .surface(id)
            .ok_or(RenderError::UnknownObject("surface", id))?;

        let (topology, order) = primitive_index_order(prim, verts.len())?;
        if order.is_empty() {
            return Ok(());
        }

        let (w, h) = (def.width as f32, def.height as f32);
        // Fog distance is a format-wide decision, not a per-vertex one
        // (the format bits are the same for every vertex in a draw): the
        // spec's window-space rule is "FOGCOORD if present, else derived
        // from rhw" -- CURRENT_FOGCOORD's own "omitted takes the current
        // value" fallback (already resolved into `v.fogcoord` by
        // `parse_window_vertices`) only actually applies to fog distance
        // when the format DOES carry FOGCOORD (an omitted vertex within
        // such a draw still gets `current.fogcoord`, per that rule); an
        // entirely FOGCOORD-less draw ignores it altogether and always
        // derives distance from `1 / rhw` instead.
        let has_fogcoord = format.has(VertexFormat::FOGCOORD);
        let to_gpu = |v: &WinVertex| -> GpuVertex {
            let rhw = if v.pos[3].abs() < 1e-8 { 1.0 } else { v.pos[3] };
            let clip_w = 1.0 / rhw;
            let ndc_x = (v.pos[0] / w) * 2.0 - 1.0;
            let ndc_y = 1.0 - (v.pos[1] / h) * 2.0;
            let ndc_z = v.pos[2];
            // `TEX_ENV(TEXCOORD_SPACE, TEXEL)` applies "in both tiers"
            // per the spec -- a window-space draw has no texgen/texture-
            // matrix stage to place this before, so it's the only
            // per-unit texcoord transform this path needs at all.
            let texcoord0 = apply_texcoord_space(state, 0, v.texcoord0);
            let texcoord1 = apply_texcoord_space(state, 1, v.texcoord1);
            GpuVertex {
                clip_pos: [ndc_x * clip_w, ndc_y * clip_w, ndc_z * clip_w, clip_w],
                color: v.color,
                texcoord0,
                fog_distance: if has_fogcoord { v.fogcoord } else { clip_w },
                texcoord1,
                // User clip planes don't apply to a window-space draw --
                // see `GpuVertex::clip_dist0`'s doc comment.
                clip_dist0: [0.0; 4],
                clip_dist1: [0.0; 2],
            }
        };

        let mut vbuf: Vec<GpuVertex> = Vec::with_capacity(order.len());
        for idx in order {
            let Some(v) = verts.get(idx) else {
                return Err(RenderError::ShortPayload("primitive vertex index"));
            };
            vbuf.push(to_gpu(v));
        }

        self.submit_draw(state, id, def, topology, vbuf, true)
    }

    /// The GL-space (object-space, `CAP_TRANSFORM`) counterpart of
    /// [`Self::op_draw_inline_win`]. Each vertex's `(x, y, z, w)`
    /// object-space position is transformed by `modelview` then
    /// `projection` (`docs/internals/c3d.md`: "follow the OpenGL 1.1
    /// specification's fixed-function pipeline exactly, including the
    /// `[-1, 1]` clip-space depth range mapped through `DEPTH_RANGE`"),
    /// then mapped through `VIEWPORT` and `DEPTH_RANGE` -- both
    /// spec-mandated transform-tier steps a window-space draw skips
    /// entirely (window-space vertices already carry final surface
    /// pixels and `[0, 1]` depth, and deliberately ignore `VIEWPORT`,
    /// per the module doc comment). Unlike the window-space path,
    /// colour is not just passed through: texgen and lighting
    /// (`apply_lighting`) both apply here, since both are meaningful
    /// only for a vertex that is still in object/eye space when this
    /// code runs.
    ///
    /// Parses `bytes` per `format` into a `Vec<GlVertex>` and hands it to
    /// [`Self::op_draw_gl`], the shared post-parse pipeline `DRAW_ARRAYS`/
    /// `DRAW_ELEMENTS` (GL-space) also use -- mirroring
    /// [`Self::op_draw_inline_win`]'s own parse-wrapper/shared-tail split.
    fn op_draw_inline_gl(
        &mut self,
        prim: PrimitiveType,
        format: VertexFormat,
        count: u32,
        bytes: &[u8],
        state: &State,
    ) -> Result<(), RenderError> {
        let verts = parse_gl_vertices(bytes, format, count, &state.current)?;
        self.op_draw_gl(prim, format, verts, state)
    }

    /// `DRAW_ARRAYS` (GL-space): fetches `count` GL-space vertices from
    /// `descriptors`'s array data (see [`parse_array_gl_vertices`]) and
    /// hands them to the same [`Self::op_draw_gl`] pipeline `DRAW_INLINE`
    /// uses.
    fn op_draw_arrays_gl(
        &mut self,
        prim: PrimitiveType,
        format: VertexFormat,
        count: u32,
        descriptors: &[u8],
        state: &State,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let verts = parse_array_gl_vertices(format, count, descriptors, &state.current, mem)?;
        self.op_draw_gl(prim, format, verts, state)
    }

    /// `DRAW_ELEMENTS` (GL-space): fetches `count` indexed GL-space
    /// vertices (see [`parse_elements_gl_vertices`]) and hands them to the
    /// same [`Self::op_draw_gl`] pipeline `DRAW_INLINE` uses.
    #[allow(clippy::too_many_arguments)]
    fn op_draw_elements_gl(
        &mut self,
        prim: PrimitiveType,
        format: VertexFormat,
        count: u32,
        index_type: u32,
        index_ref: Ref,
        descriptors: &[u8],
        state: &State,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let verts = parse_elements_gl_vertices(
            format,
            count,
            index_type,
            index_ref,
            descriptors,
            &state.current,
            mem,
        )?;
        self.op_draw_gl(prim, format, verts, state)
    }

    /// The post-parse draw pipeline shared by `DRAW_INLINE`, `DRAW_ARRAYS`
    /// and `DRAW_ELEMENTS` (all GL-space) -- everything from matrix
    /// transform onward, identical regardless of where `verts` came from.
    /// This is [`Self::op_draw_inline_gl`]'s pre-refactor body, moved here
    /// verbatim (no logic changes) so the shared tail is byte-identical to
    /// what it replaced.
    fn op_draw_gl(
        &mut self,
        prim: PrimitiveType,
        format: VertexFormat,
        verts: Vec<GlVertex>,
        state: &State,
    ) -> Result<(), RenderError> {
        let id = state.draw_surface();
        let def = *state
            .surface(id)
            .ok_or(RenderError::UnknownObject("surface", id))?;

        let (topology, order) = primitive_index_order(prim, verts.len())?;
        if order.is_empty() {
            return Ok(());
        }

        // `top_matrix` always returns `Some` for `Modelview`/`Projection`
        // (only a `Texture` stack past `MAX_TEXTURES` can be `None`; see
        // `state.rs`'s `stack`), but the fallback keeps this total rather
        // than relying on that invariant never changing.
        let modelview = state
            .top_matrix(MatrixMode::Modelview)
            .unwrap_or_else(Mat4::identity);
        let projection = state
            .top_matrix(MatrixMode::Projection)
            .unwrap_or_else(Mat4::identity);
        // `VIEWPORT`/`DEPTH_RANGE`: both transform-tier-only raster state
        // (`docs/internals/c3d.md`'s raster-state table), origin top-left
        // like every other rectangle this spec defines (`state.rs`'s
        // `Rect` doc comment). A window-space draw skips this whole step
        // (see the module doc comment: "window-space draws ignore
        // [VIEWPORT], per the spec"); `set_draw_surface` resets it to the
        // full surface, so an untouched viewport still covers everything.
        let vp = state.raster.viewport;
        let (near, far) = state.raster.depth_range;
        let (w, h) = (def.width as f32, def.height as f32);

        // Per-unit texture matrices, hoisted out of the per-vertex loop
        // (per-draw constants). `None` doubles as "identity, skip the
        // multiply entirely" so the overwhelmingly common untransformed
        // case stays byte-identical to the pre-texture-matrix path.
        let tex_matrix = |unit: usize| -> Option<Mat4> {
            state
                .texture_matrix(unit)
                .filter(|m| m.0 != Mat4::identity().0)
        };
        let (tex_matrix0, tex_matrix1) = (tex_matrix(0), tex_matrix(1));

        // Fog distance: the spec's "`FOGCOORD` if present, else derived
        // from `rhw`" rule is stated only for the window-space vertex
        // format, which has no `w` in the GL-space sense at all. For a
        // GL-space vertex without `FOGCOORD`, this falls back to GL 1.1's
        // own fixed-function default fog coordinate: the eye-space
        // distance `-eye.z` (positive in front of the viewer), computed
        // from the modelview-only transform before projection.
        let has_fogcoord = format.has(VertexFormat::FOGCOORD);
        // GL 1.1's normal transform is the inverse-transpose of the
        // modelview's upper 3x3, not the modelview itself (see
        // `Mat4::transform_normal3`'s doc comment) -- computed once per
        // draw call, not per vertex, since the modelview is fixed for the
        // whole call. A singular modelview falls back to the identity,
        // same fallback `Mat4::inverse` and `eye_transform` already use
        // elsewhere in this pipeline.
        let normal_matrix = modelview.inverse().unwrap_or_else(Mat4::identity);
        let to_gpu = |v: &GlVertex| -> GpuVertex {
            let eye = modelview.transform_point(v.pos);
            let clip = projection.transform_point(eye);
            // A vertex behind the eye at exactly `w == 0` is GL-undefined
            // (it doesn't correspond to any real point, and the wire
            // format legally allows an explicit `w = 0`); guarded the
            // same way the window-space path guards a zero `rhw` --
            // `safe_w`, not the raw `clip[3]`, is used for *every* use of
            // `w` below, including the one written into `clip_pos.w`
            // itself. (An earlier version of this guard only protected
            // the `ndc_x`/`ndc_y` division here and left the unguarded
            // `clip_w` in `clip_pos.w`/`depth_clip_z`, which still let
            // wgpu's own GPU-side perspective divide hit a real `0.0`
            // there -- `0/0 = NaN`. `draw_inline_survives_a_zero_clip_w`
            // pins this down.)
            let safe_w = if clip[3].abs() < 1e-8 { 1e-8 } else { clip[3] };
            let ndc_x = clip[0] / safe_w;
            let ndc_y = clip[1] / safe_w;

            // GL's viewport transform (origin top-left in this device's
            // window space, unlike native GL's bottom-left -- see this
            // function's doc comment) maps NDC into the `VIEWPORT` sub-
            // rectangle of the surface; wgpu's own implicit viewport
            // always covers the *whole* surface (nothing here ever calls
            // `set_viewport`, matching the window-space path), so that
            // sub-rectangle mapping is folded into a second remap back to
            // "as if the whole surface were the viewport" -- the same NDC
            // convention `op_draw_inline_win` produces from raw pixels.
            let device_x = vp.x as f32 + (ndc_x * 0.5 + 0.5) * vp.w as f32;
            let device_y = vp.y as f32 + (1.0 - (ndc_y * 0.5 + 0.5)) * vp.h as f32;
            let final_ndc_x = (device_x / w) * 2.0 - 1.0;
            let final_ndc_y = 1.0 - (device_y / h) * 2.0;

            // `DEPTH_RANGE`: GL maps clip-space `z` (after divide, in
            // `[-1, 1]`) to `[near, far]`. `gl_clip_z_to_wgpu` already
            // computes the `near = 0, far = 1` case
            // (`(clip_z_gl + clip_w) / 2`, i.e. `clip_w * (ndc_z + 1) /
            // 2`); scaling that by `(far - near)` and adding `near *
            // clip_w` generalises it to an arbitrary `DEPTH_RANGE` while
            // keeping the same undivided-clip-space convention
            // `clip_pos.z` needs (the fixture this helper was written and
            // unit-tested for -- see the module doc comment's "two
            // traps").
            let depth_clip_z = near * safe_w + (far - near) * gl_clip_z_to_wgpu(clip[2], safe_w);

            // Texgen (`TEXGEN`/`TEXGEN_PLANE`, `TEXTURE_GEN_S`/`_T`):
            // per-unit, per-coordinate, replacing the vertex-supplied (or
            // `CURRENT_TEXCOORD`-defaulted) `s`/`t` component-by-component
            // -- `apply_texgen` is a no-op when neither cap is enabled for
            // a unit, which every window-space-style draw (no `TEXGEN`
            // ever set) hits. The eye-space normal needs the modelview's
            // inverse-transpose, not the modelview itself -- see
            // `normal_matrix`'s own comment above.
            let eye_normal = normal_matrix.transform_normal3(v.normal);
            let gen_s0 = state
                .enables
                .texture_gen_s
                .first()
                .copied()
                .unwrap_or(false);
            let gen_t0 = state
                .enables
                .texture_gen_t
                .first()
                .copied()
                .unwrap_or(false);
            // `TEX_ENV(TEXCOORD_SPACE, TEXEL)`: scales the vertex-
            // supplied coordinate into the `0..1` span every later
            // stage expects, *before* texgen gets a chance to replace
            // it -- texgen's own output is already normalised (eye-
            // linear/sphere-map), so only the raw input is in question.
            let raw_texcoord0 = apply_texcoord_space(state, 0, v.texcoord0);
            let raw_texcoord1 = apply_texcoord_space(state, 1, v.texcoord1);
            let texcoord0 = match state.texgen.first() {
                Some(tg) => apply_texgen(raw_texcoord0, gen_s0, gen_t0, tg, v.pos, eye, eye_normal),
                None => raw_texcoord0,
            };
            let gen_s1 = state.enables.texture_gen_s.get(1).copied().unwrap_or(false);
            let gen_t1 = state.enables.texture_gen_t.get(1).copied().unwrap_or(false);
            let texcoord1 = match state.texgen.get(1) {
                Some(tg) => apply_texgen(raw_texcoord1, gen_s1, gen_t1, tg, v.pos, eye, eye_normal),
                None => raw_texcoord1,
            };
            // The per-unit texture matrix applies AFTER texgen, per GL
            // 1.1's pipeline order -- see `apply_texture_matrix`.
            let texcoord0 = match &tex_matrix0 {
                Some(m) => apply_texture_matrix(m, texcoord0),
                None => texcoord0,
            };
            let texcoord1 = match &tex_matrix1 {
                Some(m) => apply_texture_matrix(m, texcoord1),
                None => texcoord1,
            };

            // `CLIP_PLANE0..5`: each enabled plane's eye-space equation
            // (`state.clip_planes`'s entries are already eye-space --
            // transformed at `CLIP_PLANE` dispatch time, see
            // `State::set_clip_plane`) evaluated at this vertex's own
            // eye-space position, the same linear quantity hardware
            // `gl_ClipDistance` interpolates. Computed unconditionally
            // (cheap dot products) for every slot up to 6 regardless of
            // which are actually enabled -- `fragment_shader_source`
            // only emits a `discard` check for the ones `PipelineKey::
            // clip_planes` marks active, so an unused slot's value is
            // simply never read.
            let clip_dist = |i: usize| -> f32 {
                let Some(&[a, b, c, d]) = state.clip_planes.0.get(i) else {
                    return 0.0;
                };
                a * eye[0] + b * eye[1] + c * eye[2] + d
            };
            GpuVertex {
                clip_pos: [
                    final_ndc_x * safe_w,
                    final_ndc_y * safe_w,
                    depth_clip_z,
                    safe_w,
                ],
                color: apply_lighting(state, [eye[0], eye[1], eye[2]], eye_normal, v.color),
                texcoord0,
                fog_distance: if has_fogcoord { v.fogcoord } else { -eye[2] },
                texcoord1,
                clip_dist0: [clip_dist(0), clip_dist(1), clip_dist(2), clip_dist(3)],
                clip_dist1: [clip_dist(4), clip_dist(5)],
            }
        };

        let mut vbuf: Vec<GpuVertex> = Vec::with_capacity(order.len());
        for idx in order {
            let Some(v) = verts.get(idx) else {
                return Err(RenderError::ShortPayload("primitive vertex index"));
            };
            vbuf.push(to_gpu(v));
        }

        self.submit_draw(state, id, def, topology, vbuf, false)
    }

    /// The shared tail of [`Self::op_draw_inline_win`]/
    /// [`Self::op_draw_inline_gl`]: given an already fully-transformed
    /// [`GpuVertex`] list (in the primitive's [`primitive_index_order`]),
    /// builds/looks up the pipeline, binds the texture (if any), and
    /// submits the draw. Neither caller's vertex-transform math belongs
    /// here -- this only knows about the GPU-side shape both draw kinds
    /// converge on.
    fn submit_draw(
        &mut self,
        state: &State,
        id: u32,
        def: Surface,
        topology: PrimTopologyKey,
        vbuf: Vec<GpuVertex>,
        window_space: bool,
    ) -> Result<(), RenderError> {
        // The fixed-function tier has no cube texcoord source, so a unit
        // bound to a cube-map texture samples undefined colour, not an
        // error (`c3d-cmd-textures`'s "Textures" intro) -- treated here,
        // like an unset texture, as simply not bound for this draw's
        // pipeline-key/bind-group purposes.
        let unit0 = state.texture_units.first();
        let bound_tex0 = unit0.map(|u| u.bound_texture).unwrap_or(0);
        let unit0_bound = bound_tex0 != 0 && self.is_flat_texture(state, bound_tex0);
        let unit0_active =
            unit0_bound && state.enables.texture_2d.first().copied().unwrap_or(false);
        let unit1 = state.texture_units.get(1);
        let bound_tex1 = unit1.map(|u| u.bound_texture).unwrap_or(0);
        let unit1_bound = bound_tex1 != 0 && self.is_flat_texture(state, bound_tex1);
        let unit1_active = unit1_bound && state.enables.texture_2d.get(1).copied().unwrap_or(false);
        // The primary texturing stage: unit 0 when active, else unit 1
        // standing in alone -- see `pipeline_key_from_state`'s doc
        // comment. Only meaningful when `key.textured` (computed from
        // exactly this pair below), same as `bound_tex0`/`bound_tex1`
        // were before multitexture existed.
        let primary_bound_tex = if unit0_active { bound_tex0 } else { bound_tex1 };
        let surface_format = INTERNAL_COLOR_FORMAT;
        let key = self.pipeline_key_from_state(
            state,
            unit0_active,
            unit1_active,
            surface_format,
            topology,
            window_space,
        );

        if topology == PrimTopologyKey::Triangles && key.cull == Some(FaceKey::FrontAndBack) {
            return Ok(()); // culls every triangle: nothing to draw
        }

        let (color_view, depth_view) = {
            let gpu = self.ensure_surface(Namespace::Private(state.context_index()), id, &def)?;
            (gpu.color_view.clone(), gpu.depth_view.clone())
        };

        let vertex_bytes = gpu_vertices_to_bytes(&vbuf);
        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("c3d vertex buffer"),
                contents: &vertex_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            });

        // Ensure the pipeline and (if textured) sampler exist first --
        // `pipeline_for`/`sampler` need `&mut self` to build-and-cache --
        // then look both back up immutably afterwards: the bind group and
        // render pass only need shared borrows of `self.device`/the
        // caches, and doing every mutable ensure up front (rather than
        // interleaving) keeps that split straightforward for the borrow
        // checker.
        let sampler_key = if key.textured {
            let obj = state.texture(primary_bound_tex);
            let (ws, wt, min, aniso) = obj
                .map(|t| (t.wrap_s, t.wrap_t, t.min_filter, t.max_anisotropy))
                .unwrap_or((TexWrap::Repeat, TexWrap::Repeat, TexFilter::Linear, 1.0));
            let k: SamplerKey = (
                tex_wrap_to_address_mode(ws),
                tex_wrap_to_address_mode(wt),
                tex_filter_to_wgpu(min),
                tex_filter_mipmap_mode(min),
                aniso.round() as u16,
            );
            self.sampler(k.0, k.1, k.2, k.3, k.4);
            Some(k)
        } else {
            None
        };
        // The second stage is always unit 1's own texture object (and
        // therefore its own wrap/filter params) -- `textured1` is only
        // ever set alongside both units active, with unit 0 as the
        // primary stage (see `pipeline_key_from_state`'s doc comment).
        let sampler_key1 = if key.textured1 {
            let obj = state.texture(bound_tex1);
            let (ws, wt, min, aniso) = obj
                .map(|t| (t.wrap_s, t.wrap_t, t.min_filter, t.max_anisotropy))
                .unwrap_or((TexWrap::Repeat, TexWrap::Repeat, TexFilter::Linear, 1.0));
            let k: SamplerKey = (
                tex_wrap_to_address_mode(ws),
                tex_wrap_to_address_mode(wt),
                tex_filter_to_wgpu(min),
                tex_filter_mipmap_mode(min),
                aniso.round() as u16,
            );
            self.sampler(k.0, k.1, k.2, k.3, k.4);
            Some(k)
        } else {
            None
        };
        self.pipeline_for(&key);
        let pipeline = self.pipelines.get(&key).expect("just ensured");

        let bind_group = if key.textured1 {
            // `textured1` only ever holds when unit 0 is active (it's the
            // primary stage in that combination -- see
            // `pipeline_key_from_state`'s doc comment), so `bound_tex0` is
            // exactly `primary_bound_tex` here.
            let tex = &self.textures[&(state.namespace(), bound_tex0)];
            let sampler = self
                .sampler_cache
                .get(&sampler_key.expect("textured implies a sampler key"))
                .expect("just ensured");
            let tex1 = &self.textures[&(state.namespace(), bound_tex1)];
            let sampler1 = self
                .sampler_cache
                .get(&sampler_key1.expect("textured1 implies a sampler key"))
                .expect("just ensured");
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&tex.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&tex1.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(sampler1),
                },
            ];
            let alpha_ref_buf;
            let layout = if key.alpha_test.is_some() {
                let alpha_ref_bytes = state.raster.alpha_ref.to_le_bytes();
                alpha_ref_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("c3d alpha ref"),
                        contents: &alpha_ref_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                entries.push(wgpu::BindGroupEntry {
                    binding: 4,
                    resource: alpha_ref_buf.as_entire_binding(),
                });
                &self.bind_group_layout_textured2_alpha
            } else {
                &self.bind_group_layout_textured2
            };
            Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("c3d two-unit textured bind group"),
                layout,
                entries: &entries,
            }))
        } else if key.textured {
            // Single active stage -- unit 0 or unit 1 alone, whichever
            // `primary_bound_tex` resolved to; the layout/shader shape
            // (and this bind group) is identical either way, only
            // `tex0_source` in the key differs.
            let tex = &self.textures[&(state.namespace(), primary_bound_tex)];
            let sampler = self
                .sampler_cache
                .get(&sampler_key.expect("textured implies a sampler key"))
                .expect("just ensured");
            if key.alpha_test.is_some() {
                let alpha_ref_bytes = state.raster.alpha_ref.to_le_bytes();
                let alpha_ref = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("c3d alpha ref"),
                        contents: &alpha_ref_bytes,
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("c3d textured+alpha bind group"),
                    layout: &self.bind_group_layout_textured_alpha,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&tex.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: alpha_ref.as_entire_binding(),
                        },
                    ],
                }))
            } else {
                Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("c3d textured bind group"),
                    layout: &self.bind_group_layout_textured,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&tex.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(sampler),
                        },
                    ],
                }))
            }
        } else if key.alpha_test.is_some() {
            // Untextured but alpha-tested: the alpha-ref uniform alone,
            // at binding 0 of `bind_group_layout_alpha_only` (see
            // `fragment_shader_source`'s `alpha_ref_decl` and
            // `build_pipeline`'s layout selection -- all three must
            // agree on this shape).
            let alpha_ref_bytes = state.raster.alpha_ref.to_le_bytes();
            let alpha_ref = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("c3d alpha ref"),
                    contents: &alpha_ref_bytes,
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("c3d alpha-only bind group"),
                layout: &self.bind_group_layout_alpha_only,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: alpha_ref.as_entire_binding(),
                }],
            }))
        } else {
            None
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("c3d draw"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("c3d draw pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_stencil_reference(state.raster.stencil_ref & 0xFF);
            pass.set_blend_constant(Self::blend_constant(state));
            if let Some((x, y, sw, sh)) = Self::clamped_scissor_rect(state, def.width, def.height) {
                pass.set_scissor_rect(x, y, sw, sh);
            }
            if let Some(bg) = &bind_group {
                pass.set_bind_group(0, bg, &[]);
            }
            pass.set_vertex_buffer(0, vertex_buffer.slice(..));
            pass.draw(0..vbuf.len() as u32, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    /// Whether `id` currently names a GPU-side 2D texture: `false` for a
    /// cube-map object, and (matching the existing "a texture with no
    /// data uploaded is simply not bound, for pipeline purposes" rule)
    /// for an id with no GPU texture at all.
    fn is_flat_texture(&self, state: &State, id: u32) -> bool {
        self.textures
            .get(&(state.namespace(), id))
            .is_some_and(|t| t.kind == TexKind::Flat)
    }

    fn op_tex_image(
        &mut self,
        id: u32,
        level: u32,
        format: TexFormat,
        width: u32,
        height: u32,
        row_bytes: u32,
        data: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        if format == TexFormat::Depth {
            // G8, depth textures: dispatch.rs's own validation already
            // refuses this against a cube object and keeps `level` at
            // `0` (a depth texture has exactly one level) -- see
            // `state::State::framebuffer_attach_texture`'s doc comment
            // and `c3d-cmd-textures`'s "Depth textures".
            let depths = decode_wire_depth(width, height, row_bytes, data, mem, "TEX_IMAGE")?;
            return self.write_depth_texture_level(namespace, id, 0, 0, width, height, &depths);
        }
        if format == TexFormat::DepthStencil {
            // `GL_OES_packed_depth_stencil`'s texture half: same combined
            // storage a `DEPTH` texture already uses, with the stencil
            // aspect now carrying the guest's own values. dispatch.rs
            // validates exactly as it does for `DEPTH` (not a cube
            // object, level 0).
            let (depths, stencils) =
                decode_wire_depth_stencil(width, height, row_bytes, data, mem, "TEX_IMAGE")?;
            return self.write_depth_stencil_texture_level(
                namespace, id, 0, 0, width, height, &depths, &stencils,
            );
        }
        if format.is_float() {
            // G8, float/half-float textures: straight to the GPU's own
            // native byte layout, no palette involved (never indexed --
            // `check_not_float_texture` already keeps TEX_PALETTE off
            // these formats).
            let gpu_bytes =
                decode_wire_rgba_float(format, width, height, row_bytes, data, mem, "TEX_IMAGE")?;
            return self.define_texture_level_generic(
                namespace,
                id,
                TexKind::Flat,
                0,
                level,
                width,
                height,
                &gpu_bytes,
                texture_wgpu_format(format),
            );
        }
        if format.is_compressed() {
            // G9, BC1/BC2/BC3: no palette, no per-texel decode at all --
            // see `decode_wire_compressed`'s own doc comment.
            let blocks = decode_wire_compressed(format, width, height, row_bytes, data, mem, "TEX_IMAGE")?;
            return self.define_bc_texture_level_generic(
                namespace,
                id,
                TexKind::Flat,
                0,
                level,
                width,
                height,
                &blocks,
                format,
            );
        }
        let palette = self
            .palettes
            .get(&(namespace, id))
            .map_or(&[][..], Vec::as_slice);
        let rgba = decode_wire_rgba8(
            format,
            width,
            height,
            row_bytes,
            data,
            mem,
            "TEX_IMAGE",
            palette,
        )?;
        self.define_texture_level(namespace, id, level, width, height, &rgba)
    }

    /// `TEX_IMAGE`/`TEX_SUBIMAGE` against a `DEPTH`-format texture (G8):
    /// writes `depths` (`width`x`height`, already normalized `[0.0,
    /// 1.0]` by [`decode_wire_depth`]) into the texture's real depth
    /// storage at `(x, y)`. `TEX_IMAGE` passes `x = y = 0` and its own
    /// `width`/`height` (it defines the whole level); `TEX_SUBIMAGE`
    /// passes a possibly-smaller rect within the existing level's full
    /// size.
    ///
    /// `queue.write_texture` cannot write this directly: on an adapter
    /// using the combined `Depth32FloatStencil8` format (most of them;
    /// see [`INTERNAL_DEPTH_STENCIL_FORMAT`]'s own doc comment), `wgpu`
    /// forbids a `DepthOnly`-aspect *write* outright (confirmed
    /// empirically -- `Queue::write_texture` ... aspect DepthOnly is
    /// forbidden -- only reads are unrestricted, which is why
    /// [`Self::refresh_depth_sample_copy`]'s CPU round trip works fine
    /// in the other direction). Worked around via [`DEPTH_UPLOAD_WGSL`]:
    /// `depths` is written into a throwaway, ordinary (non-depth-format)
    /// `R32Float` texture first -- `write_texture` has no aspect
    /// restriction against a plain colour-ish format -- then a
    /// full-screen-triangle pass copies it into the real depth texture
    /// via `@builtin(frag_depth)`, which is not similarly restricted.
    ///
    /// A sub-rectangle write first reads the existing full level back
    /// ([`Self::refresh_depth_sample_copy`]'s own read mechanism, reused
    /// here for depths rather than quantized RGBA8) and splices `depths`
    /// into it on the CPU, since the upload shader always covers the
    /// whole texture (its fullscreen triangle has no sub-rectangle
    /// concept) -- the same "more CPU-side work, simpler GPU-side code"
    /// trade this module already makes elsewhere (e.g. `write_level_rect_
    /// face`'s crop-and-repack for a narrower `TEX_SUBIMAGE` write).
    /// Finishes by refreshing the RGBA8 sampling copy
    /// ([`Self::refresh_depth_sample_copy`]) so a later `sampler2D` read
    /// sees the new values.
    #[allow(clippy::too_many_arguments)]
    fn write_depth_texture_level(
        &mut self,
        namespace: Namespace,
        id: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        depths: &[f32],
    ) -> Result<(), RenderError> {
        let existing = self
            .texture_depth
            .get(&(namespace, id))
            .map(|(_, w, h)| (*w, *h));
        let (full_w, full_h) = existing.unwrap_or((x + width, y + height));
        let full_depths: Vec<f32> = if x == 0 && y == 0 && width == full_w && height == full_h {
            depths.to_vec()
        } else {
            let mut full = if existing.is_some() {
                self.read_depth_texture_full(namespace, id, full_w, full_h)?
            } else {
                vec![0f32; (full_w * full_h) as usize]
            };
            for row in 0..height {
                let dst_row = ((y + row) * full_w + x) as usize;
                let src_row = (row * width) as usize;
                full[dst_row..dst_row + width as usize]
                    .copy_from_slice(&depths[src_row..src_row + width as usize]);
            }
            full
        };
        self.upload_depth_texture_full(namespace, id, full_w, full_h, &full_depths)?;
        self.refresh_depth_sample_copy(namespace, id)
    }

    /// [`Self::write_depth_texture_level`]'s counterpart for a
    /// `DEPTH_STENCIL`-format texture: writes `depths` through the same
    /// path, then `stencils` into the stencil aspect.
    ///
    /// The two halves need different TECHNIQUES, but the same SHAPE. `wgpu`
    /// forbids a copy-to on the depth aspect of every depth format in
    /// play here, hence [`DEPTH_UPLOAD_WGSL`]'s `@builtin(frag_depth)`
    /// pass -- and WGSL has NO builtin that writes stencil, so that trick
    /// cannot generalise. It does not need to: a plain
    /// `Queue::write_texture` with aspect `StencilOnly` is permitted on a
    /// combined format (`a_stencil_only_write_texture_round_trips_on_a_
    /// combined_format`), including for a row that is not 256-byte
    /// aligned -- legal for `write_texture`, which pads internally, unlike
    /// an encoder copy. No shader needed.
    ///
    /// What that does NOT buy is a sub-rectangle write. `wgpu` validates
    /// "Partial copy ... is not supported for the Destination texture
    /// format Depth32FloatStencil8": a copy into ANY depth/stencil format
    /// must cover the whole subresource. That is the same restriction that
    /// makes the depth half read-modify-write, and it was missed by this
    /// function's first version, whose experiment happened to write a whole
    /// texture. So a sub-rectangle stencil write reads the existing full
    /// stencil back, splices the patch in on the CPU, and writes the whole
    /// aspect again -- the identical trade [`Self::write_depth_texture_level`]
    /// already makes (more CPU work, simpler GPU-side code).
    ///
    /// Depth first, then stencil, deliberately. The depth upload is what
    /// creates (or, on a size change, recreates and so zeroes) the combined
    /// texture, so the stencil must land after it or a recreate would
    /// wipe it. The upload pass runs with `stencil_ops: None`, which leaves
    /// an existing stencil aspect untouched, so a depth-only update of an
    /// already-populated texture does not disturb its stencil either.
    #[allow(clippy::too_many_arguments)]
    fn write_depth_stencil_texture_level(
        &mut self,
        namespace: Namespace,
        id: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        depths: &[f32],
        stencils: &[u8],
    ) -> Result<(), RenderError> {
        self.write_depth_texture_level(namespace, id, x, y, width, height, depths)?;
        if width == 0 || height == 0 {
            return Ok(());
        }
        // A combined format is required for a stencil aspect to exist at
        // all. On an adapter that fell back to a depth-only format the
        // texel cannot hold stencil, and TEXFMT_SUPPORTED bit 26 is not
        // advertised there, so the guest never asks -- this is the
        // defensive end of that contract rather than a reachable path.
        if self.depth_format != INTERNAL_DEPTH_STENCIL_FORMAT {
            return Err(RenderError::Unimplemented(
                "DEPTH_STENCIL texture upload on an adapter without combined depth/stencil storage",
            ));
        }
        let (texture, full_w, full_h) = {
            let (t, w, h) = self
                .texture_depth
                .get(&(namespace, id))
                .ok_or(RenderError::UnknownObject("texture", id))?;
            (t, *w, *h)
        };

        let whole = x == 0 && y == 0 && width == full_w && height == full_h;
        let full_stencil: Vec<u8> = if whole {
            stencils.to_vec()
        } else {
            let mut full = self.copy_texture_rect_to_cpu_aspect(
                texture,
                0,
                0,
                0,
                full_w,
                full_h,
                wgpu::TextureAspect::StencilOnly,
                1,
            )?;
            for row in 0..height {
                let dst = ((y + row) * full_w + x) as usize;
                let src = (row * width) as usize;
                full[dst..dst + width as usize]
                    .copy_from_slice(&stencils[src..src + width as usize]);
            }
            full
        };

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::StencilOnly,
            },
            &full_stencil,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(full_w),
                rows_per_image: Some(full_h),
            },
            wgpu::Extent3d {
                width: full_w,
                height: full_h,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// The read half of [`Self::write_depth_texture_level`]'s sub-
    /// rectangle splice: the texture's current depth values, `width`x
    /// `height`, normalized `[0.0, 1.0]` -- the same `DepthOnly`-aspect
    /// CPU round trip [`Self::refresh_depth_sample_copy`] uses, just
    /// returning the raw `f32` values instead of a quantized RGBA8
    /// buffer.
    fn read_depth_texture_full(
        &mut self,
        namespace: Namespace,
        id: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<f32>, RenderError> {
        let texture = self
            .ensure_texture_depth(namespace, id, width, height)
            .clone();
        let raw = self.copy_texture_rect_to_cpu_aspect(
            &texture,
            0,
            0,
            0,
            width,
            height,
            wgpu::TextureAspect::DepthOnly,
            4,
        )?;
        Ok((0..(width * height) as usize)
            .map(|i| {
                f32::from_bits(u32::from_le_bytes(
                    *<&[u8; 4]>::try_from(&raw[i * 4..i * 4 + 4]).expect("4-byte slice"),
                ))
            })
            .collect())
    }

    /// The real GPU write behind [`Self::write_depth_texture_level`]:
    /// writes `depths` (tightly packed, `width`x`height`, `[0.0, 1.0]`)
    /// into a throwaway `R32Float` texture via an ordinary
    /// `write_texture` (unrestricted for a plain colour-ish format),
    /// then a full-screen-triangle pass ([`DEPTH_UPLOAD_WGSL`]) copies
    /// it into the texture's real depth storage via `@builtin(frag_
    /// depth)`, sidestepping `wgpu`'s `DepthOnly`-aspect write
    /// restriction entirely.
    fn upload_depth_texture_full(
        &mut self,
        namespace: Namespace,
        id: u32,
        width: u32,
        height: u32,
        depths: &[f32],
    ) -> Result<(), RenderError> {
        let dst = self
            .ensure_texture_depth(namespace, id, width, height)
            .clone();
        let src = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("c3d depth-upload source"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut bytes = Vec::with_capacity(depths.len() * 4);
        for v in depths {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &src,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
        );
        let src_view = src.create_view(&wgpu::TextureViewDescriptor::default());
        let dst_view = dst.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c3d depth-upload bind group"),
            layout: &self.bind_group_layout_depth_upload,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&src_view),
            }],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("c3d depth upload"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("c3d depth upload pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dst_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.depth_upload_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn op_tex_subimage(
        &mut self,
        id: u32,
        level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: TexFormat,
        row_bytes: u32,
        data: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let key = (namespace, id);
        let Some(existing) = self.textures.get(&key) else {
            return Err(RenderError::UnknownObject("texture", id));
        };
        if level >= existing.mip_level_count {
            return Err(RenderError::UnknownObject("texture level", level));
        }
        let level_w = mip_extent(existing.width, level);
        let level_h = mip_extent(existing.height, level);
        if x + width > level_w || y + height > level_h {
            return Err(RenderError::ShortPayload("TEX_SUBIMAGE rectangle"));
        }

        if format == TexFormat::Depth {
            let depths = decode_wire_depth(width, height, row_bytes, data, mem, "TEX_SUBIMAGE")?;
            return self.write_depth_texture_level(namespace, id, x, y, width, height, &depths);
        }
        if format == TexFormat::DepthStencil {
            let (depths, stencils) =
                decode_wire_depth_stencil(width, height, row_bytes, data, mem, "TEX_SUBIMAGE")?;
            return self.write_depth_stencil_texture_level(
                namespace, id, x, y, width, height, &depths, &stencils,
            );
        }

        if format.is_float() {
            // G8, float/half-float textures: unlike depth, a plain
            // `write_texture` sub-rectangle write is not aspect-
            // restricted for an ordinary colour-ish format
            // (`Rgba16Float`/`Rgba32Float`), so this needs no CPU
            // read-back/splice at all -- same shape as the 8-bit path
            // just below, decoded via `decode_wire_rgba_float` instead
            // of `decode_wire_rgba8`.
            let gpu_bytes = decode_wire_rgba_float(
                format,
                width,
                height,
                row_bytes,
                data,
                mem,
                "TEX_SUBIMAGE",
            )?;
            let bytes_per_texel = gpu_bytes_per_texel(texture_wgpu_format(format));
            let texture = &self.textures[&key].texture;
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: level,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &gpu_bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * bytes_per_texel),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            return Ok(());
        }

        if format.is_compressed() {
            // G9, BC1/BC2/BC3: `dispatch.rs`'s own alignment validation
            // (x/y a multiple of 4, width/height a multiple of 4 or
            // reaching the level's own edge) has already run by the time
            // this is reached, so `write_blocks_face` -- which crops
            // against the level's real remaining extent the same way it
            // does for `TEX_IMAGE` -- can write the rectangle directly,
            // no CPU read-back/splice needed.
            let blocks = decode_wire_compressed(
                format,
                width,
                height,
                row_bytes,
                data,
                mem,
                "TEX_SUBIMAGE",
            )?;
            let block_bytes = tex_format_block_bytes(format) as u32;
            let texture = &self.textures[&key].texture;
            write_blocks_face(
                &self.queue, texture, 0, level, x, y, width, height, &blocks, block_bytes,
            );
            return Ok(());
        }

        let palette = self.palettes.get(&key).map_or(&[][..], Vec::as_slice);
        let rgba = decode_wire_rgba8(
            format,
            width,
            height,
            row_bytes,
            data,
            mem,
            "TEX_SUBIMAGE",
            palette,
        )?;

        let texture = &self.textures[&key].texture;
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: level,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn op_tex_image_face(
        &mut self,
        id: u32,
        face: u32,
        level: u32,
        format: TexFormat,
        width: u32,
        height: u32,
        row_bytes: u32,
        data: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        if format.is_float() {
            // G8, float/half-float textures: cube faces are allowed
            // (unlike depth) -- c3d.md's "Float and half-float
            // textures" explicitly permits `TEX_IMAGE_FACE` against any
            // of the ten, just never a float/half-float colour-render-
            // to-face attachment later (enforced in `state.rs`'s
            // `framebuffer_attach_texture_face`, not here).
            let gpu_bytes = decode_wire_rgba_float(
                format,
                width,
                height,
                row_bytes,
                data,
                mem,
                "TEX_IMAGE_FACE",
            )?;
            return self.define_texture_level_generic(
                namespace,
                id,
                TexKind::Cube,
                face,
                level,
                width,
                height,
                &gpu_bytes,
                texture_wgpu_format(format),
            );
        }
        let palette = self
            .palettes
            .get(&(namespace, id))
            .map_or(&[][..], Vec::as_slice);
        let rgba = decode_wire_rgba8(
            format,
            width,
            height,
            row_bytes,
            data,
            mem,
            "TEX_IMAGE_FACE",
            palette,
        )?;
        self.define_texture_level_face(namespace, id, face, level, width, height, &rgba)
    }

    #[allow(clippy::too_many_arguments)]
    fn op_tex_subimage_face(
        &mut self,
        id: u32,
        face: u32,
        level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: TexFormat,
        row_bytes: u32,
        data: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let key = (namespace, id);
        let Some(existing) = self.textures.get(&key) else {
            return Err(RenderError::UnknownObject("texture", id));
        };
        if level >= existing.mip_level_count {
            return Err(RenderError::UnknownObject("texture level", level));
        }
        let level_w = mip_extent(existing.width, level);
        let level_h = mip_extent(existing.height, level);
        if x + width > level_w || y + height > level_h {
            return Err(RenderError::ShortPayload("TEX_SUBIMAGE_FACE rectangle"));
        }

        if format.is_float() {
            let gpu_bytes = decode_wire_rgba_float(
                format,
                width,
                height,
                row_bytes,
                data,
                mem,
                "TEX_SUBIMAGE_FACE",
            )?;
            let bytes_per_texel = gpu_bytes_per_texel(texture_wgpu_format(format));
            let texture = &self.textures[&key].texture;
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: level,
                    origin: wgpu::Origin3d { x, y, z: face },
                    aspect: wgpu::TextureAspect::All,
                },
                &gpu_bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * bytes_per_texel),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            return Ok(());
        }

        if format.is_compressed() {
            // G9: unreachable in practice -- `TexImageFace`'s dispatch
            // already refuses BC1/BC2/BC3 outright, so a cube object can
            // never carry this format to begin with -- but handled for
            // defense-in-depth consistency with every other format this
            // function supports.
            let blocks = decode_wire_compressed(
                format,
                width,
                height,
                row_bytes,
                data,
                mem,
                "TEX_SUBIMAGE_FACE",
            )?;
            let block_bytes = tex_format_block_bytes(format) as u32;
            let texture = &self.textures[&key].texture;
            write_blocks_face(
                &self.queue, texture, face, level, x, y, width, height, &blocks, block_bytes,
            );
            return Ok(());
        }

        let palette = self.palettes.get(&key).map_or(&[][..], Vec::as_slice);
        let rgba = decode_wire_rgba8(
            format,
            width,
            height,
            row_bytes,
            data,
            mem,
            "TEX_SUBIMAGE_FACE",
            palette,
        )?;

        let texture = &self.textures[&key].texture;
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: level,
                origin: wgpu::Origin3d { x, y, z: face },
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// `TEX_COPY_IMAGE_FACE`: as [`Self::op_tex_copy_image`], for one
    /// face. Always goes through the CPU round trip
    /// ([`Self::copy_texture_rect_to_cpu`] then
    /// [`Self::define_texture_level_face`]) rather than replicating that
    /// function's zero-copy GPU-to-GPU fast path for a brand-new level 0
    /// -- a texture object this rare (render-to-texture sourcing a cube
    /// face) does not need that optimisation to be correct.
    fn op_tex_copy_image_face(
        &mut self,
        id: u32,
        face: u32,
        level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        state: &State,
    ) -> Result<(), RenderError> {
        let surface_id = state.draw_surface();
        let def = *state
            .surface(surface_id)
            .ok_or(RenderError::UnknownObject("surface", surface_id))?;
        let color = self
            .ensure_surface(Namespace::Private(state.context_index()), surface_id, &def)?
            .color
            .clone();
        let rgba = self.copy_texture_rect_to_cpu(&color, 0, x, y, width, height)?;
        self.define_texture_level_face(state.namespace(), id, face, level, width, height, &rgba)
    }

    /// `TEX_COPY_SUBIMAGE_FACE`: as [`Self::op_tex_copy_subimage`], for
    /// one face.
    #[allow(clippy::too_many_arguments)]
    fn op_tex_copy_subimage_face(
        &mut self,
        id: u32,
        face: u32,
        level: u32,
        xoff: u32,
        yoff: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        state: &State,
    ) -> Result<(), RenderError> {
        let Some(existing) = self.textures.get(&(state.namespace(), id)) else {
            return Err(RenderError::UnknownObject("texture", id));
        };
        if level >= existing.mip_level_count {
            return Err(RenderError::UnknownObject("texture level", level));
        }
        let level_w = mip_extent(existing.width, level);
        let level_h = mip_extent(existing.height, level);
        if xoff + width > level_w || yoff + height > level_h {
            return Err(RenderError::ShortPayload(
                "TEX_COPY_SUBIMAGE_FACE rectangle",
            ));
        }

        let surface_id = state.draw_surface();
        let def = *state
            .surface(surface_id)
            .ok_or(RenderError::UnknownObject("surface", surface_id))?;
        let color = self
            .ensure_surface(Namespace::Private(state.context_index()), surface_id, &def)?
            .color
            .clone();
        let dest = &self.textures[&(state.namespace(), id)].texture;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("c3d tex-copy-subimage-face encoder"),
            });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &color,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: dest,
                mip_level: level,
                origin: wgpu::Origin3d {
                    x: xoff,
                    y: yoff,
                    z: face,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// `TEX_PALETTE`: binds (or, at `entries == 0`, unbinds) texture
    /// `id`'s RGBA8 colour table. Only ever reached when
    /// `TEXFMT_SUPPORTED` bit 9 (`I8_INDEXED`) is advertised -- `ring.rs`
    /// rejects the opcode with `E_BAD_OPCODE` at decode time otherwise --
    /// and `entries` is already `<= 256` by the same decode-time check,
    /// so there is no limit to enforce here. Pure bookkeeping: no GPU
    /// work happens until an `I8` `TEX_IMAGE`/`TEX_SUBIMAGE` actually
    /// expands through this table (`decode_wire_rgba8`'s `palette`
    /// parameter), per the spec's "nothing indexed ever stored"
    /// contract.
    fn op_tex_palette(
        &mut self,
        id: u32,
        entries: u32,
        data: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        if entries == 0 {
            self.palettes.remove(&(namespace, id));
            return Ok(());
        }
        let loc = MemLoc::from_ref(data);
        let needed = entries as usize * 4;
        let src = mem
            .read(loc, needed)
            .ok_or_else(|| RenderError::BadMemory(format!("TEX_PALETTE ref at {loc:?}")))?;
        let palette: Vec<[u8; 4]> = src
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect();
        self.palettes.insert((namespace, id), palette);
        Ok(())
    }

    /// `TEX_GENERATE_MIPS`: generates every level `1..` up to `1x1` from
    /// `id`'s level 0, per `c3d.md`'s normative box filter -- one output
    /// texel per `2x2` input block, averaged per channel at `u32`
    /// precision and rounded to nearest, with the edge texel repeated
    /// when a dimension is odd. Each generated level is handed to
    /// [`Self::define_texture_level`], the same path `TEX_IMAGE` uses, so
    /// the GPU texture's growing `mip_level_count` is handled identically
    /// either way.
    ///
    /// "If level 0 is undefined, the generated levels are undefined but
    /// this is not an error": a texture object with no level 0 uploaded
    /// yet has no entry in `self.textures` at all (only `TEX_IMAGE`/
    /// `TEX_COPY_IMAGE` ever insert one), so this is simply a silent
    /// no-op rather than an error -- there is nothing to read from and
    /// nothing useful to write. A palette-bound `id` is not special-cased
    /// either: its stored level-0 pixels are already-expanded RGBA8 (per
    /// `TEX_PALETTE`'s own "nothing indexed ever stored" contract), so
    /// box-filtering them produces *some* deterministic result -- the
    /// spec's "undefined" licenses this without requiring it.
    /// `TEX_GENERATE_MIPS`, both kinds: a cube-map `id` generates each
    /// face's chain independently from that face's own level 0 -- no
    /// cross-face filtering at the seams, matching real GL's
    /// `glGenerateMipmap` (`c3d-cmd-textures`'s "Cube-map completeness").
    /// A `Flat` object's single "face" `0` is exactly the pre-cube-map
    /// behaviour.
    fn op_tex_generate_mips(&mut self, id: u32, namespace: Namespace) -> Result<(), RenderError> {
        let Some(tex) = self.textures.get(&(namespace, id)) else {
            return Ok(());
        };
        let (base_w, base_h, kind) = (tex.width, tex.height, tex.kind);
        for face in 0..kind.face_count() {
            self.generate_mips_for_face(namespace, id, kind, face, base_w, base_h)?;
        }
        Ok(())
    }

    /// One face's independent box-filter mip chain for
    /// [`Self::op_tex_generate_mips`]. A face whose level 0 is undefined
    /// -- not possible for `Flat` (this is only reached when `id` exists
    /// at all, and a `Flat` object has exactly one face), but routine for
    /// `Cube` under GL-lazy per-face uploads -- reads back whatever that
    /// face's level 0 currently holds (defined or not) and filters it the
    /// same deterministic way; the spec licenses, but does not require,
    /// treating an undefined source as a no-op, and filtering it anyway
    /// is simpler and no less correct, since the result is undefined
    /// either way.
    fn generate_mips_for_face(
        &mut self,
        namespace: Namespace,
        id: u32,
        kind: TexKind,
        face: u32,
        base_w: u32,
        base_h: u32,
    ) -> Result<(), RenderError> {
        let tex = &self.textures[&(namespace, id)];
        let gpu_format = tex.format;
        let texture = tex.texture.clone();
        if gpu_format != INTERNAL_COLOR_FORMAT {
            return self.generate_mips_for_face_float(
                namespace, id, kind, face, base_w, base_h, gpu_format, &texture,
            );
        }
        let (mut w, mut h) = (base_w, base_h);
        let mut prev = self.copy_texture_rect_to_cpu_face(&texture, face, 0, 0, 0, w, h, 4)?;

        let mut level = 1;
        while w > 1 || h > 1 {
            let next_w = mip_extent(w, 1);
            let next_h = mip_extent(h, 1);
            let x_taps: Vec<_> = (0..next_w).map(|ox| axis_taps(w, next_w, ox)).collect();
            let y_taps: Vec<_> = (0..next_h).map(|oy| axis_taps(h, next_h, oy)).collect();
            let mut next = vec![0u8; (next_w * next_h * 4) as usize];
            for oy in 0..next_h {
                for ox in 0..next_w {
                    let out = ((oy * next_w + ox) * 4) as usize;
                    for c in 0..4usize {
                        let mut sum = 0u32;
                        let mut total_weight = 0u32;
                        for &(sx, xw) in &x_taps[ox as usize] {
                            for &(sy, yw) in &y_taps[oy as usize] {
                                let weight = xw * yw;
                                sum += weight * prev[((sy * w + sx) * 4) as usize + c] as u32;
                                total_weight += weight;
                            }
                        }
                        // Round to nearest (round-half-up) at full u32
                        // precision before truncating back to a byte.
                        next[out + c] = ((sum + total_weight / 2) / total_weight) as u8;
                    }
                }
            }
            self.define_texture_level_generic(
                namespace,
                id,
                kind,
                face,
                level,
                next_w,
                next_h,
                &next,
                INTERNAL_COLOR_FORMAT,
            )?;
            prev = next;
            w = next_w;
            h = next_h;
            level += 1;
        }
        Ok(())
    }

    /// [`Self::generate_mips_for_face`]'s float/half-float path (G8):
    /// the exact same box filter (same `axis_taps` weighting, same
    /// "edge texel repeated on an odd dimension" rule), just averaging
    /// real `f32` channel values instead of quantizing to a `u8` -- the
    /// spec's own point in allowing `TEX_GENERATE_MIPS` on these ten
    /// formats unrestricted (unlike depth): a box average of floating-
    /// point texel values has a well-defined answer, with no rounding-
    /// direction ambiguity to pin down.
    #[allow(clippy::too_many_arguments)]
    fn generate_mips_for_face_float(
        &mut self,
        namespace: Namespace,
        id: u32,
        kind: TexKind,
        face: u32,
        base_w: u32,
        base_h: u32,
        gpu_format: wgpu::TextureFormat,
        texture: &wgpu::Texture,
    ) -> Result<(), RenderError> {
        let bytes_per_texel = gpu_bytes_per_texel(gpu_format);
        let (mut w, mut h) = (base_w, base_h);
        let raw =
            self.copy_texture_rect_to_cpu_face(texture, face, 0, 0, 0, w, h, bytes_per_texel)?;
        let mut prev: Vec<[f32; 4]> = (0..(w * h) as usize)
            .map(|i| {
                let at = i * bytes_per_texel as usize;
                gpu_bytes_to_rgba_f32(gpu_format, &raw[at..at + bytes_per_texel as usize])
            })
            .collect();

        let mut level = 1;
        while w > 1 || h > 1 {
            let next_w = mip_extent(w, 1);
            let next_h = mip_extent(h, 1);
            let x_taps: Vec<_> = (0..next_w).map(|ox| axis_taps(w, next_w, ox)).collect();
            let y_taps: Vec<_> = (0..next_h).map(|oy| axis_taps(h, next_h, oy)).collect();
            let mut next: Vec<[f32; 4]> = vec![[0.0; 4]; (next_w * next_h) as usize];
            for oy in 0..next_h {
                for ox in 0..next_w {
                    let out = (oy * next_w + ox) as usize;
                    for c in 0..4usize {
                        let mut sum = 0.0f64;
                        let mut total_weight = 0u32;
                        for &(sx, xw) in &x_taps[ox as usize] {
                            for &(sy, yw) in &y_taps[oy as usize] {
                                let weight = xw * yw;
                                sum += weight as f64 * prev[(sy * w + sx) as usize][c] as f64;
                                total_weight += weight;
                            }
                        }
                        next[out][c] = (sum / total_weight as f64) as f32;
                    }
                }
            }
            let mut bytes = Vec::with_capacity(next.len() * bytes_per_texel as usize);
            for &px in &next {
                rgba_f32_to_gpu_bytes(px, gpu_format, &mut bytes);
            }
            self.define_texture_level_generic(
                namespace, id, kind, face, level, next_w, next_h, &bytes, gpu_format,
            )?;
            prev = next;
            w = next_w;
            h = next_h;
            level += 1;
        }
        Ok(())
    }

    /// Common tail of [`Self::op_tex_image`] and the slow path of
    /// [`Self::op_tex_copy_image`]: sets level `level`'s pixel data to
    /// `rgba` (tightly packed RGBA8, `width`x`height`) and (re)builds the
    /// GPU texture object to cover it.
    ///
    /// wgpu fixes a texture's `mip_level_count` at creation time, so
    /// defining a level this object didn't already have room for means
    /// recreating the whole thing: every other already-defined level is
    /// first read back from the outgoing GPU texture into CPU memory
    /// ([`Self::copy_texture_rect_to_cpu`]) and re-uploaded alongside the
    /// new one. A guest that only ever defines level 0 (everything before
    /// M3) never pays this: the loop below has nothing else to read back,
    /// since `existing.mip_level_count` is always 1 in that case.
    fn define_texture_level(
        &mut self,
        namespace: Namespace,
        id: u32,
        level: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), RenderError> {
        self.define_texture_level_generic(
            namespace,
            id,
            TexKind::Flat,
            0,
            level,
            width,
            height,
            rgba,
            INTERNAL_COLOR_FORMAT,
        )
    }

    /// `TEX_IMAGE_FACE`/`TEX_COPY_IMAGE_FACE`: as [`Self::define_texture_level`],
    /// but for one face of a cube-map object, independently of every
    /// other face (GL-lazy -- `c3d-cmd-textures`'s "Cube-map
    /// completeness": this never fails, or depends on, another face's
    /// shape).
    fn define_texture_level_face(
        &mut self,
        namespace: Namespace,
        id: u32,
        face: u32,
        level: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), RenderError> {
        self.define_texture_level_generic(
            namespace,
            id,
            TexKind::Cube,
            face,
            level,
            width,
            height,
            rgba,
            INTERNAL_COLOR_FORMAT,
        )
    }

    /// Common tail of [`Self::define_texture_level`] and
    /// [`Self::define_texture_level_face`]: sets face `face`, level
    /// `level`'s pixel data to `rgba` (tightly packed RGBA8,
    /// `width`x`height`) and (re)builds the GPU texture object (`1`
    /// layer for `Flat`, `6` for `Cube`) to cover it.
    ///
    /// wgpu fixes a texture's `mip_level_count` (and layer count) at
    /// creation time, so defining a level this object didn't already
    /// have room for means recreating the whole thing: every other
    /// already-defined face/level is first read back from the outgoing
    /// GPU texture into CPU memory ([`Self::copy_texture_rect_to_cpu_face`])
    /// and re-uploaded alongside the new one. A guest that only ever
    /// defines level 0 of each face never pays this beyond the first
    /// five faces' worth of carry-forward, since `existing.mip_level_count`
    /// is always `1` in that case. If `id` already names a GPU texture of
    /// the *other* kind (e.g. `TEX_CREATE` recreated a once-cube object
    /// as 2D), its faces/levels are discarded outright rather than
    /// carried forward -- exactly `TEX_CREATE`'s/`TEX_CREATE_CUBE`'s own
    /// "discards its images" rule, extended to the kind itself.
    #[allow(clippy::too_many_arguments)]
    fn define_texture_level_generic(
        &mut self,
        namespace: Namespace,
        id: u32,
        kind: TexKind,
        face: u32,
        level: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
        gpu_format: wgpu::TextureFormat,
    ) -> Result<(), RenderError> {
        let key = (namespace, id);
        // A format change (G8: an ordinary texture redefined as a
        // float/half-float one, or vice versa) is discarded exactly
        // like a kind change already is above -- carrying the old
        // bytes forward into a differently-shaped GPU texture would
        // misinterpret them, not merely resize them.
        let existing = self
            .textures
            .get(&key)
            .filter(|tex| tex.kind == kind && tex.format == gpu_format);
        let bytes_per_texel = gpu_bytes_per_texel(gpu_format);
        let face_count = kind.face_count();
        // Level 0's shape is the texture's base size; a guest defining a
        // higher level before level 0 (not something any real driver
        // does) gets that level's own shape taken as the base instead,
        // which at least cannot crash -- see `mip_extent`'s use below.
        let (base_w, base_h) = match existing {
            Some(tex) if level != 0 => (tex.width, tex.height),
            _ => (width, height),
        };
        let size = wgpu::Extent3d {
            width: base_w.max(1),
            height: base_h.max(1),
            depth_or_array_layers: face_count,
        };
        // The level count only ever grows across calls -- redefining an
        // already-covered level (e.g. level 1 again, after level 2 has
        // also been defined) must not shrink the object and drop the
        // other levels it already carries. Guest-controlled `level` can
        // also be arbitrarily large; clamp to what this size can
        // actually hold so a hostile or buggy `TEX_IMAGE
        // level=0xffffffff` cannot demand an unbounded `mip_level_count`
        // from wgpu.
        let existing_mip_count = existing.map_or(0, |tex| tex.mip_level_count);
        let mip_level_count = existing_mip_count
            .max(level + 1)
            .min(size.max_mips(wgpu::TextureDimension::D2));
        let write_level = level.min(mip_level_count - 1);

        let mut carried = Vec::new();
        if let Some(tex) = existing {
            for lvl in 0..tex.mip_level_count.min(mip_level_count) {
                for f in 0..face_count {
                    if f == face && lvl == write_level {
                        continue;
                    }
                    // Size this *read* against `tex`'s own base dims, not
                    // `base_w`/`base_h` -- those name the *new* object's
                    // base, which can differ from `tex`'s when `level == 0`
                    // redefines the base size while higher levels from the
                    // old size still linger (not standard usage, but not an
                    // error either; see the comment above). `tex.texture`
                    // is still the old object, so its own levels are still
                    // sized from its own old base, regardless of what the
                    // new base will be -- using the new base here asked
                    // wgpu to read past the old texture's actual bounds.
                    let w = mip_extent(tex.width, lvl);
                    let h = mip_extent(tex.height, lvl);
                    let data = self.copy_texture_rect_to_cpu_face(
                        &tex.texture,
                        f,
                        lvl,
                        0,
                        0,
                        w,
                        h,
                        bytes_per_texel,
                    )?;
                    carried.push((f, lvl, w, h, data));
                }
            }
        }

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("c3d texture"),
            size,
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: gpu_format,
            // COPY_SRC alongside the usual TEXTURE_BINDING|COPY_DST: a
            // texture with more than one level may need reading back by
            // a *later* call to this function, to carry its other levels
            // forward across the next recreate (the loop above does
            // exactly that to `tex.texture` for whichever texture object
            // already existed before this call). RENDER_ATTACHMENT: any
            // texture object may be named by `FRAMEBUFFER_ATTACH_TEXTURE`
            // (render-to-texture), unconditionally -- the spec does not
            // distinguish a "renderable" texture from any other at the
            // `wgpu` level (G8's `RGBA16F`-only colour-attachment
            // restriction is enforced in `state.rs`, before this
            // function is ever reached, not by withholding the usage
            // flag here).
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        for (f, lvl, w, h, data) in &carried {
            write_level_rect_face(
                &self.queue,
                &texture,
                *f,
                *lvl,
                *w,
                *h,
                data,
                bytes_per_texel,
            );
        }
        write_level_rect_face(
            &self.queue,
            &texture,
            face,
            write_level,
            width,
            height,
            rgba,
            bytes_per_texel,
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(match kind {
                TexKind::Flat => wgpu::TextureViewDimension::D2,
                TexKind::Cube => wgpu::TextureViewDimension::Cube,
            }),
            ..Default::default()
        });
        self.textures.insert(
            key,
            GpuTexture {
                texture,
                view,
                kind,
                width: base_w,
                height: base_h,
                mip_level_count,
                format: gpu_format,
            },
        );
        Ok(())
    }

    /// [`Self::define_texture_level_generic`]'s BC-compressed sibling
    /// (G9): `data` is already tightly-packed compressed block bytes
    /// (`TEX_IMAGE`/`TEX_IMAGE_FACE`'s dispatch has already stripped any
    /// wire row padding via [`decode_wire_compressed`] by the time it
    /// reaches here), not RGBA texels, so every read/write against the
    /// GPU texture goes through [`Self::copy_blocks_to_cpu_face`]/
    /// [`write_blocks_face`] instead of their texel-granularity
    /// counterparts. `width`/`height` are still texel extents -- a
    /// compressed level need not be a multiple of `4` (G9's "Compressed
    /// textures": "data corresponding to texels outside the image are
    /// irrelevant and undefined") -- block count is derived with
    /// `ceil(dim/4)` exactly where [`write_blocks_face`]/
    /// [`copy_blocks_to_cpu_face`] already do it.
    ///
    /// Deliberately omits `wgpu::TextureUsages::RENDER_ATTACHMENT` from
    /// the created texture's usage flags, unlike the ordinary path above
    /// -- a `BC1`/`BC2`/`BC3` texture is never colour-renderable
    /// (`state.rs`'s `framebuffer_attach_texture`/`_face` already refuse
    /// it before this function could ever be reached for that purpose),
    /// and `wgpu` is free to reject `RENDER_ATTACHMENT` on a compressed
    /// format outright since it can never honour it.
    ///
    /// Guarded on [`Self::bc_compression_supported`] -- a compliant guest
    /// only ever sends `BC1`/`BC2`/`BC3` after observing the matching
    /// `TEXFMT_SUPPORTED` bit (`board.rs`'s `probe_bc_compression_
    /// supported` keeps that bit honest against this very same adapter
    /// query), so reaching here with the feature absent is already a
    /// guest bug -- turned into a clean [`RenderError::Unimplemented`]
    /// here rather than let `wgpu` panic deeper in texture creation for
    /// requesting a format its enabled features don't cover.
    fn define_bc_texture_level_generic(
        &mut self,
        namespace: Namespace,
        id: u32,
        kind: TexKind,
        face: u32,
        level: u32,
        width: u32,
        height: u32,
        data: &[u8],
        fmt: TexFormat,
    ) -> Result<(), RenderError> {
        if !self.bc_compression_supported {
            return Err(RenderError::Unimplemented(
                "BC1/BC2/BC3 texture on an adapter without TEXTURE_COMPRESSION_BC",
            ));
        }
        let key = (namespace, id);
        let gpu_format = texture_wgpu_format(fmt);
        let block_bytes = tex_format_block_bytes(fmt) as u32;
        let existing = self
            .textures
            .get(&key)
            .filter(|tex| tex.kind == kind && tex.format == gpu_format);
        let face_count = kind.face_count();
        let (base_w, base_h) = match existing {
            Some(tex) if level != 0 => (tex.width, tex.height),
            _ => (width, height),
        };
        let size = wgpu::Extent3d {
            width: base_w.max(1),
            height: base_h.max(1),
            depth_or_array_layers: face_count,
        };
        let existing_mip_count = existing.map_or(0, |tex| tex.mip_level_count);
        let mip_level_count = existing_mip_count
            .max(level + 1)
            .min(size.max_mips(wgpu::TextureDimension::D2));
        let write_level = level.min(mip_level_count - 1);

        let mut carried = Vec::new();
        if let Some(tex) = existing {
            for lvl in 0..tex.mip_level_count.min(mip_level_count) {
                for f in 0..face_count {
                    if f == face && lvl == write_level {
                        continue;
                    }
                    let w = mip_extent(tex.width, lvl);
                    let h = mip_extent(tex.height, lvl);
                    let data = self.copy_blocks_to_cpu_face(&tex.texture, f, lvl, w, h, block_bytes)?;
                    carried.push((f, lvl, w, h, data));
                }
            }
        }

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("c3d compressed texture"),
            size,
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: gpu_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        for (f, lvl, w, h, blocks) in &carried {
            write_blocks_face(&self.queue, &texture, *f, *lvl, 0, 0, *w, *h, blocks, block_bytes);
        }
        write_blocks_face(
            &self.queue,
            &texture,
            face,
            write_level,
            0,
            0,
            width,
            height,
            data,
            block_bytes,
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(match kind {
                TexKind::Flat => wgpu::TextureViewDimension::D2,
                TexKind::Cube => wgpu::TextureViewDimension::Cube,
            }),
            ..Default::default()
        });
        self.textures.insert(
            key,
            GpuTexture {
                texture,
                view,
                kind,
                width: base_w,
                height: base_h,
                mip_level_count,
                format: gpu_format,
            },
        );
        Ok(())
    }

    /// `TEX_COPY_IMAGE` (`glCopyTexImage2D`): defines level `level` from
    /// the draw surface's rectangle. The common case -- a texture's very
    /// first level, which is always level 0 for a real driver -- takes a
    /// GPU-side texture-to-texture copy with no CPU round trip at all, as
    /// before mip levels existed. Anything that needs the object to carry
    /// more than one level (this call defining a second or later level,
    /// or defining a non-zero level first) goes through
    /// [`Self::define_texture_level`] instead, which must read every
    /// other level back to the CPU to recreate the object -- wgpu cannot
    /// retarget an existing texture at a level count it wasn't created
    /// with. The draw surface's internal colour format is already
    /// [`INTERNAL_COLOR_FORMAT`], the same format every texture object is
    /// stored in, so neither path needs a conversion step; `format` names
    /// only the *wire* layout `TEX_IMAGE`/`TEX_SUBIMAGE` would decode
    /// from guest bytes, and goes unused here (the spec permits a device
    /// to store at higher precision than a requested format -- "Texture
    /// formats" -- which is what every texture object already does).
    fn op_tex_copy_image(
        &mut self,
        id: u32,
        level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        state: &State,
    ) -> Result<(), RenderError> {
        // With `CAP_PROGRAMMABLE` and a non-default read framebuffer
        // bound, sources from its `READ_BUFFER`-selected colour
        // attachment instead of the draw surface -- see
        // `Self::resolve_read_source`'s doc comment. `src_z` is the
        // cube-face array layer for a `TextureFace` source, else `0`.
        let Some((_, _, color, src_level, src_format, src_z)) = self.resolve_read_source(state)?
        else {
            // `READ_BUFFER` == `NONE` (or an empty slot): not a protocol
            // error, no effect. An incomplete read framebuffer is instead
            // `Err(GlError(InvalidFramebufferOperation))`, already
            // propagated by `?` above before reaching here.
            return Ok(());
        };

        // `copy_texture_to_texture` requires matching source/destination
        // formats (`wgpu`'s own validation) -- fine for the ordinary
        // `INTERNAL_COLOR_FORMAT` source, but the new texture this fast
        // path creates is always `INTERNAL_COLOR_FORMAT`, so an
        // `Rgba16Float` read-framebuffer source (G8's `RGBA16F` colour
        // attachment) must go through the CPU conversion path below
        // instead, exactly as a non-zero `level` already does.
        if level == 0
            && src_format != INTERNAL_COLOR_FORMAT
            && !self.textures.contains_key(&(state.namespace(), id))
        {
            let rgba = self.copy_texture_rect_to_cpu_rgba8(
                &color, src_format, src_z, src_level, x, y, width, height,
            )?;
            return self.define_texture_level(state.namespace(), id, level, width, height, &rgba);
        }

        if level == 0 && !self.textures.contains_key(&(state.namespace(), id)) {
            let size = wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            };
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("c3d texture (TEX_COPY_IMAGE)"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: INTERNAL_COLOR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("c3d tex-copy-image encoder"),
                });
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &color,
                    mip_level: src_level,
                    origin: wgpu::Origin3d { x, y, z: src_z },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                size,
            );
            self.queue.submit(Some(encoder.finish()));

            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.textures.insert(
                (state.namespace(), id),
                GpuTexture {
                    texture,
                    view,
                    kind: TexKind::Flat,
                    width,
                    height,
                    mip_level_count: 1,
                    format: INTERNAL_COLOR_FORMAT,
                },
            );
            return Ok(());
        }

        let rgba = self.copy_texture_rect_to_cpu_rgba8(
            &color, src_format, src_z, src_level, x, y, width, height,
        )?;
        self.define_texture_level(state.namespace(), id, level, width, height, &rgba)
    }

    /// `TEX_COPY_SUBIMAGE` (`glCopyTexSubImage2D`): the in-place mirror of
    /// [`Self::op_tex_copy_image`] -- same GPU-side copy, but into an
    /// existing level's `(xoff, yoff)` rather than creating a new texture.
    /// Never needs a recreate (the level's shape and the object's
    /// `mip_level_count` are unchanged), so, unlike `op_tex_copy_image`,
    /// there is only the one GPU-to-GPU path regardless of which level
    /// this targets. The destination rectangle is checked against the
    /// *targeted* level's own dimensions here, exactly as
    /// [`Self::op_tex_subimage`] already does for `TEX_SUBIMAGE`, since
    /// dispatch only ever validated the *source* rectangle against the
    /// live draw surface.
    #[allow(clippy::too_many_arguments)]
    fn op_tex_copy_subimage(
        &mut self,
        id: u32,
        level: u32,
        xoff: u32,
        yoff: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        state: &State,
    ) -> Result<(), RenderError> {
        let Some(existing) = self.textures.get(&(state.namespace(), id)) else {
            return Err(RenderError::UnknownObject("texture", id));
        };
        if level >= existing.mip_level_count {
            return Err(RenderError::UnknownObject("texture level", level));
        }
        let level_w = mip_extent(existing.width, level);
        let level_h = mip_extent(existing.height, level);
        if xoff + width > level_w || yoff + height > level_h {
            return Err(RenderError::ShortPayload("TEX_COPY_SUBIMAGE rectangle"));
        }

        // As `op_tex_copy_image`: sources from the bound read
        // framebuffer's `READ_BUFFER`-selected attachment with
        // `CAP_PROGRAMMABLE`, the draw surface otherwise. `None` here
        // means only `READ_BUFFER` == `NONE`/an empty slot -- an
        // incomplete read framebuffer is `Err` from `resolve_read_source`
        // itself, already propagated by `?` above. `src_z` is the
        // cube-face array layer for a `TextureFace` source, else `0`.
        let Some((_, _, color, src_level, src_format, src_z)) = self.resolve_read_source(state)?
        else {
            return Ok(());
        };

        // As `op_tex_copy_image`'s own fast path: `copy_texture_to_texture`
        // requires matching source/destination formats, so an
        // `Rgba16Float` read-framebuffer source (the destination texture
        // here is always `INTERNAL_COLOR_FORMAT`, like every texture this
        // device creates) must go through the CPU round trip instead --
        // unlike `op_tex_copy_image`, this entry point never had ANY CPU
        // fallback before, since the destination level always already
        // exists (`TEX_COPY_SUBIMAGE` never (re)creates a texture).
        if src_format != INTERNAL_COLOR_FORMAT {
            let rgba = self.copy_texture_rect_to_cpu_rgba8(
                &color, src_format, src_z, src_level, x, y, width, height,
            )?;
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.textures[&(state.namespace(), id)].texture,
                    mip_level: level,
                    origin: wgpu::Origin3d {
                        x: xoff,
                        y: yoff,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
            );
            return Ok(());
        }

        let dest = &self.textures[&(state.namespace(), id)].texture;

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("c3d tex-copy-subimage encoder"),
            });
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &color,
                mip_level: src_level,
                origin: wgpu::Origin3d { x, y, z: src_z },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: dest,
                mip_level: level,
                origin: wgpu::Origin3d {
                    x: xoff,
                    y: yoff,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// `SURFACE_UPLOAD`: the mirror of [`Self::op_surface_readback`] --
    /// reads the rectangle from the surface's own backing memory (the
    /// guest has drawn 2D into the bitmap and wants 3D composited over
    /// it) and uploads it into the render target, one row at a time for
    /// exactly the same reason the readback direction needs it: a row's
    /// position in backing memory is `address + (y + row) * stride_bytes +
    /// x * bpp`, never simply the rectangle's own tightly-packed offset.
    fn op_surface_upload(
        &mut self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        state: &State,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let id = state.draw_surface();
        let def = *state
            .surface(id)
            .ok_or(RenderError::UnknownObject("surface", id))?;
        let color = self
            .ensure_surface(Namespace::Private(state.context_index()), id, &def)?
            .color
            .clone();

        let bpp = surface_format_bytes_per_pixel(def.format);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for row in 0..h {
            let row_offset = (y + row) * def.stride_bytes + x * bpp;
            let loc = offset_backing(def.backing, row_offset);
            let needed = (w * bpp) as usize;
            let src = mem.read(loc, needed).ok_or_else(|| {
                RenderError::BadMemory(format!("SURFACE_UPLOAD read from {loc:?} (row {row})"))
            })?;
            for col in 0..w {
                let texel_at = (col * bpp) as usize;
                let pixel = src
                    .get(texel_at..)
                    .and_then(|s| decode_pixel(def.format, s))
                    .ok_or(RenderError::ShortPayload("SURFACE_UPLOAD pixel"))?;
                let out_at = ((row * w + col) * 4) as usize;
                rgba[out_at..out_at + 4].copy_from_slice(&pixel);
            }
        }

        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &color,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w.max(1),
                height: h.max(1),
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// `READ_PIXELS`: like [`Self::op_surface_readback`], reads the draw
    /// surface's rectangle back to the CPU, but into an arbitrary `dest`
    /// ref at the caller's own `row_bytes` stride rather than the
    /// surface's own backing memory and its own `stride_bytes` --
    /// `SurfaceReadback` and `ReadPixels` differ in *where* the pixels
    /// land and, for `ReadPixels`, that `Depth` is a legal target format;
    /// the row-by-row addressing the fix to `SurfaceReadback`/
    /// `SurfaceUpload` already established applies identically to the
    /// destination side here, just keyed by `row_bytes` instead of
    /// `stride_bytes`. `flags` bit 0 (`ROWS_BOTTOM_UP`) reverses which
    /// *output* row a source row lands at -- row values are unchanged,
    /// only their order -- so a client with a bottom-left image origin
    /// (`glReadPixels`) needs no row-reversal of its own.
    #[allow(clippy::too_many_arguments)]
    /// Spec draft 0.17 pinned down two points about the row loop below
    /// (already correct before that draft, restated here so the intent
    /// reads as deliberate, not incidental): each row writes exactly `w *
    /// bpp` bytes -- `row_out`'s own length -- then the *next* row starts
    /// `row_bytes` further on; the bytes between two rows' writes are
    /// never touched, so a guest may point `dest` straight at a client
    /// buffer whose final row carries no trailing pack padding.
    fn op_read_pixels(
        &mut self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        format: WireSurfaceFormat,
        row_bytes: u32,
        flags: u32,
        dest: Ref,
        state: &State,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let id = state.draw_surface();
        let def = *state
            .surface(id)
            .ok_or(RenderError::UnknownObject("surface", id))?;

        // Three branches produce one value per source texel, straight
        // from `copy_texture_to_cpu`'s raw bytes (a raw GPU-to-CPU memory
        // copy, not a serialised value, so it is read back in the same
        // little-endian convention every other GPU buffer in this module
        // uses, e.g. `gpu_vertices_to_bytes`): 4 channel bytes for an
        // ordinary colour format, one little-endian f32 for `Depth32Float`,
        // or one raw byte for `Stencil8`. Each produces its own source
        // width too: `DEPTH`/`STENCIL` stay tied to the draw surface's
        // own internal depth buffer (always `def.width`/`def.height`),
        // but the colour case's source can now be a differently-sized
        // read-framebuffer attachment.
        let bpp = surface_format_bytes_per_pixel(format);
        let raw_bpp = bpp; // the *source* copy's own per-texel size, below
                           // Writes one encoded pixel into the front of `out` and reports its
                           // length, rather than returning a fresh `Vec` per pixel -- see
                           // `encode_pixel_into`. `row_width` is the raw buffer's own row
                           // stride in texels (not `w`/the destination rectangle's width).
        let encode_at = |raw: &[u8],
                         row_width: u32,
                         sx: u32,
                         sy: u32,
                         out: &mut [u8]|
         -> Result<usize, RenderError> {
            match format {
                WireSurfaceFormat::Depth => {
                    let at = ((sy * row_width + sx) * 4) as usize;
                    let depth = f32::from_le_bytes(
                        *<&[u8; 4]>::try_from(&raw[at..at + 4]).expect("4-byte slice"),
                    );
                    let scaled = (depth.clamp(0.0, 1.0) as f64 * u32::MAX as f64).round() as u32;
                    out.get_mut(..4)
                        .ok_or(RenderError::ShortPayload("READ_PIXELS destination"))?
                        .copy_from_slice(&scaled.to_be_bytes());
                    Ok(4)
                }
                WireSurfaceFormat::Stencil => {
                    // Raw, unscaled -- the spec's "8-bit stencil
                    // value, one byte per pixel", unlike DEPTH's
                    // normalised-to-u32 scaling.
                    let at = (sy * row_width + sx) as usize;
                    out.first_mut()
                        .ok_or(RenderError::ShortPayload("READ_PIXELS destination"))
                        .map(|dst| *dst = raw[at])?;
                    Ok(1)
                }
                _ => {
                    let at = ((sy * row_width + sx) * 4) as usize;
                    let pixel = [raw[at], raw[at + 1], raw[at + 2], raw[at + 3]];
                    encode_pixel_into(format, pixel, out)
                }
            }
        };
        let (raw, src_width, src_height) = match format {
            WireSurfaceFormat::Depth => {
                let gpu = self
                    .surfaces
                    .get(&(Namespace::Private(state.context_index()), id))
                    .ok_or(RenderError::UnknownObject("surface", id))?;
                let depth = gpu.depth.clone();
                // `INTERNAL_DEPTH_STENCIL_FORMAT` has no single "all
                // aspects" copy; `INTERNAL_DEPTH_FORMAT` has only the one
                // aspect, for which `DepthOnly` and `All` are equivalent,
                // so always asking for `DepthOnly` here is correct either
                // way.
                let bytes = self.copy_texture_rect_to_cpu_aspect(
                    &depth,
                    0,
                    0,
                    0,
                    def.width,
                    def.height,
                    wgpu::TextureAspect::DepthOnly,
                    raw_bpp,
                )?;
                (bytes, def.width, def.height)
            }
            WireSurfaceFormat::Stencil => {
                // Unlike DEPTH, STENCIL has nothing to read at all on an
                // adapter that fell back to the depth-only format (no
                // adapter support for `DEPTH32FLOAT_STENCIL8` -- see
                // `Renderer::new`'s `depth_format` fallback) -- there is
                // no stencil aspect on that texture for `wgpu` to copy.
                if self.depth_format != INTERNAL_DEPTH_STENCIL_FORMAT {
                    return Err(RenderError::Unimplemented(
                        "READ_PIXELS(STENCIL) on an adapter without combined depth/stencil storage",
                    ));
                }
                let gpu = self
                    .surfaces
                    .get(&(Namespace::Private(state.context_index()), id))
                    .ok_or(RenderError::UnknownObject("surface", id))?;
                let depth = gpu.depth.clone();
                let bytes = self.copy_texture_rect_to_cpu_aspect(
                    &depth,
                    0,
                    0,
                    0,
                    def.width,
                    def.height,
                    wgpu::TextureAspect::StencilOnly,
                    raw_bpp,
                )?;
                (bytes, def.width, def.height)
            }
            _ => {
                // With `CAP_PROGRAMMABLE` and a non-default read
                // framebuffer bound, sources from its `READ_BUFFER`-
                // selected colour attachment instead of the draw
                // surface -- the same source `TEX_COPY_IMAGE` resolves
                // to, by the same rule. `src_z` is the cube-face array
                // layer for a `TextureFace` source, else `0`.
                let Some((src_width, src_height, color, level, src_format, src_z)) =
                    self.resolve_read_source(state)?
                else {
                    // `READ_BUFFER` == `NONE` (or an empty slot): not a
                    // protocol error, no effect (`dest` left unmodified).
                    // An incomplete read framebuffer is instead `Err`
                    // from `resolve_read_source` itself, already
                    // propagated by `?` above.
                    return Ok(());
                };
                // G8: an `RGBA16F` colour attachment converts per "Float
                // and half-float textures"'s own `READ_PIXELS` guarantee
                // ("always converts to whichever destination format the
                // call requests ... clamping to 0..1 only if that
                // destination format itself cannot represent a wider
                // range"). Every `WireSurfaceFormat` this wire defines is
                // 8-bit-channel, so that clamp always applies here --
                // `copy_texture_rect_to_cpu_rgba8` quantizes it once, up
                // front, into the same tightly-packed 4-byte-per-texel
                // `u8` RGBA layout every other source already produces,
                // so `encode_at` below needs no float-aware branch of its
                // own. (`src_z` is always `0` for this format in
                // practice -- a `TextureFace` attachment is never
                // `Rgba16Float`, `resolve_read_source`'s own
                // `debug_assert_eq!` -- but threaded through anyway for
                // the same reason `copy_texture_rect_to_cpu_aspect_z`
                // exists at all.) `TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE`/
                // `BLIT_FRAMEBUFFER` share this exact helper for the same
                // source format.
                let bytes = self.copy_texture_rect_to_cpu_rgba8(
                    &color, src_format, src_z, level, 0, 0, src_width, src_height,
                )?;
                (bytes, src_width, src_height)
            }
        };

        let bottom_up = flags & proto::READ_PIXELS_FLAG_ROWS_BOTTOM_UP != 0;
        for out_row in 0..h {
            let src_row = if bottom_up { h - 1 - out_row } else { out_row };
            let sy = y + src_row;
            let mut row_out = vec![0u8; (w * bpp) as usize];
            for col in 0..w {
                let sx = x + col;
                if sx >= src_width || sy >= src_height {
                    continue;
                }
                let at = (col * bpp) as usize;
                encode_at(&raw, src_width, sx, sy, &mut row_out[at..])?;
            }
            let loc = offset_ref(dest, out_row * row_bytes).ok_or_else(|| {
                RenderError::BadMemory(format!(
                    "READ_PIXELS dest address overflowed 32 bits (row {out_row})"
                ))
            })?;
            if !mem.write(loc, &row_out) {
                return Err(RenderError::BadMemory(format!(
                    "READ_PIXELS write to {loc:?} (row {out_row})"
                )));
            }
        }
        Ok(())
    }

    fn op_surface_readback(
        &mut self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        state: &State,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let id = state.draw_surface();
        let def = *state
            .surface(id)
            .ok_or(RenderError::UnknownObject("surface", id))?;
        let gpu = self
            .surfaces
            .get(&(Namespace::Private(state.context_index()), id))
            .ok_or(RenderError::UnknownObject("surface", id))?;

        let rgba = self.copy_texture_to_cpu(&gpu.color, def.width, def.height)?;

        let bpp = surface_format_bytes_per_pixel(def.format);
        // Each row lands at its own offset inside the surface's backing
        // memory -- address + (y + row) * stride_bytes + x * bpp -- one
        // `mem.write` per row, not the whole rectangle packed at the
        // surface's own base address regardless of x/y. A rectangle away
        // from the origin, or a surface whose stride_bytes carries
        // padding past width * bpp, both need this: the rect's own w * bpp
        // packing is only ever the row *length*, never where the row
        // starts.
        for row in 0..h {
            let mut out_row = vec![0u8; (w * bpp) as usize];
            for col in 0..w {
                let sx = x + col;
                let sy = y + row;
                if sx >= def.width || sy >= def.height {
                    continue;
                }
                let src_at = ((sy * def.width + sx) * 4) as usize;
                let pixel = [
                    rgba[src_at],
                    rgba[src_at + 1],
                    rgba[src_at + 2],
                    rgba[src_at + 3],
                ];
                let dst_at = (col * bpp) as usize;
                encode_pixel_into(def.format, pixel, &mut out_row[dst_at..])?;
            }
            let row_offset = (y + row) * def.stride_bytes + x * bpp;
            let loc = offset_backing(def.backing, row_offset);
            if !mem.write(loc, &out_row) {
                return Err(RenderError::BadMemory(format!(
                    "SURFACE_READBACK write to {loc:?} (row {row})"
                )));
            }
        }
        Ok(())
    }

    /// `QUERY`: the spec's whole contract is "write `result` to `dest`,
    /// as big-endian `f32`s, matrices in column-major order" -- `dispatch`
    /// has already resolved *which* state `what` meant (`resolve_query`),
    /// so there is no GL semantics left to apply here, only the guest
    /// memory write, the same big-endian convention every other
    /// guest-visible value on this wire uses (`docs/internals/c3d.md`'s
    /// "IEEE-754 single precision, big-endian").
    fn op_query(
        &mut self,
        dest: Ref,
        result: QueryResult,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let bytes: Vec<u8> = result.values[..result.count as usize]
            .iter()
            .flat_map(|f| f.to_be_bytes())
            .collect();
        let loc = MemLoc::from_ref(dest);
        if !mem.write(loc, &bytes) {
            return Err(RenderError::BadMemory(format!("QUERY write to {loc:?}")));
        }
        Ok(())
    }

    /// `SHADER_SOURCE`: reads the UTF-8 source text named by `source` and
    /// replaces the shader's previous source and compile result, per the
    /// spec ("replacing any previous source"). Non-UTF-8 bytes are
    /// replaced with the Unicode replacement character rather than
    /// failing the command outright -- the eventual `SHADER_COMPILE` will
    /// fail to parse the mangled text anyway, with a real diagnostic, and
    /// that is a better guest-visible error than a protocol-level one for
    /// what is fundamentally malformed *content*, not a malformed
    /// *command*.
    fn op_shader_source(
        &mut self,
        id: u32,
        source: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let loc = MemLoc::from_ref(source);
        let bytes = mem
            .read(loc, source.length as usize)
            .ok_or_else(|| RenderError::BadMemory(format!("SHADER_SOURCE read from {loc:?}")))?;
        let text = String::from_utf8_lossy(bytes).into_owned();
        let slot = self.shaders.entry((namespace, id)).or_default();
        slot.source = Some(text);
        slot.compiled = None;
        Ok(())
    }

    /// `SHADER_COMPILE`: compiles the shader's current source (empty if
    /// none was ever set via `SHADER_SOURCE`, which naga reports as a
    /// real parse failure -- "no main function" -- rather than this
    /// module inventing a special case for it).
    fn op_shader_compile(
        &mut self,
        id: u32,
        kind: ShaderKind,
        namespace: Namespace,
    ) -> Result<(), RenderError> {
        let key = (namespace, id);
        let source = self
            .shaders
            .get(&key)
            .and_then(|s| s.source.clone())
            .unwrap_or_default();
        let result = glsl::compile(&source, shader_stage(kind));
        self.shaders.entry(key).or_default().compiled = Some(result);
        Ok(())
    }

    /// `PROGRAM_BIND_ATTRIB_LOCATION`: reads the UTF-8 attribute name and
    /// records the requested location, consulted at the next
    /// `PROGRAM_LINK`. See [`ShaderSlot`]'s note on the UTF-8 leniency
    /// above, same reasoning.
    fn op_program_bind_attrib_location(
        &mut self,
        program: u32,
        index: u32,
        name: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let loc = MemLoc::from_ref(name);
        let bytes = mem.read(loc, name.length as usize).ok_or_else(|| {
            RenderError::BadMemory(format!("PROGRAM_BIND_ATTRIB_LOCATION read from {loc:?}"))
        })?;
        let text = String::from_utf8_lossy(bytes).into_owned();
        self.programs
            .entry((namespace, program))
            .or_default()
            .bound_attrib_locations
            .insert(text, index);
        Ok(())
    }

    /// `PROGRAM_LINK`: a program links only if both a vertex and a
    /// fragment shader are attached and each compiled successfully.
    /// There is no cross-stage varying/interface check yet (a real GLES2
    /// link also requires the two stages' varyings to agree) -- that
    /// needs comparing naga modules' I/O, deferred to the milestone that
    /// actually builds a GPU pipeline from a linked program, since it is
    /// meaningless to get right in isolation from that.
    fn op_program_link(
        &mut self,
        program: u32,
        vertex: Option<u32>,
        fragment: Option<u32>,
        namespace: Namespace,
    ) -> Result<(), RenderError> {
        let compiled = |id: Option<u32>| -> Option<bool> {
            let id = id?;
            match self.shaders.get(&(namespace, id))?.compiled.as_ref()? {
                glsl::CompileResult::Ok(_) => Some(true),
                glsl::CompileResult::Err(_) => Some(false),
            }
        };
        let (link_status, info_log) = match (vertex, compiled(vertex), fragment, compiled(fragment))
        {
            (Some(_), Some(true), Some(_), Some(true)) => (true, String::new()),
            (None, _, _, _) => (false, "no vertex shader attached".to_string()),
            (_, _, None, _) => (false, "no fragment shader attached".to_string()),
            (_, Some(false), _, _) => (
                false,
                "vertex shader did not compile successfully".to_string(),
            ),
            (_, _, _, Some(false)) => (
                false,
                "fragment shader did not compile successfully".to_string(),
            ),
            _ => (false, "attached shader has not been compiled".to_string()),
        };
        // Computed defensively (no unwrap/panic on an internal invariant
        // slipping): if a module genuinely can't be found despite
        // link_status being true, the program just reports an empty
        // interface rather than this op failing outright.
        let mut interface = Vec::new();
        let mut attrib_count = 0u32;
        let mut uniform_bindings = Vec::new();
        let mut linked_modules: Option<(naga::Module, naga::Module)> = None;
        if link_status {
            if let (Some(vid), Some(fid)) = (vertex, fragment) {
                if let (Some(vs_slot), Some(fs_slot)) = (
                    self.shaders.get(&(namespace, vid)),
                    self.shaders.get(&(namespace, fid)),
                ) {
                    if let (Some(glsl::CompileResult::Ok(vs)), Some(glsl::CompileResult::Ok(fs))) =
                        (&vs_slot.compiled, &fs_slot.compiled)
                    {
                        let attrib_entries = vertex_shader_inputs_typed(vs);
                        attrib_count = attrib_entries.len() as u32;
                        let (uniform_entries, bindings) = compute_uniform_interface(vs, fs);
                        interface = attrib_entries
                            .into_iter()
                            .map(|(name, location, gl_type)| InterfaceEntry {
                                location,
                                gl_type,
                                array_size: 1,
                                name,
                            })
                            .collect::<Vec<_>>();
                        interface.extend(uniform_entries);
                        uniform_bindings = bindings;
                        linked_modules = Some(((**vs).clone(), (**fs).clone()));
                    }
                }
            }
        }

        // `PROGRAM_GET_BINARY`'s eventual result, built once here rather
        // than re-serialized on every query -- see `ProgramSlot::
        // cached_binary`'s doc comment. Skipped entirely on a device
        // that doesn't support program binaries (`PROGRAM_BINARY_FORMAT`
        // `0`), and on a defensive (should-never-happen) serialization
        // failure: either way `cached_binary` just stays `None`, which
        // `PROGRAM_STATUS`/`PROGRAM_GET_BINARY` already treat as "not
        // available", not an error.
        let cached_binary = match (link_status, PROGRAM_BINARY_FORMAT, &linked_modules) {
            (true, format, Some((vertex_module, fragment_module))) if format != 0 => {
                let blob = ProgramBinaryBlob {
                    vertex_module: vertex_module.clone(),
                    fragment_module: fragment_module.clone(),
                    interface: interface.clone(),
                    attrib_count,
                    uniform_bindings: uniform_bindings.clone(),
                };
                bincode::serialize(&blob).ok()
            }
            _ => None,
        };

        let slot = self.programs.entry((namespace, program)).or_default();
        slot.link_status = link_status;
        slot.validate_status = false; // a new link invalidates any previous validation
        slot.info_log = info_log;
        slot.linked_vertex = if link_status { vertex } else { None };
        slot.linked_fragment = if link_status { fragment } else { None };
        // A fresh PROGRAM_LINK always re-links from attached shaders,
        // discarding any earlier PROGRAM_BINARY load's effect, per spec.
        slot.binary_modules = None;
        slot.interface = interface;
        slot.attrib_count = attrib_count;
        slot.uniform_bindings = uniform_bindings;
        slot.cached_binary = cached_binary;
        // GLES2: a new link invalidates previous uniform values and
        // sampler bindings, same reasoning as validate_status above.
        // Every active uniform gets a zeroed default (real GL's own
        // initial value for a just-linked uniform, before any UNIFORM
        // call) rather than being left unset -- so draw_prog's bind
        // group always has an entry for every binding the shader
        // actually declares, with no "what if it was never set" case to
        // handle separately at draw time.
        slot.uniform_values.clear();
        for (i, entry) in slot
            .interface
            .iter()
            .skip(slot.attrib_count as usize)
            .enumerate()
        {
            let size = gl_type_byte_size(entry.gl_type).unwrap_or(0);
            slot.uniform_values.insert(i as u32, vec![0u8; size]);
        }
        slot.sampler_bindings.clear();
        Ok(())
    }

    /// `PROGRAM_BINARY`: loads `program`'s linked state directly from the
    /// opaque blob at `data`, bypassing compiling/linking from attached
    /// shaders. A `format` not matching this device's own
    /// [`PROGRAM_BINARY_FORMAT`], or a blob that fails to deserialize
    /// despite a matching `format` (corrupt, truncated, or simply never
    /// produced by this exact build), fails exactly like a bad
    /// `PROGRAM_LINK` -- `link_status` `0` with an explanatory info log,
    /// never a protocol error and never a panic, since the blob's
    /// internal structure is guest-supplied and untrusted even when its
    /// `format` happens to match.
    fn op_program_binary(
        &mut self,
        program: u32,
        format: u32,
        data: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let loc = MemLoc::from_ref(data);
        let bytes = mem
            .read(loc, data.length as usize)
            .ok_or_else(|| RenderError::BadMemory(format!("PROGRAM_BINARY read from {loc:?}")))?;

        let fail = |slot: &mut ProgramSlot, info_log: String| {
            slot.link_status = false;
            slot.validate_status = false;
            slot.info_log = info_log;
            slot.linked_vertex = None;
            slot.linked_fragment = None;
            slot.binary_modules = None;
            slot.interface = Vec::new();
            slot.attrib_count = 0;
            slot.uniform_bindings = Vec::new();
            slot.cached_binary = None;
            slot.uniform_values.clear();
            slot.sampler_bindings.clear();
        };

        let slot = self.programs.entry((namespace, program)).or_default();
        if format != PROGRAM_BINARY_FORMAT {
            fail(
                slot,
                "PROGRAM_BINARY format does not match this device's PROGRAM_BINARY_FORMAT"
                    .to_string(),
            );
            return Ok(());
        }
        let blob: ProgramBinaryBlob = match bincode::deserialize(bytes) {
            Ok(blob) => blob,
            Err(err) => {
                fail(
                    slot,
                    format!("PROGRAM_BINARY blob failed to deserialize: {err}"),
                );
                return Ok(());
            }
        };

        slot.link_status = true;
        slot.validate_status = false;
        slot.info_log = String::new();
        slot.linked_vertex = None;
        slot.linked_fragment = None;
        slot.binary_modules = Some((Box::new(blob.vertex_module), Box::new(blob.fragment_module)));
        slot.interface = blob.interface;
        slot.attrib_count = blob.attrib_count;
        slot.uniform_bindings = blob.uniform_bindings;
        slot.cached_binary = Some(bytes.to_vec());
        slot.uniform_values.clear();
        for (i, entry) in slot
            .interface
            .iter()
            .skip(slot.attrib_count as usize)
            .enumerate()
        {
            let size = gl_type_byte_size(entry.gl_type).unwrap_or(0);
            slot.uniform_values.insert(i as u32, vec![0u8; size]);
        }
        slot.sampler_bindings.clear();
        Ok(())
    }

    /// `PROGRAM_GET_BINARY`: writes `format (u32), length (u32), binary
    /// bytes...`. `format`/`length` are both `0` (no bytes) if `program`
    /// is not currently successfully linked -- not an error.
    fn op_program_get_binary(
        &mut self,
        program: u32,
        dest: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let slot = self.programs.entry((namespace, program)).or_default();
        let mut bytes = Vec::new();
        match &slot.cached_binary {
            Some(blob) => {
                bytes.extend_from_slice(&PROGRAM_BINARY_FORMAT.to_be_bytes());
                bytes.extend_from_slice(&(blob.len() as u32).to_be_bytes());
                bytes.extend_from_slice(blob);
            }
            None => {
                bytes.extend_from_slice(&0u32.to_be_bytes());
                bytes.extend_from_slice(&0u32.to_be_bytes());
            }
        }
        let loc = MemLoc::from_ref(dest);
        if !mem.write(loc, &bytes) {
            return Err(RenderError::BadMemory(format!(
                "PROGRAM_GET_BINARY write to {loc:?}"
            )));
        }
        Ok(())
    }

    /// `PROGRAM_VALIDATE`. This milestone has no pipeline-level validation
    /// to perform (no GPU pipeline is built from a linked program yet),
    /// so validation succeeds exactly when the program is linked --
    /// matching GLES2's own "undefined... if not successfully linked"
    /// language, made concrete as "false".
    fn op_program_validate(
        &mut self,
        program: u32,
        namespace: Namespace,
    ) -> Result<(), RenderError> {
        let slot = self.programs.entry((namespace, program)).or_default();
        slot.validate_status = slot.link_status;
        Ok(())
    }

    /// Whether `location` names one of `program`'s currently active
    /// *uniforms* (not attributes -- `slot.interface`'s first
    /// `attrib_count` entries are attributes, per [`InterfaceEntry`]'s
    /// doc comment, and `UNIFORM`/`UNIFORM_SAMPLER` only ever address the
    /// uniform portion). An array uniform's `InterfaceEntry` carries only
    /// its base `location` and `array_size`; every location in
    /// `[location, location + array_size)` addresses one element of it,
    /// mirroring real GL's `glGetUniformLocation("name[i]")` numbering
    /// (`array_size` `0` for a non-array uniform is treated as `1`, one
    /// valid location). `false` for an unknown `program` too -- it
    /// trivially has no active uniforms at all.
    fn uniform_location_is_valid(&self, program: u32, location: u32, namespace: Namespace) -> bool {
        let Some(slot) = self.programs.get(&(namespace, program)) else {
            return false;
        };
        slot.interface[slot.attrib_count as usize..]
            .iter()
            .any(|e| {
                let span = e.array_size.max(1);
                location >= e.location && location < e.location + span
            })
    }

    /// `UNIFORM`. A `location` that doesn't belong to `program`'s current
    /// uniform interface -- including one stale after a relink that
    /// changed it -- is `GL_INVALID_OPERATION` (c3d.md's GL errors
    /// section), not a protocol error: a misuse of a still-valid object,
    /// left otherwise unapplied.
    fn op_uniform(
        &mut self,
        program: u32,
        location: u32,
        _type_: u32,
        _count: u32,
        values: &[u8],
        namespace: Namespace,
    ) -> Result<(), RenderError> {
        if !self.uniform_location_is_valid(program, location, namespace) {
            return Err(RenderError::GlError(state::GlError::InvalidOperation));
        }
        let slot = self
            .programs
            .get_mut(&(namespace, program))
            .expect("checked above");
        let native: Vec<u8> = values
            .chunks_exact(4)
            .flat_map(|w| w.iter().rev().copied())
            .collect();
        slot.uniform_values.insert(location, native);
        Ok(())
    }

    /// `UNIFORM_SAMPLER`. See `ProgramSlot::sampler_bindings`'s doc
    /// comment: applied by `draw_prog` at the next programmable draw.
    /// Same `GL_INVALID_OPERATION` rule as [`Self::op_uniform`] for a
    /// `location` outside `program`'s current uniform interface.
    fn op_uniform_sampler(
        &mut self,
        program: u32,
        location: u32,
        unit: u32,
        namespace: Namespace,
    ) -> Result<(), RenderError> {
        if !self.uniform_location_is_valid(program, location, namespace) {
            return Err(RenderError::GlError(state::GlError::InvalidOperation));
        }
        let slot = self
            .programs
            .get_mut(&(namespace, program))
            .expect("checked above");
        slot.sampler_bindings.insert(location, unit);
        Ok(())
    }

    /// `PROGRAM_INTERFACE`.
    fn op_program_interface(
        &mut self,
        program: u32,
        dest: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let slot = self.programs.entry((namespace, program)).or_default();
        let uniform_count = slot.interface.len() as u32 - slot.attrib_count;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&slot.attrib_count.to_be_bytes());
        bytes.extend_from_slice(&uniform_count.to_be_bytes());
        for entry in &slot.interface {
            bytes.extend_from_slice(&(entry.location as i32).to_be_bytes());
            bytes.extend_from_slice(&entry.gl_type.to_be_bytes());
            bytes.extend_from_slice(&entry.array_size.to_be_bytes());
            bytes.extend_from_slice(&(entry.name.len() as u32).to_be_bytes());
            bytes.extend_from_slice(entry.name.as_bytes());
        }
        let loc = MemLoc::from_ref(dest);
        if !mem.write(loc, &bytes) {
            return Err(RenderError::BadMemory(format!(
                "PROGRAM_INTERFACE write to {loc:?}"
            )));
        }
        Ok(())
    }

    fn op_shader_status(
        &mut self,
        shader: u32,
        dest: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let (compile_status, log) = match self
            .shaders
            .get(&(namespace, shader))
            .and_then(|s| s.compiled.as_ref())
        {
            Some(glsl::CompileResult::Ok(_)) => (1u32, String::new()),
            Some(glsl::CompileResult::Err(log)) => (0u32, log.clone()),
            None => (0u32, "not compiled".to_string()),
        };
        let mut bytes = Vec::with_capacity(8 + log.len());
        bytes.extend_from_slice(&compile_status.to_be_bytes());
        bytes.extend_from_slice(&(log.len() as u32).to_be_bytes());
        bytes.extend_from_slice(log.as_bytes());
        let loc = MemLoc::from_ref(dest);
        if !mem.write(loc, &bytes) {
            return Err(RenderError::BadMemory(format!(
                "SHADER_STATUS write to {loc:?}"
            )));
        }
        Ok(())
    }

    /// `FRAMEBUFFER_STATUS`: writes `status` (already resolved from pure
    /// state at dispatch time by [`dispatch::Context::apply`] -- see
    /// [`RenderOp::FramebufferStatus`]'s doc comment -- no GPU resource
    /// involved) to `dest` as one `u32`.
    fn op_framebuffer_status(
        &mut self,
        dest: Ref,
        status: u32,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let loc = MemLoc::from_ref(dest);
        if !mem.write(loc, &status.to_be_bytes()) {
            return Err(RenderError::BadMemory(format!(
                "FRAMEBUFFER_STATUS write to {loc:?}"
            )));
        }
        Ok(())
    }

    /// `SYNC_STATUS`: `status` was already resolved at dispatch time
    /// (`RenderOp::SyncStatus`'s doc comment) -- this just writes it, the
    /// same shape as [`Self::op_framebuffer_status`].
    fn op_sync_status(
        &mut self,
        dest: Ref,
        status: u32,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let loc = MemLoc::from_ref(dest);
        if !mem.write(loc, &status.to_be_bytes()) {
            return Err(RenderError::BadMemory(format!(
                "SYNC_STATUS write to {loc:?}"
            )));
        }
        Ok(())
    }

    fn op_program_status(
        &mut self,
        program: u32,
        dest: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let slot = self.programs.entry((namespace, program)).or_default();
        let binary_length = slot.cached_binary.as_ref().map_or(0, |b| b.len() as u32);
        let mut bytes = Vec::with_capacity(16 + slot.info_log.len());
        bytes.extend_from_slice(&(slot.link_status as u32).to_be_bytes());
        bytes.extend_from_slice(&(slot.validate_status as u32).to_be_bytes());
        bytes.extend_from_slice(&binary_length.to_be_bytes());
        bytes.extend_from_slice(&(slot.info_log.len() as u32).to_be_bytes());
        bytes.extend_from_slice(slot.info_log.as_bytes());
        let loc = MemLoc::from_ref(dest);
        if !mem.write(loc, &bytes) {
            return Err(RenderError::BadMemory(format!(
                "PROGRAM_STATUS write to {loc:?}"
            )));
        }
        Ok(())
    }

    /// `BUFFER_DATA`: (re)allocates the buffer's storage. A null ref
    /// (address `0`, length `0`, per the spec's "allocates uninitialised
    /// storage") stores `size` zero bytes without touching `mem` at all;
    /// otherwise `size` bytes are read from `data` and become the
    /// buffer's contents verbatim (still big-endian wire bytes -- see
    /// `Renderer::buffers`'s doc comment for why no conversion happens
    /// here), replacing whatever the id previously held.
    fn op_buffer_data(
        &mut self,
        id: u32,
        size: u32,
        data: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let bytes = if data.address == 0 && data.length == 0 {
            vec![0u8; size as usize]
        } else {
            let loc = MemLoc::from_ref(data);
            mem.read(loc, size as usize)
                .ok_or_else(|| RenderError::BadMemory(format!("BUFFER_DATA read from {loc:?}")))?
                .to_vec()
        };
        self.buffers.insert((namespace, id), bytes);
        Ok(())
    }

    /// `BUFFER_SUBDATA`: replaces `size` bytes at `offset` in an existing
    /// buffer. `GL_INVALID_OPERATION`-shaped (`UnknownObject`) if the
    /// buffer has never had `BUFFER_DATA` allocate it -- there is nothing
    /// to write a sub-range of yet; `ShortPayload` if the range doesn't
    /// fit the buffer's current size.
    fn op_buffer_subdata(
        &mut self,
        id: u32,
        offset: u32,
        size: u32,
        data: Ref,
        namespace: Namespace,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let loc = MemLoc::from_ref(data);
        let src = mem
            .read(loc, size as usize)
            .ok_or_else(|| RenderError::BadMemory(format!("BUFFER_SUBDATA read from {loc:?}")))?
            .to_vec();
        let buffer = self
            .buffers
            .get_mut(&(namespace, id))
            .ok_or(RenderError::UnknownObject("buffer", id))?;
        let (offset, size) = (offset as usize, size as usize);
        let Some(dest) = buffer.get_mut(offset..offset + size) else {
            return Err(RenderError::ShortPayload("BUFFER_SUBDATA range"));
        };
        dest.copy_from_slice(&src);
        Ok(())
    }

    fn op_draw_arrays_prog(
        &mut self,
        prim: PrimitiveType,
        first: u32,
        count: u32,
        state: &State,
    ) -> Result<(), RenderError> {
        let base_indices: Vec<u32> = (first..first + count).collect();
        self.draw_prog(prim, count, &base_indices, state)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn op_draw_elements_prog(
        &mut self,
        prim: PrimitiveType,
        count: u32,
        index_type: u32,
        base_vertex: i32,
        index_ref: Ref,
        state: &State,
        mem: &mut dyn Memory,
    ) -> Result<(), RenderError> {
        let loc = MemLoc::from_ref(index_ref);
        // G10: UNSIGNED_INT joins the other two -- DRAW_ELEMENTS (the
        // fixed-function tier's own equivalent) already accepts all
        // three unconditionally, baseline, and this gap turned out to
        // have no real tie to GLSL ES 3.00/SHADER_LANGS_SUPPORTED at all
        // (GL_OES_element_index_uint is an independent GLES2 extension)
        // -- see c3d.md's draft-history entry for the full reasoning.
        let bytes_per_index = match index_type {
            GL_UNSIGNED_BYTE => 1,
            GL_UNSIGNED_SHORT => 2,
            GL_UNSIGNED_INT => 4,
            other => {
                return Err(RenderError::Unimplemented(
                    "DRAW_ELEMENTS_PROG index_type (only UNSIGNED_BYTE/UNSIGNED_SHORT/UNSIGNED_INT are spec'd for this tier)",
                ))
                .inspect_err(|_| log::warn!("c3d: DRAW_ELEMENTS_PROG index_type {other:#x}"));
            }
        };
        let needed = count as usize * bytes_per_index;
        let bytes = mem.read(loc, needed).ok_or_else(|| {
            RenderError::BadMemory(format!("DRAW_ELEMENTS_PROG read from {loc:?}"))
        })?;
        // DRAW_ELEMENTS_BASE_VERTEX_PROG (0x0C02): the offset is added
        // HERE, to the decoded index, rather than handed to wgpu's own
        // `draw_indexed` base_vertex parameter -- which would be wrong,
        // not merely different. The vertex buffer `draw_prog` binds is
        // not the guest's buffer: it is a fresh per-draw repack, densely
        // identity-mapped from guest vertex 0 and sized exactly
        // `max(index) + 1` (see `draw_prog`). A non-zero native
        // base_vertex would therefore index past the end of a buffer
        // that was never built to hold those vertices. Offsetting the
        // index instead makes `vertex_count` grow to cover the shifted
        // range automatically, so the repack picks up precisely the
        // guest vertices GL says should be fetched -- for buffer-backed
        // and constant attributes alike.
        //
        // Summed in i64: `base_vertex` is signed and an index is a full
        // u32, so neither an i32 nor a u32 add can hold every legal
        // pair. A negative sum is E_BAD_ARG per the spec row -- it is
        // nonsense rather than the merely-undefined fetch an index past
        // the end of a slot is, and left unchecked it would wrap into a
        // ~4-billion-vertex index and a correspondingly absurd repack.
        let mut base_indices: Vec<u32> = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let raw = read_index(bytes, i * bytes_per_index, index_type).unwrap_or(0);
            let sum = raw as i64 + base_vertex as i64;
            if sum < 0 {
                return Err(RenderError::GlError(state::GlError::InvalidValue))
                    .inspect_err(|_| {
                        log::warn!(
                            "c3d: DRAW_ELEMENTS_BASE_VERTEX_PROG index {raw} + \
                             base_vertex {base_vertex} is negative"
                        )
                    });
            }
            base_indices.push(sum as u32);
        }
        self.draw_prog(prim, count, &base_indices, state)
    }

    /// The post-decode draw pipeline shared by `DRAW_ARRAYS_PROG` and
    /// `DRAW_ELEMENTS_PROG`: `base_indices` is the per-draw vertex index
    /// sequence before primitive expansion (`first..first+count` for the
    /// arrays form, the guest's own decoded index array for the elements
    /// form). [`primitive_index_order`] -- the same function the
    /// fixed-function draw path uses to expand `TRIANGLE_FAN`/`QUADS`/etc.
    /// into `wgpu`'s native topology set -- then composes with it to
    /// produce the actual GPU index buffer, so the expansion logic is
    /// shared rather than reimplemented here.
    ///
    /// Builds and submits a fresh `wgpu::RenderPipeline` on every call --
    /// no cache, unlike the fixed-function path's `PipelineKey`. This is
    /// a deliberate scope cut for the first working vertical slice, not
    /// an oversight: caching would need a key covering the linked
    /// program's identity, the full vertex-buffer layout (which can vary
    /// per draw with the current attribute state) and the raster state
    /// below, and getting that key wrong silently reuses a stale
    /// pipeline -- a correctness bug, not just a missed optimisation.
    /// Revisit once a real workload shows this costs something
    /// measurable (the proposal's own staged plan defers exactly this
    /// kind of optimisation to "Phase 6: optimize from measurements").
    fn draw_prog(
        &mut self,
        prim: PrimitiveType,
        count: u32,
        base_indices: &[u32],
        state: &State,
    ) -> Result<(), RenderError> {
        let program_id = state.current_program();
        let Some(prog) = self.programs.get(&(state.namespace(), program_id)) else {
            return Ok(()); // never linked; a draw with it current has no effect
        };
        if !prog.link_status {
            return Ok(());
        }
        // A program loaded via `PROGRAM_BINARY` owns its compiled modules
        // directly (`binary_modules`); a normally `PROGRAM_LINK`ed one is
        // looked up by shader id instead, as before -- see
        // `ProgramSlot::binary_modules`'s doc comment for why these are
        // two separate paths rather than one.
        let (mut vs_module, mut fs_module) = if let Some((vs, fs)) = &prog.binary_modules {
            ((**vs).clone(), (**fs).clone())
        } else {
            let (Some(vs_id), Some(fs_id)) = (prog.linked_vertex, prog.linked_fragment) else {
                return Ok(());
            };
            let vs_module = match self
                .shaders
                .get(&(state.namespace(), vs_id))
                .and_then(|s| s.compiled.as_ref())
            {
                Some(glsl::CompileResult::Ok(m)) => (**m).clone(),
                _ => return Ok(()), // shader destroyed or re-sourced since link
            };
            let fs_module = match self
                .shaders
                .get(&(state.namespace(), fs_id))
                .and_then(|s| s.compiled.as_ref())
            {
                Some(glsl::CompileResult::Ok(m)) => (**m).clone(),
                _ => return Ok(()),
            };
            (vs_module, fs_module)
        };
        // G10, `CLIP_CONTROL`: applied to this fresh per-draw clone, not
        // the cached compiled module -- see `glsl::apply_clip_control_
        // remap`'s own doc comment for why (the mode can change between
        // two draws of the same already-linked program).
        glsl::apply_clip_control_remap(
            &mut vs_module,
            state.raster.clip_control == state::ClipControl::ZeroToOne,
        );
        let bound_attrib_locations = prog.bound_attrib_locations.clone();
        let uniform_bindings = prog.uniform_bindings.clone();
        let uniform_values: Vec<Vec<u8>> = (0..uniform_bindings.len() as u32)
            .map(|i| prog.uniform_values.get(&i).cloned().unwrap_or_default())
            .collect();
        let sampler_bindings = prog.sampler_bindings.clone();
        let interface = prog.interface.clone();
        let attrib_count = prog.attrib_count;
        // `TEX_PARAMF`'s `TEXTURE_LOD_BIAS`: resolved here, before this
        // draw's fragment shader module is built below, rather than
        // reusing `sampler_textures` further down (which resolves the
        // same sampler-uniform/bound-texture correspondence again, for
        // bind-group construction) -- that happens only AFTER this
        // draw's shader modules already exist. Array elements beyond
        // the first (a `uniform sampler2D tex[N];` array uniform) all
        // share element 0's own bias, a documented simplification: a
        // per-element bias would need tracing which array index each
        // `ImageSample` call site actually used, not just which
        // BINDING it samples from (`glsl::apply_lod_bias`'s own doc
        // comment). See `glsl::apply_lod_bias` for why this needs no
        // new per-draw uniform/bind-group entry either way -- the bias
        // is baked into the shader module itself, a texture-OBJECT
        // property already readable at this point.
        let lod_bias_by_binding: Vec<(u32, f32)> = uniform_bindings
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                if !b.is_sampler {
                    return None;
                }
                let binding = b.fragment_binding?;
                let unit = sampler_bindings.get(&(i as u32)).copied().unwrap_or(0);
                let bias = state
                    .texture_units
                    .get(unit as usize)
                    .and_then(|u| state.texture(u.bound_texture))
                    .map(|t| t.lod_bias)
                    .unwrap_or(0.0);
                Some((binding, bias))
            })
            .collect();
        glsl::apply_lod_bias(&mut fs_module, &lod_bias_by_binding);
        let frag_locations = fragment_output_locations(&fs_module);

        let (topology, order) = primitive_index_order(prim, count as usize)?;
        if order.is_empty() {
            return Ok(());
        }
        let final_indices: Vec<u32> = order
            .iter()
            .map(|&i| {
                base_indices
                    .get(i)
                    .copied()
                    .ok_or(RenderError::ShortPayload("programmable draw vertex index"))
            })
            .collect::<Result<_, _>>()?;

        let Some((
            target_width,
            target_height,
            color_views,
            depth_view,
            persistent_depth,
            target_samples,
            depth_texture_target,
        )) = self.resolve_draw_target(state)?
        else {
            // A programmable draw against an incomplete bound framebuffer
            // is not a protocol error, but it has no effect AND sets
            // GL_INVALID_FRAMEBUFFER_OPERATION -- required detection, per
            // c3d.md's GL errors section and `DRAW_ARRAYS_PROG`'s own row.
            return Err(RenderError::GlError(
                state::GlError::InvalidFramebufferOperation,
            ));
        };

        // One `wgpu::VertexBufferLayout`/bound buffer per shader input,
        // located by name (remapped through `PROGRAM_BIND_ATTRIB_LOCATION`
        // if the guest called it, else naga's own declaration-order
        // assignment -- confirmed directly: an unbound `attribute vec4
        // position;` gets location 0).
        // Every referenced vertex, 0..=the highest index the (expanded)
        // draw touches: simplest correct bound for the fresh per-draw
        // buffer built below, not necessarily the tightest one.
        let vertex_count = final_indices
            .iter()
            .copied()
            .max()
            .map_or(0, |m| m as usize + 1);

        let inputs = vertex_shader_inputs_typed(&vs_module);
        let mut layouts = Vec::with_capacity(inputs.len());
        let mut gpu_buffers = Vec::with_capacity(inputs.len());
        for (shader_location, (name, naga_location, gl_type)) in inputs.iter().enumerate() {
            let attrib_index = bound_attrib_locations
                .get(name)
                .copied()
                .unwrap_or(*naga_location);
            let attrib = state.vertex_attrib(attrib_index);
            let pointer = attrib
                .filter(|a| a.enabled)
                .and_then(|a| a.pointer.as_ref());
            let (stride, format, gpu_buffer) = if let Some(pointer) = pointer {
                let Some(format) =
                    vertex_attrib_wgpu_format(pointer.type_, pointer.size, pointer.normalized)
                else {
                    return Err(RenderError::Unimplemented(
                        "VERTEX_ATTRIB_POINTER type/size/normalized combination with no direct wgpu vertex format",
                    ));
                };
                let raw = self
                    .buffers
                    .get(&(state.namespace(), pointer.buffer))
                    .ok_or(RenderError::UnknownObject("buffer", pointer.buffer))?;
                let component_bytes = component_byte_size(pointer.type_);
                let read_stride = if pointer.stride_bytes == 0 {
                    pointer.size as usize * component_bytes
                } else {
                    pointer.stride_bytes as usize
                };
                // The wire is big-endian throughout, per the spec's own
                // convention ("the 68k never byte-swaps") -- vertex array
                // bytes are no exception, but `wgpu`'s vertex-fetch formats
                // assume host-native (little-endian, on every real target)
                // byte order, with no "big-endian" format variant to ask
                // for. Converting per element here, at draw time, is the
                // one point `VERTEX_ATTRIB_POINTER`'s type is actually
                // known (`Renderer::buffers`'s doc comment explains why it
                // can't happen earlier, at upload time).
                // Bound-check BEFORE allocating, not only while reading.
                // The loop below already fails cleanly on a short buffer
                // (`raw.get(..)` -> ShortPayload), but `vertex_count`
                // comes from the largest index the draw names, so without
                // this a wild index -- or, now, an innocuous index plus a
                // large `base_vertex` -- would ask for a multi-gigabyte
                // `with_capacity` and abort the process before the read
                // ever got the chance to reject it. Same resulting error,
                // raised early enough to be survivable.
                let last_vertex_end = vertex_count.checked_sub(1).and_then(|last| {
                    last.checked_mul(read_stride)?
                        .checked_add(pointer.offset as usize)?
                        .checked_add(pointer.size as usize * component_bytes)
                });
                match last_vertex_end {
                    Some(end) if end <= raw.len() => {}
                    // vertex_count == 0 draws nothing and needs no bytes.
                    None if vertex_count == 0 => {}
                    _ => {
                        return Err(RenderError::ShortPayload(
                            "programmable draw vertex attribute data",
                        ));
                    }
                }
                let mut gpu_bytes =
                    Vec::with_capacity(vertex_count * pointer.size as usize * component_bytes);
                for v in 0..vertex_count {
                    let base = pointer.offset as usize + v * read_stride;
                    for c in 0..pointer.size as usize {
                        let at = base + c * component_bytes;
                        let Some(src) = raw.get(at..at + component_bytes) else {
                            return Err(RenderError::ShortPayload(
                                "programmable draw vertex attribute data",
                            ));
                        };
                        gpu_bytes.extend(src.iter().rev());
                    }
                }
                let gpu_buffer =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("c3d programmable vertex attribute buffer"),
                            contents: &gpu_bytes,
                            usage: wgpu::BufferUsages::VERTEX,
                        });
                (
                    (pointer.size as usize * component_bytes) as u64,
                    format,
                    gpu_buffer,
                )
            } else {
                // Disabled (or enabled with no buffer pointer ever set,
                // which the spec leaves undefined for a real guest but
                // which this renderer treats the same as disabled rather
                // than reading uninitialised GPU memory): `VERTEX_ATTRIB_
                // ENABLE`'s "a disabled slot's draw-time value is its
                // constant" (`VERTEX_ATTRIB_CONSTANT`, GLES2's initial
                // `(0, 0, 0, 1)` when never set). A buffer filled with
                // that constant, repeated for every vertex the draw
                // touches, reuses every other mechanism below unchanged
                // (pipeline layout, vertex buffer binding) rather than
                // threading a second, uniform-based input path through
                // the shader template.
                let constant = attrib.map_or([0.0, 0.0, 0.0, 1.0], |a| a.constant);
                let Some((format, components)) = constant_attrib_wgpu_format(*gl_type) else {
                    return Err(RenderError::Unimplemented(
                        "programmable draw vertex shader input type with no direct wgpu vertex format for a constant attribute",
                    ));
                };
                let mut gpu_bytes = Vec::with_capacity(vertex_count * components * 4);
                for _ in 0..vertex_count {
                    for c in &constant[..components] {
                        gpu_bytes.extend_from_slice(&c.to_le_bytes());
                    }
                }
                let gpu_buffer =
                    self.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("c3d programmable constant vertex attribute buffer"),
                            contents: &gpu_bytes,
                            usage: wgpu::BufferUsages::VERTEX,
                        });
                ((components * 4) as u64, format, gpu_buffer)
            };
            gpu_buffers.push(gpu_buffer);
            layouts.push((stride, format, shader_location as u32));
        }

        let vs_shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("c3d programmable vertex shader"),
                source: wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(vs_module)),
            });
        let fs_shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("c3d programmable fragment shader"),
                source: wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(fs_module)),
            });

        let vertex_attrs: Vec<[wgpu::VertexAttribute; 1]> = layouts
            .iter()
            .map(|&(_, format, shader_location)| {
                [wgpu::VertexAttribute {
                    format,
                    offset: 0,
                    shader_location,
                }]
            })
            .collect();
        let vertex_buffers: Vec<wgpu::VertexBufferLayout> = layouts
            .iter()
            .zip(&vertex_attrs)
            .map(|(&(stride, _, _), attrs)| wgpu::VertexBufferLayout {
                array_stride: stride,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: attrs,
            })
            .collect();

        // Every `sampler2D`/`samplerCube` uniform's bound texture unit(s)
        // (`UNIFORM_SAMPLER`, defaulting to unit 0 exactly like GLES2's
        // own "a sampler uniform's initial value is 0" rule, since
        // `sampler_bindings` has no zeroed-default entry the way
        // `uniform_values` does). A sampler *array* uniform
        // (`uniform sampler2D tex[N];`) occupies `N` consecutive
        // locations starting at its own (its element `0`'s), exactly
        // like a real GLES2 `glGetUniformLocation("tex[i]")` -- each is
        // independently settable via its own `UNIFORM_SAMPLER` call, so
        // `texture_ids` below collects one resolved texture per element.
        // A sampler uniform (or any one array element) whose unit has no
        // bound texture object makes the draw a no-op, same reasoning as
        // the "shader destroyed since link" early returns above -- there
        // is nothing correct to bind.
        let mut sampler_textures: Vec<(UniformBinding, TexKind, Vec<u32>)> = Vec::new();
        for (i, binding) in uniform_bindings.iter().enumerate() {
            if !binding.is_sampler {
                continue;
            }
            let interface_entry = interface.get(attrib_count as usize + i);
            let gl_type = interface_entry.map(|e| e.gl_type).unwrap_or(GL_SAMPLER_2D);
            let want_kind = if gl_type == GL_SAMPLER_CUBE {
                TexKind::Cube
            } else {
                TexKind::Flat
            };
            let array_len = interface_entry.map_or(1, |e| e.array_size).max(1);
            if array_len > 1 && !self.texture_binding_array_supported {
                return Err(RenderError::Unimplemented(
                    "programmable draw sampling a sampler array (this adapter lacks wgpu::Features::TEXTURE_BINDING_ARRAY)",
                ));
            }
            let mut texture_ids = Vec::with_capacity(array_len as usize);
            for elem in 0..array_len {
                let unit = sampler_bindings
                    .get(&(i as u32 + elem))
                    .copied()
                    .unwrap_or(0);
                let texture_id = state
                    .texture_units
                    .get(unit as usize)
                    .map(|u| u.bound_texture)
                    .unwrap_or(0);
                // A `samplerCube` uniform reading a unit bound to a 2D
                // texture (or vice versa) is `GL_INVALID_OPERATION` and
                // the draw has no effect (`c3d-cmd-textures`'s
                // "Binding") -- treated here, like an unbound unit, as a
                // silent no-op; this renderer does not yet set `GL_ERROR`
                // for a draw-time-only GL error detected this deep into
                // bind-group construction (the same pre-existing gap as
                // an incomplete-framebuffer draw's `GL_INVALID_
                // FRAMEBUFFER_OPERATION`, which `resolve_draw_target`
                // also doesn't set).
                match self.textures.get(&(state.namespace(), texture_id)) {
                    Some(tex) if tex.kind == want_kind => {}
                    _ => return Ok(()),
                }
                texture_ids.push(texture_id);
            }
            sampler_textures.push((binding.clone(), want_kind, texture_ids));
        }
        // Ensure each bound texture's sampler exists in the cache before
        // building any bind group entries -- `Renderer::sampler` needs
        // `&mut self`, so this has to happen before the entries below
        // borrow `self.textures`/`self.sampler_cache` immutably (mirrors
        // `submit_draw`'s identical ensure-then-look-up split).
        // G8: a texture unit bound to a 32-bit float format (`RGBA32F`/
        // `RGB32F`/`LA32F`/`L32F`/`A32F`) is sampled nearest-only, always
        // -- `wgpu`'s own unfilterable-by-default rule for `Rgba32Float`
        // (see `texture_wgpu_format`'s doc comment), and conveniently
        // the exact behaviour c3d.md's "Float and half-float textures"
        // already licenses a device to pick regardless of the bound
        // `TEX_PARAM` filter, matching the real `ladislawv/ogles2`
        // driver's own documented deviation. `wgpu` further requires a
        // `NonFiltering`-bound sampler to itself use only `Nearest`
        // filter modes, so the sampler key is forced here, not just the
        // bind-group-layout's `sample_type` below -- both must agree.
        let all_filterable: Vec<bool> = sampler_textures
            .iter()
            .map(|(_, _, texture_ids)| {
                texture_ids.iter().all(|id| {
                    self.textures
                        .get(&(state.namespace(), *id))
                        .is_none_or(|t| t.format != wgpu::TextureFormat::Rgba32Float)
                })
            })
            .collect();
        let mut sampler_keys: Vec<Vec<SamplerKey>> = Vec::with_capacity(sampler_textures.len());
        for ((_, _, texture_ids), &filterable) in sampler_textures.iter().zip(&all_filterable) {
            let mut keys = Vec::with_capacity(texture_ids.len());
            for &texture_id in texture_ids {
                let obj = state.texture(texture_id);
                let (ws, wt, min, aniso) = obj
                    .map(|t| (t.wrap_s, t.wrap_t, t.min_filter, t.max_anisotropy))
                    .unwrap_or((TexWrap::Repeat, TexWrap::Repeat, TexFilter::Linear, 1.0));
                let key: SamplerKey = if filterable {
                    (
                        tex_wrap_to_address_mode(ws),
                        tex_wrap_to_address_mode(wt),
                        tex_filter_to_wgpu(min),
                        tex_filter_mipmap_mode(min),
                        aniso.round() as u16,
                    )
                } else {
                    (
                        tex_wrap_to_address_mode(ws),
                        tex_wrap_to_address_mode(wt),
                        wgpu::FilterMode::Nearest,
                        None,
                        1,
                    )
                };
                self.sampler(key.0, key.1, key.2, key.3, key.4);
                keys.push(key);
            }
            sampler_keys.push(keys);
        }

        // One uniform buffer per active plain-value uniform (group 0),
        // bound at each stage's own naga binding number -- a uniform used
        // by both stages gets two bind-group entries pointing at the same
        // buffer, exactly matching `glsl.rs`'s disjoint per-stage binding
        // ranges. Every active uniform already has a value (a zeroed
        // default from PROGRAM_LINK if never set -- see op_program_link's
        // doc comment), so there is no "unset" case to special-case here.
        // Sampler uniforms (`is_sampler`) are excluded here -- their
        // texture/sampler pair is bound below instead, from
        // `sampler_textures`/`sampler_keys`.
        let mut uniform_gpu_buffers = Vec::with_capacity(uniform_bindings.len());
        let mut bind_group_layout_entries = Vec::new();
        let mut bind_group_slot_buffers: Vec<(u32, usize)> = Vec::new();
        for (binding, value) in uniform_bindings.iter().zip(&uniform_values) {
            if binding.is_sampler {
                continue;
            }
            let buf_index = uniform_gpu_buffers.len();
            uniform_gpu_buffers.push(self.device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("c3d programmable uniform buffer"),
                    contents: value,
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            ));
            for (slot, visibility) in [
                (binding.vertex_binding, wgpu::ShaderStages::VERTEX),
                (binding.fragment_binding, wgpu::ShaderStages::FRAGMENT),
            ] {
                let Some(slot) = slot else { continue };
                bind_group_layout_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: slot,
                    visibility,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
                bind_group_slot_buffers.push((slot, buf_index));
            }
        }
        // `Vec<u32>`/`Vec<SamplerKey>` of length `1` for an ordinary
        // scalar sampler uniform (using a plain `TextureView`/`Sampler`
        // resource below, exactly as before this type's array support
        // existed -- no `wgpu` feature required, unchanged on every
        // adapter), longer for a sampler array (using `TextureViewArray`/
        // `SamplerArray`, gated on `texture_binding_array_supported`
        // above).
        let mut bind_group_slot_textures: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut bind_group_slot_samplers: Vec<(u32, Vec<SamplerKey>)> = Vec::new();
        for (((binding, want_kind, texture_ids), keys), &filterable) in sampler_textures
            .iter()
            .zip(&sampler_keys)
            .zip(&all_filterable)
        {
            let array_count =
                std::num::NonZeroU32::new(texture_ids.len() as u32).filter(|n| n.get() > 1);
            let view_dimension = match want_kind {
                TexKind::Flat => wgpu::TextureViewDimension::D2,
                TexKind::Cube => wgpu::TextureViewDimension::Cube,
            };
            for (slot, visibility) in [
                (binding.vertex_binding, wgpu::ShaderStages::VERTEX),
                (binding.fragment_binding, wgpu::ShaderStages::FRAGMENT),
            ] {
                let Some(slot) = slot else { continue };
                bind_group_layout_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: slot,
                    visibility,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable },
                        view_dimension,
                        multisampled: false,
                    },
                    count: array_count,
                });
                bind_group_slot_textures.push((slot, texture_ids.clone()));
            }
            // G8: a `NonFiltering` sampler binding pairs with the
            // `filterable: false` texture entry above (`Rgba32Float`) --
            // `wgpu` requires the two to agree.
            let sampler_binding_type = if filterable {
                wgpu::SamplerBindingType::Filtering
            } else {
                wgpu::SamplerBindingType::NonFiltering
            };
            for (slot, visibility) in [
                (binding.vertex_sampler_binding, wgpu::ShaderStages::VERTEX),
                (
                    binding.fragment_sampler_binding,
                    wgpu::ShaderStages::FRAGMENT,
                ),
            ] {
                let Some(slot) = slot else { continue };
                bind_group_layout_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: slot,
                    visibility,
                    ty: wgpu::BindingType::Sampler(sampler_binding_type),
                    count: array_count,
                });
                bind_group_slot_samplers.push((slot, keys.clone()));
            }
        }
        let uniform_bind_group = if bind_group_layout_entries.is_empty() {
            None
        } else {
            let layout = self
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("c3d programmable uniform bind group layout"),
                    entries: &bind_group_layout_entries,
                });
            let mut entries: Vec<wgpu::BindGroupEntry> = bind_group_slot_buffers
                .iter()
                .map(|&(binding, idx)| wgpu::BindGroupEntry {
                    binding,
                    resource: uniform_gpu_buffers[idx].as_entire_binding(),
                })
                .collect();
            // One `Vec<&TextureView>`/`Vec<&Sampler>` per slot, kept
            // alive until `create_bind_group` below runs: `wgpu`'s array
            // resource variants borrow the slice itself, not just its
            // elements, so the `Vec`s need to outlive the `BindGroupEntry`
            // that references them.
            let texture_views: Vec<Vec<&wgpu::TextureView>> = bind_group_slot_textures
                .iter()
                .map(|(_, ids)| {
                    ids.iter()
                        .map(|id| &self.textures[&(state.namespace(), *id)].view)
                        .collect()
                })
                .collect();
            entries.extend(bind_group_slot_textures.iter().zip(&texture_views).map(
                |(&(binding, _), views)| wgpu::BindGroupEntry {
                    binding,
                    resource: if let [view] = views[..] {
                        wgpu::BindingResource::TextureView(view)
                    } else {
                        wgpu::BindingResource::TextureViewArray(views)
                    },
                },
            ));
            let samplers: Vec<Vec<&wgpu::Sampler>> = bind_group_slot_samplers
                .iter()
                .map(|(_, keys)| {
                    keys.iter()
                        .map(|key| self.sampler_cache.get(key).expect("just ensured"))
                        .collect()
                })
                .collect();
            entries.extend(bind_group_slot_samplers.iter().zip(&samplers).map(
                |(&(binding, _), samps)| wgpu::BindGroupEntry {
                    binding,
                    resource: if let [samp] = samps[..] {
                        wgpu::BindingResource::Sampler(samp)
                    } else {
                        wgpu::BindingResource::SamplerArray(samps)
                    },
                },
            ));
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("c3d programmable uniform bind group"),
                layout: &layout,
                entries: &entries,
            });
            Some((layout, bind_group))
        };

        let bind_group_layouts: &[Option<&wgpu::BindGroupLayout>] = match &uniform_bind_group {
            Some((layout, _)) => &[Some(layout)],
            None => &[],
        };
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("c3d programmable pipeline layout"),
                bind_group_layouts,
                immediate_size: 0,
            });

        let blend = if state.enables.blend {
            Some(wgpu::BlendState {
                color: blend_component_for(
                    BlendEquationKey::from(state.raster.blend_equation).to_wgpu(),
                    BlendFactorKey::from(state.raster.blend_src_rgb).to_wgpu(),
                    BlendFactorKey::from(state.raster.blend_dst_rgb).to_wgpu(),
                ),
                alpha: blend_component_for(
                    BlendEquationKey::from(state.raster.blend_equation_alpha).to_wgpu(),
                    BlendFactorKey::from(state.raster.blend_src_alpha).to_wgpu(),
                    BlendFactorKey::from(state.raster.blend_dst_alpha).to_wgpu(),
                ),
            })
        } else {
            None
        };

        // One target per fragment-shader output location (`gl_FragData[n]`/
        // a single `gl_FragColor`), indexed by location value, not
        // declaration order -- `wgpu` requires the pipeline's `targets[i]`
        // and the render pass's `color_attachments[i]` to agree on `Some`/
        // `None` at every index, so a shader using locations `{0, 2}`
        // (skipping `1`) needs a 3-long array with index `1` `None` in
        // both. A used location with no real attachment bound there
        // (`DRAW_BUFFERS` names `NONE`, or nothing attached) still needs
        // `Some` on both sides -- GL's "write discarded, not an error" is
        // represented by `Self::scratch_color_view`'s throwaway texture,
        // not by `None`, since `None` here would mean "this location
        // isn't a pipeline output at all".
        let target_count = frag_locations
            .iter()
            .copied()
            .max()
            .map_or(0, |m| m as usize + 1);
        // G8: each location's own real attachment format -- `RGBA16F`
        // for a render-to-float-texture colour attachment, else
        // `INTERNAL_COLOR_FORMAT`, including a location with no real
        // attachment bound (the scratch stand-in below is always an
        // ordinary `INTERNAL_COLOR_FORMAT` texture). Unlike the
        // sampling bind-group entries above, every colour target here
        // is filterable's own non-concern -- `wgpu::ColorTargetState`
        // has no filterable field, only `BlendState`, which `RGBA16F`
        // already supports (unlike `RGBA32F`, never colour-renderable
        // in the first place -- `state.rs` already refused it before
        // this draw could ever reach here).
        let target_format = |loc: usize| -> wgpu::TextureFormat {
            color_views
                .get(loc)
                .and_then(|v| v.as_ref())
                .map(|(_, f)| *f)
                .unwrap_or(INTERNAL_COLOR_FORMAT)
        };
        let mut targets: Vec<Option<wgpu::ColorTargetState>> = vec![None; target_count];
        for &loc in &frag_locations {
            targets[loc as usize] = Some(wgpu::ColorTargetState {
                format: target_format(loc as usize),
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            });
        }
        // Owned views first (one per used location, a real attachment or
        // a scratch stand-in), so the render pass descriptor below can
        // borrow them -- `wgpu::TextureView` is a cheap handle clone, not
        // a deep copy.
        let pass_views: Vec<Option<wgpu::TextureView>> = (0..target_count)
            .map(|loc| {
                targets[loc].as_ref()?;
                Some(match color_views.get(loc).and_then(|v| v.as_ref()) {
                    Some((view, _)) => view.clone(),
                    None => self.scratch_color_view(target_width, target_height),
                })
            })
            .collect();
        let pass_color_attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = pass_views
            .iter()
            .map(|view| {
                view.as_ref().map(|view| wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();

        let pipeline = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("c3d programmable pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &vs_shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    buffers: &vertex_buffers,
                },
                primitive: wgpu::PrimitiveState {
                    topology: topology.to_wgpu(),
                    strip_index_format: None,
                    front_face: front_face_to_wgpu(state.raster.front_face),
                    cull_mode: if state.enables.cull_face && topology == PrimTopologyKey::Triangles
                    {
                        cull_to_wgpu(Some(FaceKey::from(state.raster.cull_face_mode)))
                    } else {
                        None
                    },
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: self.depth_format,
                    depth_write_enabled: Some(state.raster.depth_mask),
                    depth_compare: Some(if state.enables.depth_test {
                        CompareFuncKey::from(state.raster.depth_func).to_wgpu()
                    } else {
                        wgpu::CompareFunction::Always
                    }),
                    stencil: if state.enables.stencil_test {
                        StencilKey {
                            front: StencilFaceKey {
                                func: state.raster.stencil_func.into(),
                                fail: state.raster.stencil_fail_op.into(),
                                zfail: state.raster.stencil_zfail_op.into(),
                                zpass: state.raster.stencil_zpass_op.into(),
                            },
                            back: StencilFaceKey {
                                func: state.raster.stencil_func_back.into(),
                                fail: state.raster.stencil_fail_op_back.into(),
                                zfail: state.raster.stencil_zfail_op_back.into(),
                                zpass: state.raster.stencil_zpass_op_back.into(),
                            },
                            read_mask: (state.raster.stencil_read_mask & 0xFF) as u8,
                            write_mask: (state.raster.stencil_write_mask & 0xFF) as u8,
                        }
                        .to_wgpu()
                    } else {
                        wgpu::StencilState::default()
                    },
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: target_samples.max(1),
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &fs_shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
                multiview_mask: None,
                cache: None,
            });

        let index_bytes: Vec<u8> = final_indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let index_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("c3d programmable index buffer"),
                contents: &index_bytes,
                usage: wgpu::BufferUsages::INDEX,
            });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("c3d programmable draw"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("c3d programmable draw pass"),
                color_attachments: &pass_color_attachments,
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: if persistent_depth {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(1.0)
                        },
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: Some(wgpu::Operations {
                        load: if persistent_depth {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(0)
                        },
                        store: wgpu::StoreOp::Store,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_stencil_reference(state.raster.stencil_ref & 0xFF);
            pass.set_blend_constant(Self::blend_constant(state));
            if let Some((_, bind_group)) = &uniform_bind_group {
                pass.set_bind_group(0, bind_group, &[]);
            }
            if let Some((x, y, sw, sh)) =
                Self::clamped_scissor_rect(state, target_width, target_height)
            {
                pass.set_scissor_rect(x, y, sw, sh);
            }
            if let Some((x, y, w, h, near, far)) =
                Self::clamped_viewport_for_programmable_draw(state, target_width, target_height)
            {
                pass.set_viewport(x, y, w, h, near, far);
            }
            for (i, buffer) in gpu_buffers.iter().enumerate() {
                pass.set_vertex_buffer(i as u32, buffer.slice(..));
            }
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..final_indices.len() as u32, 0, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        // G8, depth textures: this draw may have written depth (depth
        // testing has no separate "did it actually write" tracking, so
        // -- same "always refresh, no dirty bit" choice as `op_clear` --
        // unconditionally refresh when the depth attachment was a
        // DEPTH-format texture at all. See `resolve_draw_target`'s
        // `depth_texture_target` doc comment.
        if let Some((ns, id)) = depth_texture_target {
            self.refresh_depth_sample_copy(ns, id)?;
        }
        Ok(())
    }

    /// Copies a colour texture's whole contents (level 0, from the
    /// origin) to a CPU-side RGBA8 buffer, blocking on the map. Used by
    /// [`Self::op_surface_readback`] and by callers (the trace runner,
    /// `selftest`) that want to inspect or golden-compare a rendered
    /// surface directly. [`Self::copy_texture_rect_to_cpu`] is the
    /// general form this delegates to.
    pub fn copy_texture_to_cpu(
        &self,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, RenderError> {
        self.copy_texture_rect_to_cpu(texture, 0, 0, 0, width, height)
    }

    /// The general form of [`Self::copy_texture_to_cpu`]: an arbitrary
    /// mip level and origin, used by [`Self::define_texture_level`] (to
    /// preserve a texture object's other levels across a recreate) and
    /// by [`Self::op_tex_copy_image`]/[`Self::op_tex_copy_subimage`]'s
    /// slow paths (to pull a rectangle off the draw surface into the CPU
    /// level cache a recreate needs).
    fn copy_texture_rect_to_cpu(
        &self,
        texture: &wgpu::Texture,
        mip_level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, RenderError> {
        self.copy_texture_rect_to_cpu_aspect(
            texture,
            mip_level,
            x,
            y,
            width,
            height,
            wgpu::TextureAspect::All,
            4,
        )
    }

    /// [`Self::copy_texture_rect_to_cpu`], plus an explicit copy aspect
    /// and the aspect's own per-texel byte size: needed for
    /// [`Self::op_read_pixels`]'s `DEPTH`/`STENCIL` formats against
    /// [`INTERNAL_DEPTH_STENCIL_FORMAT`] -- a combined depth/stencil
    /// texture has no single "all aspects" copy (`wgpu` requires naming
    /// one), unlike every other texture this module ever reads back
    /// (always single-aspect colour, 4 bytes/texel, which is why every
    /// other caller goes through the `All`-aspect, 4-byte wrapper above
    /// instead of this one directly). The two aspects are differently
    /// sized texel-for-texel: `DepthOnly` is 4 bytes (`Depth32Float`'s
    /// own well-defined layout -- see [`INTERNAL_DEPTH_STENCIL_FORMAT`]'s
    /// doc comment), `StencilOnly` is 1 (`Stencil8`'s single byte) --
    /// getting this wrong would ask `wgpu` for a row stride that doesn't
    /// match what the aspect actually copies, not just misdecode the
    /// result.
    fn copy_texture_rect_to_cpu_aspect(
        &self,
        texture: &wgpu::Texture,
        mip_level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        aspect: wgpu::TextureAspect,
        bytes_per_texel: u32,
    ) -> Result<Vec<u8>, RenderError> {
        self.copy_texture_rect_to_cpu_aspect_z(
            texture,
            mip_level,
            x,
            y,
            0,
            width,
            height,
            aspect,
            bytes_per_texel,
        )
    }

    /// [`Self::copy_texture_rect_to_cpu_aspect`], plus an explicit `z`
    /// (array layer) origin -- [`Self::copy_texture_rect_to_cpu_aspect`]
    /// itself is just this with `z` pinned to `0`, kept as its own
    /// wrapper rather than adding a `z` parameter to every one of its
    /// many existing (always-layer-`0`) call sites. [`Self::
    /// copy_texture_rect_to_cpu_face`] is the colour-only,
    /// always-`TextureAspect::All` convenience wrapper over this same
    /// function, for a cube face specifically.
    #[allow(clippy::too_many_arguments)]
    fn copy_texture_rect_to_cpu_aspect_z(
        &self,
        texture: &wgpu::Texture,
        mip_level: u32,
        x: u32,
        y: u32,
        z: u32,
        width: u32,
        height: u32,
        aspect: wgpu::TextureAspect,
        bytes_per_texel: u32,
    ) -> Result<Vec<u8>, RenderError> {
        let bytes_per_row_unaligned = width * bytes_per_texel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = bytes_per_row_unaligned.div_ceil(align) * align;

        let buffer_size = (padded_bytes_per_row * height) as wgpu::BufferAddress;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c3d readback buffer"),
            size: buffer_size.max(4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("c3d readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level,
                origin: wgpu::Origin3d { x, y, z },
                aspect,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::Gpu(e.to_string()))?;
        rx.recv()
            .map_err(|e| RenderError::Gpu(e.to_string()))?
            .map_err(|e| RenderError::Gpu(e.to_string()))?;

        let data = slice.get_mapped_range();
        let row_bytes = (width * bytes_per_texel) as usize;
        let mut out = vec![0u8; row_bytes * height as usize];
        for row in 0..height as usize {
            let src_start = row * padded_bytes_per_row as usize;
            let dst_start = row * row_bytes;
            out[dst_start..dst_start + row_bytes]
                .copy_from_slice(&data[src_start..src_start + row_bytes]);
        }
        drop(data);
        buffer.unmap();
        Ok(out)
    }

    /// [`Self::copy_texture_rect_to_cpu`], but against array layer `face`
    /// rather than always layer `0` -- the cube-map per-face readback this
    /// module's `TEX_IMAGE_FACE`/`TEX_COPY_*_FACE` paths need to carry a
    /// face's other levels forward across a [`Self::define_texture_level_generic`]
    /// recreate, or to read a face's rectangle back off a GPU-side
    /// texture-to-texture copy destination. Always `TextureAspect::All`
    /// -- every texture object (unlike the depth/stencil surface aspect
    /// split) is colour-only -- but `bytes_per_texel` is now the
    /// caller's own concern (G8: `4` for `Rgba8Unorm`, `8`/`16` for a
    /// float/half-float texture, see [`gpu_bytes_per_texel`]), not
    /// always `4`.
    fn copy_texture_rect_to_cpu_face(
        &self,
        texture: &wgpu::Texture,
        face: u32,
        mip_level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        bytes_per_texel: u32,
    ) -> Result<Vec<u8>, RenderError> {
        self.copy_texture_rect_to_cpu_aspect_z(
            texture,
            mip_level,
            x,
            y,
            face,
            width,
            height,
            wgpu::TextureAspect::All,
            bytes_per_texel,
        )
    }

    /// [`copy_texture_rect_to_cpu_face`], but format-aware rather than
    /// always assuming `4` bytes/texel of already-`u8` colour: for an
    /// `Rgba16Float` source (G8's real-render-target-and-sampler2D
    /// `RGBA16F`, the only float/half-float format that is ever colour-
    /// renderable, `c3d.md`'s "Float and half-float textures" -- the
    /// only format [`Self::resolve_read_source`] can ever actually
    /// return here), reads the real 8-bytes/texel content and quantizes
    /// it to tightly-packed `u8` RGBA8, clamping to `0..1` first exactly
    /// as [`Self::op_read_pixels`]'s own identical branch already does
    /// for the same source ("always converts to whichever destination
    /// format the call requests ... clamping to `0..1` only if that
    /// destination format itself cannot represent a wider range" --
    /// every reader of an `RGBA16F` attachment this device has,
    /// `READ_PIXELS`/`TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE`/
    /// `BLIT_FRAMEBUFFER` alike, shares this one rule, `c3d.md`'s own
    /// "Float and half-float textures" section). Every other format
    /// (always `INTERNAL_COLOR_FORMAT` in practice) is the ordinary
    /// `4`-bytes/texel path, unchanged.
    ///
    /// `TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE`/`BLIT_FRAMEBUFFER` sourcing
    /// an `RGBA16F` read-framebuffer attachment used to reach a
    /// zero-copy `copy_texture_to_texture` (whose source and
    /// destination formats must match, `wgpu`'s own validation) or this
    /// module's OWN CPU round trip with a hardcoded `4` bytes/texel
    /// (silently reading the wrong byte count/stride for an 8-byte/
    /// texel source) -- a real, previously-unclosed gap
    /// (`docs/compat-gaps.md`, upstream `amiga-ogles-c3d`), not a
    /// deliberate scope boundary; every call site above now routes
    /// through this function instead whenever the source format isn't
    /// the plain colour format they used to assume unconditionally.
    fn copy_texture_rect_to_cpu_rgba8(
        &self,
        texture: &wgpu::Texture,
        src_format: wgpu::TextureFormat,
        face: u32,
        mip_level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, RenderError> {
        if src_format != wgpu::TextureFormat::Rgba16Float {
            return self.copy_texture_rect_to_cpu_face(
                texture, face, mip_level, x, y, width, height, 4,
            );
        }
        let raw = self.copy_texture_rect_to_cpu_aspect_z(
            texture,
            mip_level,
            x,
            y,
            face,
            width,
            height,
            wgpu::TextureAspect::All,
            8,
        )?;
        let mut out = vec![0u8; (width * height * 4) as usize];
        for i in 0..(width * height) as usize {
            let [r, g, b, a] = gpu_bytes_to_rgba_f32(src_format, &raw[i * 8..i * 8 + 8]);
            let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[i * 4..i * 4 + 4].copy_from_slice(&[to_u8(r), to_u8(g), to_u8(b), to_u8(a)]);
        }
        Ok(out)
    }

    /// [`copy_texture_rect_to_cpu_face`]'s BC-compressed sibling (G9):
    /// `width`/`height` are texel extents (as the level itself reports
    /// them, possibly not a multiple of `4`), but the copy and the
    /// returned buffer are addressed in whole 4x4 blocks -- the same
    /// `ceil(dim/4)` rounding [`write_blocks_face`] and the wire format
    /// both use. `bytes_per_row`/`rows_per_image` for
    /// `copy_texture_to_buffer` are still in bytes here (unlike
    /// `write_texture`, `CommandEncoder`'s copy methods have no
    /// block-unit special case), so the row stride still needs the usual
    /// `COPY_BYTES_PER_ROW_ALIGNMENT` padding, just computed from the
    /// block-row byte count rather than a texel-row one.
    fn copy_blocks_to_cpu_face(
        &self,
        texture: &wgpu::Texture,
        face: u32,
        mip_level: u32,
        width: u32,
        height: u32,
        block_bytes: u32,
    ) -> Result<Vec<u8>, RenderError> {
        let blocks_w = width.div_ceil(4);
        let blocks_h = height.div_ceil(4);
        let bytes_per_row_unaligned = blocks_w * block_bytes;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = bytes_per_row_unaligned.div_ceil(align) * align;

        let buffer_size = (padded_bytes_per_row * blocks_h) as wgpu::BufferAddress;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c3d compressed cube-face readback buffer"),
            size: buffer_size.max(4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("c3d compressed cube-face readback encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level,
                origin: wgpu::Origin3d { x: 0, y: 0, z: face },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(blocks_h),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::Gpu(e.to_string()))?;
        rx.recv()
            .map_err(|e| RenderError::Gpu(e.to_string()))?
            .map_err(|e| RenderError::Gpu(e.to_string()))?;

        let data = slice.get_mapped_range();
        let row_bytes = (blocks_w * block_bytes) as usize;
        let mut out = vec![0u8; row_bytes * blocks_h as usize];
        for row in 0..blocks_h as usize {
            let src_start = row * padded_bytes_per_row as usize;
            let dst_start = row * row_bytes;
            out[dst_start..dst_start + row_bytes]
                .copy_from_slice(&data[src_start..src_start + row_bytes]);
        }
        drop(data);
        buffer.unmap();
        Ok(out)
    }

    /// Reads back surface `id`'s current colour contents as RGBA8, for a
    /// runner's `GOLD` comparison or `selftest`. Not a [`RenderOp`] --
    /// `SurfaceReadback` writes through `Memory` in the surface's own wire
    /// format instead -- this is the convenience path a runner uses
    /// directly against the renderer.
    /// Always resolves against `Namespace::Private(0)` -- every caller
    /// (every test in this module, and `c3d-trace`'s runner) only ever
    /// drives a single context, context index `0`, so this is exactly
    /// the surface that context's own `SET_DRAW_SURFACE`/`SURFACE_DEFINE`
    /// calls populated. A multi-context test or tool reading a surface
    /// back would need its own context-aware accessor; none exists yet
    /// because nothing has needed one.
    pub fn read_surface_rgba8(&self, id: u32) -> Result<(u32, u32, Vec<u8>), RenderError> {
        let gpu = self
            .surfaces
            .get(&(Namespace::Private(0), id))
            .ok_or(RenderError::UnknownObject("surface", id))?;
        let pixels = self.copy_texture_to_cpu(&gpu.color, gpu.def.width, gpu.def.height)?;
        Ok((gpu.def.width, gpu.def.height, pixels))
    }
}

/// The GPU-side vertex layout: `clip_pos` is already fully perspective-
/// ready clip-space `(x*w, y*w, z*w, w)`, `color`/`texcoord0`/
/// `fog_distance` are the undivided attribute values the spec describes --
/// the hardware's own perspective-correct interpolation (driven by
/// `clip_pos.w`) does exactly the "interpolate `attr * rhw`, recover
/// `attr` per fragment" the spec asks for, with no per-fragment division
/// written by this module. `fog_distance` is carried unconditionally
/// (like `texcoord0` for an untextured draw) even on a pipeline with fog
/// disabled, where the fragment shader simply never reads it. `texcoord1`
/// (unit 1, `CAP_MULTITEXTURE`) is carried the same unconditional way,
/// after `fog_distance` -- see [`GpuVertex`]'s vertex-buffer layout in
/// `Renderer::build_pipeline`, which must stay in lockstep with this field
/// order.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GpuVertex {
    clip_pos: [f32; 4],
    color: [f32; 4],
    texcoord0: [f32; 2],
    fog_distance: f32,
    texcoord1: [f32; 2],
    /// `CLIP_PLANE0..5`'s per-vertex plane-equation distance (eye-space
    /// `dot(plane.xyz, eye_pos) + plane.w`), carried unconditionally --
    /// like `fog_distance` -- even when no clip plane is enabled, and
    /// always `0.0` (a value no plane ever tests) for a window-space
    /// draw, which user clip planes never apply to (see
    /// `Renderer::op_draw_win`'s doc comment). Split across two
    /// locations (`[f32; 4]` + `[f32; 2]`) rather than one `[f32; 6]`
    /// purely because WGSL vertex inputs cap out at `vec4`.
    clip_dist0: [f32; 4],
    clip_dist1: [f32; 2],
}

/// Serialises a vertex list to the plain little-endian bytes a wgpu vertex
/// buffer expects. No `bytemuck` dependency: this crate does not declare
/// one directly (it is only ever pulled in transitively), so this module
/// writes the bytes itself rather than reaching for `cast_slice`.
fn gpu_vertices_to_bytes(vertices: &[GpuVertex]) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(vertices));
    for v in vertices {
        for f in v.clip_pos {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in v.color {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in v.texcoord0 {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&v.fog_distance.to_le_bytes());
        for f in v.texcoord1 {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in v.clip_dist0 {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for f in v.clip_dist1 {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    out
}

use wgpu::util::DeviceExt;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::c3d::state::CurrentVertex;

    fn current() -> CurrentVertex {
        CurrentVertex {
            color: [1.0, 1.0, 1.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            texcoord: vec![(0.0, 0.0), (0.0, 0.0)],
            fogcoord: 0.0,
        }
    }

    fn f32be(v: f32) -> [u8; 4] {
        v.to_be_bytes()
    }

    // -- unpack_color / gl_clip_z_to_wgpu / wrap trap --------------------

    #[test]
    fn unpack_color_scales_bytes_to_zero_one() {
        assert_eq!(
            unpack_color(0xFF80_4000),
            [1.0, 128.0 / 255.0, 64.0 / 255.0, 0.0]
        );
        assert_eq!(unpack_color(0x0000_00FF), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn gl_clip_z_to_wgpu_maps_the_documented_endpoints() {
        // GL NDC z=-1 (near) with w=1 -> wgpu clip z=0 (dividing by w=1).
        assert_eq!(gl_clip_z_to_wgpu(-1.0, 1.0), 0.0);
        // GL NDC z=+1 (far) with w=1 -> wgpu clip z=1.
        assert_eq!(gl_clip_z_to_wgpu(1.0, 1.0), 1.0);
        // GL NDC z=0 (mid) with w=1 -> wgpu clip z=0.5.
        assert_eq!(gl_clip_z_to_wgpu(0.0, 1.0), 0.5);
        // Scales correctly with a non-unit w (still pre-perspective-divide).
        assert_eq!(gl_clip_z_to_wgpu(-2.0, 2.0), 0.0);
        assert_eq!(gl_clip_z_to_wgpu(2.0, 2.0), 2.0);
    }

    #[test]
    fn mip_extent_halves_with_a_floor_of_one_and_never_panics_on_a_huge_level() {
        assert_eq!(mip_extent(64, 0), 64);
        assert_eq!(mip_extent(64, 1), 32);
        assert_eq!(mip_extent(64, 6), 1);
        assert_eq!(mip_extent(64, 7), 1);
        // `level` is guest-controlled; a shift amount at or past the
        // type's bit width must not panic (`checked_shr`, not `>>`).
        assert_eq!(mip_extent(64, 1000), 1);
    }

    #[test]
    fn tex_filter_mipmap_mode_is_none_only_for_the_two_plain_filters() {
        assert_eq!(tex_filter_mipmap_mode(TexFilter::Nearest), None);
        assert_eq!(tex_filter_mipmap_mode(TexFilter::Linear), None);
        assert_eq!(
            tex_filter_mipmap_mode(TexFilter::NearestMipmapNearest),
            Some(wgpu::MipmapFilterMode::Nearest)
        );
        assert_eq!(
            tex_filter_mipmap_mode(TexFilter::LinearMipmapNearest),
            Some(wgpu::MipmapFilterMode::Nearest)
        );
        assert_eq!(
            tex_filter_mipmap_mode(TexFilter::NearestMipmapLinear),
            Some(wgpu::MipmapFilterMode::Linear)
        );
        assert_eq!(
            tex_filter_mipmap_mode(TexFilter::LinearMipmapLinear),
            Some(wgpu::MipmapFilterMode::Linear)
        );
    }

    #[test]
    fn clamp_wraps_to_edge_never_to_a_border() {
        assert_eq!(
            tex_wrap_to_address_mode(TexWrap::Clamp),
            wgpu::AddressMode::ClampToEdge
        );
        assert_eq!(
            tex_wrap_to_address_mode(TexWrap::ClampToEdge),
            wgpu::AddressMode::ClampToEdge
        );
        assert_eq!(
            tex_wrap_to_address_mode(TexWrap::Repeat),
            wgpu::AddressMode::Repeat
        );
    }

    // -- vertex parsing ---------------------------------------------------

    #[test]
    fn parses_a_pos_only_window_vertex_with_default_pos_count() {
        // POS_COUNT=0 (4 words): x,y,z,rhw.
        let mut bytes = Vec::new();
        for v in [1.0f32, 2.0, 0.25, 0.5] {
            bytes.extend_from_slice(&f32be(v));
        }
        let format = VertexFormat(0);
        let verts = parse_window_vertices(&bytes, format, 1, &current()).unwrap();
        assert_eq!(verts.len(), 1);
        assert_eq!(verts[0].pos, [1.0, 2.0, 0.25, 0.5]);
        assert_eq!(verts[0].color, [1.0, 1.0, 1.0, 1.0]); // from `current`
    }

    #[test]
    fn parses_pos3_with_default_rhw_of_one() {
        let mut bytes = Vec::new();
        for v in [10.0f32, 20.0, 0.75] {
            bytes.extend_from_slice(&f32be(v));
        }
        let format = VertexFormat(1 << VertexFormat::POS_COUNT_SHIFT);
        let verts = parse_window_vertices(&bytes, format, 1, &current()).unwrap();
        assert_eq!(verts[0].pos, [10.0, 20.0, 0.75, 1.0]);
    }

    #[test]
    fn parses_color_packed_and_texcoord0() {
        let mut bytes = Vec::new();
        for v in [0.0f32, 0.0, 0.0, 1.0] {
            bytes.extend_from_slice(&f32be(v)); // POS_COUNT=0
        }
        bytes.extend_from_slice(&0xFF804000u32.to_be_bytes()); // COLOR_PACKED
        bytes.extend_from_slice(&f32be(0.25)); // TEXCOORD0.s
        bytes.extend_from_slice(&f32be(0.75)); // TEXCOORD0.t
        let format = VertexFormat(VertexFormat::COLOR_PACKED | VertexFormat::TEXCOORD0);
        let verts = parse_window_vertices(&bytes, format, 1, &current()).unwrap();
        assert_eq!(verts[0].color, unpack_color(0xFF804000));
        assert_eq!(verts[0].texcoord0, [0.25, 0.75]);
    }

    #[test]
    fn a_truncated_vertex_buffer_is_a_short_payload_error() {
        let bytes = [0u8; 4]; // one word short of even one POS4 vertex
        let format = VertexFormat(0);
        let err = parse_window_vertices(&bytes, format, 1, &current()).unwrap_err();
        assert!(matches!(err, RenderError::ShortPayload(_)));
    }

    #[test]
    fn skips_unused_components_words_correctly_to_reach_the_next_vertex_and_reads_fogcoord() {
        // Two POS-only vertices, each with its own FOGCOORD word.
        let format = VertexFormat(1 << VertexFormat::POS_COUNT_SHIFT | VertexFormat::FOGCOORD);
        let mut bytes = Vec::new();
        for vertex in [[1.0f32, 2.0, 0.0], [3.0, 4.0, 0.0]] {
            for v in vertex {
                bytes.extend_from_slice(&f32be(v));
            }
            bytes.extend_from_slice(&f32be(9.0)); // fogcoord
        }
        let verts = parse_window_vertices(&bytes, format, 2, &current()).unwrap();
        assert_eq!(verts.len(), 2);
        assert_eq!(verts[0].pos[0..2], [1.0, 2.0]);
        assert_eq!(verts[1].pos[0..2], [3.0, 4.0]);
        assert_eq!(verts[0].fogcoord, 9.0);
        assert_eq!(verts[1].fogcoord, 9.0);
    }

    #[test]
    fn an_omitted_fogcoord_takes_the_current_value() {
        let format = VertexFormat(1 << VertexFormat::POS_COUNT_SHIFT); // no FOGCOORD bit
        let bytes = [f32be(1.0), f32be(2.0), f32be(0.0)].concat();
        let mut cur = current();
        cur.fogcoord = 4.5;
        let verts = parse_window_vertices(&bytes, format, 1, &cur).unwrap();
        assert_eq!(verts[0].fogcoord, 4.5);
    }

    // -- DRAW_ARRAYS_WIN / DRAW_ELEMENTS_WIN vertex fetch ------------------

    /// Builds one 16-byte array descriptor (`type, stride_bytes, ref`),
    /// always naming an aperture ref (space bit clear), matching
    /// [`proto::ArrayDescriptor::decode`]'s layout.
    fn descriptor_bytes(array_type: u32, stride_bytes: u32, addr: u32, len: u32) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0..4].copy_from_slice(&array_type.to_be_bytes());
        b[4..8].copy_from_slice(&stride_bytes.to_be_bytes());
        b[8..12].copy_from_slice(&addr.to_be_bytes());
        b[12..16].copy_from_slice(&len.to_be_bytes());
        b
    }

    #[test]
    fn parse_array_window_vertices_reads_position_and_color_from_independent_buffers() {
        // POS_COUNT=2 (x, y only) plus COLOR, each array living at a
        // completely different aperture address with its own stride --
        // proving the array path addresses each attribute independently,
        // unlike the inline path's single interleaved run.
        let format = VertexFormat((2 << VertexFormat::POS_COUNT_SHIFT) | VertexFormat::COLOR);

        let mut mem_bytes = vec![0u8; 4096];
        // Position array at 0x0000, tightly packed (stride 0), 2 vertices.
        let pos = [(1.0f32, 2.0f32), (3.0, 4.0)];
        let mut at = 0usize;
        for (x, y) in pos {
            mem_bytes[at..at + 4].copy_from_slice(&f32be(x));
            mem_bytes[at + 4..at + 8].copy_from_slice(&f32be(y));
            at += 8;
        }
        // Colour array far away at 0x0800, tightly packed, 2 vertices.
        let colors = [(0.25f32, 0.5, 0.75, 1.0), (0.1, 0.2, 0.3, 0.4)];
        let color_base = 0x0800usize;
        at = color_base;
        for (r, g, b, a) in colors {
            for c in [r, g, b, a] {
                mem_bytes[at..at + 4].copy_from_slice(&f32be(c));
                at += 4;
            }
        }

        let mut descriptors = Vec::new();
        descriptors.extend_from_slice(&descriptor_bytes(GL_FLOAT, 0, 0, 8 * 2));
        descriptors.extend_from_slice(&descriptor_bytes(GL_FLOAT, 0, color_base as u32, 16 * 2));

        let mut mem = TestMemory {
            aperture: mem_bytes,
        };

        let verts =
            parse_array_window_vertices(format, 2, &descriptors, &current(), &mut mem).unwrap();
        assert_eq!(verts.len(), 2);
        assert_eq!(verts[0].pos, [1.0, 2.0, 0.0, 1.0]); // z/w default
        assert_eq!(verts[1].pos, [3.0, 4.0, 0.0, 1.0]);
        assert_eq!(verts[0].color, [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(verts[1].color, [0.1, 0.2, 0.3, 0.4]);
    }

    #[test]
    fn parse_array_window_vertices_converts_short_positions_as_plain_integers() {
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT);
        let mut bytes = vec![0u8; 8];
        bytes[0..2].copy_from_slice(&100i16.to_be_bytes());
        bytes[2..4].copy_from_slice(&(-200i16).to_be_bytes());
        bytes[4..6].copy_from_slice(&5i16.to_be_bytes());
        bytes[6..8].copy_from_slice(&6i16.to_be_bytes());
        let descriptors = descriptor_bytes(GL_SHORT, 0, 0, 8);
        let mut mem = TestMemory { aperture: bytes };
        let verts =
            parse_array_window_vertices(format, 2, &descriptors, &current(), &mut mem).unwrap();
        assert_eq!(verts[0].pos[0..2], [100.0, -200.0]);
        assert_eq!(verts[1].pos[0..2], [5.0, 6.0]);
    }

    #[test]
    fn parse_array_window_vertices_normalises_unsigned_byte_colours() {
        let format = VertexFormat((2 << VertexFormat::POS_COUNT_SHIFT) | VertexFormat::COLOR);
        let mut bytes = vec![0u8; 32];
        bytes[0..8].copy_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]); // two pos vertices
        bytes[8..12].copy_from_slice(&[0, 128, 255, 64]); // colour, vertex 0
        bytes[12..16].copy_from_slice(&[255, 255, 255, 255]); // colour, vertex 1
        let mut descriptors = Vec::new();
        descriptors.extend_from_slice(&descriptor_bytes(GL_FLOAT, 0, 0, 8));
        descriptors.extend_from_slice(&descriptor_bytes(GL_UNSIGNED_BYTE, 0, 8, 8));
        let mut mem = TestMemory { aperture: bytes };
        let verts =
            parse_array_window_vertices(format, 2, &descriptors, &current(), &mut mem).unwrap();
        assert_eq!(verts[0].color, [0.0, 128.0 / 255.0, 1.0, 64.0 / 255.0]);
        assert_eq!(verts[1].color, [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn parse_array_window_vertices_honors_a_stride_and_a_component_count_override() {
        // TEXCOORD0's array_type overrides the table's default 2
        // components down to 1 (`glTexCoordPointer(size=1, ...)`): only
        // `s` is read, `t` stays the default 0.0. The position array is
        // interleaved with a 4-byte padding gap `stride_bytes` must
        // account for.
        let format = VertexFormat((2 << VertexFormat::POS_COUNT_SHIFT) | VertexFormat::TEXCOORD0);
        // pos vertex 0: x=1,y=2, PAD(4 bytes), pos vertex 1: x=3,y=4, PAD
        let mut pos_bytes = Vec::new();
        for (x, y) in [(1.0f32, 2.0f32), (3.0, 4.0)] {
            pos_bytes.extend_from_slice(&f32be(x));
            pos_bytes.extend_from_slice(&f32be(y));
            pos_bytes.extend_from_slice(&[0xAA; 4]); // padding, must be skipped
        }
        let texcoord_base = 0x1000u32;
        let mut mem_bytes = pos_bytes;
        mem_bytes.resize(texcoord_base as usize, 0);
        mem_bytes.extend_from_slice(&f32be(0.75)); // s for vertex 0
        mem_bytes.extend_from_slice(&f32be(0.25)); // s for vertex 1

        let ncomp_override_1: u32 = 1 << 28;
        let mut descriptors = Vec::new();
        descriptors.extend_from_slice(&descriptor_bytes(GL_FLOAT, 12, 0, 12 * 2));
        descriptors.extend_from_slice(&descriptor_bytes(
            ncomp_override_1 | GL_FLOAT,
            0,
            texcoord_base,
            8,
        ));

        let mut mem = TestMemory {
            aperture: mem_bytes,
        };
        let verts =
            parse_array_window_vertices(format, 2, &descriptors, &current(), &mut mem).unwrap();
        assert_eq!(verts[0].pos[0..2], [1.0, 2.0]);
        assert_eq!(verts[1].pos[0..2], [3.0, 4.0]);
        assert_eq!(verts[0].texcoord0, [0.75, 0.0]); // t defaults, size override honored
        assert_eq!(verts[1].texcoord0, [0.25, 0.0]);
    }

    #[test]
    fn parse_elements_window_vertices_fetches_indices_non_contiguously() {
        // Three distinct positions in the array; the index buffer visits
        // them out of order and repeats one -- proving DRAW_ELEMENTS_WIN
        // is a real indirection, not just "same as DRAW_ARRAYS_WIN".
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT);
        let positions = [(0.0f32, 0.0f32), (10.0, 10.0), (20.0, 20.0)];
        let mut pos_bytes = Vec::new();
        for (x, y) in positions {
            pos_bytes.extend_from_slice(&f32be(x));
            pos_bytes.extend_from_slice(&f32be(y));
        }
        let index_base = 0x2000usize;
        let mut mem_bytes = pos_bytes;
        mem_bytes.resize(index_base, 0);
        // Indices (UNSIGNED_SHORT): 2, 0, 1, 2 -- revisits vertex 2.
        for idx in [2u16, 0, 1, 2] {
            mem_bytes.extend_from_slice(&idx.to_be_bytes());
        }

        let descriptors = descriptor_bytes(GL_FLOAT, 0, 0, 8 * 3);
        let index_ref = Ref {
            address: index_base as u32,
            space: RefSpace::Aperture,
            length: 8,
        };
        let mut mem = TestMemory {
            aperture: mem_bytes,
        };
        // min_index/max_index deliberately the spec's self-scan sentinel
        // (both 0xFFFF_FFFF) -- proving they are never consulted.
        let verts = parse_elements_window_vertices(
            format,
            4,
            GL_UNSIGNED_SHORT,
            index_ref,
            &descriptors,
            &current(),
            &mut mem,
        )
        .unwrap();
        assert_eq!(verts.len(), 4);
        assert_eq!(verts[0].pos[0..2], [20.0, 20.0]); // index 2
        assert_eq!(verts[1].pos[0..2], [0.0, 0.0]); // index 0
        assert_eq!(verts[2].pos[0..2], [10.0, 10.0]); // index 1
        assert_eq!(verts[3].pos[0..2], [20.0, 20.0]); // index 2 again
    }

    #[test]
    fn parse_elements_window_vertices_reads_unsigned_byte_indices() {
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT);
        let positions = [(1.0f32, 1.0f32), (2.0, 2.0)];
        let mut pos_bytes = Vec::new();
        for (x, y) in positions {
            pos_bytes.extend_from_slice(&f32be(x));
            pos_bytes.extend_from_slice(&f32be(y));
        }
        let index_base = 0x100usize;
        let mut mem_bytes = pos_bytes;
        mem_bytes.resize(index_base, 0);
        mem_bytes.extend_from_slice(&[1u8, 0]);

        let descriptors = descriptor_bytes(GL_FLOAT, 0, 0, 8 * 2);
        let index_ref = Ref {
            address: index_base as u32,
            space: RefSpace::Aperture,
            length: 2,
        };
        let mut mem = TestMemory {
            aperture: mem_bytes,
        };
        let verts = parse_elements_window_vertices(
            format,
            2,
            GL_UNSIGNED_BYTE,
            index_ref,
            &descriptors,
            &current(),
            &mut mem,
        )
        .unwrap();
        assert_eq!(verts[0].pos[0..2], [2.0, 2.0]);
        assert_eq!(verts[1].pos[0..2], [1.0, 1.0]);
    }

    #[test]
    fn array_element_type_outside_the_documented_four_is_an_error() {
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT);
        let descriptors = descriptor_bytes(0x9999, 0, 0, 8);
        let mut mem = TestMemory {
            aperture: vec![0u8; 16],
        };
        let err =
            parse_array_window_vertices(format, 1, &descriptors, &current(), &mut mem).unwrap_err();
        assert!(matches!(err, RenderError::ShortPayload(_)));
    }

    #[test]
    fn index_type_outside_the_documented_three_is_an_error() {
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT);
        let descriptors = descriptor_bytes(GL_FLOAT, 0, 0, 8);
        let index_ref = Ref {
            address: 0,
            space: RefSpace::Aperture,
            length: 4,
        };
        let mut mem = TestMemory {
            aperture: vec![0u8; 16],
        };
        let err = parse_elements_window_vertices(
            format,
            1,
            0x9999,
            index_ref,
            &descriptors,
            &current(),
            &mut mem,
        )
        .unwrap_err();
        assert!(matches!(err, RenderError::ShortPayload(_)));
    }

    /// A `count` far beyond any plausible draw must become an ordinary
    /// `Err` *before* `Vec::with_capacity` is ever called -- not an
    /// allocator abort. `0xFFFF_FFFF` vertices of `WinVertex` (44 bytes)
    /// would ask for roughly 189 GB; if this test ever starts actually
    /// allocating instead of erroring, it will abort the whole test
    /// process rather than fail cleanly, which is exactly the bug this
    /// guards against.
    #[test]
    fn a_huge_array_draw_count_is_rejected_before_any_allocation() {
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT);
        let descriptors = descriptor_bytes(GL_FLOAT, 0, 0, 8);
        let mut mem = TestMemory {
            aperture: vec![0u8; 16],
        };
        let err = parse_array_window_vertices(format, u32::MAX, &descriptors, &current(), &mut mem)
            .unwrap_err();
        assert!(matches!(err, RenderError::LimitExceeded(_)));
    }

    /// Same guard, `DRAW_ELEMENTS_WIN` side: even though its own `count`
    /// is less directly dangerous (the index-buffer `mem.read` against it
    /// fails first for a `count` this large against a tiny backing store),
    /// it must still be rejected explicitly rather than relying on that
    /// happening to be bounded -- see `check_draw_vertex_count`'s doc
    /// comment.
    #[test]
    fn a_huge_elements_draw_count_is_rejected_before_any_allocation() {
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT);
        let descriptors = descriptor_bytes(GL_FLOAT, 0, 0, 8);
        let index_ref = Ref {
            address: 0,
            space: RefSpace::Aperture,
            length: 4,
        };
        let mut mem = TestMemory {
            aperture: vec![0u8; 16],
        };
        let err = parse_elements_window_vertices(
            format,
            u32::MAX,
            GL_UNSIGNED_BYTE,
            index_ref,
            &descriptors,
            &current(),
            &mut mem,
        )
        .unwrap_err();
        assert!(matches!(err, RenderError::LimitExceeded(_)));
    }

    /// The spec's own words: "positions may be `2`, `3` or `4`
    /// components" -- `1` is illegal specifically for `POS` (unlike every
    /// other attribute, which real GL's own per-pointer `size` convention
    /// does allow down to `1` for texture coordinates).
    #[test]
    fn a_position_component_count_of_one_is_rejected() {
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT);
        let override_count_1: u32 = 1 << 28;
        let descriptors = descriptor_bytes(override_count_1 | GL_FLOAT, 0, 0, 4);
        let mut mem = TestMemory {
            aperture: vec![0u8; 16],
        };
        let err =
            parse_array_window_vertices(format, 1, &descriptors, &current(), &mut mem).unwrap_err();
        assert!(matches!(err, RenderError::ShortPayload(_)));
    }

    // -- DRAW_ARRAYS/DRAW_ELEMENTS (GL-space) vertex fetch -------------

    /// `NORMAL` is legal in a GL-space array draw (unlike the window-space
    /// array fetch, where `ring.rs` rejects it before this module ever
    /// sees it). This milestone's `GlVertex` carries no normal field, so
    /// `NORMAL`'s descriptor must be walked (kept in the descriptor list,
    /// consuming its own descriptor slot) but never dereferenced -- proven
    /// here by putting a `TEXCOORD0` descriptor *after* `NORMAL` in the
    /// format and checking it still decodes correctly, which only happens
    /// if `NORMAL`'s own descriptor was correctly skipped over rather than
    /// misaligning every descriptor after it.
    #[test]
    fn parse_array_gl_vertices_skips_normal_but_keeps_descriptor_alignment() {
        let format = VertexFormat(
            (2 << VertexFormat::POS_COUNT_SHIFT) | VertexFormat::NORMAL | VertexFormat::TEXCOORD0,
        );
        let mut mem_bytes = vec![0u8; 4096];
        // Position array at 0x0000.
        mem_bytes[0..4].copy_from_slice(&f32be(1.0));
        mem_bytes[4..8].copy_from_slice(&f32be(2.0));
        // Normal array at 0x0100 -- present, but must never be read.
        let normal_base = 0x0100u32;
        // Texcoord0 array at 0x0200 -- must decode correctly despite
        // NORMAL's descriptor sitting between POS's and this one.
        let texcoord_base = 0x0200u32;
        mem_bytes[0x0200..0x0204].copy_from_slice(&f32be(0.5));
        mem_bytes[0x0204..0x0208].copy_from_slice(&f32be(0.75));

        let mut descriptors = Vec::new();
        descriptors.extend_from_slice(&descriptor_bytes(GL_FLOAT, 0, 0, 8)); // POS
        descriptors.extend_from_slice(&descriptor_bytes(GL_FLOAT, 0, normal_base, 12)); // NORMAL
        descriptors.extend_from_slice(&descriptor_bytes(GL_FLOAT, 0, texcoord_base, 8)); // TEXCOORD0

        let mut mem = TestMemory {
            aperture: mem_bytes,
        };
        let verts = parse_array_gl_vertices(format, 1, &descriptors, &current(), &mut mem).unwrap();
        assert_eq!(verts.len(), 1);
        assert_eq!(verts[0].pos[0..2], [1.0, 2.0]);
        assert_eq!(verts[0].texcoord0, [0.5, 0.75]);
    }

    /// GL-space object-space position defaults `w` to `1.0` when `POS`'s
    /// component count is `2` or `3` -- same rule
    /// `parse_array_window_vertices_reads_position_and_color_from_independent_buffers`
    /// already pins down for the window-space array fetch, and the same
    /// default `parse_vertices_raw` uses for the inline path -- proven here
    /// for the GL-space array path specifically.
    #[test]
    fn parse_array_gl_vertices_defaults_w_to_one_for_a_three_component_position() {
        // POS_COUNT_SHIFT's table row 1 means "3 components" (row 0 = 4,
        // row 2 = 2 -- see `proto.rs`'s `pos_words` and its own test);
        // not to be confused with the component count itself.
        let format = VertexFormat(1 << VertexFormat::POS_COUNT_SHIFT);
        let mut mem_bytes = vec![0u8; 32];
        mem_bytes[0..4].copy_from_slice(&f32be(1.0));
        mem_bytes[4..8].copy_from_slice(&f32be(2.0));
        mem_bytes[8..12].copy_from_slice(&f32be(3.0));
        let descriptors = descriptor_bytes(GL_FLOAT, 0, 0, 12);
        let mut mem = TestMemory {
            aperture: mem_bytes,
        };
        let verts = parse_array_gl_vertices(format, 1, &descriptors, &current(), &mut mem).unwrap();
        assert_eq!(verts[0].pos, [1.0, 2.0, 3.0, 1.0]);
    }

    /// Same DoS-reasoning cap as the window-space array fetch
    /// (`a_huge_array_draw_count_is_rejected_before_any_allocation`) --
    /// space-independent per the module doc comment, so the GL-space path
    /// must reject an unreasonable `count` before any count-sized
    /// allocation just as surely.
    #[test]
    fn a_huge_gl_array_draw_count_is_rejected_before_any_allocation() {
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT);
        let descriptors = descriptor_bytes(GL_FLOAT, 0, 0, 8);
        let mut mem = TestMemory {
            aperture: vec![0u8; 16],
        };
        let err = parse_array_gl_vertices(format, u32::MAX, &descriptors, &current(), &mut mem)
            .unwrap_err();
        assert!(matches!(err, RenderError::LimitExceeded(_)));
    }

    // -- triangulation ------------------------------------------------

    #[test]
    fn triangles_provoking_vertex_is_rotated_to_the_third_vertex() {
        let tris = triangulate(PrimitiveType::Triangles, 3).unwrap();
        assert_eq!(tris, vec![[2, 0, 1]]);
    }

    #[test]
    fn quads_split_normatively_with_v3_as_the_provoking_vertex() {
        let tris = triangulate(PrimitiveType::Quads, 4).unwrap();
        // (v0 v1 v2), (v0 v2 v3), flat colour v3 for both -> v3 first in
        // both, cyclically rotated (winding-preserving).
        assert_eq!(tris, vec![[3, 0, 1], [3, 0, 2]]);
    }

    #[test]
    fn quad_strip_splits_normatively() {
        // One quad: v0 v1 v2 v3 -> (v0 v1 v3),(v0 v3 v2), provoking v3.
        let tris = triangulate(PrimitiveType::QuadStrip, 4).unwrap();
        assert_eq!(tris, vec![[3, 0, 1], [3, 0, 2]]);
    }

    #[test]
    fn triangle_fan_provoking_vertex_is_the_last_of_each_triangle() {
        let tris = triangulate(PrimitiveType::TriangleFan, 4).unwrap();
        // Triangles (v0 v1 v2), (v0 v2 v3); provoking = last = v2, v3.
        assert_eq!(tris, vec![[2, 0, 1], [3, 0, 2]]);
    }

    #[test]
    fn polygon_takes_its_flat_colour_from_the_polygons_own_last_vertex() {
        let tris = triangulate(PrimitiveType::Polygon, 5).unwrap();
        // Fan from v0, but every triangle's provoking vertex is v4 (n-1),
        // not each triangle's own last vertex (contrast with a fan).
        for tri in &tris {
            assert_eq!(tri[0], 4);
        }
        assert_eq!(tris.len(), 3);
    }

    #[test]
    fn triangle_strip_alternates_winding_with_a_rotated_provoking_vertex() {
        let tris = triangulate(PrimitiveType::TriangleStrip, 5).unwrap();
        assert_eq!(tris.len(), 3);
        // Odd-indexed generated triangles swap two indices relative to
        // even ones (GL's alternating strip winding), while every
        // triangle's provoking vertex (its own last) leads.
        assert_eq!(tris[0], [2, 0, 1]);
        assert_eq!(tris[1], [3, 2, 1]);
        assert_eq!(tris[2], [4, 2, 3]);
    }

    #[test]
    fn an_incomplete_final_primitive_is_silently_dropped() {
        // 4 vertices for TRIANGLES: only one full triangle, remainder
        // dropped, per GL.
        let tris = triangulate(PrimitiveType::Triangles, 4).unwrap();
        assert_eq!(tris.len(), 1);
    }

    #[test]
    fn point_and_line_primitives_are_reported_unimplemented_not_panicking() {
        assert!(matches!(
            triangulate(PrimitiveType::Points, 3),
            Err(RenderError::Unimplemented(_))
        ));
        assert!(matches!(
            triangulate(PrimitiveType::Lines, 4),
            Err(RenderError::Unimplemented(_))
        ));
    }

    #[test]
    fn primitive_index_order_maps_points_one_to_one() {
        let (topology, idx) = primitive_index_order(PrimitiveType::Points, 3).unwrap();
        assert_eq!(topology, PrimTopologyKey::Points);
        assert_eq!(idx, vec![0, 1, 2]);
    }

    #[test]
    fn primitive_index_order_pairs_lines_with_the_provoking_vertex_first() {
        // LINES (v0 v1 v2 v3) -> segments (v0 v1), (v2 v3); GL's
        // provoking vertex is each segment's second, emitted first to
        // line up with wgpu/WGSL's first-vertex flat interpolation.
        let (topology, idx) = primitive_index_order(PrimitiveType::Lines, 4).unwrap();
        assert_eq!(topology, PrimTopologyKey::Lines);
        assert_eq!(idx, vec![1, 0, 3, 2]);
    }

    #[test]
    fn primitive_index_order_drops_an_incomplete_trailing_line() {
        let (_, idx) = primitive_index_order(PrimitiveType::Lines, 3).unwrap();
        assert_eq!(idx, vec![1, 0]);
    }

    #[test]
    fn primitive_index_order_decomposes_line_strip_into_segments() {
        // LINE_STRIP (v0 v1 v2) -> (v0 v1), (v1 v2).
        let (topology, idx) = primitive_index_order(PrimitiveType::LineStrip, 3).unwrap();
        assert_eq!(topology, PrimTopologyKey::Lines);
        assert_eq!(idx, vec![1, 0, 2, 1]);
    }

    #[test]
    fn primitive_index_order_closes_line_loop_back_to_the_first_vertex() {
        // LINE_LOOP (v0 v1 v2) -> (v0 v1), (v1 v2), (v2 v0).
        let (topology, idx) = primitive_index_order(PrimitiveType::LineLoop, 3).unwrap();
        assert_eq!(topology, PrimTopologyKey::Lines);
        assert_eq!(idx, vec![1, 0, 2, 1, 0, 2]);
    }

    #[test]
    fn primitive_index_order_still_delegates_triangle_family_to_triangulate() {
        let (topology, idx) = primitive_index_order(PrimitiveType::Triangles, 3).unwrap();
        assert_eq!(topology, PrimTopologyKey::Triangles);
        assert_eq!(idx, vec![2, 0, 1]);
    }

    // -- format conversion ---------------------------------------------

    #[test]
    fn rgba8_texel_round_trips_exactly() {
        let px = convert_texel_to_rgba8(TexFormat::Rgba8, &[10, 20, 30, 40]).unwrap();
        assert_eq!(px, [10, 20, 30, 40]);
    }

    #[test]
    fn rgb565_texel_expands_to_full_range_white_and_black() {
        let white = convert_texel_to_rgba8(TexFormat::Rgb565, &0xFFFFu16.to_be_bytes()).unwrap();
        assert_eq!(white, [255, 255, 255, 255]);
        let black = convert_texel_to_rgba8(TexFormat::Rgb565, &0x0000u16.to_be_bytes()).unwrap();
        assert_eq!(black, [0, 0, 0, 255]);
    }

    #[test]
    fn a8_texel_carries_alpha_only() {
        let px = convert_texel_to_rgba8(TexFormat::A8, &[0x80]).unwrap();
        assert_eq!(px, [0, 0, 0, 0x80]);
    }

    #[test]
    fn a_short_texel_source_is_none_not_a_panic() {
        assert_eq!(convert_texel_to_rgba8(TexFormat::Rgba8, &[1, 2]), None);
        assert_eq!(convert_texel_to_rgba8(TexFormat::L8, &[]), None);
    }

    #[test]
    fn bgra8_texel_swizzles_to_rgba8() {
        let px = convert_texel_to_rgba8(TexFormat::Bgra8, &[30, 20, 10, 40]).unwrap();
        assert_eq!(px, [10, 20, 30, 40]);
        assert_eq!(tex_format_bytes_per_pixel(TexFormat::Bgra8), 4);
    }

    #[test]
    fn encode_pixel_packs_a8r8g8b8_in_the_documented_byte_order() {
        let bytes = encode_pixel(WireSurfaceFormat::A8r8g8b8, [0x11, 0x22, 0x33, 0xFF]).unwrap();
        assert_eq!(bytes, vec![0xFF, 0x11, 0x22, 0x33]);
    }

    #[test]
    fn encode_pixel_packs_b8g8r8a8_in_the_documented_byte_order() {
        let bytes = encode_pixel(WireSurfaceFormat::B8g8r8a8, [0x11, 0x22, 0x33, 0xFF]).unwrap();
        assert_eq!(bytes, vec![0x33, 0x22, 0x11, 0xFF]);
    }

    #[test]
    fn encode_pixel_rejects_depth_as_unimplemented() {
        assert!(matches!(
            encode_pixel(WireSurfaceFormat::Depth, [0, 0, 0, 0]),
            Err(RenderError::Unimplemented(_))
        ));
    }

    // -- GPU-dependent tests: gated on adapter availability ---------------
    //
    // Per `tests/README.md`'s asset-gated pattern: skip cleanly (print and
    // return) rather than fail when no adapter -- hardware or software --
    // is available at all, which is a real, if rare, environment (a
    // container with no Vulkan/Metal/DX12 loader and no llvmpipe/WARP
    // installed) rather than a bug.

    #[test]
    fn renderer_new_either_succeeds_or_reports_no_adapter_cleanly() {
        match Renderer::new() {
            Ok(r) => {
                // A real adapter was found; describe() must not panic.
                let _ = r.describe();
            }
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available in this environment");
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        }
    }

    /// Encodes one command's wire bytes: a header word (`opcode << 16 |
    /// length`) followed by `payload_words`, big-endian. Shared by tests
    /// that drive the real `dispatch::Context::submit` -> `Renderer::
    /// execute` pipeline rather than constructing `RenderOp`s directly,
    /// to exercise dispatch's own state-handling, not just the
    /// renderer's.
    fn cmd(opcode: u16, payload_words: &[u32]) -> Vec<u8> {
        let length = 1 + payload_words.len() as u32;
        let mut bytes = ((opcode as u32) << 16 | length).to_be_bytes().to_vec();
        for w in payload_words {
            bytes.extend_from_slice(&w.to_be_bytes());
        }
        bytes
    }

    /// [`cmd`], for an opcode whose payload words are `f32`s (e.g.
    /// `CLEAR_COLOR`) rather than `u32`s.
    fn cmd_f32(opcode: u16, payload: &[f32]) -> Vec<u8> {
        cmd(
            opcode,
            &payload.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
        )
    }

    /// Submits every byte of `commands` concatenated as one ring, in one
    /// `Context::submit` call, and executes the resulting ops against a
    /// fresh [`TestMemory`]. Panics on a protocol error, a pending GL
    /// error, or a renderer error -- every test using this helper expects
    /// its command stream to succeed outright, so any of those would
    /// mean the test itself is wrong, not that it's exercising an error
    /// path on purpose.
    fn submit_commands(renderer: &mut Renderer, commands: &[Vec<u8>]) {
        let mut ring: Vec<u8> = commands.concat();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0); // spare word: see RingCursor::new's own doc comment
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let mut out = Vec::new();
        ctx.submit(
            &ring,
            total,
            &super::super::ring::DeviceConfig::default(),
            &mut out,
        );
        assert_eq!(ctx.error_code, 0, "unexpected protocol error");
        assert_eq!(
            ctx.state.gl_error(),
            state::GL_NO_ERROR,
            "unexpected GL error"
        );
        let mut mem = TestMemory::new(4096);
        let errs = renderer.execute(&out, &mut mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    }

    /// [`submit_commands`], but against an existing `ctx` rather than a
    /// fresh one -- needed whenever a test must split its commands
    /// across more than one submission while keeping context-level
    /// state (bound program, textures, etc.) from the first visible to
    /// the second, e.g. to read a `PROGRAM_INTERFACE` result back from
    /// `mem` before issuing the commands that depend on it.
    fn submit_commands_ctx(
        ctx: &mut super::super::dispatch::Context,
        renderer: &mut Renderer,
        mem: &mut TestMemory,
        commands: &[Vec<u8>],
    ) {
        let mut ring: Vec<u8> = commands.concat();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0);
        // Each call here builds a brand-new, independent ring buffer
        // starting at byte 0 (unlike a real guest, which keeps writing
        // into the same physical ring across doorbells) -- `ring_head`
        // must be reset to match, or the second call's framing starts
        // from wherever the first call's buffer left `ring_head`, mid-
        // command in this entirely different buffer.
        ctx.ring_head = 0;
        let mut out = Vec::new();
        ctx.submit(
            &ring,
            total,
            &super::super::ring::DeviceConfig::default(),
            &mut out,
        );
        assert_eq!(ctx.error_code, 0, "unexpected protocol error");
        assert_eq!(
            ctx.state.gl_error(),
            state::GL_NO_ERROR,
            "unexpected GL error"
        );
        let errs = renderer.execute(&out, mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    }

    /// [`submit_commands_ctx`] with extra `TEXFMT_SUPPORTED` bits set in
    /// the device config -- the way a real device would report an
    /// adapter-gated optional format (`BC1`..`BC3`, `DEPTH_STENCIL`) once
    /// its probe confirms support. `DeviceConfig::default()` deliberately
    /// leaves those bits clear (a default config must not promise what
    /// only a real adapter can), so a test exercising one has to set it
    /// itself, exactly as the BC1 test does inline.
    fn submit_commands_ctx_with_texfmt(
        ctx: &mut super::super::dispatch::Context,
        renderer: &mut Renderer,
        mem: &mut TestMemory,
        commands: &[Vec<u8>],
        extra_texfmt_bits: u32,
    ) {
        let mut ring: Vec<u8> = commands.concat();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0);
        ctx.ring_head = 0;
        let mut out = Vec::new();
        let mut config = super::super::ring::DeviceConfig::default();
        config.texfmt_supported |= extra_texfmt_bits;
        ctx.submit(&ring, total, &config, &mut out);
        assert_eq!(ctx.error_code, 0, "unexpected protocol error");
        assert_eq!(
            ctx.state.gl_error(),
            state::GL_NO_ERROR,
            "unexpected GL error"
        );
        let errs = renderer.execute(&out, mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    }

    struct TestMemory {
        aperture: Vec<u8>,
    }
    impl TestMemory {
        fn new(size: usize) -> Self {
            TestMemory {
                aperture: vec![0u8; size],
            }
        }
    }
    impl Memory for TestMemory {
        fn read(&mut self, loc: MemLoc, len: usize) -> Option<&[u8]> {
            match loc {
                MemLoc::Aperture(addr) => {
                    let start = addr as usize;
                    self.aperture.get(start..start + len)
                }
                MemLoc::Guest(_) => None,
            }
        }
        fn write(&mut self, loc: MemLoc, data: &[u8]) -> bool {
            match loc {
                MemLoc::Aperture(addr) => {
                    let start = addr as usize;
                    if start + data.len() > self.aperture.len() {
                        return false;
                    }
                    self.aperture[start..start + data.len()].copy_from_slice(data);
                    true
                }
                MemLoc::Guest(_) => false,
            }
        }
    }

    /// Renders a clear then reads it back, checking the surface is
    /// uniformly the clear colour -- the M1 selftest's own check, pinned
    /// here as a unit test too. Skips cleanly with no adapter.
    #[test]
    fn a_clear_produces_a_uniformly_coloured_surface() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 8,
                height: 8,
                stride_bytes: 32,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 1.0, 0.0, 1.0);

        let mut mem = TestMemory::new(4096);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_COLOR | proto::CLEAR_MASK_DEPTH,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (w, h, pixels) = renderer.read_surface_rgba8(1).unwrap();
        assert_eq!((w, h), (8, 8));
        for px in pixels.chunks(4) {
            assert_eq!(px, [0, 255, 0, 255]);
        }
    }

    /// A scissored `CLEAR` must touch only the rectangle inside
    /// `SCISSOR`, leaving everything outside it exactly as it was --
    /// this is the case `wgpu::LoadOp::Clear` alone cannot express
    /// (see `Renderer::op_clear`'s doc comment), so it is the one worth
    /// checking pixel-by-pixel rather than trusting "no error".
    #[test]
    fn a_scissored_clear_touches_only_the_scissor_rectangle() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 8,
                height: 8,
                stride_bytes: 32,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);

        let mut mem = TestMemory::new(4096);
        // First, an ordinary full clear to a known background (blue), so
        // "untouched" has an unambiguous value to check against.
        state.set_clear_color(0.0, 0.0, 1.0, 1.0);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_COLOR,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        // Then a scissored clear to red, restricted to the top-left 3x2
        // rectangle only.
        state.set_clear_color(1.0, 0.0, 0.0, 1.0);
        state.enable(state::Capability::ScissorTest);
        state.set_scissor(0, 0, 3, 2);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_COLOR,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        for y in 0..8u32 {
            for x in 0..8u32 {
                let at = ((y * 8 + x) * 4) as usize;
                let px = &pixels[at..at + 4];
                if x < 3 && y < 2 {
                    assert_eq!(
                        px,
                        [255, 0, 0, 255],
                        "({x}, {y}) should be red (inside scissor)"
                    );
                } else {
                    assert_eq!(
                        px,
                        [0, 0, 255, 255],
                        "({x}, {y}) should still be blue (outside scissor)"
                    );
                }
            }
        }
    }

    /// Regression test for the bug `RenderOp`'s state-snapshot doc
    /// comment explains: a `CLEAR` scissored to one rectangle, followed
    /// in the *same* `Context::submit` call by `SCISSOR` changing the
    /// rectangle and a second `CLEAR`, must apply each clear against the
    /// scissor rect that was actually current when *that* clear ran --
    /// not both against whatever `SCISSOR` happens to be set to by the
    /// time the whole submission's `RenderOp`s are finally executed.
    /// Before the fix, both clears would have seen the *second* scissor
    /// rect (state is mutated eagerly during decode, while the ops
    /// themselves are executed only after the whole submission has
    /// finished decoding), painting the right half green twice and
    /// leaving the left half at its untouched initial-clear colour
    /// instead of red.
    #[test]
    fn two_differently_scissored_clears_in_one_submission_each_see_their_own_scissor() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        const A8R8G8B8: u32 = 5;
        submit_commands(
            &mut renderer,
            &[
                cmd(proto::OP_SURFACE_DEFINE, &[1, 8, 8, 32, A8R8G8B8, 0, 0]),
                cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
                cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 0.0, 1.0]), // black background
                cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
                cmd(proto::OP_ENABLE, &[0x0C11]), // GL_SCISSOR_TEST
                cmd(proto::OP_SCISSOR, &[0, 0, 4, 8]), // left half
                cmd_f32(proto::OP_CLEAR_COLOR, &[1.0, 0.0, 0.0, 1.0]), // red
                cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
                cmd(proto::OP_SCISSOR, &[4, 0, 4, 8]), // right half
                cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 1.0, 0.0, 1.0]), // green
                cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            ],
        );

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        for y in 0..8u32 {
            for x in 0..8u32 {
                let at = ((y * 8 + x) * 4) as usize;
                let px = &pixels[at..at + 4];
                if x < 4 {
                    assert_eq!(
                        px,
                        [255, 0, 0, 255],
                        "({x}, {y}) should be red (left scissor)"
                    );
                } else {
                    assert_eq!(
                        px,
                        [0, 255, 0, 255],
                        "({x}, {y}) should be green (right scissor)"
                    );
                }
            }
        }
    }

    /// `CLEAR` must act on the *bound draw framebuffer*, not
    /// unconditionally on the draw surface -- extending `DRAW_ARRAYS_PROG`/
    /// `DRAW_ELEMENTS_PROG`'s existing rule to `CLEAR` too (see
    /// `c3d.md`'s `CLEAR` entry). One submission: clear the default
    /// framebuffer (the draw surface) blue, bind an off-screen
    /// framebuffer with a texture colour attachment, clear *that* red,
    /// unbind back to the default framebuffer, then sample the texture
    /// to colour a small on-screen triangle. If `CLEAR` incorrectly
    /// targeted the draw surface the whole time, the "off-screen" red
    /// clear would have painted the visible surface red instead of the
    /// texture, and the final composite would sample the texture's
    /// untouched initial contents instead.
    #[test]
    fn clear_targets_the_bound_draw_framebuffer_not_always_the_draw_surface() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        const RGBA8: u32 = 0;
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;
        const GL_FRAMEBUFFER: u32 = 0x8D40;
        const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"precision mediump float;\nuniform sampler2D tex;\nvoid main() { gl_FragColor = texture2D(tex, vec2(0.5, 0.5)); }\n";
        // Solid green initially -- overwritten by the off-screen CLEAR if
        // (and only if) the fix under test actually works.
        let tex_init = [0u8, 255, 0, 255].repeat(4 * 4);
        let verts: Vec<f32> = vec![
            0.0, 0.8, 0.0, 1.0, -0.8, -0.8, 0.0, 1.0, 0.8, -0.8, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_tex_init = 0x2000u32;
        let a_verts = 0x2100u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_tex_init), &tex_init);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        fn reference(address: u32, length: u32) -> [u32; 2] {
            [address, length] // space 0 (aperture)
        }

        let commands = [
            cmd(proto::OP_SURFACE_DEFINE, &[1, 64, 64, 256, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 1.0, 1.0]), // blue background
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_TEX_CREATE, &[1]),
            {
                let r = reference(a_tex_init, tex_init.len() as u32);
                cmd(proto::OP_TEX_IMAGE, &[1, 0, RGBA8, 4, 4, 16, r[0], r[1]])
            },
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[GL_FRAMEBUFFER, 1]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_TEXTURE,
                &[GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 1, 0],
            ),
            cmd_f32(proto::OP_CLEAR_COLOR, &[1.0, 0.0, 0.0, 1.0]), // red -- must land in the texture
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[GL_FRAMEBUFFER, 0]), // back to the default framebuffer
            cmd(proto::OP_TEX_BIND, &[0, 1]),
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            {
                let r = reference(a_vs, vs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[1, r[0], r[1]])
            },
            {
                let r = reference(a_fs, fs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[2, r[0], r[1]])
            },
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            {
                let r = reference(a_verts, verts_bytes.len() as u32);
                cmd(
                    proto::OP_BUFFER_DATA,
                    &[1, verts_bytes.len() as u32, 0x88E4, r[0], r[1]],
                )
            },
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[0, 4, GL_FLOAT, 0, 0, 0, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_UNIFORM_SAMPLER, &[1, 0, 0]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 3]), // GL_TRIANGLES
        ];
        let mut ring: Vec<u8> = commands.concat();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let mut out = Vec::new();
        ctx.submit(
            &ring,
            total,
            &super::super::ring::DeviceConfig::default(),
            &mut out,
        );
        assert_eq!(ctx.error_code, 0, "unexpected protocol error");
        assert_eq!(
            ctx.state.gl_error(),
            state::GL_NO_ERROR,
            "unexpected GL error"
        );
        let errs = renderer.execute(&out, &mut mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let inside = &pixels[(32 * 64 + 32) * 4..][..4];
        assert_eq!(
            inside,
            [255, 0, 0, 255],
            "triangle centre should sample the off-screen-cleared (red) texture: {inside:?}"
        );
        let outside = &pixels[(2 * 64 + 2) * 4..][..4];
        assert_eq!(
            outside, [0, 0, 255, 255],
            "outside the triangle should still be the draw surface's own blue background: {outside:?}"
        );
    }

    /// `VIEWPORT` must be honoured by a programmable draw on a device
    /// with `CAP_PROGRAMMABLE` but *not* `CAP_TRANSFORM` (spec commit
    /// `a5f8f04`: either capability is enough, not `CAP_TRANSFORM`
    /// alone -- a programmable-only device is explicitly legal and must
    /// still be able to map a vertex shader's clip-space `gl_Position`
    /// through a sub-rectangle `VIEWPORT`, not just the whole surface).
    /// A single huge triangle covers the entire `[-1, 1]` NDC square;
    /// with `VIEWPORT` constrained to a 32x32 sub-rectangle of a 64x64
    /// surface, the rendered colour must appear only inside that
    /// sub-rectangle (origin top-left, matching the device's own window-
    /// space convention) and nowhere else.
    #[test]
    fn programmable_draw_honours_viewport_without_cap_transform() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src =
            b"precision mediump float;\nvoid main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }\n";
        // Comfortably covers the whole [-1, 1] NDC square.
        let verts: Vec<f32> = vec![
            -3.0, -3.0, 0.0, 1.0, 3.0, -3.0, 0.0, 1.0, 0.0, 3.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2100u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        fn reference(address: u32, length: u32) -> [u32; 2] {
            [address, length]
        }

        let commands = [
            cmd(proto::OP_SURFACE_DEFINE, &[1, 64, 64, 256, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 1.0, 1.0]), // blue background
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            {
                let r = reference(a_vs, vs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[1, r[0], r[1]])
            },
            {
                let r = reference(a_fs, fs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[2, r[0], r[1]])
            },
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            {
                let r = reference(a_verts, verts_bytes.len() as u32);
                cmd(
                    proto::OP_BUFFER_DATA,
                    &[1, verts_bytes.len() as u32, 0x88E4, r[0], r[1]],
                )
            },
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[0, 4, GL_FLOAT, 0, 0, 0, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            // Confine rendering to a 32x32 sub-rectangle of the 64x64
            // surface, origin top-left.
            cmd(proto::OP_VIEWPORT, &[16, 16, 32, 32]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 3]), // GL_TRIANGLES
        ];
        let mut ring: Vec<u8> = commands.concat();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0);

        // CAP_PROGRAMMABLE on, CAP_TRANSFORM off -- the exact combination
        // this test exists to prove.
        let config = super::super::ring::DeviceConfig {
            transform: false,
            programmable: true,
            ..super::super::ring::DeviceConfig::default()
        };
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let mut out = Vec::new();
        ctx.submit(&ring, total, &config, &mut out);
        assert_eq!(ctx.error_code, 0, "unexpected protocol error");
        assert_eq!(
            ctx.state.gl_error(),
            state::GL_NO_ERROR,
            "unexpected GL error"
        );
        let errs = renderer.execute(&out, &mut mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let px = |x: usize, y: usize| -> &[u8] { &pixels[(y * 64 + x) * 4..][..4] };

        // Inside the 32x32 viewport sub-rect (16..48, 16..48): red.
        assert_eq!(
            px(32, 32),
            [255, 0, 0, 255],
            "centre of the viewport sub-rect should be red"
        );
        assert_eq!(
            px(17, 17),
            [255, 0, 0, 255],
            "just inside the viewport sub-rect should be red"
        );
        assert_eq!(
            px(46, 46),
            [255, 0, 0, 255],
            "just inside the far corner of the viewport sub-rect should be red"
        );

        // Outside it: still the blue background, even though the
        // triangle itself covers the whole surface in clip space --
        // proving VIEWPORT, not scissor or luck, is what's constraining
        // the output.
        assert_eq!(
            px(2, 2),
            [0, 0, 255, 255],
            "top-left corner, outside the viewport, should stay blue"
        );
        assert_eq!(
            px(60, 60),
            [0, 0, 255, 255],
            "bottom-right corner, outside the viewport, should stay blue"
        );
        assert_eq!(
            px(32, 2),
            [0, 0, 255, 255],
            "above the viewport sub-rect should stay blue"
        );
    }

    /// A disabled programmable-draw vertex attribute must actually reach
    /// the shader as its `VERTEX_ATTRIB_CONSTANT` value, not merely
    /// decode and store without effect (`c3d.md`'s `VERTEX_ATTRIB_
    /// ENABLE`: "A disabled slot's draw-time value is its constant").
    /// `position` is buffer-backed and enabled as usual; `color` is left
    /// disabled with a known constant set and must colour every covered
    /// pixel exactly that constant.
    #[test]
    fn a_disabled_vertex_attribute_draws_with_its_constant_value() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;

        let vs_src = b"attribute vec4 position;\nattribute vec4 color;\nvarying vec4 v_color;\nvoid main() { gl_Position = position; v_color = color; }\n";
        let fs_src = b"precision mediump float;\nvarying vec4 v_color;\nvoid main() { gl_FragColor = v_color; }\n";
        let verts: Vec<f32> = vec![
            0.0, 0.8, 0.0, 1.0, -0.8, -0.8, 0.0, 1.0, 0.8, -0.8, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2000u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        fn reference(address: u32, length: u32) -> [u32; 2] {
            [address, length] // space 0 (aperture)
        }

        let commands = [
            cmd(proto::OP_SURFACE_DEFINE, &[1, 64, 64, 256, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 1.0, 1.0]), // blue background
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            {
                let r = reference(a_vs, vs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[1, r[0], r[1]])
            },
            {
                let r = reference(a_fs, fs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[2, r[0], r[1]])
            },
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            {
                let r = reference(a_verts, verts_bytes.len() as u32);
                cmd(
                    proto::OP_BUFFER_DATA,
                    &[1, verts_bytes.len() as u32, 0x88E4, r[0], r[1]],
                )
            },
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[0, 4, GL_FLOAT, 0, 0, 0, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            // `color` (location 1) is left disabled -- never enabled,
            // never pointed at a buffer -- with a known constant set.
            cmd(
                proto::OP_VERTEX_ATTRIB_CONSTANT,
                &[
                    1,
                    1.0f32.to_bits(),
                    1.0f32.to_bits(),
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                ],
            ),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 3]), // GL_TRIANGLES
        ];
        let mut ring: Vec<u8> = commands.concat();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let mut out = Vec::new();
        ctx.submit(
            &ring,
            total,
            &super::super::ring::DeviceConfig::default(),
            &mut out,
        );
        assert_eq!(ctx.error_code, 0, "unexpected protocol error");
        assert_eq!(
            ctx.state.gl_error(),
            state::GL_NO_ERROR,
            "unexpected GL error"
        );
        let errs = renderer.execute(&out, &mut mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let inside = &pixels[(32 * 64 + 32) * 4..][..4];
        assert_eq!(
            inside,
            [255, 255, 0, 255],
            "triangle centre should be the disabled attribute's constant (yellow): {inside:?}"
        );
        let outside = &pixels[(2 * 64 + 2) * 4..][..4];
        assert_eq!(
            outside,
            [0, 0, 255, 255],
            "outside the triangle should still be the background: {outside:?}"
        );
    }

    /// The GLES2 initial value for a generic vertex attribute is `(0, 0,
    /// 0, 1)` -- opaque black -- per `c3d.md`'s `VERTEX_ATTRIB_CONSTANT`
    /// and GLES2 itself, *without* ever calling `VERTEX_ATTRIB_CONSTANT`
    /// at all. Same shape as the test above but skips that command
    /// entirely, exercising `State`'s own default rather than an
    /// explicitly-set one.
    #[test]
    fn a_never_set_vertex_attribute_constant_defaults_to_opaque_black() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;

        let vs_src = b"attribute vec4 position;\nattribute vec4 color;\nvarying vec4 v_color;\nvoid main() { gl_Position = position; v_color = color; }\n";
        let fs_src = b"precision mediump float;\nvarying vec4 v_color;\nvoid main() { gl_FragColor = v_color; }\n";
        let verts: Vec<f32> = vec![
            0.0, 0.8, 0.0, 1.0, -0.8, -0.8, 0.0, 1.0, 0.8, -0.8, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2000u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        fn reference(address: u32, length: u32) -> [u32; 2] {
            [address, length]
        }

        let commands = [
            cmd(proto::OP_SURFACE_DEFINE, &[1, 64, 64, 256, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 1.0, 1.0]), // blue background
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            {
                let r = reference(a_vs, vs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[1, r[0], r[1]])
            },
            {
                let r = reference(a_fs, fs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[2, r[0], r[1]])
            },
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            {
                let r = reference(a_verts, verts_bytes.len() as u32);
                cmd(
                    proto::OP_BUFFER_DATA,
                    &[1, verts_bytes.len() as u32, 0x88E4, r[0], r[1]],
                )
            },
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[0, 4, GL_FLOAT, 0, 0, 0, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            // `color` (location 1): never enabled, never pointed, never
            // given an explicit constant -- the GLES2 default applies.
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 3]), // GL_TRIANGLES
        ];
        let mut ring: Vec<u8> = commands.concat();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let mut out = Vec::new();
        ctx.submit(
            &ring,
            total,
            &super::super::ring::DeviceConfig::default(),
            &mut out,
        );
        assert_eq!(ctx.error_code, 0, "unexpected protocol error");
        assert_eq!(
            ctx.state.gl_error(),
            state::GL_NO_ERROR,
            "unexpected GL error"
        );
        let errs = renderer.execute(&out, &mut mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let inside = &pixels[(32 * 64 + 32) * 4..][..4];
        assert_eq!(
            inside,
            [0, 0, 0, 255],
            "triangle centre should be the GLES2 default constant (opaque black): {inside:?}"
        );
    }

    /// `STENCIL_TEST` must actually gate a *later*, unrelated draw's
    /// colour writes -- not just decode and store without effect. Two
    /// passes on an 8x8 surface: the first (scissored to the left half,
    /// `STENCIL_FUNC(ALWAYS, 1, 0xFF)`/`STENCIL_OP(KEEP, KEEP, REPLACE)`)
    /// writes stencil `1` into columns `0..4` only; the second (no
    /// scissor, a fresh fully-covering triangle, `STENCIL_FUNC(EQUAL, 1,
    /// 0xFF)`) tries to paint the *whole* surface green but must only
    /// succeed where stencil reads `1` -- i.e. exactly the left half the
    /// first pass wrote. A renderer that decoded `STENCIL_FUNC`/
    /// `STENCIL_OP`/`STENCIL_TEST` into `state` but never wired them into
    /// the actual pipeline would paint the whole surface green instead.
    #[test]
    fn stencil_test_gates_a_later_draws_colour_writes() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 8,
                height: 8,
                stride_bytes: 32,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);
        state.enable(state::Capability::StencilTest);

        // Fully covers an 8x8 surface from any window-space origin, same
        // "triple the extent" construction the fog test above uses.
        let covering_tri = [(-8.0f32, -8.0f32), (-8.0, 24.0), (24.0, -8.0)];
        let verts = {
            let mut v = Vec::new();
            for (x, y) in covering_tri {
                for w in [x, y, 0.5f32, 1.0f32] {
                    v.extend_from_slice(&w.to_bits().to_be_bytes());
                }
            }
            v
        };

        let mut mem = TestMemory::new(65536);

        // A full-surface clear first, *before* the scissor restricting
        // pass 1's write to the left half is even set -- otherwise this
        // clear would itself be scissored to that same half, leaving the
        // right half's colour and stencil at whatever uninitialised
        // contents the GPU texture started with instead of a known
        // background.
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_COLOR | proto::CLEAR_MASK_STENCIL,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(
            errs.is_empty(),
            "unexpected errors (background clear): {errs:?}"
        );

        // Pass 1: scissored to the left half, writes stencil 1 there.
        state.set_scissor(0, 0, 4, 8);
        state.enable(state::Capability::ScissorTest);
        state.set_stencil_func(state::StencilCompareFunc::Always, 1, 0xFF);
        state.set_stencil_op(
            state::StencilOp::Keep,
            state::StencilOp::Keep,
            state::StencilOp::Replace,
        );
        state.set_stencil_mask(0xFF);
        state.set_current_color(1.0, 0.0, 0.0, 1.0); // irrelevant -- overwritten (or not) by pass 2
        let errs = renderer.execute(
            &[RenderOp::Draw {
                prim: PrimitiveType::Triangles,
                format: VertexFormat(0),
                count: 3,
                window_space: true,
                vertices: DrawVertices::Inline(&verts),
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors (write pass): {errs:?}");

        // Pass 2: no scissor, full-covering green triangle, gated by the
        // stencil test instead.
        state.disable(state::Capability::ScissorTest);
        state.set_stencil_func(state::StencilCompareFunc::Equal, 1, 0xFF);
        state.set_stencil_op(
            state::StencilOp::Keep,
            state::StencilOp::Keep,
            state::StencilOp::Keep,
        );
        state.set_current_color(0.0, 1.0, 0.0, 1.0);
        let errs = renderer.execute(
            &[RenderOp::Draw {
                prim: PrimitiveType::Triangles,
                format: VertexFormat(0),
                count: 3,
                window_space: true,
                vertices: DrawVertices::Inline(&verts),
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors (test pass): {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        for y in 0..8u32 {
            for x in 0..8u32 {
                let at = ((y * 8 + x) * 4) as usize;
                let px = &pixels[at..at + 4];
                if x < 4 {
                    assert_eq!(
                        px,
                        [0, 255, 0, 255],
                        "({x}, {y}) should be green: stencil 1 was written here"
                    );
                } else {
                    assert_eq!(
                        px,
                        [0, 0, 0, 255],
                        "({x}, {y}) should still be black: the stencil test must have rejected it"
                    );
                }
            }
        }
    }

    /// A `CLEAR` with a partial colour mask must leave the masked-off
    /// channels exactly as they were, even for a full-surface clear with
    /// no scissor -- the same `wgpu::LoadOp::Clear` limitation as the
    /// scissored case, for a different reason (per-channel masking
    /// rather than a sub-rectangle).
    #[test]
    fn a_clear_with_a_partial_colour_mask_leaves_the_masked_channels_alone() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 4,
                height: 4,
                stride_bytes: 16,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        let mut mem = TestMemory::new(4096);

        // Background: opaque white, so every channel starts at 255 and a
        // masked-off channel staying at 255 is unambiguous.
        state.set_clear_color(1.0, 1.0, 1.0, 1.0);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_COLOR,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        // Clear to black with only the red channel writable.
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);
        state.set_color_mask(true, false, false, false);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_COLOR,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        for px in pixels.chunks(4) {
            assert_eq!(
                px,
                [0, 255, 255, 255],
                "red should have cleared to 0; green/blue/alpha must stay untouched at 255"
            );
        }
    }

    /// The bug `SURFACE_UPLOAD`'s own implementation would otherwise have
    /// repeated: a rectangle away from the surface's origin, and a
    /// surface whose `stride_bytes` carries padding past `width * bpp`,
    /// both need each row placed at
    /// `address + (y + row) * stride_bytes + x * bpp` in backing memory
    /// -- never the readback rectangle's own tightly-packed offset,
    /// which is only ever a row's *length*. This clears a padded,
    /// wider-than-tall surface to a known colour, reads back a 2x2
    /// rectangle away from the origin, and checks the bytes landed at
    /// the correct strided offset -- with the padding bytes (and
    /// everything outside the rectangle) left exactly as they started,
    /// proving this does not merely "work" by writing more than it
    /// should.
    #[test]
    fn a_surface_readback_of_a_subrectangle_lands_at_the_correct_strided_offset() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        const WIDTH: u32 = 8;
        const HEIGHT: u32 = 8;
        const BPP: u32 = 4; // A8R8G8B8
        const STRIDE: u32 = WIDTH * BPP + 16; // deliberate padding past width * bpp
        const BACKING_LEN: usize = (STRIDE * HEIGHT) as usize;

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: WIDTH,
                height: HEIGHT,
                stride_bytes: STRIDE,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 1.0, 0.0, 1.0); // opaque green

        let mut mem = TestMemory::new(BACKING_LEN);
        // Mark the whole backing buffer with a sentinel first, so
        // "untouched" is unambiguous -- a real readback bug that writes
        // zeros where it shouldn't would otherwise be indistinguishable
        // from a freshly zeroed test buffer.
        mem.aperture.fill(0xAA);

        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::SurfaceReadback {
                    x: 3,
                    y: 2,
                    w: 2,
                    h: 2,
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        // A R G B for opaque green.
        let green = [0xFFu8, 0x00, 0xFF, 0x00];
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                let at = (row * STRIDE + col * BPP) as usize;
                let in_rect = (3..5).contains(&col) && (2..4).contains(&row);
                if in_rect {
                    assert_eq!(
                        &mem.aperture[at..at + 4],
                        &green,
                        "({col}, {row}) is inside the rectangle and should be green"
                    );
                } else {
                    assert_eq!(
                        &mem.aperture[at..at + 4],
                        &[0xAA, 0xAA, 0xAA, 0xAA],
                        "({col}, {row}) is outside the rectangle and must be untouched"
                    );
                }
            }
            // Stride padding for this row must also be untouched.
            let pad_at = (row * STRIDE + WIDTH * BPP) as usize;
            assert_eq!(
                &mem.aperture[pad_at..pad_at + 16],
                &[0xAAu8; 16][..],
                "row {row}'s stride padding must be untouched"
            );
        }
    }

    /// The mirror of the readback test above, same surface shape: an
    /// upload from backing memory must read each row from its own
    /// strided offset too, not the rectangle's tightly-packed offset.
    #[test]
    fn a_surface_upload_reads_a_subrectangle_from_the_correct_strided_offset() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        const WIDTH: u32 = 8;
        const HEIGHT: u32 = 8;
        const BPP: u32 = 4;
        const STRIDE: u32 = WIDTH * BPP + 16;
        const BACKING_LEN: usize = (STRIDE * HEIGHT) as usize;

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: WIDTH,
                height: HEIGHT,
                stride_bytes: STRIDE,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0); // black background

        let mut mem = TestMemory::new(BACKING_LEN);
        // Paint just the 2x2 rectangle at (3, 2) opaque blue (A R G B) in
        // backing memory, at its correct strided position; everything
        // else stays the zeroed TestMemory default.
        let blue = [0xFFu8, 0x00, 0x00, 0xFF];
        for row in 2..4u32 {
            for col in 3..5u32 {
                let at = (row * STRIDE + col * BPP) as usize;
                mem.aperture[at..at + 4].copy_from_slice(&blue);
            }
        }

        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::SurfaceUpload {
                    x: 3,
                    y: 2,
                    w: 2,
                    h: 2,
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                let at = ((row * WIDTH + col) * 4) as usize;
                let in_rect = (3..5).contains(&col) && (2..4).contains(&row);
                if in_rect {
                    assert_eq!(
                        &pixels[at..at + 4],
                        &[0, 0, 255, 255],
                        "({col}, {row}) should be blue (uploaded)"
                    );
                } else {
                    assert_eq!(
                        &pixels[at..at + 4],
                        &[0, 0, 0, 255],
                        "({col}, {row}) should still be black (never uploaded)"
                    );
                }
            }
        }
    }

    /// A colour `READ_PIXELS` with `ROWS_BOTTOM_UP` set must land the
    /// surface's own top row *last* in the destination -- the row
    /// *values* are unchanged, only which output row each lands at, so a
    /// two-colour surface (top red, bottom green) proves the flip
    /// unambiguously in a way a uniform colour never could.
    #[test]
    fn read_pixels_with_rows_bottom_up_reverses_output_row_order_not_values() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 2,
                height: 2,
                stride_bytes: 8,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);

        let mut mem = TestMemory::new(64);
        // Top row (y=0) red via a scissored clear, bottom row (y=1) green.
        state.set_clear_color(1.0, 0.0, 0.0, 1.0);
        state.enable(state::Capability::ScissorTest);
        state.set_scissor(0, 0, 2, 1);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_COLOR,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        state.set_clear_color(0.0, 1.0, 0.0, 1.0);
        state.set_scissor(0, 1, 2, 1);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_COLOR,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let dest = Ref {
            address: 32,
            space: RefSpace::Aperture,
            length: 16,
        };
        let errs = renderer.execute(
            &[RenderOp::ReadPixels {
                x: 0,
                y: 0,
                w: 2,
                h: 2,
                format: WireSurfaceFormat::A8r8g8b8,
                row_bytes: 8,
                flags: proto::READ_PIXELS_FLAG_ROWS_BOTTOM_UP,
                dest,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        // A R G B. Bottom-up: output row 0 = source row 1 (green), output
        // row 1 = source row 0 (red) -- the reverse of plain top-down.
        let green = [0xFFu8, 0x00, 0xFF, 0x00];
        let red = [0xFFu8, 0xFF, 0x00, 0x00];
        assert_eq!(
            &mem.aperture[32..36],
            &green,
            "output row 0 must be the source's bottom row"
        );
        assert_eq!(
            &mem.aperture[40..44],
            &red,
            "output row 1 must be the source's top row"
        );
    }

    /// `READ_PIXELS` with `format = Depth` reads the depth buffer, not
    /// the colour one, as a 32-bit unsigned value scaled from wgpu's own
    /// `[0, 1]` depth range -- `0` at the near plane, `0xFFFFFFFF` at the
    /// far plane, per the spec. A `CLEAR_DEPTH` to a known value is the
    /// simplest way to put a known depth in the buffer without a real
    /// draw.
    #[test]
    fn read_pixels_of_depth_reads_the_depth_buffer_as_a_scaled_u32() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 2,
                height: 2,
                stride_bytes: 8,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_depth(0.5);
        let mut mem = TestMemory::new(64);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_DEPTH,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let dest = Ref {
            address: 0,
            space: RefSpace::Aperture,
            length: 16,
        };
        let errs = renderer.execute(
            &[RenderOp::ReadPixels {
                x: 0,
                y: 0,
                w: 2,
                h: 2,
                format: WireSurfaceFormat::Depth,
                row_bytes: 8,
                flags: 0,
                dest,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let expected = ((0.5f64) * u32::MAX as f64).round() as u32;
        for chunk in mem.aperture[0..16].chunks_exact(4) {
            let value = u32::from_be_bytes(chunk.try_into().unwrap());
            // Within 1 of the expected scaled value: acceptable f32
            // rounding either side of the exact midpoint.
            assert!(
                (value as i64 - expected as i64).abs() <= 1,
                "expected roughly {expected}, got {value}"
            );
        }
    }

    /// `CLEAR`'s depth bit must honour `DEPTH_MASK`: with it `false`,
    /// `CLEAR(CLEAR_MASK_DEPTH)` leaves the depth buffer's prior contents
    /// untouched, per GL. Seeds a known depth via a real (unmasked)
    /// clear, then a second, masked-off `CLEAR` attempting a different
    /// depth must not move the value `READ_PIXELS` reads back.
    #[test]
    fn clear_depth_is_a_no_op_while_depth_mask_is_false() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 2,
                height: 2,
                stride_bytes: 8,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        let mut mem = TestMemory::new(64);

        // Seed a known depth with DEPTH_MASK still true (the default).
        state.set_clear_depth(0.5);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_DEPTH,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        // DEPTH_MASK false, then a CLEAR to a different depth -- must be
        // a no-op for the depth buffer.
        state.set_depth_mask(false);
        state.set_clear_depth(0.9);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_DEPTH,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let dest = Ref {
            address: 0,
            space: RefSpace::Aperture,
            length: 16,
        };
        let errs = renderer.execute(
            &[RenderOp::ReadPixels {
                x: 0,
                y: 0,
                w: 2,
                h: 2,
                format: WireSurfaceFormat::Depth,
                row_bytes: 8,
                flags: 0,
                dest,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let expected = ((0.5f64) * u32::MAX as f64).round() as u32;
        for chunk in mem.aperture[0..16].chunks_exact(4) {
            let value = u32::from_be_bytes(chunk.try_into().unwrap());
            assert!(
                (value as i64 - expected as i64).abs() <= 1,
                "DEPTH_MASK=false CLEAR must not have moved the depth value: expected roughly {expected}, got {value}"
            );
        }
    }

    /// `READ_PIXELS` with `format = Stencil` reads the stencil buffer as
    /// a raw, unscaled byte per pixel -- unlike `Depth`'s `[0, 1]`-to-
    /// `u32` scaling, the spec's "8-bit stencil value, one byte per
    /// pixel" is exact. `CLEAR_STENCIL`+`CLEAR`'s stencil bit is the
    /// simplest way to put a known value in the buffer, mirroring
    /// `read_pixels_of_depth_reads_the_depth_buffer_as_a_scaled_u32`
    /// above. Skips cleanly (not a failure) on an adapter that fell back
    /// to depth-only storage -- see `Renderer::new`'s `depth_format`
    /// feature-detection fallback -- since there is then no stencil
    /// buffer to read at all, the same reasoning `op_read_pixels` itself
    /// uses to turn that case into an `Unimplemented` error rather than
    /// reading garbage.
    #[test]
    fn read_pixels_of_stencil_reads_the_stencil_buffer_as_a_raw_byte() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        if renderer.depth_format != INTERNAL_DEPTH_STENCIL_FORMAT {
            eprintln!("skipping: this adapter has no combined depth/stencil storage");
            return;
        }

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 2,
                height: 2,
                stride_bytes: 8,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.enable(state::Capability::StencilTest);
        state.set_stencil_mask(0xFF);
        state.set_clear_stencil(0x2A);
        let mut mem = TestMemory::new(64);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_STENCIL,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let dest = Ref {
            address: 0,
            space: RefSpace::Aperture,
            length: 4,
        };
        let errs = renderer.execute(
            &[RenderOp::ReadPixels {
                x: 0,
                y: 0,
                w: 2,
                h: 2,
                format: WireSurfaceFormat::Stencil,
                row_bytes: 2,
                flags: 0,
                dest,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        assert_eq!(
            &mem.aperture[0..4],
            &[0x2A, 0x2A, 0x2A, 0x2A],
            "every pixel should read back the exact CLEAR_STENCIL value, unscaled"
        );
    }

    /// Draws a single fully-covering triangle at a fixed window-space
    /// depth of 0.5 onto a freshly-cleared depth buffer, then reads that
    /// depth back at a pixel known to be inside it. `set_extra_state` sets
    /// up `POLYGON_OFFSET`/`Capability::PolygonOffsetFill` (or leaves them
    /// at their default-off state, for the baseline run).
    fn drawn_depth_at_center(set_extra_state: impl FnOnce(&mut State)) -> Option<u32> {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return None;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_depth(0.0);
        set_extra_state(&mut state);

        // A large triangle fully covering the whole 16x16 surface, at
        // window-space z = 0.5.
        let tri = [(-16.0f32, -16.0f32), (-16.0, 48.0), (48.0, -16.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            for w in [x, y, 0.5f32, 1.0f32] {
                verts.extend_from_slice(&w.to_bits().to_be_bytes());
            }
        }
        let mut mem = TestMemory::new(65536);
        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_DEPTH,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format: VertexFormat(0),
                    count: 3,
                    window_space: true,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let dest = Ref {
            address: 0,
            space: RefSpace::Aperture,
            length: 4,
        };
        let errs = renderer.execute(
            &[RenderOp::ReadPixels {
                x: 8,
                y: 8,
                w: 1,
                h: 1,
                format: WireSurfaceFormat::Depth,
                row_bytes: 4,
                flags: 0,
                dest,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        Some(u32::from_be_bytes(mem.aperture[0..4].try_into().unwrap()))
    }

    /// `POLYGON_OFFSET` must actually reach the pipeline's depth bias --
    /// before this test, `set_polygon_offset`'s state was decoded but
    /// `build_pipeline` always used `DepthBiasState::default()`, so no
    /// amount of offset changed a thing. The exact GL-to-hardware scale
    /// for `units` is implementation-defined (the spec itself leaves it
    /// that way), so this only checks that a large offset moves the
    /// written depth by something far larger than ordinary f32 rounding
    /// noise -- not a specific formula.
    #[test]
    fn polygon_offset_shifts_the_written_depth_value() {
        let Some(baseline) = drawn_depth_at_center(|_| {}) else {
            return; // no adapter
        };
        let Some(offset) = drawn_depth_at_center(|s| {
            s.enable(state::Capability::PolygonOffsetFill);
            s.set_polygon_offset(0.0, 100_000.0);
        }) else {
            return; // no adapter
        };
        assert!(
            (offset as i64 - baseline as i64).abs() > 1_000_000,
            "a large POLYGON_OFFSET units value should shift the written \
             depth well past f32 rounding noise: baseline={baseline}, offset={offset}"
        );
    }

    /// Clears `surface` id `1` (16x16) to `top` for rows `0..8` and
    /// `bottom` for rows `8..16`, via a plain clear plus one scissored
    /// clear -- shared by the two `TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE`
    /// tests below, which need a surface whose two halves are
    /// distinguishable so a copy's `(x, y)` origin is actually load-
    /// bearing, not just "some colour landed in the texture".
    fn two_tone_surface(
        renderer: &mut Renderer,
        state: &mut State,
        top: [f32; 4],
        bottom: [f32; 4],
    ) {
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        let mut mem = TestMemory::new(65536);
        state.set_clear_color(bottom[0], bottom[1], bottom[2], bottom[3]);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_COLOR,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        state.set_clear_color(top[0], top[1], top[2], top[3]);
        state.enable(state::Capability::ScissorTest);
        state.set_scissor(0, 0, 16, 8);
        let errs = renderer.execute(
            &[RenderOp::Clear {
                mask: proto::CLEAR_MASK_COLOR,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        state.disable(state::Capability::ScissorTest);
    }

    /// `TEX_COPY_IMAGE` must capture the draw surface's *rectangle*, not
    /// just some pixels from it -- copies the bottom (blue) half of a
    /// two-tone surface and checks every texel came out blue, not the top
    /// half's red. A wrong `origin` on the GPU-side
    /// `copy_texture_to_texture` call (the easy mistake: it takes a
    /// separate origin per side, source and destination) would silently
    /// copy from the wrong place without erroring.
    #[test]
    fn tex_copy_image_captures_the_draw_surfaces_rectangle() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut state = State::new(state::Limits::default());
        two_tone_surface(
            &mut renderer,
            &mut state,
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        );

        let mut mem = TestMemory::new(65536);
        let errs = renderer.execute(
            &[RenderOp::TexCopyImage {
                id: 1,
                level: 0,
                format: TexFormat::Rgba8,
                x: 0,
                y: 8,
                width: 16,
                height: 8,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let tex = renderer
            .textures
            .get(&(Namespace::Private(0), 1))
            .expect("TEX_COPY_IMAGE created it");
        assert_eq!((tex.width, tex.height), (16, 8));
        let pixels = renderer
            .copy_texture_to_cpu(&tex.texture, tex.width, tex.height)
            .unwrap();
        for (i, px) in pixels.chunks(4).enumerate() {
            assert_eq!(
                px,
                [0, 0, 255, 255],
                "texel {i} should be the bottom half's blue, not the top half's red"
            );
        }
    }

    /// `TEX_COPY_SUBIMAGE` overwrites an existing level *in place* --
    /// captures the top (red) half with `TEX_COPY_IMAGE`, then replaces
    /// the whole thing with the bottom (blue) half via
    /// `TEX_COPY_SUBIMAGE`, and checks the texture actually changed.
    #[test]
    fn tex_copy_subimage_overwrites_the_existing_level_in_place() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut state = State::new(state::Limits::default());
        two_tone_surface(
            &mut renderer,
            &mut state,
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        );

        let mut mem = TestMemory::new(65536);
        let errs = renderer.execute(
            &[RenderOp::TexCopyImage {
                id: 1,
                level: 0,
                format: TexFormat::Rgba8,
                x: 0,
                y: 0,
                width: 16,
                height: 8,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        let before = renderer
            .copy_texture_to_cpu(&tex.texture, tex.width, tex.height)
            .unwrap();
        assert_eq!(
            &before[..4],
            [255, 0, 0, 255],
            "sanity: captured the red top half first"
        );

        let errs = renderer.execute(
            &[RenderOp::TexCopySubImage {
                id: 1,
                level: 0,
                xoff: 0,
                yoff: 0,
                x: 0,
                y: 8,
                width: 16,
                height: 8,
                state: state.clone(),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        let after = renderer
            .copy_texture_to_cpu(&tex.texture, tex.width, tex.height)
            .unwrap();
        for (i, px) in after.chunks(4).enumerate() {
            assert_eq!(
                px,
                [0, 0, 255, 255],
                "texel {i} should now be the bottom half's blue after TEX_COPY_SUBIMAGE"
            );
        }
    }

    /// `TEX_GENERATE_MIPS`'s box filter must produce *exact*, precisely
    /// predictable values, not just "something plausible" -- a 4x4 level
    /// 0 with four distinct, internally-uniform 2x2 colour quadrants
    /// means every level-1 texel is the exact average of four identical
    /// source texels (its own quadrant's colour, no rounding ambiguity
    /// at all), and level 2 (1x1) is the one point in this test where
    /// real averaging and the spec's "rounded to nearest" actually bite,
    /// checked against a hand-computed exact byte value.
    #[test]
    fn tex_generate_mips_box_filters_down_to_1x1_with_exact_values() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut mem = TestMemory::new(65536);

        const RED: [u8; 4] = [255, 0, 0, 255];
        const GREEN: [u8; 4] = [0, 255, 0, 255];
        const BLUE: [u8; 4] = [0, 0, 255, 255];
        const WHITE: [u8; 4] = [255, 255, 255, 255];
        let mut level0 = Vec::with_capacity(4 * 4 * 4);
        for row in 0..4u32 {
            for col in 0..4u32 {
                let px = match (col < 2, row < 2) {
                    (true, true) => RED,
                    (false, true) => GREEN,
                    (true, false) => BLUE,
                    (false, false) => WHITE,
                };
                level0.extend_from_slice(&px);
            }
        }
        mem.write(MemLoc::Aperture(0), &level0);

        let errs = renderer.execute(
            &[
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 4,
                    height: 4,
                    row_bytes: 16,
                    data: Ref {
                        address: 0,
                        space: RefSpace::Aperture,
                        length: 64,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::TexGenerateMips {
                    id: 1,
                    namespace: Namespace::Private(0),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        assert_eq!(tex.mip_level_count, 3, "4x4 -> 2x2 -> 1x1 is three levels");

        let lvl1 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 1, 0, 0, 2, 2)
            .unwrap();
        assert_eq!(
            &lvl1[0..4],
            &RED,
            "level 1 (0,0) should be the red quadrant's exact colour"
        );
        assert_eq!(
            &lvl1[4..8],
            &GREEN,
            "level 1 (1,0) should be the green quadrant's exact colour"
        );
        assert_eq!(
            &lvl1[8..12],
            &BLUE,
            "level 1 (0,1) should be the blue quadrant's exact colour"
        );
        assert_eq!(
            &lvl1[12..16],
            &WHITE,
            "level 1 (1,1) should be the white quadrant's exact colour"
        );

        // Level 2 (1x1): the average of (red, green, blue, white).
        // R: (255+0+0+255)/4 = 127.5 -> 128; same for G, B; A is 255
        // throughout.
        let lvl2 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 2, 0, 0, 1, 1)
            .unwrap();
        assert_eq!(&lvl2[0..4], &[128, 128, 128, 255]);
    }

    /// The spec's "edge texel repeated when a dimension is odd" rule,
    /// checked with hand-computed exact values. Mip level sizing is
    /// floor-based ([`mip_extent`], matching wgpu's own mip-chain
    /// extents), so a 3x1 texture's *only* further level is 1x1, not
    /// 2x1 -- there is no room for a second output texel, so "the edge
    /// texel repeated" must mean the single output's box includes all
    /// three source texels, with the true edge (index 2, blue) counted
    /// twice rather than silently dropped. For (red, green, blue) with
    /// weights (1, 1, 2) over total weight 4: R=(255+0+0)/4=63.75->64,
    /// G=(0+255+0)/4=63.75->64, B=(0+0+2*255)/4=127.5->128, A=255.
    #[test]
    fn tex_generate_mips_repeats_the_edge_texel_on_an_odd_dimension() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut mem = TestMemory::new(65536);

        let level0: Vec<u8> = [[255u8, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]].concat();
        mem.write(MemLoc::Aperture(0), &level0);

        let errs = renderer.execute(
            &[
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 3,
                    height: 1,
                    row_bytes: 12,
                    data: Ref {
                        address: 0,
                        space: RefSpace::Aperture,
                        length: 12,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::TexGenerateMips {
                    id: 1,
                    namespace: Namespace::Private(0),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        assert_eq!(tex.mip_level_count, 2, "3x1 -> 1x1 is only two levels");

        let lvl1 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 1, 0, 0, 1, 1)
            .unwrap();
        assert_eq!(
            &lvl1[0..4],
            &[64, 64, 128, 255],
            "edge (blue) weighted double against red and green, not dropped"
        );
    }

    /// `TEX_IMAGE` for level 1 on top of an already-defined level 0 must
    /// grow the object to two mip levels and leave both readable --
    /// level 0 still red, level 1 its own solid green, not level 0's
    /// colour (which would mean the recreate silently dropped or
    /// overwrote the wrong level).
    #[test]
    fn tex_image_defines_a_second_mip_level_without_disturbing_the_first() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut mem = TestMemory::new(65536);
        let level0 = [255u8, 0, 0, 255].repeat(4 * 4);
        let level1 = [0u8, 255, 0, 255].repeat(2 * 2);
        mem.write(MemLoc::Aperture(0), &level0);
        mem.write(MemLoc::Aperture(1024), &level1);

        let errs = renderer.execute(
            &[
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 4,
                    height: 4,
                    row_bytes: 16,
                    data: Ref {
                        address: 0,
                        space: RefSpace::Aperture,
                        length: 64,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::TexImage {
                    id: 1,
                    level: 1,
                    format: TexFormat::Rgba8,
                    width: 2,
                    height: 2,
                    row_bytes: 8,
                    data: Ref {
                        address: 1024,
                        space: RefSpace::Aperture,
                        length: 16,
                    },
                    namespace: Namespace::Private(0),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        assert_eq!(tex.mip_level_count, 2);
        let lvl0 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 0, 0, 0, 4, 4)
            .unwrap();
        assert_eq!(&lvl0[..4], [255, 0, 0, 255], "level 0 should stay red");
        let lvl1 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 1, 0, 0, 2, 2)
            .unwrap();
        assert_eq!(
            &lvl1[..4],
            [0, 255, 0, 255],
            "level 1 should be its own green"
        );

        // Redefining level 0 again must not shrink the object back down
        // and drop level 1 -- the easy mistake with a recreate-on-every-
        // write design (`Renderer::define_texture_level`'s whole point
        // is to guard against exactly this).
        let errs = renderer.execute(
            &[RenderOp::TexImage {
                id: 1,
                level: 0,
                format: TexFormat::Rgba8,
                width: 4,
                height: 4,
                row_bytes: 16,
                data: Ref {
                    address: 0,
                    space: RefSpace::Aperture,
                    length: 64,
                },
                namespace: Namespace::Private(0),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        assert_eq!(
            tex.mip_level_count, 2,
            "redefining level 0 must not shrink the object and drop level 1"
        );
        let lvl1 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 1, 0, 0, 2, 2)
            .unwrap();
        assert_eq!(
            &lvl1[..4],
            [0, 255, 0, 255],
            "level 1 should have survived the level-0 redefine"
        );
    }

    /// Redefining level 0 at a *different* size than before, while a
    /// higher level from the old size still exists, must not crash.
    /// `define_texture_level`'s carry-forward loop reads the old levels
    /// back off the *old* texture object before recreating it, and that
    /// read has to be sized against the old object's own base
    /// (`tex.width`/`tex.height`), not the new target's -- using the new
    /// (larger) base to size a read off the old (smaller) texture asks
    /// wgpu to copy past the old texture's real bounds, which wgpu
    /// treats as a fatal validation error by default (a hard process
    /// abort, not a catchable `RenderError`).
    #[test]
    fn redefining_level_0_at_a_different_size_does_not_crash_reading_back_old_levels() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut mem = TestMemory::new(65536);
        let level0_old = [255u8, 0, 0, 255].repeat(4 * 4); // 4x4 red
        let level1 = [0u8, 255, 0, 255].repeat(2 * 2); // 2x2 green
        let level0_new = [0u8, 0, 255, 255].repeat(8 * 8); // 8x8 blue
        mem.write(MemLoc::Aperture(0), &level0_old);
        mem.write(MemLoc::Aperture(1024), &level1);
        mem.write(MemLoc::Aperture(2048), &level0_new);

        let errs = renderer.execute(
            &[
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 4,
                    height: 4,
                    row_bytes: 16,
                    data: Ref {
                        address: 0,
                        space: RefSpace::Aperture,
                        length: 64,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::TexImage {
                    id: 1,
                    level: 1,
                    format: TexFormat::Rgba8,
                    width: 2,
                    height: 2,
                    row_bytes: 8,
                    data: Ref {
                        address: 1024,
                        space: RefSpace::Aperture,
                        length: 16,
                    },
                    namespace: Namespace::Private(0),
                },
                // Redefine level 0 bigger than before -- old level 1
                // (sized from the old 4x4 base) must be read back
                // against its own real size, not the new 8x8 base's.
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 8,
                    height: 8,
                    row_bytes: 32,
                    data: Ref {
                        address: 2048,
                        space: RefSpace::Aperture,
                        length: 256,
                    },
                    namespace: Namespace::Private(0),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        let lvl0 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 0, 0, 0, 8, 8)
            .unwrap();
        assert_eq!(
            &lvl0[..4],
            [0, 0, 255, 255],
            "level 0 should be the new blue"
        );
    }

    /// `TEX_SUBIMAGE` against a non-zero level patches that level in
    /// place and must be bounds-checked against *that level's* own
    /// shape, not level 0's -- a 2x2 level 1 rejects a rect that would
    /// fit level 0's 4x4.
    #[test]
    fn tex_subimage_targets_a_non_zero_level_and_is_bounds_checked_against_it() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut mem = TestMemory::new(65536);
        let level0 = [0u8, 0, 0, 255].repeat(4 * 4);
        let level1 = [0u8, 0, 0, 255].repeat(2 * 2);
        mem.write(MemLoc::Aperture(0), &level0);
        mem.write(MemLoc::Aperture(1024), &level1);
        let errs = renderer.execute(
            &[
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 4,
                    height: 4,
                    row_bytes: 16,
                    data: Ref {
                        address: 0,
                        space: RefSpace::Aperture,
                        length: 64,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::TexImage {
                    id: 1,
                    level: 1,
                    format: TexFormat::Rgba8,
                    width: 2,
                    height: 2,
                    row_bytes: 8,
                    data: Ref {
                        address: 1024,
                        space: RefSpace::Aperture,
                        length: 16,
                    },
                    namespace: Namespace::Private(0),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        // A 2x2 rect at (1,1) is out of bounds for level 1's own 2x2
        // shape (it would fit level 0's 4x4 fine), so this must be
        // rejected, not silently clamped or written out of bounds.
        let errs = renderer.execute(
            &[RenderOp::TexSubImage {
                id: 1,
                level: 1,
                x: 1,
                y: 1,
                width: 2,
                height: 2,
                format: TexFormat::Rgba8,
                row_bytes: 8,
                data: Ref {
                    address: 1024,
                    space: RefSpace::Aperture,
                    length: 16,
                },
                namespace: Namespace::Private(0),
            }],
            &mut mem,
        );
        assert_eq!(errs.len(), 1);
        assert!(matches!(errs[0], RenderError::ShortPayload(_)));

        // The whole of level 1, at (0,0), fits and must patch it to
        // white without disturbing level 0.
        let white = [255u8, 255, 255, 255].repeat(2 * 2);
        mem.write(MemLoc::Aperture(2048), &white);
        let errs = renderer.execute(
            &[RenderOp::TexSubImage {
                id: 1,
                level: 1,
                x: 0,
                y: 0,
                width: 2,
                height: 2,
                format: TexFormat::Rgba8,
                row_bytes: 8,
                data: Ref {
                    address: 2048,
                    space: RefSpace::Aperture,
                    length: 16,
                },
                namespace: Namespace::Private(0),
            }],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        let lvl0 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 0, 0, 0, 4, 4)
            .unwrap();
        assert_eq!(&lvl0[..4], [0, 0, 0, 255], "level 0 untouched");
        let lvl1 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 1, 0, 0, 2, 2)
            .unwrap();
        for (i, px) in lvl1.chunks(4).enumerate() {
            assert_eq!(
                px,
                [255, 255, 255, 255],
                "level 1 texel {i} should be white"
            );
        }
    }

    /// `TEX_COPY_IMAGE` for a second level on an already-existing
    /// texture must take the slow (CPU-readback) path and still
    /// preserve level 0 -- the fast GPU-to-GPU path only applies to a
    /// texture's very first level.
    #[test]
    fn tex_copy_image_defines_a_second_level_via_the_slow_path() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut state = State::new(state::Limits::default());
        two_tone_surface(
            &mut renderer,
            &mut state,
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        );
        let mut mem = TestMemory::new(65536);

        let errs = renderer.execute(
            &[
                RenderOp::TexCopyImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    x: 0,
                    y: 0,
                    width: 16,
                    height: 8,
                    state: state.clone(),
                },
                // Level 1 of a 16x8 base texture is 8x4 (`mip_extent`) --
                // copy from the blue bottom half at that size, a
                // conformant mip chain rather than exercising the
                // defensive oversized-write clamp in `write_level_rect`.
                RenderOp::TexCopyImage {
                    id: 1,
                    level: 1,
                    format: TexFormat::Rgba8,
                    x: 0,
                    y: 8,
                    width: 8,
                    height: 4,
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        assert_eq!(tex.mip_level_count, 2);
        let lvl0 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 0, 0, 0, 16, 8)
            .unwrap();
        assert_eq!(
            &lvl0[..4],
            [255, 0, 0, 255],
            "level 0 should stay the red top half"
        );
        let lvl1 = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 1, 0, 0, 8, 4)
            .unwrap();
        assert_eq!(
            &lvl1[..4],
            [0, 0, 255, 255],
            "level 1 should be the blue bottom half"
        );
    }

    /// `TEX_PALETTE` must expand a bound palette's entries into an `I8`
    /// upload's indices at upload time: index 0 and index 1 of a
    /// two-colour palette land as that colour's RGBA8, not as `I8`'s
    /// plain intensity meaning (which would make every non-zero index
    /// look identical regardless of which colour it names).
    #[test]
    fn tex_palette_expands_an_i8_uploads_indices_through_the_bound_colours() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut mem = TestMemory::new(65536);

        // Palette: index 0 = red, index 1 = green.
        mem.write(MemLoc::Aperture(0), &[255u8, 0, 0, 255, 0, 255, 0, 255]);
        // A 2x1 I8 image: index 1 then index 0.
        mem.write(MemLoc::Aperture(1024), &[1u8, 0]);

        let errs = renderer.execute(
            &[
                RenderOp::TexPalette {
                    id: 1,
                    entries: 2,
                    data: Ref {
                        address: 0,
                        space: RefSpace::Aperture,
                        length: 8,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::I8,
                    width: 2,
                    height: 1,
                    row_bytes: 2,
                    data: Ref {
                        address: 1024,
                        space: RefSpace::Aperture,
                        length: 2,
                    },
                    namespace: Namespace::Private(0),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        let rgba = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 0, 0, 0, 2, 1)
            .unwrap();
        assert_eq!(
            &rgba[..4],
            [0, 255, 0, 255],
            "index 1 should be the palette's green"
        );
        assert_eq!(
            &rgba[4..8],
            [255, 0, 0, 255],
            "index 0 should be the palette's red"
        );
    }

    /// Unbinding a palette (`TEX_PALETTE` with `entries = 0`) must
    /// revert a *subsequent* `I8` upload to its plain intensity meaning
    /// -- `decode_wire_rgba8` consults the palette fresh on every
    /// upload, so this is a live switch, not a one-time choice baked in
    /// at `TEX_CREATE`.
    #[test]
    fn tex_palette_unbind_reverts_a_later_i8_upload_to_plain_intensity() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(0), &[0u8, 255, 0, 255]); // palette index 0 = green
        mem.write(MemLoc::Aperture(1024), &[0u8]); // one I8 texel: index/intensity 0

        let errs = renderer.execute(
            &[
                RenderOp::TexPalette {
                    id: 1,
                    entries: 1,
                    data: Ref {
                        address: 0,
                        space: RefSpace::Aperture,
                        length: 4,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::TexPalette {
                    id: 1,
                    entries: 0, // unbind
                    data: Ref {
                        address: 0,
                        space: RefSpace::Aperture,
                        length: 0,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::I8,
                    width: 1,
                    height: 1,
                    row_bytes: 1,
                    data: Ref {
                        address: 1024,
                        space: RefSpace::Aperture,
                        length: 1,
                    },
                    namespace: Namespace::Private(0),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let tex = renderer.textures.get(&(Namespace::Private(0), 1)).unwrap();
        let rgba = renderer
            .copy_texture_rect_to_cpu(&tex.texture, 0, 0, 0, 1, 1)
            .unwrap();
        assert_eq!(
            &rgba[..4],
            [0, 0, 0, 0],
            "intensity 0 is R=G=B=A=0, not the unbound palette's leftover green"
        );
    }

    /// `ALPHA_TEST` is independent of texturing -- GL still runs it
    /// against the vertex colour's own alpha when no texture is bound at
    /// all. This is a real combination (not merely a defensive guard):
    /// `build_pipeline`'s layout selection, `fragment_shader_source`'s
    /// `alpha_ref_decl`, and the per-draw bind-group construction all
    /// have to agree on using `bind_group_layout_alpha_only` for it, or
    /// `create_render_pipeline` panics with a binding/layout mismatch
    /// (the alpha-ref uniform the shader declares has nowhere to live).
    /// Draws two covering triangles with `GL_GREATER`/`alpha_ref = 0.5`:
    /// one above the reference (must land), one at or below it (must be
    /// discarded, leaving the clear colour).
    #[test]
    fn alpha_test_against_vertex_colour_alone_neither_panics_nor_mis_discards() {
        let draw_with_alpha = |alpha: f32| -> Option<[u8; 4]> {
            let mut renderer = match Renderer::new() {
                Ok(r) => r,
                Err(RenderError::NoAdapter) => {
                    eprintln!("skipping: no wgpu adapter available");
                    return None;
                }
                Err(e) => panic!("unexpected renderer error: {e}"),
            };
            let mut state = State::new(state::Limits::default());
            state.surface_define(
                1,
                Surface {
                    width: 16,
                    height: 16,
                    stride_bytes: 64,
                    format: WireSurfaceFormat::A8r8g8b8,
                    backing: state::Backing::Aperture(0),
                },
            );
            state.set_draw_surface(1);
            state.set_clear_color(0.0, 0.0, 0.0, 1.0);
            state.set_current_color(1.0, 1.0, 1.0, alpha);
            state.enable(state::Capability::AlphaTest);
            state.set_alpha_func(state::CompareFunc::Greater, 0.5);

            let tri = [(-16.0f32, -16.0f32), (-16.0, 48.0), (48.0, -16.0)];
            let mut verts = Vec::new();
            for (x, y) in tri {
                for w in [x, y, 0.5f32, 1.0f32] {
                    verts.extend_from_slice(&w.to_bits().to_be_bytes());
                }
            }
            let mut mem = TestMemory::new(65536);
            let errs = renderer.execute(
                &[
                    RenderOp::Clear {
                        mask: proto::CLEAR_MASK_COLOR,
                        state: state.clone(),
                    },
                    RenderOp::Draw {
                        prim: PrimitiveType::Triangles,
                        format: VertexFormat(0),
                        count: 3,
                        window_space: true,
                        vertices: DrawVertices::Inline(&verts),
                        state: state.clone(),
                    },
                ],
                &mut mem,
            );
            assert!(errs.is_empty(), "unexpected errors: {errs:?}");
            let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
            let (row, col) = (8usize, 8usize);
            let px = &pixels[(row * 16 + col) * 4..][..4];
            Some([px[0], px[1], px[2], px[3]])
        };

        let Some(above_ref) = draw_with_alpha(0.75) else {
            return; // no adapter
        };
        assert_eq!(
            above_ref,
            [255, 255, 255, 191], // alpha test discards/keeps; it never clamps alpha to 1.0
            "alpha 0.75 > ref 0.5 should pass GL_GREATER and land: {above_ref:?}"
        );

        let Some(below_ref) = draw_with_alpha(0.25) else {
            return; // no adapter
        };
        assert_eq!(
            below_ref,
            [0, 0, 0, 255],
            "alpha 0.25 <= ref 0.5 should fail GL_GREATER and stay the clear colour: {below_ref:?}"
        );
    }

    /// Draws a single fully-covering triangle at window-space `rhw` (so
    /// fog distance -- `1 / rhw` when the format carries no `FOGCOORD` --
    /// is under the caller's control) with `Capability::Fog` enabled, and
    /// returns the RGBA8 bytes at a pixel known to be inside it.
    fn draw_fogged_covering_triangle(
        rhw: f32,
        current_color: [f32; 4],
        set_fog_state: impl FnOnce(&mut State),
    ) -> Option<[u8; 4]> {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return None;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);
        let [r, g, b, a] = current_color;
        state.set_current_color(r, g, b, a);
        state.enable(state::Capability::Fog);
        set_fog_state(&mut state);

        let tri = [(-16.0f32, -16.0f32), (-16.0, 48.0), (48.0, -16.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            for w in [x, y, 0.5f32, rhw] {
                verts.extend_from_slice(&w.to_bits().to_be_bytes());
            }
        }
        let mut mem = TestMemory::new(65536);
        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format: VertexFormat(0),
                    count: 3,
                    window_space: true,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let px = &pixels[(8 * 16 + 8) * 4..][..4];
        Some([px[0], px[1], px[2], px[3]])
    }

    /// `FOG` must actually reach the fragment shader -- picks `rhw` so
    /// `1 / rhw` (the fog distance a `FOGCOORD`-less format derives, per
    /// the window-space rule) lands exactly on `fog_start` in one draw and
    /// exactly on `fog_end` in another, giving `LINEAR` fog factors of
    /// exactly `1.0` and `0.0` -- clean byte-exact endpoints with no
    /// rounding tolerance needed, unlike an arbitrary mid-fog distance.
    #[test]
    fn linear_fog_blends_toward_the_fog_colour_based_on_distance_from_1_over_rhw() {
        let sample = |rhw: f32| {
            draw_fogged_covering_triangle(rhw, [1.0, 1.0, 1.0, 1.0], |s| {
                s.set_fog_mode(FogMode::Linear);
                s.set_fog_params(0.0, 1.0, 5.0); // density unused by LINEAR
                s.set_fog_color(0.0, 0.0, 0.0, 1.0);
            })
        };

        let Some(at_start) = sample(1.0) else {
            return; // no adapter; distance = 1/1.0 = fog_start
        };
        assert_eq!(
            at_start,
            [255, 255, 255, 255],
            "at fog_start, colour should pass through completely unfogged: {at_start:?}"
        );

        let Some(at_end) = sample(0.2) else {
            return; // distance = 1/0.2 = fog_end
        };
        assert_eq!(
            at_end,
            [0, 0, 0, 255],
            "at fog_end, colour should be fully replaced by the fog colour: {at_end:?}"
        );
    }

    /// `FOGCOORD`, when the vertex format carries it, must override the
    /// `1 / rhw` default entirely -- an `rhw` that alone would land
    /// exactly on `fog_start` (no fog) still ends up fully fogged once an
    /// explicit per-vertex `FOGCOORD` names `fog_end` instead.
    #[test]
    fn an_explicit_fogcoord_overrides_the_rhw_derived_distance() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);
        state.enable(state::Capability::Fog);
        state.set_fog_mode(FogMode::Linear);
        state.set_fog_params(0.0, 1.0, 5.0);
        state.set_fog_color(0.0, 0.0, 0.0, 1.0);

        // rhw = 1.0 (distance would be fog_start, i.e. unfogged) but every
        // vertex carries an explicit FOGCOORD of fog_end instead.
        // POS(4) + COLOR(4) + FOGCOORD(1) per vertex.
        let tri = [(-16.0f32, -16.0f32), (-16.0, 48.0), (48.0, -16.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            for w in [x, y, 0.5f32, 1.0f32] {
                verts.extend_from_slice(&w.to_bits().to_be_bytes());
            }
            for c in [1.0f32, 1.0, 1.0, 1.0] {
                verts.extend_from_slice(&c.to_bits().to_be_bytes());
            }
            verts.extend_from_slice(&5.0f32.to_bits().to_be_bytes()); // FOGCOORD = fog_end
        }

        let mut mem = TestMemory::new(65536);
        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format: VertexFormat(VertexFormat::COLOR | VertexFormat::FOGCOORD),
                    count: 3,
                    window_space: true,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let px = &pixels[(8 * 16 + 8) * 4..][..4];
        assert_eq!(
            &px[..3],
            &[0, 0, 0],
            "an explicit FOGCOORD of fog_end should fully fog the pixel \
             even though 1/rhw alone would have meant no fog at all: {px:?}"
        );
    }

    // -- DRAW_INLINE (GL-space, CAP_TRANSFORM, position transform only) --

    /// Builds and executes a `RenderOp::Draw { window_space: false, .. }`
    /// against a fresh 16x16 surface cleared to black, drawing `verts`
    /// (already-encoded GL-space vertex bytes, `POS(4) + COLOR(4)`) as one
    /// `TRIANGLES` primitive, and returns the rendered RGBA8 pixels (or
    /// `None` if no adapter is available, the usual skip-cleanly path).
    fn draw_gl_space_triangle(
        format: VertexFormat,
        set_extra_state: impl FnOnce(&mut State),
        verts: &[u8],
    ) -> Option<Vec<u8>> {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return None;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);
        set_extra_state(&mut state);

        let mut mem = TestMemory::new(65536);
        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    window_space: false,
                    vertices: DrawVertices::Inline(verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        Some(pixels)
    }

    fn encode_gl_vertex(pos: [f32; 4], color: [f32; 4], out: &mut Vec<u8>) {
        for w in pos {
            out.extend_from_slice(&w.to_bits().to_be_bytes());
        }
        for c in color {
            out.extend_from_slice(&c.to_bits().to_be_bytes());
        }
    }

    /// [`encode_gl_vertex`], plus a `NORMAL` -- wire order is bit order
    /// (`COLOR` is bit 0, `NORMAL` is bit 1), so `color` still precedes
    /// `normal` here. Caller must pass a `format` that sets both bits,
    /// with `POS_COUNT` left `0` (4 words) to match `pos`'s unconditional
    /// 4-word encoding, e.g. `VertexFormat::COLOR | VertexFormat::NORMAL`.
    fn encode_gl_vertex_with_normal(
        pos: [f32; 4],
        color: [f32; 4],
        normal: [f32; 3],
        out: &mut Vec<u8>,
    ) {
        encode_gl_vertex(pos, color, out);
        for n in normal {
            out.extend_from_slice(&n.to_bits().to_be_bytes());
        }
    }

    /// Proves `DRAW_INLINE` transforms object-space positions by
    /// `modelview` *then* `projection` -- not the other order, and not
    /// both folded into one matrix -- by putting a rotation on the
    /// `MODELVIEW` stack and a translation on the (separate) `PROJECTION`
    /// stack. `ROTATE(90, 0, 0, 1)` and `TRANSLATE(1, 0, 0)` do not
    /// commute, so applying them in the wrong order sends the triangle
    /// somewhere else entirely, not just to a slightly different pixel --
    /// a test that folded both onto one stack (or used two commuting
    /// operations) would only re-check `state.rs`'s own within-stack
    /// `MULT_MATRIX` ordering (already covered by
    /// `mult_matrix_post_multiplies` there), not this module's
    /// modelview-before-projection composition.
    ///
    /// The triangle's object-space anchor `(0, 1, 0)` is chosen so the
    /// *correct* order (`eye = modelview.transform_point(obj)`, `clip =
    /// projection.transform_point(eye)`, i.e. `clip = TRANSLATE(ROTATE(obj))`)
    /// lands exactly on NDC `(0, 0)` -- the surface's centre pixel, `(8,
    /// 8)` on a 16x16 surface -- while the wrong order (`ROTATE(TRANSLATE(obj))`)
    /// lands near NDC `(-0.7, 0.7)` to `(-1.3, 1.0)`, nowhere near the
    /// centre. Radius `0.3` keeps the triangle comfortably larger than a
    /// pixel (a rotation and a translation are both isometries in `x`/
    /// `y`, so nothing here shrinks it), avoiding the subpixel-coverage
    /// ambiguity a scaled-down test triangle would risk.
    ///
    /// Verified per this session's practice: temporarily swapping the two
    /// `transform_point` calls in `op_draw_inline_gl` (applying
    /// `projection` before `modelview`) was confirmed to fail this
    /// assertion (the centre pixel stayed the clear colour) before this
    /// fix was restored.
    #[test]
    fn draw_inline_transforms_by_modelview_then_projection() {
        let anchor = (0.0f32, 1.0f32);
        let tri = [
            (anchor.0 - 0.3, anchor.1 - 0.3),
            (anchor.0 + 0.3, anchor.1 - 0.3),
            (anchor.0, anchor.1 + 0.3),
        ];
        let mut verts = Vec::new();
        for (x, y) in tri {
            encode_gl_vertex([x, y, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], &mut verts);
        }

        let Some(pixels) = draw_gl_space_triangle(
            VertexFormat(VertexFormat::COLOR),
            |s| {
                s.set_matrix_mode(MatrixMode::Modelview);
                s.rotate(90.0, 0.0, 0.0, 1.0);
                s.set_matrix_mode(MatrixMode::Projection);
                s.translate(1.0, 0.0, 0.0);
            },
            &verts,
        ) else {
            return; // no adapter
        };

        let center = &pixels[(8 * 16 + 8) * 4..][..4];
        assert_eq!(
            &center[..3],
            &[255, 255, 255],
            "the correctly-ordered modelview*projection transform should \
             land the triangle's centre on the surface's centre pixel: {center:?}"
        );
    }

    /// `VIEWPORT` (transform-tier-only, unlike `DRAW_INLINE_WIN` which
    /// ignores it per the spec) must be folded into the NDC mapping: a
    /// full-NDC-covering triangle (`(-1,-1)`, `(3,-1)`, `(-1,3)`, which
    /// over-covers `[-1, 1]^2` the same way `drawn_depth_at_center`'s
    /// window-space triangle over-covers its surface) restricted to
    /// `VIEWPORT(4, 4, 8, 8)` on a 16x16 surface should colour only that
    /// 8x8 sub-rectangle, leaving every pixel outside it at the clear
    /// colour.
    #[test]
    fn draw_inline_folds_viewport_into_the_full_surface_ndc_mapping() {
        let tri = [(-1.0f32, -1.0), (3.0, -1.0), (-1.0, 3.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            encode_gl_vertex([x, y, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], &mut verts);
        }

        let Some(pixels) = draw_gl_space_triangle(
            VertexFormat(VertexFormat::COLOR),
            |s| {
                s.set_viewport(4, 4, 8, 8);
            },
            &verts,
        ) else {
            return; // no adapter
        };

        // Inside the viewport: coloured white.
        let (row, col) = (8usize, 8usize);
        let inside = &pixels[(row * 16 + col) * 4..][..4];
        assert_eq!(
            &inside[..3],
            &[255, 255, 255],
            "(8, 8) is inside VIEWPORT(4, 4, 8, 8) and should be coloured: {inside:?}"
        );
        // Outside the viewport (top-left corner): still the clear colour.
        let (row, col) = (1usize, 1usize);
        let outside = &pixels[(row * 16 + col) * 4..][..4];
        assert_eq!(
            &outside[..3],
            &[0, 0, 0],
            "(1, 1) is outside VIEWPORT(4, 4, 8, 8) and must stay the clear colour: {outside:?}"
        );
    }

    /// `DEPTH_RANGE(near, far)` maps GL clip-space `z` (post-divide, `[-1,
    /// 1]`) onto `[near, far]`, per the spec's "OpenGL 1.1 ... including
    /// the `[-1, 1]` clip-space depth range mapped through `DEPTH_RANGE`".
    /// With identity modelview/projection, an object-space `z` of exactly
    /// `-1.0`/`1.0` *is* the post-divide clip `z` (`w = 1`), so the
    /// written device depth should land exactly on `near`/`far` -- clean
    /// endpoints, avoiding the float-rounding ambiguity a mid-range value
    /// would risk (the same reasoning `POLYGON_OFFSET`'s and the LINEAR
    /// fog test's endpoint choices followed this session).
    #[test]
    fn draw_inline_maps_depth_range_onto_near_and_far() {
        let sample = |z: f32| -> Option<u32> {
            let mut renderer = match Renderer::new() {
                Ok(r) => r,
                Err(RenderError::NoAdapter) => {
                    eprintln!("skipping: no wgpu adapter available");
                    return None;
                }
                Err(e) => panic!("unexpected renderer error: {e}"),
            };
            let mut state = State::new(state::Limits::default());
            state.surface_define(
                1,
                Surface {
                    width: 16,
                    height: 16,
                    stride_bytes: 64,
                    format: WireSurfaceFormat::A8r8g8b8,
                    backing: state::Backing::Aperture(0),
                },
            );
            state.set_draw_surface(1);
            state.set_clear_depth(0.0);
            state.set_depth_range(0.25, 0.75);

            let tri = [(-16.0f32, -16.0), (-16.0, 48.0), (48.0, -16.0)];
            let mut verts = Vec::new();
            for (x, y) in tri {
                encode_gl_vertex([x, y, z, 1.0], [1.0, 1.0, 1.0, 1.0], &mut verts);
            }

            let mut mem = TestMemory::new(65536);
            let errs = renderer.execute(
                &[
                    RenderOp::Clear {
                        mask: proto::CLEAR_MASK_DEPTH,
                        state: state.clone(),
                    },
                    RenderOp::Draw {
                        prim: PrimitiveType::Triangles,
                        format: VertexFormat(VertexFormat::COLOR),
                        count: 3,
                        window_space: false,
                        vertices: DrawVertices::Inline(&verts),
                        state: state.clone(),
                    },
                ],
                &mut mem,
            );
            assert!(errs.is_empty(), "unexpected errors: {errs:?}");

            let dest = Ref {
                address: 0,
                space: RefSpace::Aperture,
                length: 4,
            };
            let errs = renderer.execute(
                &[RenderOp::ReadPixels {
                    x: 8,
                    y: 8,
                    w: 1,
                    h: 1,
                    format: WireSurfaceFormat::Depth,
                    row_bytes: 4,
                    flags: 0,
                    dest,
                    state: state.clone(),
                }],
                &mut mem,
            );
            assert!(errs.is_empty(), "unexpected errors: {errs:?}");
            Some(u32::from_be_bytes(mem.aperture[0..4].try_into().unwrap()))
        };

        let Some(at_near) = sample(-1.0) else {
            return; // no adapter
        };
        let expected_near = (0.25f64 * u32::MAX as f64).round() as u32;
        assert!(
            (at_near as i64 - expected_near as i64).abs() <= 1,
            "object z = -1.0 should map to DEPTH_RANGE's near (0.25): expected ~{expected_near}, got {at_near}"
        );

        let Some(at_far) = sample(1.0) else {
            return; // no adapter
        };
        let expected_far = (0.75f64 * u32::MAX as f64).round() as u32;
        assert!(
            (at_far as i64 - expected_far as i64).abs() <= 1,
            "object z = 1.0 should map to DEPTH_RANGE's far (0.75): expected ~{expected_far}, got {at_far}"
        );
    }

    /// A vertex whose clip-space `w` is exactly `0.0` -- legal on the
    /// wire (an explicit `POS` `w` of `0.0`, or, under a real `FRUSTUM`/
    /// `PERSPECTIVE` projection, any object point with eye-space `z ==
    /// 0`) -- must not turn into a GPU-side `NaN`. `clip_pos.w` is what
    /// wgpu's own hardware perspective divide (`clip_pos.xyz /
    /// clip_pos.w`) uses to recover NDC; if the *raw* (unguarded)
    /// `clip[3]` is written there while `clip_pos.xyz` was built from a
    /// `safe_w`-divided NDC and then re-multiplied by that same raw,
    /// zero `clip_w`, the result is `clip_pos = [0, 0, z, 0]` and the
    /// GPU computes `0 / 0 = NaN` -- silently, with no `RenderError` at
    /// all, since nothing on the Rust side ever divides by the raw zero.
    ///
    /// This constructs the same over-sized covering triangle
    /// `drawn_depth_at_center`/`draw_inline_maps_depth_range_onto_near_and_far`
    /// use, but gives its third vertex an explicit `w = 0.0` (identity
    /// modelview/projection, so `clip == obj` exactly and this vertex's
    /// `clip[3]` really is `0.0`, not just close to it). With the fix
    /// (`safe_w` used consistently for every occurrence of `w` in
    /// `clip_pos`, including the last component), this vertex becomes an
    /// enormous but finite point in the same direction its `w = 1.0`
    /// self would have been, and the triangle -- built from two ordinary
    /// vertices plus this one -- still covers the surface's centre pixel.
    ///
    /// Verified per this session's practice: reverting the fix (using
    /// the raw `clip[3]`/`clip_w` for `clip_pos`'s `x`/`y`/`z`/`w`
    /// components, as the first version of this function did) was
    /// confirmed to fail this assertion (the centre pixel stayed the
    /// clear colour -- the degenerate `NaN` vertex collapses the
    /// triangle instead of rendering it) before the fix was restored.
    #[test]
    fn draw_inline_survives_a_zero_clip_w() {
        let mut verts = Vec::new();
        for (x, y) in [(-16.0f32, -16.0), (-16.0, 48.0)] {
            encode_gl_vertex([x, y, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], &mut verts);
        }
        // The third vertex: same direction as an ordinary covering
        // triangle's corner, but with an explicit w = 0.0.
        encode_gl_vertex([48.0, -16.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], &mut verts);

        let Some(pixels) =
            draw_gl_space_triangle(VertexFormat(VertexFormat::COLOR), |_| {}, &verts)
        else {
            return; // no adapter
        };

        let center = &pixels[(8 * 16 + 8) * 4..][..4];
        assert_eq!(
            &center[..3],
            &[255, 255, 255],
            "a vertex with clip w = 0.0 must not collapse the triangle to \
             nothing via a GPU-side NaN divide; centre pixel: {center:?}"
        );
    }

    /// `LIGHTING` must actually reach the rendered pixel, with a
    /// precisely predictable value: `LIGHT0`'s untouched defaults
    /// (direction `(0, 0, 1)`, diffuse/specular white, ambient black --
    /// `Lights::new`'s doc comment) against a `+Z`-facing covering
    /// triangle under an identity modelview (so eye space == object
    /// space, and the light's own default direction, never transformed
    /// by any `LIGHT POSITION` call, is already exactly the direction
    /// this test needs) gives `N . L == 1`, collapsing GL 1.1's lighting
    /// equation to `emission + ambient*model_ambient + diffuse*1*1 +
    /// specular*1*1`. With every other state at its default (material
    /// ambient `0.2`, diffuse `0.8`, specular `0`, `LIGHT_MODEL_AMBIENT`
    /// `0.2`), that's `0.0 + 0.2*0.2 + 0.8*1.0 + 0.0 = 0.84` per channel,
    /// alpha `1.0` (the material's own diffuse alpha, per GL -- not
    /// summed across lights). A renderer that decoded `LIGHT`/`MATERIAL`
    /// into `state` but never wired them into rendering would instead
    /// show the current colour (`CURRENT_COLOR`'s default white).
    #[test]
    fn lighting_produces_the_predicted_lit_colour() {
        let tri = [(-16.0f32, -16.0), (-16.0, 48.0), (48.0, -16.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            encode_gl_vertex_with_normal(
                [x, y, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0], // deliberately not white or black: COLOR_MATERIAL is off, so this must be ignored entirely
                [0.0, 0.0, 1.0],
                &mut verts,
            );
        }
        // POS_COUNT field 0 (unset): 4 words -- matches
        // `encode_gl_vertex_with_normal`'s unconditional 4-word `pos`.
        let format = VertexFormat(VertexFormat::COLOR | VertexFormat::NORMAL);

        let Some(pixels) = draw_gl_space_triangle(
            format,
            |s| {
                s.enable(state::Capability::Lighting);
                s.enable(state::Capability::Light(state::LightId::Light0));
            },
            &verts,
        ) else {
            return; // no adapter
        };

        let center = &pixels[(8 * 16 + 8) * 4..][..4];
        let expected = (0.84f32 * 255.0).round() as i16;
        for (i, &byte) in center.iter().take(3).enumerate() {
            assert!(
                (byte as i16 - expected).abs() <= 2,
                "channel {i} should be close to the predicted lit value {expected}: {center:?}"
            );
        }
        assert_eq!(
            center[3], 255,
            "alpha should be the material's own diffuse alpha: {center:?}"
        );
    }

    /// `LIGHT_MODEL_TWO_SIDE` is GL 1.1's own *per-vertex* rule (section
    /// 2.13.1), not a per-triangle facing test: a vertex whose (eye-space)
    /// normal points away from the eye direction uses the *back*
    /// material with the normal negated, not the front one. This
    /// triangle's normal is `(0, 0, -1)` (facing away from the `+Z`
    /// viewer) under an identity modelview, with the back material set
    /// to solid green and the front material left at its default
    /// (greyish) diffuse -- distinguishing which one actually got used,
    /// not just whether lighting happened at all.
    #[test]
    fn two_sided_lighting_uses_the_back_material_for_an_away_facing_normal() {
        let tri = [(-16.0f32, -16.0), (-16.0, 48.0), (48.0, -16.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            encode_gl_vertex_with_normal(
                [x, y, 0.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, -1.0],
                &mut verts,
            );
        }
        let format = VertexFormat(VertexFormat::COLOR | VertexFormat::NORMAL);

        let Some(pixels) = draw_gl_space_triangle(
            format,
            |s| {
                s.enable(state::Capability::Lighting);
                s.enable(state::Capability::Light(state::LightId::Light0));
                s.light_model.two_side = true;
                s.material_back.ambient = [0.0, 0.0, 0.0, 1.0];
                s.material_back.diffuse = [0.0, 1.0, 0.0, 1.0];
            },
            &verts,
        ) else {
            return; // no adapter
        };

        let center = &pixels[(8 * 16 + 8) * 4..][..4];
        assert_eq!(
            center,
            &[0, 255, 0, 255],
            "an away-facing normal under LIGHT_MODEL_TWO_SIDE should be lit with the back \
             material (solid green here), not the front one (its default greyish diffuse): {center:?}"
        );
    }

    /// `COLOR_MATERIAL` substitutes the incoming vertex colour for the
    /// tracked material component(s) -- `AMBIENT_AND_DIFFUSE` here, GL's
    /// own default mode -- in place of the static `MATERIAL` value, for
    /// every subsequent lit vertex, until disabled again.
    #[test]
    fn color_material_substitutes_the_vertex_colour_for_the_tracked_component() {
        let tri = [(-16.0f32, -16.0), (-16.0, 48.0), (48.0, -16.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            // Not material_front's default grey ambient/diffuse, and not
            // white/black either -- a value only COLOR_MATERIAL actually
            // reaching the lit colour could produce.
            encode_gl_vertex_with_normal(
                [x, y, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 1.0],
                &mut verts,
            );
        }
        let format = VertexFormat(VertexFormat::COLOR | VertexFormat::NORMAL);

        let Some(pixels) = draw_gl_space_triangle(
            format,
            |s| {
                s.enable(state::Capability::Lighting);
                s.enable(state::Capability::Light(state::LightId::Light0));
                s.enable(state::Capability::ColorMaterial);
                s.set_color_material(Face::FrontAndBack, ColorMaterialMode::AmbientAndDiffuse);
            },
            &verts,
        ) else {
            return; // no adapter
        };

        let center = &pixels[(8 * 16 + 8) * 4..][..4];
        // Global ambient and per-light ambient both use the (now blue)
        // material ambient, but are themselves black (LIGHT0's own
        // ambient is black by default, and the vertex colour's R/G
        // channels are 0) -- so only the diffuse term's blue channel
        // ends up non-zero: 1.0 (N.L) * 1.0 (vertex blue) * 1.0 (LIGHT0
        // diffuse) = 1.0, i.e. 255.
        assert_eq!(
            center,
            &[0, 0, 255, 255],
            "the lit colour's blue channel should come from the vertex colour via \
             COLOR_MATERIAL's AMBIENT_AND_DIFFUSE tracking, not the material's own default: {center:?}"
        );
    }

    /// `CLIP_PLANE0` must actually discard fragments on the wrong side
    /// of the plane, not just decode and store the equation. Plane
    /// `(1, 0, 0, 0)` -- `x >= 0` passes -- under the identity modelview
    /// `draw_gl_space_triangle` sets up (eye space == object space, so
    /// the plane's own object-space coefficients need no further
    /// transform to reason about here), against a white triangle
    /// covering the whole 16x16 surface: object-space `x = 0` lands
    /// exactly at pixel column 8 (the surface's horizontal midpoint,
    /// `to_gpu`'s viewport maths), so columns `0..8` (x < 0) must show
    /// the black `CLEAR` background and columns `8..16` (x >= 0) must
    /// show the triangle's white.
    #[test]
    fn clip_plane_discards_the_half_on_the_wrong_side_of_the_plane() {
        let tri = [(-16.0f32, -16.0), (-16.0, 48.0), (48.0, -16.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            encode_gl_vertex([x, y, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], &mut verts);
        }
        let format = VertexFormat(VertexFormat::COLOR);

        let Some(pixels) = draw_gl_space_triangle(
            format,
            |s| {
                s.set_clip_plane(state::ClipPlaneId::ClipPlane0, [1.0, 0.0, 0.0, 0.0]);
                s.enable(state::Capability::ClipPlane(state::ClipPlaneId::ClipPlane0));
            },
            &verts,
        ) else {
            return; // no adapter
        };

        for y in 0..16u32 {
            for x in 0..16u32 {
                let px = &pixels[((y * 16 + x) * 4) as usize..][..4];
                if x < 8 {
                    assert_eq!(
                        px,
                        [0, 0, 0, 255],
                        "({x}, {y}) is x<0: should be clipped to the background: {px:?}"
                    );
                } else {
                    assert_eq!(
                        px,
                        [255, 255, 255, 255],
                        "({x}, {y}) is x>=0: should pass the clip plane: {px:?}"
                    );
                }
            }
        }
    }

    /// User clip planes are an eye-space concept a window-space vertex
    /// -- already fully transformed, with no modelview/projection left
    /// to place it relative to a plane -- has no equivalent of
    /// (`PipelineKey::clip_planes`' doc comment). The same plane and
    /// scene as the test above, but driven through the window-space
    /// draw path (`RenderOp::Draw`'s `window_space: true`) instead of
    /// `draw_gl_space_triangle`'s GL-space one: every pixel must show
    /// the triangle's colour, including the left half a GL-space draw
    /// with the same plane would have clipped away.
    #[test]
    fn clip_plane_does_not_affect_a_window_space_draw() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);
        state.set_clip_plane(state::ClipPlaneId::ClipPlane0, [1.0, 0.0, 0.0, 0.0]);
        state.enable(state::Capability::ClipPlane(state::ClipPlaneId::ClipPlane0));

        // Window-space format: x, y, z, rhw (not an object-space
        // position at all), covering the whole 16x16 surface.
        let tri = [(-16.0f32, -16.0), (-16.0, 48.0), (48.0, -16.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            for w in [x, y, 0.5f32, 1.0f32] {
                verts.extend_from_slice(&w.to_bits().to_be_bytes());
            }
            for c in [1.0f32, 1.0, 1.0, 1.0] {
                verts.extend_from_slice(&c.to_bits().to_be_bytes());
            }
        }
        let format = VertexFormat(VertexFormat::COLOR);

        let mut mem = TestMemory::new(65536);
        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    window_space: true,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        for y in 0..16u32 {
            for x in 0..16u32 {
                let px = &pixels[((y * 16 + x) * 4) as usize..][..4];
                assert_eq!(
                    px,
                    [255, 255, 255, 255],
                    "({x}, {y}): a window-space draw must ignore CLIP_PLANE0 entirely: {px:?}"
                );
            }
        }
    }

    /// `parse_gl_vertices` must accept `NORMAL` (illegal only in a
    /// window-space draw, per `ring.rs`'s `check_window_space_format`),
    /// walk its three words so a following component lands at the right
    /// offset, and -- now that texgen needs it -- actually extract its
    /// value into [`GlVertex::normal`], rather than merely skipping it.
    #[test]
    fn parse_gl_vertices_extracts_normal() {
        let format = VertexFormat(
            (1 << VertexFormat::POS_COUNT_SHIFT) | VertexFormat::NORMAL | VertexFormat::COLOR,
        );
        let mut bytes = Vec::new();
        for w in [1.0f32, 2.0, 3.0] {
            // POS (3 words: POS_COUNT = 1)
            bytes.extend_from_slice(&w.to_bits().to_be_bytes());
        }
        // The wire's fixed component order is POS, then bit order (COLOR
        // is bit 0, NORMAL is bit 1), so COLOR precedes NORMAL here --
        // not the format table's row order, which merely lists bits.
        for w in [0.5f32, 0.25, 0.75, 1.0] {
            // COLOR
            bytes.extend_from_slice(&w.to_bits().to_be_bytes());
        }
        for w in [0.0f32, 1.0, 0.0] {
            // NORMAL -- deliberately NOT the current-value default
            // ([0, 0, 1]), so a bug that silently fell back to the
            // default instead of reading the bytes would be caught.
            bytes.extend_from_slice(&w.to_bits().to_be_bytes());
        }

        let verts = parse_gl_vertices(&bytes, format, 1, &current()).unwrap();
        assert_eq!(verts.len(), 1);
        assert_eq!(verts[0].pos, [1.0, 2.0, 3.0, 1.0]);
        assert_eq!(verts[0].color, [0.5, 0.25, 0.75, 1.0]);
        assert_eq!(verts[0].normal, [0.0, 1.0, 0.0]);
    }

    /// An omitted `NORMAL` takes [`state::CurrentVertex::normal`] (`CURRENT_NORMAL`'s
    /// "omitted component takes the current value" rule, same as every
    /// other optional component).
    #[test]
    fn parse_gl_vertices_normal_falls_back_to_current_normal() {
        let format = VertexFormat(1 << VertexFormat::POS_COUNT_SHIFT); // POS only
        let mut bytes = Vec::new();
        for w in [1.0f32, 2.0, 3.0] {
            bytes.extend_from_slice(&w.to_bits().to_be_bytes());
        }
        let mut cur = current();
        cur.normal = [0.5, 0.5, 0.5];

        let verts = parse_gl_vertices(&bytes, format, 1, &cur).unwrap();
        assert_eq!(verts[0].normal, [0.5, 0.5, 0.5]);
    }

    // -- TEXGEN / TEXGEN_PLANE (transform tier) ------------------------

    /// GL 1.1's normative `SPHERE_MAP` derivation (section 2.10.4): a
    /// normal pointing straight back at the eye, with the vertex directly
    /// in front of it along the same axis, reflects the view vector
    /// straight back out along `+z` -- the one case the formula's own
    /// geometry makes exact by inspection, landing precisely on the
    /// sphere map's own centre `(0.5, 0.5)` with no rounding.
    #[test]
    fn sphere_map_texgen_centre_case() {
        let (s, t) = sphere_map_texgen([0.0, 0.0, -1.0], [0.0, 0.0, 1.0]);
        assert_eq!((s, t), (0.5, 0.5));
    }

    /// A less trivial `SPHERE_MAP` case (both inputs already unit length,
    /// so `normalize3` is a no-op and the whole computation is exact in
    /// binary floating point): a `3-4-5`-derived unit normal
    /// `(0.36, 0.48, 0.8)` against the view vector `(0, 0, -1)` reflects
    /// to `r = (0.576, 0.768, 0.28)`, `m = 3.2` exactly, giving
    /// `s = 0.68`, `t = 0.74` -- values chosen so every intermediate
    /// division comes out to a terminating decimal, not just the final
    /// answer, avoiding any "did I get lucky on the last digit" doubt.
    #[test]
    fn sphere_map_texgen_off_centre_case() {
        let (s, t) = sphere_map_texgen([0.0, 0.0, -1.0], [0.36, 0.48, 0.8]);
        assert!((s - 0.68).abs() < 1e-6, "s = {s}");
        assert!((t - 0.74).abs() < 1e-6, "t = {t}");
    }

    /// `SPHERE_MAP` normalises its inputs internally -- scaling the eye
    /// position or the normal by an arbitrary positive factor must not
    /// change the result (both `u` and `n` are directions, not
    /// magnitudes).
    #[test]
    fn sphere_map_texgen_is_scale_invariant() {
        let base = sphere_map_texgen([0.0, 0.0, -1.0], [0.36, 0.48, 0.8]);
        let scaled = sphere_map_texgen([0.0, 0.0, -7.0], [1.8, 2.4, 4.0]);
        assert!((base.0 - scaled.0).abs() < 1e-6);
        assert!((base.1 - scaled.1).abs() < 1e-6);
    }

    /// `OBJECT_LINEAR`/`EYE_LINEAR` (the same `dot(pos, plane)` formula
    /// for both, just fed different position/plane pairs by the caller):
    /// a plane that only reads `x` reproduces `x`, and a plane that only
    /// reads `w` proves the fourth component genuinely participates in
    /// the dot product (a bug that only summed `x, y, z` would silently
    /// pass every other case here).
    #[test]
    fn linear_texgen_dot_product() {
        let pos = [3.0, 4.0, 5.0, 2.0];
        assert_eq!(linear_texgen(pos, [1.0, 0.0, 0.0, 0.0]), 3.0);
        assert_eq!(linear_texgen(pos, [0.0, 1.0, 0.0, 0.0]), 4.0);
        assert_eq!(linear_texgen(pos, [0.0, 0.0, 0.0, 1.0]), 2.0);
        assert_eq!(linear_texgen(pos, [1.0, 1.0, 1.0, 1.0]), 14.0);
    }

    /// Draws one `TRIANGLES` `DRAW_INLINE` (GL-space) on a fresh 16x16
    /// surface with identity `MODELVIEW`/`PROJECTION` (so eye space
    /// equals object space, and NDC equals eye `x, y` directly -- see the
    /// call sites' own comments for how the vertex coordinates were
    /// chosen), texture unit 0 bound to a `2x2` `RGBA8` texture, `REPLACE`
    /// env mode so the sampled texel is the output colour unchanged.
    /// Returns the RGBA8 pixel at `sample_col_row` (each call site picks
    /// its own, confirmed by direct computation to land inside its
    /// triangle with margin), or `None` with no adapter.
    fn draw_gl_space_texgen_triangle(
        set_extra_state: impl FnOnce(&mut State),
        verts_xy: [(f32, f32); 3],
        wire_texcoord0: (f32, f32),
        texels_2x2: [[u8; 4]; 4], // row0: (s<.5,t<.5), (s>=.5,t<.5); row1: (s<.5,t>=.5), (s>=.5,t>=.5)
        sample_col_row: (usize, usize),
    ) -> Option<[u8; 4]> {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return None;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);

        state.tex_create(1);
        state.tex_bind(0, 1);
        state.set_tex_env(0, state::TexEnvParam::Mode(TexEnvMode::Replace));
        state.enable(state::Capability::Texture2D);

        set_extra_state(&mut state);

        let mut mem = TestMemory::new(65536);
        let tex_addr = 0x1000u32;
        for (i, texel) in texels_2x2.iter().enumerate() {
            let at = tex_addr as usize + i * 4;
            mem.aperture[at..at + 4].copy_from_slice(texel);
        }

        let mut verts = Vec::new();
        for (x, y) in verts_xy {
            for w in [x, y, -1.0f32] {
                verts.extend_from_slice(&w.to_be_bytes());
            }
            for w in [wire_texcoord0.0, wire_texcoord0.1] {
                verts.extend_from_slice(&w.to_be_bytes());
            }
        }
        let format = VertexFormat((1 << VertexFormat::POS_COUNT_SHIFT) | VertexFormat::TEXCOORD0);

        let errs = renderer.execute(
            &[
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 2,
                    height: 2,
                    row_bytes: 8,
                    data: Ref {
                        address: tex_addr,
                        space: RefSpace::Aperture,
                        length: 16,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    window_space: false,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let (col, row) = sample_col_row;
        let at = (row * 16 + col) * 4;
        Some(pixels[at..at + 4].try_into().unwrap())
    }

    /// `SPHERE_MAP` texgen, enabled on both `S` and `T` for unit 0, must
    /// actually drive which texel a GL-space draw samples -- not just
    /// decode into unused state. Object-space vertices `(0.3, 0.9, -1)`,
    /// `(0.9, 0.3, -1)`, `(0.6, 0.8, -1)` under identity `MODELVIEW`/
    /// `PROJECTION` (eye space = object space) each generate `s, t > 0.5`
    /// with GL 1.1's default normal `(0, 0, 1)` (`CURRENT_NORMAL`'s
    /// default, no per-vertex `NORMAL` needed) against view direction
    /// `(x, y, -1)` -- confirmed by direct computation, `s, t >= 0.558`,
    /// clear of the `0.5` texel boundary. Interpolated `s`/`t` across the
    /// triangle is a convex combination of the three vertices' generated
    /// values, so every fragment stays on the same side of `0.5` the
    /// vertices are on -- the sample point `(12, 2)` (confirmed by
    /// barycentric computation to land inside, with margin, not on an
    /// edge) must be the `(s>=.5, t>=.5)` texel (blue) even though the
    /// vertex-supplied `TEXCOORD0` is a decoy.
    ///
    /// Verified per this session's practice: temporarily dropping the
    /// `+ 1.0` from `sphere_map_texgen`'s `m` (a one-character mutation
    /// of the normative formula) was confirmed to change the sampled
    /// pixel away from blue before restoring the fix.
    #[test]
    fn sphere_map_texgen_drives_texture_sampling() {
        let red = [255, 0, 0, 255];
        let green = [0, 255, 0, 255];
        let yellow = [255, 255, 0, 255];
        let blue = [0, 0, 255, 255];

        let Some(px) = draw_gl_space_texgen_triangle(
            |s| {
                s.enable(state::Capability::TextureGenS);
                s.enable(state::Capability::TextureGenT);
                s.set_texgen_mode(0, state::TexCoord::S, TexGenMode::SphereMap);
                s.set_texgen_mode(0, state::TexCoord::T, TexGenMode::SphereMap);
            },
            [(0.3, 0.9), (0.9, 0.3), (0.6, 0.8)],
            // Decoy wire TEXCOORD0: if texgen didn't override it, this
            // would sample (s<.5, t<.5) = red instead.
            (0.05, 0.05),
            [red, green, yellow, blue],
            (12, 2),
        ) else {
            return; // no adapter
        };
        assert_eq!(
            px, blue,
            "SPHERE_MAP-generated (s, t) should land in the (s>=.5, t>=.5) texel: {px:?}"
        );
    }

    /// `TEXTURE_GEN_S`/`TEXTURE_GEN_T` are independently enabled per the
    /// spec (`docs/internals/c3d.md`'s "Lighting, clipping and texgen":
    /// `TEXGEN` takes effect "when `TEXTURE_GEN_S`/`TEXTURE_GEN_T` is
    /// enabled", stated separately per coordinate) -- confirmed as the
    /// first client's own usage pattern (S and T enabled independently,
    /// per this project's own notes). Only `S` is enabled here
    /// (`OBJECT_LINEAR`, plane `(1, 0, 0, 0)`, i.e. generated `s =
    /// object-space x`); `T` must still come from the vertex's own
    /// `TEXCOORD0`. All three vertices share `x in {0.6, 0.6, 0.9}` (all
    /// `> 0.5`, so the generated `s` stays on the same side of the texel
    /// boundary everywhere in the triangle by the same convexity
    /// argument as the `SPHERE_MAP` test) and an identical wire `t =
    /// 0.75` (`>= 0.5`, and exactly constant since it is never
    /// generated), landing on the `(s>=.5, t>=.5)` texel (blue) at the
    /// same sample point. The wire `s = 0.05` is a decoy the generated
    /// value must override.
    ///
    /// Verified per this session's practice: temporarily swapping which
    /// of `gen_s0`/`gen_t0` gates which coordinate in `op_draw_inline_gl`
    /// (so `S` incorrectly took `T`'s enable and vice versa) was
    /// confirmed to change the sampled pixel away from blue (the swap
    /// leaves `S` ungenerated -- back to the `0.05` decoy -- while `T`
    /// gets wrongly generated) before restoring the fix.
    #[test]
    fn texgen_s_and_t_are_independently_enabled() {
        let red = [255, 0, 0, 255];
        let green = [0, 255, 0, 255];
        let yellow = [255, 255, 0, 255];
        let blue = [0, 0, 255, 255];

        let Some(px) = draw_gl_space_texgen_triangle(
            |s| {
                s.enable(state::Capability::TextureGenS);
                // TextureGenT deliberately left disabled.
                s.set_texgen_mode(0, state::TexCoord::S, TexGenMode::ObjectLinear);
                s.set_texgen_plane(
                    0,
                    state::TexCoord::S,
                    state::TexGenPlaneKind::ObjectPlane,
                    [1.0, 0.0, 0.0, 0.0],
                );
            },
            [(0.6, -0.3), (0.6, 0.3), (0.9, 0.0)],
            (0.05, 0.75), // decoy s, real (must-pass-through) t
            [red, green, yellow, blue],
            (13, 8),
        ) else {
            return; // no adapter
        };
        assert_eq!(
            px, blue,
            "S must be generated (overriding the 0.05 decoy) and T must stay the vertex's \
             own 0.75, landing on (s>=.5, t>=.5): {px:?}"
        );
    }

    /// `TEX_ENV(TEXCOORD_SPACE, TEXEL)` must actually rescale the
    /// vertex-supplied texcoord into the `0..1` range the sampler
    /// expects -- not just decode into unused per-unit state, the same
    /// gap lighting/clip-planes/the texture matrix each were before
    /// their own fix. Texel-space `(1.5, 1.5)` is the exact centre of
    /// texel `(1, 1)` in this `2x2` texture (each texel spans `1.0`
    /// texel unit), which normalises to `(0.75, 0.75)` -- landing
    /// unambiguously on the `(s>=.5, t>=.5)` texel (blue). Left
    /// unscaled (the pre-fix no-op), `1.5` read directly as a
    /// *normalised* coordinate wraps under `REPEAT` to exactly `0.5`,
    /// sitting right on the texel boundary -- not a reliable "blue"
    /// either way, so a wrong or missing scale doesn't coincidentally
    /// still pass.
    #[test]
    fn texcoord_space_texel_scales_wire_coordinates_into_the_normalised_range() {
        let red = [255, 0, 0, 255];
        let green = [0, 255, 0, 255];
        let yellow = [255, 255, 0, 255];
        let blue = [0, 0, 255, 255];

        let Some(px) = draw_gl_space_texgen_triangle(
            |s| {
                s.set_tex_env(
                    0,
                    state::TexEnvParam::CoordSpace(state::TexCoordSpace::Texel),
                );
            },
            [(0.6, -0.3), (0.6, 0.3), (0.9, 0.0)],
            (1.5, 1.5),
            [red, green, yellow, blue],
            (13, 8),
        ) else {
            return; // no adapter
        };
        assert_eq!(
            px, blue,
            "TEXCOORD_SPACE=TEXEL should scale (1.5, 1.5) texels to (0.75, 0.75), sampling blue: {px:?}"
        );
    }

    /// Regression check: `NORMALISED` (the default -- no `TEX_ENV`
    /// call at all) must sample exactly as it did before `TEXCOORD_
    /// SPACE` existed. Samples with the already-normalised `(0.75,
    /// 0.75)` directly -- the same point the `TEXEL` test above scales
    /// `(1.5, 1.5)` down to -- so both tests target the identical texel
    /// for an easy side-by-side comparison.
    #[test]
    fn texcoord_space_normalised_is_unaffected() {
        let red = [255, 0, 0, 255];
        let green = [0, 255, 0, 255];
        let yellow = [255, 255, 0, 255];
        let blue = [0, 0, 255, 255];

        let Some(px) = draw_gl_space_texgen_triangle(
            |_| {}, // NORMALISED is the default; nothing to set
            [(0.6, -0.3), (0.6, 0.3), (0.9, 0.0)],
            (0.75, 0.75),
            [red, green, yellow, blue],
            (13, 8),
        ) else {
            return; // no adapter
        };
        assert_eq!(
            px, blue,
            "default NORMALISED sampling must be unaffected by TEXCOORD_SPACE's addition: {px:?}"
        );
    }

    /// `TEXCOORD_SPACE` applies "in both tiers" per the spec -- unlike
    /// user clip planes (GL-space only, no modelview/projection left in
    /// a window-space vertex to clip against), there is no reason for
    /// texel-space texcoords to be fixed-function-GL-space-only: a
    /// window-space draw still samples a texture, and the spec states
    /// no exemption for it. Drives `DRAW_ARRAYS_WIN`-shaped input (a
    /// `RenderOp::Draw` with `window_space: true`) directly, rather
    /// than through [`draw_gl_space_texgen_triangle`] (GL-space only),
    /// with a big covering triangle in surface pixels and the same
    /// texel-space `(1.5, 1.5)` the GL-space test above uses.
    #[test]
    fn texcoord_space_texel_scales_window_space_coordinates_too() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let red = [255u8, 0, 0, 255];
        let green = [0u8, 255, 0, 255];
        let yellow = [255u8, 255, 0, 255];
        let blue = [0u8, 0, 255, 255];

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);
        state.tex_create(1);
        state.tex_bind(0, 1);
        state.set_tex_env(0, state::TexEnvParam::Mode(TexEnvMode::Replace));
        state.set_tex_env(
            0,
            state::TexEnvParam::CoordSpace(state::TexCoordSpace::Texel),
        );
        state.enable(state::Capability::Texture2D);

        let mut mem = TestMemory::new(65536);
        let tex_addr = 0x1000u32;
        let texels_2x2: [[u8; 4]; 4] = [red, green, yellow, blue];
        for (i, texel) in texels_2x2.iter().enumerate() {
            let at = tex_addr as usize + i * 4;
            mem.aperture[at..at + 4].copy_from_slice(texel);
        }

        // Covers the whole 16x16 surface: (x, y) in [0, 16] always has
        // x + y <= 32, the triangle's own hypotenuse.
        let tri = [(0.0f32, 0.0f32), (0.0, 32.0), (32.0, 0.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            for w in [x, y, 0.5f32, 1.0f32] {
                verts.extend_from_slice(&w.to_be_bytes());
            }
            for w in [1.5f32, 1.5f32] {
                verts.extend_from_slice(&w.to_be_bytes());
            }
        }
        let format = VertexFormat(VertexFormat::TEXCOORD0);

        let errs = renderer.execute(
            &[
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 2,
                    height: 2,
                    row_bytes: 8,
                    data: Ref {
                        address: tex_addr,
                        space: RefSpace::Aperture,
                        length: 16,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    window_space: true,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let at = (8 * 16 + 13) * 4;
        let px: [u8; 4] = pixels[at..at + 4].try_into().unwrap();
        assert_eq!(
            px, blue,
            "TEXCOORD_SPACE=TEXEL should scale window-space texcoords too: {px:?}"
        );
    }

    /// The unit-0 `GL_TEXTURE` matrix must actually transform the
    /// texcoords a GL-space draw samples with -- not just sit decoded in
    /// `state.rs`'s per-unit stacks (which it did, fully tracked but
    /// never applied, until the first client's driver made
    /// `glMatrixMode(GL_TEXTURE)` real in v27.2 and the gap became
    /// load-bearing). A constant wire `TEXCOORD0` of `(0.05, 0.75)`
    /// samples the `(s<.5, t>=.5)` texel untransformed; a texture-matrix
    /// `TRANSLATE(0.5, 0, 0)` must carry `s` to `0.55`, landing on
    /// `(s>=.5, t>=.5)` (blue) instead.
    ///
    /// Verified per this session's practice: temporarily reverting the
    /// `apply_texture_matrix` wiring in `op_draw_gl` (passing the
    /// texgen output straight through, the pre-fix behaviour) was
    /// confirmed to sample yellow instead of blue before restoring.
    #[test]
    fn the_texture_matrix_transforms_sampled_texcoords() {
        let red = [255, 0, 0, 255];
        let green = [0, 255, 0, 255];
        let yellow = [255, 255, 0, 255];
        let blue = [0, 0, 255, 255];

        let Some(px) = draw_gl_space_texgen_triangle(
            |s| {
                s.set_matrix_mode(MatrixMode::Texture);
                s.translate(0.5, 0.0, 0.0);
                s.set_matrix_mode(MatrixMode::Modelview);
            },
            [(0.6, -0.3), (0.6, 0.3), (0.9, 0.0)],
            (0.05, 0.75),
            [red, green, yellow, blue],
            (13, 8),
        ) else {
            return; // no adapter
        };
        assert_eq!(
            px, blue,
            "TRANSLATE(0.5) on the texture matrix should carry s = 0.05 to 0.55: {px:?}"
        );
    }

    /// GL 1.1's pipeline order: the texture matrix applies to the
    /// *texgen output*, not to the wire coordinate texgen then
    /// overwrites. `OBJECT_LINEAR` with plane `(0, 0, 0, 0.125)`
    /// generates a constant `s = 0.125` (position-independent: the plane
    /// dots only against `w = 1`); a texture-matrix `TRANSLATE(0.5)`
    /// applied AFTER texgen carries it to `0.625` (blue half). Applied
    /// in the wrong order -- or not at all -- texgen's own `0.125`
    /// (yellow half) is what samples; both failure modes land on the
    /// same wrong texel, so one assertion discriminates the order and
    /// the wiring at once.
    #[test]
    fn the_texture_matrix_applies_after_texgen_not_before() {
        let red = [255, 0, 0, 255];
        let green = [0, 255, 0, 255];
        let yellow = [255, 255, 0, 255];
        let blue = [0, 0, 255, 255];

        let Some(px) = draw_gl_space_texgen_triangle(
            |s| {
                s.enable(state::Capability::TextureGenS);
                s.set_texgen_mode(0, state::TexCoord::S, TexGenMode::ObjectLinear);
                s.set_texgen_plane(
                    0,
                    state::TexCoord::S,
                    state::TexGenPlaneKind::ObjectPlane,
                    [0.0, 0.0, 0.0, 0.125],
                );
                s.set_matrix_mode(MatrixMode::Texture);
                s.translate(0.5, 0.0, 0.0);
                s.set_matrix_mode(MatrixMode::Modelview);
            },
            [(0.6, -0.3), (0.6, 0.3), (0.9, 0.0)],
            (0.9, 0.75), // decoy s (texgen must override), pass-through t
            [red, green, yellow, blue],
            (13, 8),
        ) else {
            return; // no adapter
        };
        assert_eq!(
            px, blue,
            "texgen's s = 0.125 then TRANSLATE(0.5) should sample at 0.625: {px:?}"
        );
    }

    /// `QUERY` needs no GPU work at all -- `dispatch::Context` has
    /// already resolved the state into a `QueryResult`, so this checks
    /// only that `op_query` writes the right bytes, in the wire's
    /// big-endian convention, to the right place. A `Renderer` is still
    /// needed to call `execute` on (device creation itself may skip with
    /// no adapter, even though this op never touches it).
    #[test]
    fn a_query_writes_its_result_as_big_endian_f32s_to_the_dest_ref() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut mem = TestMemory::new(256);

        // A vec4-shaped result (as CURRENT_COLOR/VIEWPORT/etc. all are),
        // written to aperture offset 16 so a non-zero base offset is
        // exercised too.
        let result = QueryResult {
            values: [
                1.5, -2.25, 3.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            count: 4,
        };
        let dest = Ref {
            address: 16,
            space: RefSpace::Aperture,
            length: 16,
        };

        let errs = renderer.execute(&[RenderOp::Query { dest, result }], &mut mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let written = mem.aperture[16..32].to_vec();
        let expected: Vec<u8> = [1.5f32, -2.25, 3.0, 0.5]
            .iter()
            .flat_map(|f| f.to_be_bytes())
            .collect();
        assert_eq!(
            written, expected,
            "QUERY must write big-endian f32s, matching every other guest-visible value on this wire"
        );
    }

    /// A `count` shorter than 16 (a vec4/vec2 result, not a matrix) must
    /// write only that many floats -- nothing past the result's own
    /// length, so a small destination buffer is never over-run and a
    /// caller reading exactly `count` floats back sees nothing stray
    /// after them.
    #[test]
    fn a_query_writes_exactly_count_floats_not_the_full_16_word_buffer() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut mem = TestMemory::new(256);

        let result = QueryResult {
            values: [9.0; 16],
            count: 2, // e.g. CURRENT_TEXTURE_COORDS (s, t)
        };
        let dest = Ref {
            address: 0,
            space: RefSpace::Aperture,
            length: 8,
        };
        let errs = renderer.execute(&[RenderOp::Query { dest, result }], &mut mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        assert_eq!(mem.aperture[0..8].to_vec(), 9.0f32.to_be_bytes().repeat(2));
    }

    /// Culling is the one piece of window-space rasterisation whose
    /// orientation cannot be reasoned about safely: the vertex stage maps
    /// y-down window space to wgpu's y-up NDC, and wgpu's viewport
    /// transform maps NDC back to a y-down framebuffer, so the two flips
    /// cancel and a triangle's winding in framebuffer space -- which is
    /// where WebGPU decides facing -- is its winding in window space. A
    /// triangle wound counter-clockwise in the spec's y-down window space,
    /// with `FRONT_FACE` `CCW` and `CULL_FACE` `BACK`, must therefore
    /// survive. This renders it and asserts pixels actually arrived.
    #[test]
    fn a_front_facing_triangle_survives_back_face_culling() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        // Counter-clockwise with y pointing DOWN: (1,1) -> (1,15) -> (15,1)
        // sweeps anticlockwise on screen.
        let ccw = [(1.0f32, 1.0f32), (1.0, 15.0), (15.0, 1.0)];
        let cw = [(1.0f32, 1.0f32), (15.0, 1.0), (1.0, 15.0)];

        let covered = |renderer: &mut Renderer, tri: [(f32, f32); 3]| -> usize {
            let mut state = State::new(state::Limits::default());
            state.surface_define(
                1,
                Surface {
                    width: 16,
                    height: 16,
                    stride_bytes: 64,
                    format: WireSurfaceFormat::A8r8g8b8,
                    backing: state::Backing::Aperture(0),
                },
            );
            state.set_draw_surface(1);
            state.set_clear_color(0.0, 0.0, 0.0, 1.0);
            state.enable(state::Capability::CullFace);
            state.set_cull_face(Face::Back);
            state.set_front_face(FrontFace::Ccw);

            let mut verts = Vec::new();
            for (x, y) in tri {
                for w in [x, y, 0.5f32, 1.0f32] {
                    verts.extend_from_slice(&w.to_bits().to_be_bytes());
                }
            }
            let mut mem = TestMemory::new(65536);
            let errs = renderer.execute(
                &[
                    RenderOp::Clear {
                        mask: proto::CLEAR_MASK_COLOR | proto::CLEAR_MASK_DEPTH,
                        state: state.clone(),
                    },
                    RenderOp::Draw {
                        prim: PrimitiveType::Triangles,
                        format: VertexFormat(0),
                        count: 3,
                        window_space: true,
                        vertices: DrawVertices::Inline(&verts),
                        state: state.clone(),
                    },
                ],
                &mut mem,
            );
            assert!(errs.is_empty(), "unexpected errors: {errs:?}");
            let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
            pixels.chunks(4).filter(|px| px[..3] != [0, 0, 0]).count()
        };

        let front = covered(&mut renderer, ccw);
        let back = covered(&mut renderer, cw);
        assert!(
            front > 0,
            "a front-facing (CCW in y-down window space) triangle was culled"
        );
        assert_eq!(
            back, 0,
            "a back-facing (CW in y-down window space) triangle was drawn"
        );
    }

    /// `POLYGON_MODE::Line` must actually change rendered output: a large,
    /// fully-covering triangle rasterised in `Line` mode should leave
    /// interior pixels at the background colour that `Fill` mode would
    /// have covered. This is the one behaviour this whole change is
    /// about -- decode and state tracking already existed
    /// (`state::set_polygon_mode`); only `render.rs`'s pipeline
    /// construction was missing.
    #[test]
    fn polygon_mode_line_leaves_interior_pixels_unfilled_unlike_fill() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        if !renderer.polygon_mode_line_supported {
            eprintln!("skipping: adapter has no POLYGON_MODE_LINE support");
            return;
        }

        // A large triangle covering most of a 32x32 surface, wound CCW
        // in y-down window space (matches the culling test above).
        let tri = [(2.0f32, 2.0f32), (2.0, 30.0), (30.0, 2.0)];

        // Draws `tri` under `mode` and returns (lit-pixel count, the
        // pixel at (10, 10) -- well inside the triangle, away from every
        // edge, so it distinguishes Fill's interior fill from Line's bare
        // outline).
        let draw = |renderer: &mut Renderer, mode: state::PolygonMode| -> (usize, [u8; 4]) {
            let mut state = State::new(state::Limits::default());
            state.surface_define(
                1,
                Surface {
                    width: 32,
                    height: 32,
                    stride_bytes: 128,
                    format: WireSurfaceFormat::A8r8g8b8,
                    backing: state::Backing::Aperture(0),
                },
            );
            state.set_draw_surface(1);
            state.set_clear_color(0.0, 0.0, 0.0, 1.0);
            state.set_polygon_mode(Face::FrontAndBack, mode);

            let mut verts = Vec::new();
            for (x, y) in tri {
                for w in [x, y, 0.5f32, 1.0f32] {
                    verts.extend_from_slice(&w.to_bits().to_be_bytes());
                }
            }
            let mut mem = TestMemory::new(65536);
            let errs = renderer.execute(
                &[
                    RenderOp::Clear {
                        mask: proto::CLEAR_MASK_COLOR | proto::CLEAR_MASK_DEPTH,
                        state: state.clone(),
                    },
                    RenderOp::Draw {
                        prim: PrimitiveType::Triangles,
                        format: VertexFormat(0),
                        count: 3,
                        window_space: true,
                        vertices: DrawVertices::Inline(&verts),
                        state: state.clone(),
                    },
                ],
                &mut mem,
            );
            assert!(errs.is_empty(), "unexpected errors: {errs:?}");
            let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
            let lit = pixels.chunks(4).filter(|px| px[..3] != [0, 0, 0]).count();
            let idx = (10 * 32 + 10) * 4; // well inside the triangle
            let interior = [
                pixels[idx],
                pixels[idx + 1],
                pixels[idx + 2],
                pixels[idx + 3],
            ];
            (lit, interior)
        };

        let (fill_count, fill_interior) = draw(&mut renderer, PolygonMode::Fill);
        let (line_count, line_interior) = draw(&mut renderer, PolygonMode::Line);
        assert!(
            fill_count > line_count,
            "Line mode ({line_count} lit pixels) did not leave fewer lit \
             pixels than Fill ({fill_count}) -- POLYGON_MODE::Line is not \
             actually reaching the rasteriser"
        );
        assert!(
            line_count > 0,
            "Line mode drew nothing at all -- the previous assertion alone \
             would pass vacuously if the pipeline silently dropped the draw \
             instead of actually outlining the triangle"
        );
        assert_ne!(
            fill_interior[..3],
            [0, 0, 0],
            "Fill mode should have lit the triangle's interior"
        );
        assert_eq!(
            line_interior[..3],
            [0, 0, 0],
            "Line mode should have left the triangle's interior at the \
             background colour"
        );
    }

    /// GL applies `CullFace` to polygons only -- a `LINES` draw must land
    /// pixels even with `Face::FrontAndBack` enabled (which discards every
    /// triangle unconditionally). Before `op_draw_inline_win`'s own
    /// "cull == FrontAndBack -> nothing to draw" short-circuit was made
    /// topology-aware, it fired for every primitive type, silently
    /// dropping every line/point draw whenever a client legitimately left
    /// FrontAndBack culling enabled between polygon and line draws.
    #[test]
    fn cull_face_front_and_back_never_discards_a_line_draw() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);
        state.set_current_color(1.0, 1.0, 1.0, 1.0);
        state.enable(state::Capability::CullFace);
        state.set_cull_face(Face::FrontAndBack);

        // A horizontal line straight through the pixel this test samples
        // -- 8.5, not 8.0, to sit on row 8's pixel *center* rather than
        // the ambiguous boundary between rows 7 and 8.
        let line = [(2.0f32, 8.5f32), (14.0, 8.5)];
        let mut verts = Vec::new();
        for (x, y) in line {
            for w in [x, y, 0.5f32, 1.0f32] {
                verts.extend_from_slice(&w.to_bits().to_be_bytes());
            }
        }
        let mut mem = TestMemory::new(65536);
        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Lines,
                    format: VertexFormat(0),
                    count: 2,
                    window_space: true,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let px = &pixels[(8 * 16 + 8) * 4..][..4];
        assert_eq!(
            &px[..3],
            &[255, 255, 255],
            "the line should have lit this pixel regardless of FrontAndBack culling: {px:?}"
        );
    }

    /// Draws a single fully-covering opaque-red triangle over a cleared
    /// surface with `Blend` enabled, and returns the RGBA8 bytes at a
    /// pixel known to be inside it. Shared by the two `BLEND_FUNC_SEPARATE`/
    /// `BLEND_EQUATION` tests below, which only differ in the blend state
    /// they set before drawing.
    fn draw_blended_covering_triangle(
        clear_color: (f32, f32, f32, f32),
        current_color: (f32, f32, f32, f32),
        set_blend_state: impl FnOnce(&mut State),
    ) -> Option<[u8; 4]> {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return None;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        let (cr, cg, cb, ca) = clear_color;
        state.set_clear_color(cr, cg, cb, ca);
        let (vr, vg, vb, va) = current_color;
        state.set_current_color(vr, vg, vb, va);
        state.enable(state::Capability::Blend);
        set_blend_state(&mut state);

        // A large triangle fully covering the whole 16x16 surface.
        let tri = [(-16.0f32, -16.0f32), (-16.0, 48.0), (48.0, -16.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            for w in [x, y, 0.5f32, 1.0f32] {
                verts.extend_from_slice(&w.to_bits().to_be_bytes());
            }
        }
        let mut mem = TestMemory::new(65536);
        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format: VertexFormat(0),
                    count: 3,
                    window_space: true,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let px = &pixels[(8 * 16 + 8) * 4..][..4];
        Some([px[0], px[1], px[2], px[3]])
    }

    /// `BLEND_FUNC_SEPARATE` must apply its RGB factors to colour and its
    /// alpha factors to alpha independently -- not share one factor pair
    /// across both, which is what the pipeline did before this test
    /// existed. Colour uses (One, Zero) so it comes through unchanged from
    /// the fragment; alpha uses (Zero, One) so it comes through unchanged
    /// from the destination instead -- a shared-factor implementation
    /// would give alpha the fragment's value (1.0) rather than the
    /// destination's (0.4).
    #[test]
    fn blend_func_separate_applies_independent_rgb_and_alpha_factors() {
        let Some(px) =
            draw_blended_covering_triangle((0.0, 0.0, 0.0, 0.4), (1.0, 0.0, 0.0, 1.0), |s| {
                s.set_blend_func_separate(
                    BlendFactor::One,
                    BlendFactor::Zero,
                    BlendFactor::Zero,
                    BlendFactor::One,
                );
            })
        else {
            return; // no adapter
        };
        assert_eq!(
            &px[..3],
            &[255, 0, 0],
            "colour factors (One, Zero) should pass the fragment's RGB through unchanged: {px:?}"
        );
        assert!(
            (px[3] as i32 - 102).abs() <= 2,
            "alpha factors (Zero, One) should pass the destination's alpha (0.4 ~= 102) through, not the fragment's: {px:?}"
        );
    }

    /// `BLEND_EQUATION` must select the combine operation, not just the
    /// factors -- `FuncSubtract` with (One, One) computes `src - dst`
    /// rather than the default `FuncAdd`'s `src + dst`.
    #[test]
    fn blend_equation_selects_the_combine_operation() {
        let Some(px) = draw_blended_covering_triangle(
            (50.0 / 255.0, 0.0, 0.0, 1.0),
            (200.0 / 255.0, 0.0, 0.0, 1.0),
            |s| {
                s.set_blend_func_separate(
                    BlendFactor::One,
                    BlendFactor::One,
                    BlendFactor::One,
                    BlendFactor::One,
                );
                s.set_blend_equation(BlendEquation::FuncSubtract);
            },
        ) else {
            return; // no adapter
        };
        assert!(
            (px[0] as i32 - 150).abs() <= 2,
            "FuncSubtract with (One, One) should compute src(200) - dst(50) = 150: {px:?}"
        );
    }

    /// G10 (`GL_EXT_blend_minmax`): `BLEND_EQUATION` `MIN`/`MAX` with the
    /// GL *default* blend factors (`ONE, ZERO` -- deliberately NOT
    /// overridden here, unlike every other blend test in this file) must
    /// neither crash pipeline creation nor silently ignore the source
    /// colour. Real regression: `wgpu`'s own validator hard-rejects any
    /// `Min`/`Max` pipeline whose factors are not literally both `One`
    /// ("Blend factor must be `one` when using min/max blend
    /// operations"), confirmed the hard way via a real guest boot test
    /// (`g10test.c`) that panicked the renderer outright before
    /// `blend_component_for`'s factor substitution existed.
    #[test]
    fn blend_equation_max_with_default_factors_does_not_crash_and_computes_max() {
        let Some(px) = draw_blended_covering_triangle(
            (50.0 / 255.0, 0.0, 0.0, 1.0),
            (200.0 / 255.0, 0.0, 0.0, 1.0),
            |s| {
                s.set_blend_equation(BlendEquation::Max);
            },
        ) else {
            return; // no adapter
        };
        assert!(
            (px[0] as i32 - 200).abs() <= 2,
            "BLEND_EQUATION Max must compute max(src=200, dst=50) = 200, \
             and must not have crashed pipeline creation getting here: \
             {px:?}"
        );
    }

    /// Same regression, `CAP_PROGRAMMABLE`'s own independent pipeline-
    /// building call site -- the actual path `g10test.c` exercised when
    /// it first caught this (a programmable draw, not a fixed-function
    /// one). Two overlapping full-screen quads via `DRAW_ARRAYS_PROG`,
    /// `BLEND_EQUATION` `MIN`, default factors.
    #[test]
    fn programmable_draw_blend_equation_min_with_default_factors_does_not_crash() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_MIN_EXT: u32 = 0x8007;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"precision mediump float;\nuniform vec4 uColor;\nvoid main() { gl_FragColor = uColor; }\n";
        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,
            -1.0, -1.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2000u32;
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_SURFACE_DEFINE, &[1, 4, 4, 16, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[200.0 / 255.0, 0.0, 0.0, 1.0]),
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_ENABLE, &[0x0BE2]), // GL_BLEND
            cmd(proto::OP_BLEND_EQUATION, &[GL_MIN_EXT]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[1, verts_bytes.len() as u32, 0x88E4, a_verts, verts_bytes.len() as u32],
            ),
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[0, 4, 0x1406, 0, 0, 0, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            // UNIFORM's payload is `program, location, type, count,
            // values...` -- GL_FLOAT_VEC4 (0x8B52), count 1, then the
            // vec4's own 4 words as f32 bit patterns (cmd()'s plain u32
            // words and a float's `to_bits()` share the same wire
            // representation, so no separate float-payload helper is
            // needed here).
            cmd(
                proto::OP_UNIFORM,
                &[
                    1,
                    0,
                    0x8B52,
                    1,
                    (50.0f32 / 255.0).to_bits(),
                    0.0f32.to_bits(),
                    0.0f32.to_bits(),
                    1.0f32.to_bits(),
                ],
            ),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let px = &pixels[0..4];
        assert!(
            (px[0] as i32 - 50).abs() <= 2,
            "BLEND_EQUATION Min on a programmable draw must compute \
             min(src=50, dst=200) = 50, and must not have crashed \
             pipeline creation getting here: {px:?}"
        );
    }

    // -- DRAW_ARRAYS_WIN / DRAW_ELEMENTS_WIN: pixel-level ------------------

    /// `DRAW_ARRAYS_WIN` must read position and colour from their own
    /// independently-addressed arrays and actually rasterise the result --
    /// not just decode without error. An oversized triangle (far outside
    /// the surface on two sides) covers the whole 4x4 surface regardless
    /// of exact winding; the colour comes from a `COLOR` array living at a
    /// different aperture address than the position array.
    #[test]
    fn draw_arrays_win_paints_the_surface_from_independent_position_and_color_arrays() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 4,
                height: 4,
                stride_bytes: 16,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);

        // Position array at 0x0000: an oversized covering triangle,
        // tightly packed FLOAT x,y pairs.
        let mut aperture = vec![0u8; 4096];
        let mut at = 0usize;
        for (x, y) in [(-10.0f32, -10.0f32), (20.0, -10.0), (-10.0, 20.0)] {
            aperture[at..at + 4].copy_from_slice(&x.to_be_bytes());
            aperture[at + 4..at + 8].copy_from_slice(&y.to_be_bytes());
            at += 8;
        }
        // Colour array at 0x0800: green for every vertex, far from the
        // position array's own address.
        let color_base = 0x0800usize;
        at = color_base;
        for _ in 0..3 {
            for c in [0.0f32, 1.0, 0.0, 1.0] {
                aperture[at..at + 4].copy_from_slice(&c.to_be_bytes());
                at += 4;
            }
        }

        let mut descriptors = Vec::new();
        descriptors.extend_from_slice(&descriptor_bytes(GL_FLOAT, 0, 0, 8 * 3));
        descriptors.extend_from_slice(&descriptor_bytes(GL_FLOAT, 0, color_base as u32, 16 * 3));

        let format = VertexFormat((2 << VertexFormat::POS_COUNT_SHIFT) | VertexFormat::COLOR);
        let mut mem = TestMemory { aperture };
        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR | proto::CLEAR_MASK_DEPTH,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    window_space: true,
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    vertices: DrawVertices::Arrays(&descriptors),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        for px in pixels.chunks(4) {
            assert_eq!(
                px,
                [0, 255, 0, 255],
                "expected every pixel green: {pixels:?}"
            );
        }
    }

    /// `DRAW_ELEMENTS_WIN` must fetch vertices through the index buffer's
    /// indirection, not sequentially: the array holds four positions in
    /// array order `v0, v1, v2, v3`, but only indices `2, 0, 1` are drawn
    /// (`v3` is a decoy the correct implementation never touches). Reading
    /// the wrong slot -- e.g. an off-by-one in the index/array-offset
    /// arithmetic -- substitutes the decoy for one of the real vertices
    /// and shrinks the triangle enough to uncover the checked pixel, which
    /// is what this test's break-and-restore check (see the commit
    /// message) exercises.
    #[test]
    fn draw_elements_win_indexes_into_the_array_not_sequentially() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 4,
                height: 4,
                stride_bytes: 16,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);

        // v0, v1, v2: an oversized triangle covering the whole surface.
        // v3: the decoy -- a point that only reaches partway down the
        // surface, so substituting it for v2 leaves the bottom rows
        // uncovered.
        let positions = [
            (-10.0f32, -10.0f32),
            (20.0, -10.0),
            (-10.0, 20.0),
            (1.0, 1.0),
        ];
        let mut aperture = vec![0u8; 4096];
        let mut at = 0usize;
        for (x, y) in positions {
            aperture[at..at + 4].copy_from_slice(&x.to_be_bytes());
            aperture[at + 4..at + 8].copy_from_slice(&y.to_be_bytes());
            at += 8;
        }
        let index_base = 0x0800usize;
        at = index_base;
        for idx in [2u16, 0, 1] {
            aperture[at..at + 2].copy_from_slice(&idx.to_be_bytes());
            at += 2;
        }

        let descriptors = descriptor_bytes(GL_FLOAT, 0, 0, 8 * 4);
        let index_ref = Ref {
            address: index_base as u32,
            space: RefSpace::Aperture,
            length: 6,
        };
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT); // no COLOR: current (white)
        let mut mem = TestMemory { aperture };
        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR | proto::CLEAR_MASK_DEPTH,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    window_space: true,
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    vertices: DrawVertices::Elements {
                        index_type: GL_UNSIGNED_SHORT,
                        // Deliberately the spec's self-scan sentinel:
                        // never consulted by this milestone's direct
                        // per-index fetch (see this section's module doc
                        // comment).
                        min_index: 0xFFFF_FFFF,
                        max_index: 0xFFFF_FFFF,
                        index_ref,
                        descriptors: &descriptors,
                    },
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (w, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        // Bottom-left pixel (row 3, col 0): covered by the real triangle
        // (v2, v0, v1), NOT by the decoy-substituted one (v3, v0, v1).
        let row = 3usize;
        let col = 0usize;
        let idx = (row * w as usize + col) * 4;
        assert_eq!(
            &pixels[idx..idx + 4],
            &[255, 255, 255, 255],
            "bottom-left pixel should be covered by the indexed triangle: {pixels:?}"
        );
    }

    // -- DRAW_ARRAYS/DRAW_ELEMENTS (GL-space): pixel-level -------------

    /// `DRAW_ARRAYS` (GL-space) must run array-fetched vertices through
    /// the same full modelview*projection transform as `DRAW_INLINE`
    /// (GL-space) -- proven the same way
    /// `draw_inline_transforms_by_modelview_then_projection` proves it for
    /// the inline path: a rotation on `MODELVIEW` and a (non-commuting)
    /// translation on `PROJECTION`, with the triangle's object-space
    /// anchor chosen so only the correctly-ordered transform lands its
    /// centre on the surface's centre pixel.
    #[test]
    fn draw_arrays_gl_transforms_by_modelview_then_projection() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 16,
                height: 16,
                stride_bytes: 64,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);
        state.set_matrix_mode(MatrixMode::Modelview);
        state.rotate(90.0, 0.0, 0.0, 1.0);
        state.set_matrix_mode(MatrixMode::Projection);
        state.translate(1.0, 0.0, 0.0);

        // Object-space anchor (0, 1, 0), same as
        // `draw_inline_transforms_by_modelview_then_projection`: only the
        // correctly-ordered transform (modelview then projection) lands
        // this triangle's centre on the surface's centre pixel.
        let anchor = (0.0f32, 1.0f32);
        let tri = [
            (anchor.0 - 0.3, anchor.1 - 0.3),
            (anchor.0 + 0.3, anchor.1 - 0.3),
            (anchor.0, anchor.1 + 0.3),
        ];
        let mut aperture = vec![0u8; 4096];
        let mut at = 0usize;
        for (x, y) in tri {
            aperture[at..at + 4].copy_from_slice(&x.to_be_bytes());
            aperture[at + 4..at + 8].copy_from_slice(&y.to_be_bytes());
            at += 8;
        }
        let descriptors = descriptor_bytes(GL_FLOAT, 0, 0, 8 * 3);
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT); // no COLOR: current (white)
        let mut mem = TestMemory { aperture };

        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR | proto::CLEAR_MASK_DEPTH,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    window_space: false,
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    vertices: DrawVertices::Arrays(&descriptors),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let center = &pixels[(8 * 16 + 8) * 4..][..4];
        assert_eq!(
            &center[..3],
            &[255, 255, 255],
            "the correctly-ordered modelview*projection transform should \
             land the array-fetched triangle's centre on the surface's \
             centre pixel: {center:?}"
        );
    }

    /// `DRAW_ELEMENTS` (GL-space) must fetch vertices through the index
    /// buffer's indirection, not sequentially -- the GL-space mirror of
    /// `draw_elements_win_indexes_into_the_array_not_sequentially`: the
    /// array holds four object-space positions in array order `v0, v1, v2,
    /// v3`, but only indices `2, 0, 1` are drawn (`v3` is a decoy the
    /// correct implementation never touches). A wrong index/array-offset
    /// arithmetic substitutes the decoy for one of the real vertices and
    /// shrinks the triangle enough to uncover the checked pixel.
    #[test]
    fn draw_elements_gl_indexes_into_the_array_not_sequentially() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 4,
                height: 4,
                stride_bytes: 16,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);

        // v0, v1, v2: an oversized triangle covering the whole [-1, 1]^2
        // NDC square (identity modelview/projection, so object space ==
        // clip space here). v3: the decoy -- a point that only reaches
        // partway down the surface, so substituting it for v2 leaves the
        // bottom rows uncovered.
        let positions = [
            (-10.0f32, -10.0f32),
            (20.0, -10.0),
            (-10.0, 20.0),
            (1.0, 1.0),
        ];
        let mut aperture = vec![0u8; 4096];
        let mut at = 0usize;
        for (x, y) in positions {
            aperture[at..at + 4].copy_from_slice(&x.to_be_bytes());
            aperture[at + 4..at + 8].copy_from_slice(&y.to_be_bytes());
            at += 8;
        }
        let index_base = 0x0800usize;
        at = index_base;
        for idx in [2u16, 0, 1] {
            aperture[at..at + 2].copy_from_slice(&idx.to_be_bytes());
            at += 2;
        }

        let descriptors = descriptor_bytes(GL_FLOAT, 0, 0, 8 * 4);
        let index_ref = Ref {
            address: index_base as u32,
            space: RefSpace::Aperture,
            length: 6,
        };
        let format = VertexFormat(2 << VertexFormat::POS_COUNT_SHIFT); // no COLOR: current (white)
        let mut mem = TestMemory { aperture };
        let errs = renderer.execute(
            &[
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR | proto::CLEAR_MASK_DEPTH,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    window_space: false,
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    vertices: DrawVertices::Elements {
                        index_type: GL_UNSIGNED_SHORT,
                        // Deliberately the spec's self-scan sentinel:
                        // never consulted by this milestone's direct
                        // per-index fetch (see this section's module doc
                        // comment).
                        min_index: 0xFFFF_FFFF,
                        max_index: 0xFFFF_FFFF,
                        index_ref,
                        descriptors: &descriptors,
                    },
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (w, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        // Bottom-left pixel (row 3, col 0): covered by the real triangle
        // (v2, v0, v1), NOT by the decoy-substituted one (v3, v0, v1).
        let row = 3usize;
        let col = 0usize;
        let idx = (row * w as usize + col) * 4;
        assert_eq!(
            &pixels[idx..idx + 4],
            &[255, 255, 255, 255],
            "bottom-left pixel should be covered by the indexed triangle: {pixels:?}"
        );
    }

    // -- Two-unit multitexture: pixel-level ---------------------------

    /// Draws a single fully-covering opaque triangle over a black-cleared
    /// 4x4 surface with texture units 0 and 1 both bound, enabled and
    /// given their own `TEX_ENV` mode, and returns the RGBA8 bytes at a
    /// pixel known to be inside it. `tex1_texels` is `tex1_wh.0 *
    /// tex1_wh.1` `RGBA8` entries, row-major. Every vertex carries the
    /// *same* `texcoord0`/`texcoord1`, so the whole triangle samples one
    /// texel per unit (no interpolation to account for) -- shared by every
    /// two-unit multitexture pixel test below.
    #[allow(clippy::too_many_arguments)]
    fn draw_two_unit_textured_triangle(
        tex0_rgba: [u8; 4],
        tex0_env: TexEnvMode,
        tex1_wh: (u32, u32),
        tex1_texels: &[[u8; 4]],
        tex1_env: TexEnvMode,
        texcoord0: (f32, f32),
        texcoord1: (f32, f32),
    ) -> Option<[u8; 4]> {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return None;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 4,
                height: 4,
                stride_bytes: 16,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);

        state.tex_create(1);
        state.tex_create(2);
        state.tex_bind(0, 1);
        state.tex_bind(1, 2);
        state.set_tex_env(0, state::TexEnvParam::Mode(tex0_env));
        state.set_tex_env(1, state::TexEnvParam::Mode(tex1_env));
        state.set_active_unit(0);
        state.enable(state::Capability::Texture2D);
        state.set_active_unit(1);
        state.enable(state::Capability::Texture2D);
        state.set_active_unit(0);

        let mut mem = TestMemory::new(65536);
        let tex0_addr = 0x1000u32;
        mem.aperture[tex0_addr as usize..tex0_addr as usize + 4].copy_from_slice(&tex0_rgba);

        let tex1_addr = 0x2000u32;
        let (tw, th) = tex1_wh;
        assert_eq!(tex1_texels.len(), (tw * th) as usize, "test setup bug");
        for (i, texel) in tex1_texels.iter().enumerate() {
            let at = tex1_addr as usize + i * 4;
            mem.aperture[at..at + 4].copy_from_slice(texel);
        }

        // An oversized triangle fully covering the whole 4x4 surface,
        // POS_COUNT=1 (3 words: x, y, z; rhw defaults to 1.0), TEXCOORD0
        // and TEXCOORD1 both present and identical on every vertex.
        let tri = [(-4.0f32, -4.0f32), (-4.0, 12.0), (12.0, -4.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            for w in [x, y, 0.0f32] {
                verts.extend_from_slice(&w.to_be_bytes());
            }
            for w in [texcoord0.0, texcoord0.1, texcoord1.0, texcoord1.1] {
                verts.extend_from_slice(&w.to_be_bytes());
            }
        }
        let format = VertexFormat(
            (1 << VertexFormat::POS_COUNT_SHIFT)
                | VertexFormat::TEXCOORD0
                | VertexFormat::TEXCOORD1,
        );

        let errs = renderer.execute(
            &[
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 1,
                    height: 1,
                    row_bytes: 4,
                    data: Ref {
                        address: tex0_addr,
                        space: RefSpace::Aperture,
                        length: 4,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::TexImage {
                    id: 2,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: tw,
                    height: th,
                    row_bytes: tw * 4,
                    data: Ref {
                        address: tex1_addr,
                        space: RefSpace::Aperture,
                        length: tw * th * 4,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    window_space: true,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let px = &pixels[(2 * 4 + 2) * 4..][..4];
        Some([px[0], px[1], px[2], px[3]])
    }

    /// Unit 0 (`REPLACE`, solid opaque red) and unit 1 (`MODULATE`, solid
    /// 50%-grey) must combine as a true single-pass cascade: unit 1's
    /// texel multiplies unit 0's *result*, not the original vertex
    /// colour. Red is chosen as exactly `1.0` so unit 0's contribution to
    /// the red channel is a no-op multiplier -- the expected output is
    /// unit 1's grey value in the red channel and `0` everywhere else,
    /// byte-exact with no rounding tolerance needed.
    #[test]
    fn two_unit_multitexture_cascades_unit1_onto_unit0s_result() {
        let Some(px) = draw_two_unit_textured_triangle(
            [255, 0, 0, 255],
            TexEnvMode::Replace,
            (1, 1),
            &[[128, 128, 128, 255]],
            TexEnvMode::Modulate,
            (0.5, 0.5),
            (0.5, 0.5),
        ) else {
            return; // no adapter
        };
        assert_eq!(
            px,
            [128, 0, 0, 255],
            "unit 1's grey (128) should modulate unit 0's red (255 -> a no-op multiplier), \
             not the original vertex colour: {px:?}"
        );
    }

    /// Unit 1 must sample at its *own* `TEXCOORD1`, not unit 0's
    /// `TEXCOORD0` -- unit 0 is solid white under `REPLACE` (so its
    /// result is a pure pass-through, `1.0` in every channel, and
    /// `MODULATE`ing unit 1 onto it reproduces unit 1's texel exactly),
    /// unit 1 is a 2x1 `NEAREST`-sampled texture (red at u<0.5, green at
    /// u>=0.5). `texcoord0` is fixed at the *green* half (`u=0.75`) and
    /// `texcoord1` at the *red* half (`u=0.25`) -- a renderer that
    /// (bug) sampled unit 1 with `in.texcoord0` instead of `in.texcoord1`
    /// would read green, not red.
    #[test]
    fn two_unit_multitexture_unit1_samples_its_own_texcoord_not_unit0s() {
        let red = [255, 0, 0, 255];
        let green = [0, 255, 0, 255];
        let Some(px) = draw_two_unit_textured_triangle(
            [255, 255, 255, 255],
            TexEnvMode::Replace,
            (2, 1),
            &[red, green],
            TexEnvMode::Modulate,
            (0.75, 0.5), // unit 0's texcoord: irrelevant (unit 0 has no texcoord1-shaped texture)
            (0.25, 0.5), // unit 1's texcoord: left half (red)
        ) else {
            return; // no adapter
        };
        assert_eq!(
            px, red,
            "unit 1 must sample at its own texcoord1 (u=0.25, red), not unit 0's \
             texcoord0 (u=0.75, which would read green): {px:?}"
        );
    }

    /// The refactor that generalised `submit_draw`/`pipeline_key_from_state`
    /// to two units must leave the single-unit (unit 1 disabled) path
    /// byte-identical to before: same pipeline shape, same bind group,
    /// same output. Unit 1 is bound and enabled with a texture that WOULD
    /// change the result if sampled (opaque blue, `REPLACE`) but
    /// `TEXTURE_2D` is left disabled on unit 1, so it must never
    /// contribute.
    #[test]
    fn two_unit_multitexture_with_unit1_disabled_matches_the_single_unit_path() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 4,
                height: 4,
                stride_bytes: 16,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);

        state.tex_create(1);
        state.tex_create(2);
        state.tex_bind(0, 1);
        state.tex_bind(1, 2);
        state.set_tex_env(0, state::TexEnvParam::Mode(TexEnvMode::Replace));
        state.set_tex_env(1, state::TexEnvParam::Mode(TexEnvMode::Replace));
        // Unit 0 only: unit 1 stays disabled (TEXTURE_2D never enabled
        // for it), even though it has a real, bound, would-change-the-
        // result texture.
        state.set_active_unit(0);
        state.enable(state::Capability::Texture2D);

        let mut mem = TestMemory::new(65536);
        let tex0_addr = 0x1000u32;
        mem.aperture[tex0_addr as usize..tex0_addr as usize + 4].copy_from_slice(&[0, 255, 0, 255]); // solid green
        let tex1_addr = 0x2000u32;
        mem.aperture[tex1_addr as usize..tex1_addr as usize + 4].copy_from_slice(&[0, 0, 255, 255]); // solid blue -- must never show up

        let tri = [(-4.0f32, -4.0f32), (-4.0, 12.0), (12.0, -4.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            for w in [x, y, 0.0f32] {
                verts.extend_from_slice(&w.to_be_bytes());
            }
            for w in [0.5f32, 0.5, 0.5, 0.5] {
                verts.extend_from_slice(&w.to_be_bytes());
            }
        }
        let format = VertexFormat(
            (1 << VertexFormat::POS_COUNT_SHIFT)
                | VertexFormat::TEXCOORD0
                | VertexFormat::TEXCOORD1,
        );

        let errs = renderer.execute(
            &[
                RenderOp::TexImage {
                    id: 1,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 1,
                    height: 1,
                    row_bytes: 4,
                    data: Ref {
                        address: tex0_addr,
                        space: RefSpace::Aperture,
                        length: 4,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::TexImage {
                    id: 2,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 1,
                    height: 1,
                    row_bytes: 4,
                    data: Ref {
                        address: tex1_addr,
                        space: RefSpace::Aperture,
                        length: 4,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    window_space: true,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let px = &pixels[(2 * 4 + 2) * 4..][..4];
        assert_eq!(
            px,
            [0, 255, 0, 255],
            "unit 1 (blue) must not contribute while TEXTURE_2D is disabled for it -- \
             only unit 0's green REPLACE result should show: {px:?}"
        );
    }

    /// A guest may legally enable `TEXTURE_2D` on unit 1 while leaving
    /// unit 0 off entirely (`docs/internals/c3d.md`: `TEXTURE_2D` is a
    /// per-unit toggle with no rule coupling the units, matching GL
    /// 1.1/`ARB_multitexture`) -- this must still texture the draw, from
    /// unit 1's *own* texture and its *own* `texcoord1`, not silently
    /// render as plain vertex colour. Unit 0 is left entirely unbound
    /// (the default null texture); unit 1 is a 2x1 `NEAREST`-sampled
    /// `REPLACE` texture (red at `u<0.5`, green at `u>=0.5`).
    /// `texcoord0` is fixed at the *green* half (`u=0.75`) and
    /// `texcoord1` at the *red* half (`u=0.25`) -- a renderer that
    /// (bug) sourced the single-active-stage sample from `texcoord0`
    /// would read green, not red.
    #[test]
    fn two_unit_multitexture_unit1_only_samples_its_own_texture_and_texcoord() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        let mut state = State::new(state::Limits::default());
        state.surface_define(
            1,
            Surface {
                width: 4,
                height: 4,
                stride_bytes: 16,
                format: WireSurfaceFormat::A8r8g8b8,
                backing: state::Backing::Aperture(0),
            },
        );
        state.set_draw_surface(1);
        state.set_clear_color(0.0, 0.0, 0.0, 1.0);

        // Unit 0 is left entirely alone: never created, never bound,
        // never enabled. Unit 1 only.
        state.tex_create(2);
        state.tex_bind(1, 2);
        state.set_tex_env(1, state::TexEnvParam::Mode(TexEnvMode::Replace));
        state.set_active_unit(1);
        state.enable(state::Capability::Texture2D);

        let mut mem = TestMemory::new(65536);
        let tex1_addr = 0x2000u32;
        // Red at texel 0 (u<0.5), green at texel 1 (u>=0.5).
        mem.aperture[tex1_addr as usize..tex1_addr as usize + 4].copy_from_slice(&[255, 0, 0, 255]);
        mem.aperture[tex1_addr as usize + 4..tex1_addr as usize + 8]
            .copy_from_slice(&[0, 255, 0, 255]);

        let tri = [(-4.0f32, -4.0f32), (-4.0, 12.0), (12.0, -4.0)];
        let mut verts = Vec::new();
        for (x, y) in tri {
            for w in [x, y, 0.0f32] {
                verts.extend_from_slice(&w.to_be_bytes());
            }
            // texcoord0 = green half, texcoord1 = red half.
            for w in [0.75f32, 0.5, 0.25, 0.5] {
                verts.extend_from_slice(&w.to_be_bytes());
            }
        }
        let format = VertexFormat(
            (1 << VertexFormat::POS_COUNT_SHIFT)
                | VertexFormat::TEXCOORD0
                | VertexFormat::TEXCOORD1,
        );

        let errs = renderer.execute(
            &[
                RenderOp::TexImage {
                    id: 2,
                    level: 0,
                    format: TexFormat::Rgba8,
                    width: 2,
                    height: 1,
                    row_bytes: 8,
                    data: Ref {
                        address: tex1_addr,
                        space: RefSpace::Aperture,
                        length: 8,
                    },
                    namespace: Namespace::Private(0),
                },
                RenderOp::Clear {
                    mask: proto::CLEAR_MASK_COLOR,
                    state: state.clone(),
                },
                RenderOp::Draw {
                    prim: PrimitiveType::Triangles,
                    format,
                    count: 3,
                    window_space: true,
                    vertices: DrawVertices::Inline(&verts),
                    state: state.clone(),
                },
            ],
            &mut mem,
        );
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let px = &pixels[(2 * 4 + 2) * 4..][..4];
        assert_eq!(
            px,
            [255, 0, 0, 255],
            "unit 1 alone must texture the draw from its own texture, sampled at its own \
             texcoord1 (u=0.25, red) -- not unit 0's texcoord0 (u=0.75, green), and not \
             plain untextured vertex colour: {px:?}"
        );
    }

    // -- CAP_PROGRAMMABLE: programmable draw's pure helpers --------------

    #[test]
    fn component_byte_size_matches_each_types_wire_width() {
        assert_eq!(component_byte_size(VertexAttribType::Byte), 1);
        assert_eq!(component_byte_size(VertexAttribType::UnsignedByte), 1);
        assert_eq!(component_byte_size(VertexAttribType::Short), 2);
        assert_eq!(component_byte_size(VertexAttribType::UnsignedShort), 2);
        assert_eq!(component_byte_size(VertexAttribType::Float), 4);
    }

    #[test]
    fn vertex_attrib_wgpu_format_covers_float_at_every_size() {
        assert_eq!(
            vertex_attrib_wgpu_format(VertexAttribType::Float, 1, false),
            Some(wgpu::VertexFormat::Float32)
        );
        assert_eq!(
            vertex_attrib_wgpu_format(VertexAttribType::Float, 4, false),
            Some(wgpu::VertexFormat::Float32x4)
        );
    }

    #[test]
    fn vertex_attrib_wgpu_format_has_no_match_for_an_unrepresentable_combination() {
        // wgpu has no Unorm8x1/x3 -- a legal GLES2 VERTEX_ATTRIB_POINTER
        // combination this renderer can't map directly, by design (see
        // vertex_attrib_wgpu_format's doc comment).
        assert_eq!(
            vertex_attrib_wgpu_format(VertexAttribType::UnsignedByte, 1, true),
            None
        );
        assert_eq!(
            vertex_attrib_wgpu_format(VertexAttribType::UnsignedByte, 3, true),
            None
        );
    }

    #[test]
    fn vertex_shader_inputs_finds_the_vertex_stage_only() {
        let glsl::CompileResult::Ok(vs) = glsl::compile(
            "attribute vec4 position;\nattribute vec3 normal;\nvoid main() { gl_Position = position + vec4(normal, 0.0); }\n",
            naga::ShaderStage::Vertex,
        ) else {
            panic!("vertex shader failed to compile");
        };
        let inputs = vertex_shader_inputs_typed(&vs);
        assert_eq!(
            inputs,
            vec![
                ("position".to_string(), 0, GL_FLOAT_VEC4),
                ("normal".to_string(), 1, GL_FLOAT_VEC3),
            ]
        );

        let glsl::CompileResult::Ok(fs) = glsl::compile(
            "precision mediump float;\nvoid main() { gl_FragColor = vec4(1.0); }\n",
            naga::ShaderStage::Fragment,
        ) else {
            panic!("fragment shader failed to compile");
        };
        assert!(vertex_shader_inputs_typed(&fs).is_empty());
    }

    #[test]
    fn gl_type_byte_size_matches_naga_type_to_gl_enum_for_every_recognised_type() {
        // Every type naga_type_to_gl_enum can produce must have a byte
        // size -- draw_prog relies on this to zero-initialise every
        // active uniform at link time with no "unknown size" gap.
        for gl_type in [
            GL_FLOAT,
            GL_INT,
            GL_FLOAT_VEC2,
            GL_FLOAT_VEC3,
            GL_FLOAT_VEC4,
            GL_INT_VEC2,
            GL_INT_VEC3,
            GL_INT_VEC4,
            GL_FLOAT_MAT2,
            GL_FLOAT_MAT3,
            GL_FLOAT_MAT4,
        ] {
            assert!(gl_type_byte_size(gl_type).is_some(), "{gl_type:#x}");
        }
        assert_eq!(gl_type_byte_size(GL_FLOAT_VEC4), Some(16));
        assert_eq!(gl_type_byte_size(GL_FLOAT_MAT4), Some(64));
    }

    #[test]
    fn compute_uniform_interface_merges_a_shared_name_across_both_stages() {
        let glsl::CompileResult::Ok(vs) = glsl::compile(
            "uniform float scale;\nattribute vec4 position;\nvoid main() { gl_Position = position * scale; }\n",
            naga::ShaderStage::Vertex,
        ) else {
            panic!("vertex shader failed to compile");
        };
        let glsl::CompileResult::Ok(fs) = glsl::compile(
            "precision mediump float;\nuniform float scale;\nuniform vec4 tint;\nvoid main() { gl_FragColor = tint * scale; }\n",
            naga::ShaderStage::Fragment,
        ) else {
            panic!("fragment shader failed to compile");
        };
        let (entries, bindings) = compute_uniform_interface(&vs, &fs);
        assert_eq!(entries.len(), 2);
        assert_eq!(bindings.len(), 2);

        let scale = entries.iter().position(|e| e.name == "scale").unwrap();
        assert!(bindings[scale].vertex_binding.is_some());
        assert!(bindings[scale].fragment_binding.is_some());

        let tint = entries.iter().position(|e| e.name == "tint").unwrap();
        assert!(bindings[tint].vertex_binding.is_none());
        assert!(bindings[tint].fragment_binding.is_some());
        assert_eq!(entries[tint].gl_type, GL_FLOAT_VEC4);
    }

    /// A sampler *array* uniform (`uniform sampler2D tex[4];`) must still
    /// show up in the reflected interface as one `GL_SAMPLER_2D` entry --
    /// `module_samplers` has to unwrap naga's `Array`-typed global to
    /// find the underlying `Image` type, since an array compiles
    /// differently from a scalar sampler uniform (see `glsl.rs`'s
    /// `inject_uniform_bindings` doc comment). No GPU/`Renderer` needed:
    /// `compute_uniform_interface` is pure over the compiled `naga::
    /// Module`s.
    #[test]
    fn compute_uniform_interface_reflects_a_sampler_array_uniform() {
        let glsl::CompileResult::Ok(vs) = glsl::compile(
            "attribute vec4 position;\nvoid main() { gl_Position = position; }\n",
            naga::ShaderStage::Vertex,
        ) else {
            panic!("vertex shader failed to compile");
        };
        let glsl::CompileResult::Ok(fs) = glsl::compile(
            "precision mediump float;\nuniform sampler2D tex[4];\nvarying vec2 uv;\nvoid main() { gl_FragColor = texture2D(tex[1], uv); }\n",
            naga::ShaderStage::Fragment,
        ) else {
            panic!("fragment shader failed to compile");
        };
        let (entries, bindings) = compute_uniform_interface(&vs, &fs);
        let tex = entries.iter().position(|e| e.name == "tex").unwrap();
        assert_eq!(entries[tex].gl_type, GL_SAMPLER_2D);
        assert!(bindings[tex].is_sampler);
        assert!(bindings[tex].fragment_binding.is_some());
        assert!(bindings[tex].fragment_sampler_binding.is_some());
    }

    /// End-to-end GPU validation that `draw_prog` actually samples each
    /// element of a `uniform sampler2D tex[2];` array from its own,
    /// independently-bound texture -- not two aliases of the same unit.
    /// `tex[0]` and `tex[1]` occupy consecutive `UNIFORM_SAMPLER`
    /// locations (0 and 1, the natural extension of the existing scalar
    /// opcode semantics -- no wire-protocol change), each pointed at a
    /// distinct solid-colour texture via a separate `OP_UNIFORM_SAMPLER`
    /// call. A full-screen quad interpolates a varying from -1 (left) to
    /// +1 (right); the fragment shader branches on that varying with a
    /// compile-time-constant array index in each arm (GLSL ES 1.00
    /// forbids a non-constant sampler-array index, but the branch
    /// condition itself may be dynamic), so the left half must render
    /// `tex[0]`'s colour and the right half `tex[1]`'s.
    #[test]
    fn draw_prog_samples_each_element_of_a_sampler_array_from_its_own_texture() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        if !renderer.texture_binding_array_supported {
            eprintln!("skipping: adapter lacks wgpu::Features::TEXTURE_BINDING_ARRAY");
            return;
        }

        const RGBA8: u32 = 0;
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;

        let vs_src = b"attribute vec4 position;\nvarying float side;\nvoid main() { gl_Position = position; side = position.x; }\n";
        let fs_src = b"precision mediump float;\nvarying float side;\nuniform sampler2D tex[2];\nvoid main() {\n  if (side < 0.0) {\n    gl_FragColor = texture2D(tex[0], vec2(0.5, 0.5));\n  } else {\n    gl_FragColor = texture2D(tex[1], vec2(0.5, 0.5));\n  }\n}\n";

        let tex_red = [255u8, 0, 0, 255].repeat(4 * 4);
        let tex_green = [0u8, 255, 0, 255].repeat(4 * 4);

        // A full-screen quad: two triangles spanning NDC [-1,1]x[-1,1].
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_tex_red = 0x2000u32;
        let a_tex_green = 0x2100u32;
        let a_verts = 0x2200u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_tex_red), &tex_red);
        mem.write(MemLoc::Aperture(a_tex_green), &tex_green);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        fn reference(address: u32, length: u32) -> [u32; 2] {
            [address, length] // space 0 (aperture)
        }

        let commands = [
            cmd(proto::OP_SURFACE_DEFINE, &[1, 64, 64, 256, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 0.0, 1.0]),
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_TEX_CREATE, &[1]),
            {
                let r = reference(a_tex_red, tex_red.len() as u32);
                cmd(proto::OP_TEX_IMAGE, &[1, 0, RGBA8, 4, 4, 16, r[0], r[1]])
            },
            cmd(proto::OP_TEX_CREATE, &[2]),
            {
                let r = reference(a_tex_green, tex_green.len() as u32);
                cmd(proto::OP_TEX_IMAGE, &[2, 0, RGBA8, 4, 4, 16, r[0], r[1]])
            },
            cmd(proto::OP_TEX_BIND, &[0, 1]),
            cmd(proto::OP_TEX_BIND, &[1, 2]),
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            {
                let r = reference(a_vs, vs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[1, r[0], r[1]])
            },
            {
                let r = reference(a_fs, fs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[2, r[0], r[1]])
            },
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            {
                let r = reference(a_verts, verts_bytes.len() as u32);
                cmd(
                    proto::OP_BUFFER_DATA,
                    &[1, verts_bytes.len() as u32, 0x88E4, r[0], r[1]],
                )
            },
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[0, 4, GL_FLOAT, 0, 0, 0, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            // tex[0] -> texture unit 0 (the red texture); tex[1] -> unit 1 (green).
            cmd(proto::OP_UNIFORM_SAMPLER, &[1, 0, 0]),
            cmd(proto::OP_UNIFORM_SAMPLER, &[1, 1, 1]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]), // GL_TRIANGLES
        ];
        let mut ring: Vec<u8> = commands.concat();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let mut out = Vec::new();
        ctx.submit(
            &ring,
            total,
            &super::super::ring::DeviceConfig::default(),
            &mut out,
        );
        assert_eq!(ctx.error_code, 0, "unexpected protocol error");
        assert_eq!(
            ctx.state.gl_error(),
            state::GL_NO_ERROR,
            "unexpected GL error"
        );
        let errs = renderer.execute(&out, &mut mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let left = &pixels[(32 * 64 + 8) * 4..][..4];
        assert_eq!(
            left,
            [255, 0, 0, 255],
            "left half should sample tex[0] (red): {left:?}"
        );
        let right = &pixels[(32 * 64 + 56) * 4..][..4];
        assert_eq!(
            right,
            [0, 255, 0, 255],
            "right half should sample tex[1] (green): {right:?}"
        );
    }

    /// Reads back a `PROGRAM_INTERFACE` result written at `addr` and
    /// returns the `location` of each requested uniform/attribute `name`,
    /// in the same order as `names` -- panics if any name is missing.
    /// Uniform/attribute locations are assigned by the compile pipeline,
    /// not specified by the wire protocol itself, so a test that needs a
    /// specific uniform's location must look it up this way rather than
    /// assume a declaration-order numbering.
    fn program_interface_locations(mem: &mut TestMemory, addr: u32, names: &[&str]) -> [u32; 2] {
        let header = mem.read(MemLoc::Aperture(addr), 8).unwrap().to_vec();
        let attrib_count = u32::from_be_bytes(header[0..4].try_into().unwrap());
        let uniform_count = u32::from_be_bytes(header[4..8].try_into().unwrap());
        let total_entries = attrib_count + uniform_count;
        // Over-read a generous fixed window and parse until every entry
        // is consumed; 512 bytes comfortably covers this module's tiny
        // test interfaces.
        let buf = mem.read(MemLoc::Aperture(addr), 512).unwrap().to_vec();
        let mut found = [None; 2];
        let mut off = 8usize;
        for _ in 0..total_entries {
            let location = i32::from_be_bytes(buf[off..off + 4].try_into().unwrap()) as u32;
            let name_len = u32::from_be_bytes(buf[off + 12..off + 16].try_into().unwrap());
            let name =
                String::from_utf8_lossy(&buf[off + 16..off + 16 + name_len as usize]).to_string();
            for (i, want) in names.iter().enumerate() {
                if name == *want {
                    found[i] = Some(location);
                }
            }
            off += 16 + name_len as usize;
        }
        [
            found[0].unwrap_or_else(|| panic!("{:?} not found in program interface", names[0])),
            found[1].unwrap_or_else(|| panic!("{:?} not found in program interface", names[1])),
        ]
    }

    /// Creates a cube-map texture `id` whose six faces are each a single
    /// solid 2x2 colour, `LINEAR`-filtered (no mipmap min filter, so each
    /// 1-level face samples flatly). Shared by every cube-map GPU test
    /// below.
    fn cube_commands(
        mem: &mut TestMemory,
        id: u32,
        base_addr: u32,
        colors: [[u8; 4]; 6],
    ) -> Vec<Vec<u8>> {
        const RGBA8: u32 = 0;
        const GL_LINEAR: u32 = 0x2601;
        const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
        const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;

        let mut commands = vec![
            cmd(proto::OP_TEX_CREATE_CUBE, &[id]),
            cmd(proto::OP_TEX_PARAM, &[id, GL_TEXTURE_MIN_FILTER, GL_LINEAR]),
            cmd(proto::OP_TEX_PARAM, &[id, GL_TEXTURE_MAG_FILTER, GL_LINEAR]),
        ];
        for (face, color) in colors.iter().enumerate() {
            let pixels = color.repeat(4); // 2x2
            let addr = base_addr + face as u32 * 64;
            mem.write(MemLoc::Aperture(addr), &pixels);
            commands.push(cmd(
                proto::OP_TEX_IMAGE_FACE,
                &[
                    id,
                    face as u32,
                    0,
                    RGBA8,
                    2,
                    2,
                    8,
                    addr,
                    pixels.len() as u32,
                ],
            ));
        }
        commands
    }

    /// End-to-end GPU validation of cube-map sampling (`c3d-cmd-textures`'s
    /// "Cube-map completeness"/"Binding"): a `samplerCube` uniform
    /// samples each of the six independently-uploaded faces by GL's own
    /// face numbering and orientation, and sampling exactly on the edge
    /// between two faces (equal-magnitude major axes, `LINEAR` filter)
    /// blends across the seam rather than snapping to one face's pure
    /// colour -- `wgpu` is unconditionally seamless for a `Cube`-view
    /// texture, so this is the spec's mandatory seamless filtering
    /// falling out for free, not special-cased renderer logic.
    #[test]
    fn draw_prog_samples_cube_faces_and_blends_seamlessly_across_an_edge() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT_VEC3: u32 = 0x8B51;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"precision mediump float;\nuniform samplerCube cube;\nuniform vec3 dir;\nvoid main() { gl_FragColor = textureCube(cube, dir); }\n";

        // Face order: +X, -X, +Y, -Y, +Z, -Z.
        let red = [255, 0, 0, 255];
        let cyan = [0, 255, 255, 255];
        let green = [0, 255, 0, 255];
        let magenta = [255, 0, 255, 255];
        let blue = [0, 0, 255, 255];
        let yellow = [255, 255, 0, 255];
        let colors = [red, cyan, green, magenta, blue, yellow];

        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_cube = 0x2000u32; // 6 faces * 64 bytes = 384 bytes
        let a_verts = 0x2400u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        fn reference(address: u32, length: u32) -> [u32; 2] {
            [address, length]
        }

        let iface_addr = 0x5200u32;
        let link_commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            {
                let r = reference(a_vs, vs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[1, r[0], r[1]])
            },
            {
                let r = reference(a_fs, fs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[2, r[0], r[1]])
            },
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_PROGRAM_INTERFACE, &[1, iface_addr, 512]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
        ];
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &link_commands);
        // Uniform locations are assigned by the compile pipeline, not by
        // this test -- look them up by name via `PROGRAM_INTERFACE`
        // rather than assuming a declaration-order numbering that isn't
        // part of the spec's contract.
        let [cube_loc, dir_loc] =
            program_interface_locations(&mut mem, iface_addr, &["cube", "dir"]);

        let mut commands = vec![
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            {
                let r = reference(a_verts, verts_bytes.len() as u32);
                cmd(
                    proto::OP_BUFFER_DATA,
                    &[1, verts_bytes.len() as u32, 0x88E4, r[0], r[1]],
                )
            },
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_UNIFORM_SAMPLER, &[1, cube_loc, 0]),
        ];
        commands.extend(cube_commands(&mut mem, 1, a_cube, colors));
        commands.push(cmd(proto::OP_TEX_BIND, &[0, 1]));

        // One draw per test direction, each into its own tiny surface so
        // every direction's result is independently readable.
        let directions: [(u32, [f32; 3]); 7] = [
            (10, [1.0, 0.0, 0.0]),  // +X: red
            (11, [-1.0, 0.0, 0.0]), // -X: cyan
            (12, [0.0, 1.0, 0.0]),  // +Y: green
            (13, [0.0, -1.0, 0.0]), // -Y: magenta
            (14, [0.0, 0.0, 1.0]),  // +Z: blue
            (15, [0.0, 0.0, -1.0]), // -Z: yellow
            (16, [1.0, 1.0, 0.0]),  // seam: +X/+Y edge
        ];
        for (surf_id, dir) in directions {
            commands.push(cmd(
                proto::OP_SURFACE_DEFINE,
                &[surf_id, 2, 2, 8, A8R8G8B8, 0, 0],
            ));
            commands.push(cmd(proto::OP_SET_DRAW_SURFACE, &[surf_id]));
            commands.push(cmd(
                proto::OP_UNIFORM,
                &[
                    1,
                    dir_loc,
                    GL_FLOAT_VEC3,
                    1,
                    dir[0].to_bits(),
                    dir[1].to_bits(),
                    dir[2].to_bits(),
                ],
            ));
            commands.push(cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6])); // GL_TRIANGLES
        }

        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        for (i, &expected) in colors.iter().enumerate() {
            let surf_id = 10 + i as u32;
            let (_, _, pixels) = renderer.read_surface_rgba8(surf_id).unwrap();
            assert_eq!(
                &pixels[0..4],
                &expected[..],
                "face {i} direction should sample its own colour: {pixels:?}"
            );
        }

        let (_, _, seam_pixels) = renderer.read_surface_rgba8(16).unwrap();
        let seam = &seam_pixels[0..4];
        assert_ne!(
            seam,
            &red[..],
            "seam direction must not be the pure +X colour: {seam:?}"
        );
        assert_ne!(
            seam,
            &green[..],
            "seam direction must not be the pure +Y colour: {seam:?}"
        );
        assert!(
            seam[0] > 20 && seam[1] > 20,
            "seam direction should blend red and green across the +X/+Y edge, got {seam:?}"
        );
    }

    /// `TEX_GENERATE_MIPS` on a cube-map object generates each face's mip
    /// chain independently from that face's own level 0, with no
    /// cross-face filtering -- the generated level 1 of a solid-colour
    /// face must still be exactly that face's colour, not a blend with
    /// any neighbour.
    #[test]
    fn tex_generate_mips_on_a_cube_generates_each_face_independently() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let red = [255, 0, 0, 255];
        let cyan = [0, 255, 255, 255];
        let green = [0, 255, 0, 255];
        let magenta = [255, 0, 255, 255];
        let blue = [0, 0, 255, 255];
        let yellow = [255, 255, 0, 255];
        let colors = [red, cyan, green, magenta, blue, yellow];

        let mut mem = TestMemory::new(65536);
        let mut commands = cube_commands(&mut mem, 1, 0x1000, colors);
        commands.push(cmd(proto::OP_TEX_GENERATE_MIPS, &[1]));
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let tex = &renderer.textures[&(Namespace::Private(0), 1)];
        assert_eq!(
            tex.mip_level_count, 2,
            "a 2x2 base should generate exactly one more level (1x1)"
        );
        for (face, &expected) in colors.iter().enumerate() {
            let pixel = renderer
                .copy_texture_rect_to_cpu_face(&tex.texture, face as u32, 1, 0, 0, 1, 1, 4)
                .unwrap();
            assert_eq!(
                pixel, expected,
                "face {face}'s generated mip 1 must stay that face's own colour, not blend with a neighbour"
            );
        }
    }

    /// `FRAMEBUFFER_ATTACH_TEXTURE_FACE`: render-to-cube-face. Clearing a
    /// framebuffer whose colour attachment is one face of a cube-map
    /// texture writes only that face -- a different face read back
    /// afterwards is untouched (still its original upload, not the
    /// clear colour).
    #[test]
    fn framebuffer_attach_texture_face_renders_into_only_that_face() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let red = [255, 0, 0, 255];
        let cyan = [0, 255, 255, 255];
        let green = [0, 255, 0, 255];
        let magenta = [255, 0, 255, 255];
        let blue = [0, 0, 255, 255];
        let yellow = [255, 255, 0, 255];
        let colors = [red, cyan, green, magenta, blue, yellow];

        const A8R8G8B8: u32 = 5;
        let mut mem = TestMemory::new(65536);
        let mut commands = cube_commands(&mut mem, 1, 0x1000, colors);
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        // CLEAR's `E_NO_SURFACE` check is independent of the bound
        // framebuffer (`c3d-cmd-surfaces`'s "Interaction with the fixed-
        // function tier"): a draw surface must still be set even though
        // this CLEAR's actual pixels land on the bound framebuffer's
        // attachment, not this surface.
        commands.push(cmd(proto::OP_SURFACE_DEFINE, &[2, 2, 2, 8, A8R8G8B8, 0, 0]));
        commands.push(cmd(proto::OP_SET_DRAW_SURFACE, &[2]));
        commands.push(cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]));
        commands.push(cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 1]));
        // Render into face 2 (+Y), which was uploaded green.
        commands.push(cmd(
            proto::OP_FRAMEBUFFER_ATTACH_TEXTURE_FACE,
            &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1, 2, 0],
        ));
        commands.push(cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 0.0, 1.0])); // black
        commands.push(cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]));
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let tex = &renderer.textures[&(Namespace::Private(0), 1)];
        let face2 = renderer
            .copy_texture_rect_to_cpu_face(&tex.texture, 2, 0, 0, 0, 2, 2, 4)
            .unwrap();
        assert_eq!(
            &face2[0..4],
            &[0, 0, 0, 255],
            "face 2 should now be cleared to black: {face2:?}"
        );
        let face0 = renderer
            .copy_texture_rect_to_cpu_face(&tex.texture, 0, 0, 0, 0, 2, 2, 4)
            .unwrap();
        assert_eq!(
            &face0[0..4],
            &red[..],
            "face 0 must be untouched by a face-2 render target: {face0:?}"
        );
    }

    /// `READ_PIXELS`/`TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE` sourcing from a
    /// `FRAMEBUFFER_ATTACH_TEXTURE_FACE`-attached read framebuffer: the
    /// gap `resolve_read_source` used to refuse outright
    /// (`RenderError::Unimplemented`). Reads back two different,
    /// deliberately non-zero faces (2, +Y, green; 5, -Z, yellow) through
    /// all three paths -- a regression that silently dropped the array-
    /// layer origin back to `0` would read face 0 (red) for both and
    /// this would catch it, where reading the SAME face for both would
    /// not.
    #[test]
    fn read_pixels_and_tex_copy_source_from_a_cube_face_attached_read_framebuffer() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let red = [255, 0, 0, 255];
        let cyan = [0, 255, 255, 255];
        let green = [0, 255, 0, 255];
        let magenta = [255, 0, 255, 255];
        let blue = [0, 0, 255, 255];
        let yellow = [255, 255, 0, 255];
        let colors = [red, cyan, green, magenta, blue, yellow];

        const A8R8G8B8: u32 = 5;
        const RGBA8: u32 = 0;
        const READ_FRAMEBUFFER: u32 = 0x8CA8;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        let mut mem = TestMemory::new(65536);
        let mut commands = cube_commands(&mut mem, 1, 0x1000, colors);
        // A draw surface is still required (`E_NO_SURFACE` is checked
        // independently of the bound read framebuffer, same rule
        // `framebuffer_attach_texture_face_renders_into_only_that_face`
        // documents above), even though nothing here actually draws
        // into it.
        commands.push(cmd(proto::OP_SURFACE_DEFINE, &[2, 2, 2, 8, A8R8G8B8, 0, 0]));
        commands.push(cmd(proto::OP_SET_DRAW_SURFACE, &[2]));
        commands.push(cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]));
        commands.push(cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 1]));
        // Face 2 (+Y), uploaded green.
        commands.push(cmd(
            proto::OP_FRAMEBUFFER_ATTACH_TEXTURE_FACE,
            &[READ_FRAMEBUFFER, COLOR_ATTACHMENT0, 1, 2, 0],
        ));
        commands.push(cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT0]));

        let dest = 0x4000u32;
        commands.push(cmd(
            proto::OP_READ_PIXELS,
            &[0, 0, 1, 1, A8R8G8B8, 4, 0, dest, 4],
        ));
        // `TEX_COPY_IMAGE` never implicitly creates the destination
        // object (`State::define_tex_level_face` raises `GL_INVALID_
        // OPERATION` against an id with no object at all) -- unlike the
        // in-process `RenderOp::TexCopyImage` tests elsewhere in this
        // file, which call `Renderer::execute` directly and skip that
        // `State`-layer check entirely.
        commands.push(cmd(proto::OP_TEX_CREATE, &[3]));
        commands.push(cmd(
            proto::OP_TEX_COPY_IMAGE,
            &[3, 0, RGBA8, 0, 0, 2, 2],
        ));

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);
        assert_eq!(
            ctx.error_code, 0,
            "unexpected GL error after READ_PIXELS/TEX_COPY_IMAGE from face 2"
        );

        let got = mem.read(MemLoc::Aperture(dest), 4).unwrap().to_vec();
        let green_argb = encode_pixel(WireSurfaceFormat::A8r8g8b8, green).unwrap();
        assert_eq!(
            got, green_argb,
            "READ_PIXELS must read face 2 (green), not face 0 or the draw surface: {got:?}"
        );
        let tex3 = renderer.textures[&(Namespace::Private(0), 3)].texture.clone();
        let tex3_pixels = renderer.copy_texture_to_cpu(&tex3, 2, 2).unwrap();
        for (i, px) in tex3_pixels.chunks(4).enumerate() {
            assert_eq!(
                px, green,
                "TEX_COPY_IMAGE texel {i} must be face 2's green, not face 0's red: {px:?}"
            );
        }

        // Re-point the read framebuffer at a DIFFERENT, also non-zero
        // face (5, -Z, yellow), and overwrite texture 3 in place via
        // TEX_COPY_SUBIMAGE -- if the array-layer origin silently
        // reverted to 0 for this op specifically (the bug a copy-paste
        // of `op_tex_copy_image`'s fix could introduce), this would
        // still read face 2's green instead of face 5's yellow.
        let more_commands = vec![
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_TEXTURE_FACE,
                &[READ_FRAMEBUFFER, COLOR_ATTACHMENT0, 1, 5, 0],
            ),
            cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT0]),
            cmd(
                proto::OP_TEX_COPY_SUBIMAGE,
                &[3, 0, 0, 0, 0, 0, 2, 2],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &more_commands);
        assert_eq!(
            ctx.error_code, 0,
            "unexpected GL error after TEX_COPY_SUBIMAGE from face 5"
        );

        let tex3 = renderer.textures[&(Namespace::Private(0), 3)].texture.clone();
        let tex3_pixels = renderer.copy_texture_to_cpu(&tex3, 2, 2).unwrap();
        for (i, px) in tex3_pixels.chunks(4).enumerate() {
            assert_eq!(
                px, yellow,
                "TEX_COPY_SUBIMAGE texel {i} must be overwritten with face 5's yellow, not left as face 2's green: {px:?}"
            );
        }
    }

    /// A `samplerCube` uniform reading a unit bound to a *2D* texture is
    /// `GL_INVALID_OPERATION` and the draw has no effect
    /// (`c3d-cmd-textures`'s "Binding") -- the surface stays whatever
    /// `CLEAR` left it, not the colour a correctly-bound cube texture
    /// would have produced.
    #[test]
    fn draw_prog_sampling_a_sampler_cube_uniform_against_a_flat_texture_has_no_effect() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const RGBA8: u32 = 0;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT_VEC3: u32 = 0x8B51;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"precision mediump float;\nuniform samplerCube cube;\nuniform vec3 dir;\nvoid main() { gl_FragColor = textureCube(cube, dir); }\n";
        let flat_pixels = [0u8, 255, 255, 255].repeat(4); // 2x2 solid cyan -- would never legitimately appear
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_tex = 0x2000u32;
        let a_verts = 0x2100u32;
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_tex), &flat_pixels);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);
        fn reference(address: u32, length: u32) -> [u32; 2] {
            [address, length]
        }

        let iface_addr = 0x5200u32;
        let link_commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            {
                let r = reference(a_vs, vs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[1, r[0], r[1]])
            },
            {
                let r = reference(a_fs, fs_src.len() as u32);
                cmd(proto::OP_SHADER_SOURCE, &[2, r[0], r[1]])
            },
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_PROGRAM_INTERFACE, &[1, iface_addr, 512]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
        ];
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &link_commands);
        let [cube_loc, dir_loc] =
            program_interface_locations(&mut mem, iface_addr, &["cube", "dir"]);

        let commands = [
            cmd(proto::OP_SURFACE_DEFINE, &[1, 2, 2, 8, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 0.0, 1.0]),
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_TEX_CREATE, &[1]),
            {
                let r = reference(a_tex, flat_pixels.len() as u32);
                cmd(proto::OP_TEX_IMAGE, &[1, 0, RGBA8, 2, 2, 8, r[0], r[1]])
            },
            cmd(proto::OP_TEX_BIND, &[0, 1]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            {
                let r = reference(a_verts, verts_bytes.len() as u32);
                cmd(
                    proto::OP_BUFFER_DATA,
                    &[1, verts_bytes.len() as u32, 0x88E4, r[0], r[1]],
                )
            },
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_UNIFORM_SAMPLER, &[1, cube_loc, 0]),
            cmd(
                proto::OP_UNIFORM,
                &[1, dir_loc, GL_FLOAT_VEC3, 1, 1.0f32.to_bits(), 0u32, 0u32],
            ),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        assert_eq!(
            &pixels[0..4],
            &[0, 0, 0, 255],
            "a samplerCube/sampler2D kind mismatch must leave the clear colour untouched: {pixels:?}"
        );
    }

    /// `UNIFORM`/`UNIFORM_SAMPLER` with a `location` that doesn't belong
    /// to the named program's current interface is `GL_INVALID_OPERATION`
    /// (c3d.md's GL errors section), surfaced from `Renderer::execute` as
    /// `RenderError::GlError` for the caller (`board.rs`) to apply to the
    /// submitting context -- not a protocol error, and the value must not
    /// be stored (a later valid draw must not see it).
    #[test]
    fn uniform_with_a_location_outside_the_programs_interface_is_invalid_operation() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"precision mediump float;\nuniform float x;\nvoid main() { gl_FragColor = vec4(x, 0.0, 0.0, 1.0); }\n";
        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let mut mem = TestMemory::new(16384);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);

        let iface_addr = 0x3000u32;
        let link_commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_PROGRAM_INTERFACE, &[1, iface_addr, 512]),
        ];
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &link_commands);
        let [x_loc, _] = program_interface_locations(&mut mem, iface_addr, &["x", "position"]);
        let bad_loc = x_loc + 100; // nowhere near a real uniform/attribute location

        // Submitted directly (not via `submit_commands_ctx`, which asserts
        // `errs.is_empty()`) since this command's whole point is to
        // produce one.
        let commands: Vec<Vec<u8>> = vec![cmd(
            proto::OP_UNIFORM,
            &[1, bad_loc, GL_FLOAT, 1, 1.0f32.to_bits()],
        )];
        let mut ring: Vec<u8> = commands.concat();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0);
        ctx.ring_head = 0;
        let mut out = Vec::new();
        ctx.submit(
            &ring,
            total,
            &super::super::ring::DeviceConfig::default(),
            &mut out,
        );
        assert_eq!(
            ctx.error_code, 0,
            "a bad location is a GL error, not a protocol error"
        );
        let errs = renderer.execute(&out, &mut mem);
        assert!(
            matches!(
                errs.as_slice(),
                [RenderError::GlError(state::GlError::InvalidOperation)]
            ),
            "expected exactly one GL_INVALID_OPERATION, got: {errs:?}"
        );

        // The real location is unaffected and still accepted normally --
        // confirms the rejection is specific to the bad location, not a
        // side effect that broke the program generally.
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[cmd(
                proto::OP_UNIFORM,
                &[1, x_loc, GL_FLOAT, 1, 1.0f32.to_bits()],
            )],
        );
    }

    /// End-to-end MRT: a fragment shader writing `gl_FragData[0]`/`[1]`,
    /// `DRAW_BUFFERS` mapping both slots to two real (renderbuffer)
    /// colour attachments, and `READ_BUFFER`/`READ_PIXELS` reading each
    /// one back distinctly -- the full round trip `c3d.md`'s `DRAW_
    /// BUFFERS`/`READ_BUFFER` rows describe, exercising the pipeline's
    /// multi-target fragment state, the render pass's multi-attachment
    /// array, and the `READ_PIXELS` read-framebuffer-awareness fix all
    /// at once.
    #[test]
    fn draw_prog_writes_two_fragment_outputs_to_two_real_attachments_read_back_distinctly() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const BOTH_FRAMEBUFFER: u32 = 0x8D40;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const COLOR_ATTACHMENT1: u32 = 0x8CE1;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"void main() {\n    gl_FragData[0] = vec4(1.0, 0.0, 0.0, 1.0);\n    gl_FragData[1] = vec4(0.0, 0.0, 1.0, 1.0);\n}\n";
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0, //
            1.0, -1.0, 0.0, 1.0, //
            1.0, 1.0, 0.0, 1.0, //
            -1.0, 1.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2100u32;
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        let commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            // CLEAR's E_NO_SURFACE check is independent of the bound
            // framebuffer -- see `framebuffer_attach_texture_face_
            // renders_into_only_that_face`'s identical note.
            cmd(proto::OP_SURFACE_DEFINE, &[9, 2, 2, 8, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[9]),
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[BOTH_FRAMEBUFFER, 1]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[1, 2, 2, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1],
            ),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[2]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[2, 2, 2, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT1, 2],
            ),
            cmd(
                proto::OP_DRAW_BUFFERS,
                &[2, COLOR_ATTACHMENT0, COLOR_ATTACHMENT1],
            ),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_bytes.len() as u32,
                    0x88E4,
                    a_verts,
                    verts_bytes.len() as u32,
                ],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]),
        ];
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let dest0 = 0x4000u32;
        let dest1 = 0x4100u32;
        let readback = vec![
            cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT0]),
            cmd(
                proto::OP_READ_PIXELS,
                &[0, 0, 2, 2, A8R8G8B8, 8, 0, dest0, 32],
            ),
            cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT1]),
            cmd(
                proto::OP_READ_PIXELS,
                &[0, 0, 2, 2, A8R8G8B8, 8, 0, dest1, 32],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback);

        let red = mem.read(MemLoc::Aperture(dest0), 4).unwrap().to_vec();
        let blue = mem.read(MemLoc::Aperture(dest1), 4).unwrap().to_vec();
        assert_eq!(
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 0, 0, 255]).unwrap(),
            red.as_slice(),
            "COLOR_ATTACHMENT0 (gl_FragData[0]) should read back red: {red:?}"
        );
        assert_eq!(
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [0, 0, 255, 255]).unwrap(),
            blue.as_slice(),
            "COLOR_ATTACHMENT1 (gl_FragData[1]) should read back blue: {blue:?}"
        );
    }

    /// `c3d-cmd-programmable-draw`'s "Point size": a vertex shader
    /// assigning a huge value to `gl_PointSize` must still compile and
    /// link successfully (GLSL ES 1.00 requires the builtin to exist),
    /// and the resulting `POINTS` draw's rendered footprint must stay
    /// exactly one pixel -- this device's `ALIASED_POINT_SIZE_MIN`/`_MAX`
    /// both report `1.0`, so `gl_PointSize`'s value has no rasterization
    /// effect, a spec-legal degenerate case rather than a bug.
    #[test]
    fn a_huge_gl_point_size_still_renders_a_single_pixel_footprint() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_POINTS: u32 = 0;

        // 5x5 (odd) so NDC (0,0) maps unambiguously to one centre pixel.
        let vs_src = b"attribute vec4 position;\nvoid main() {\n    gl_Position = position;\n    gl_PointSize = 1000.0;\n}\n";
        let fs_src = b"void main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }\n";
        let verts: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2100u32;
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        let commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_SURFACE_DEFINE, &[1, 5, 5, 20, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 1.0, 1.0]), // blue background
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_bytes.len() as u32,
                    0x88E4,
                    a_verts,
                    verts_bytes.len() as u32,
                ],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[GL_POINTS, 0, 1]),
        ];
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let dest = 0x4000u32;
        let readback = vec![cmd(
            proto::OP_READ_PIXELS,
            &[0, 0, 5, 5, A8R8G8B8, 20, 0, dest, 100],
        )];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback);

        let pixels = mem.read(MemLoc::Aperture(dest), 100).unwrap().to_vec();
        let red = encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 0, 0, 255]).unwrap();
        let blue = encode_pixel(WireSurfaceFormat::A8r8g8b8, [0, 0, 255, 255]).unwrap();
        let red_count = pixels.chunks(4).filter(|p| *p == red.as_slice()).count();
        let blue_count = pixels.chunks(4).filter(|p| *p == blue.as_slice()).count();
        assert_eq!(
            red_count, 1,
            "gl_PointSize = 1000.0 must still touch exactly one pixel, found {red_count}: {pixels:?}"
        );
        assert_eq!(
            blue_count, 24,
            "every other pixel of the 5x5 surface must remain the untouched background"
        );
    }

    /// `c3d-cmd-programmable-draw`'s "Point size": `gl_PointCoord` reads
    /// a fixed `(0.5, 0.5)` on this device (`ALIASED_POINT_SIZE_MAX ==
    /// 1.0`) -- the centre of the one-pixel point, since there is no
    /// real sub-point extent to interpolate across.
    #[test]
    fn gl_point_coord_reads_a_fixed_half_half_on_this_device() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_POINTS: u32 = 0;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src =
            b"precision mediump float;\nvoid main() { gl_FragColor = vec4(gl_PointCoord, 0.0, 1.0); }\n";
        let verts: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2100u32;
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        let commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_SURFACE_DEFINE, &[1, 5, 5, 20, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 0.0, 1.0]),
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_bytes.len() as u32,
                    0x88E4,
                    a_verts,
                    verts_bytes.len() as u32,
                ],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[GL_POINTS, 0, 1]),
        ];
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let dest = 0x4000u32;
        let readback = vec![cmd(
            proto::OP_READ_PIXELS,
            &[2, 2, 1, 1, A8R8G8B8, 4, 0, dest, 4],
        )];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback);

        let pixel = mem.read(MemLoc::Aperture(dest), 4).unwrap().to_vec();
        // A8R8G8B8 byte order per `encode_pixel_packs_a8r8g8b8_in_the_
        // documented_byte_order`: [A, R, G, B] -- R and G should both be
        // a rounded 0.5 (127 or 128), B should be 0 (gl_PointCoord has no
        // third component), A should be 255.
        let (a, r, g, b) = (pixel[0], pixel[1], pixel[2], pixel[3]);
        assert_eq!(a, 255, "{pixel:?}");
        assert_eq!(b, 0, "{pixel:?}");
        assert!((120..=135).contains(&r), "R should be ~0.5*255: {pixel:?}");
        assert!((120..=135).contains(&g), "G should be ~0.5*255: {pixel:?}");
    }

    /// `PROGRAM_GET_BINARY` on a successfully linked program, followed by
    /// `PROGRAM_BINARY` loading that exact blob into a *different* program
    /// object, draws the same solid colour the original program would --
    /// proof the round trip actually skips recompiling GLSL (no shader
    /// source or shader objects are ever attached to the second program)
    /// rather than just not crashing.
    #[test]
    fn program_binary_round_trip_draws_identically_to_the_original_program() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"void main() { gl_FragColor = vec4(0.0, 1.0, 0.0, 1.0); }\n";
        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2100u32;
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let setup = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_SURFACE_DEFINE, &[9, 2, 2, 8, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[9]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_bytes.len() as u32,
                    0x88E4,
                    a_verts,
                    verts_bytes.len() as u32,
                ],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &setup);

        // PROGRAM_STATUS's binary_length must say exactly how big the
        // PROGRAM_GET_BINARY blob about to be fetched is.
        let status_dest = 0x3000u32;
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[cmd(proto::OP_PROGRAM_STATUS, &[1, status_dest, 512])],
        );
        let status_head = mem
            .read(MemLoc::Aperture(status_dest), 12)
            .unwrap()
            .to_vec();
        assert_eq!(
            u32::from_be_bytes(status_head[0..4].try_into().unwrap()),
            1,
            "program 1 should link successfully"
        );
        // `binary_length` now precedes the variable-length log (so it's
        // always at this fixed offset, regardless of log length) -- the
        // whole point of the reordering this field prefix-testability.
        let binary_length = u32::from_be_bytes(status_head[8..12].try_into().unwrap());
        assert!(
            binary_length > 0,
            "a linked program on a PROGRAM_BINARY_FORMAT-supporting device should have a nonzero binary_length"
        );

        let get_binary_dest = 0x4000u32;
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[cmd(
                proto::OP_PROGRAM_GET_BINARY,
                &[1, get_binary_dest, binary_length + 16],
            )],
        );
        let gb_head = mem
            .read(MemLoc::Aperture(get_binary_dest), 8)
            .unwrap()
            .to_vec();
        let format = u32::from_be_bytes(gb_head[0..4].try_into().unwrap());
        let length = u32::from_be_bytes(gb_head[4..8].try_into().unwrap());
        assert_eq!(
            length, binary_length,
            "PROGRAM_GET_BINARY's length should match PROGRAM_STATUS's binary_length"
        );
        let blob_addr = get_binary_dest + 8;

        // Load the blob into a *different* program object -- no shader
        // objects attached, no SHADER_SOURCE/SHADER_COMPILE at all -- and
        // draw with it instead.
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[
                cmd(proto::OP_PROGRAM_CREATE, &[2]),
                cmd(proto::OP_PROGRAM_BINARY, &[2, format, blob_addr, length]),
                cmd(proto::OP_USE_PROGRAM, &[2]),
                cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]),
            ],
        );

        let dest = 0x5000u32;
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[cmd(
                proto::OP_READ_PIXELS,
                &[0, 0, 2, 2, A8R8G8B8, 8, 0, dest, 32],
            )],
        );
        let pixel = mem.read(MemLoc::Aperture(dest), 4).unwrap().to_vec();
        assert_eq!(
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [0, 255, 0, 255]).unwrap(),
            pixel.as_slice(),
            "a program loaded via PROGRAM_BINARY should draw the same green the original program would: {pixel:?}"
        );
    }

    /// A `format` not equal to this device's `PROGRAM_BINARY_FORMAT` is
    /// not a protocol error: it fails exactly like a bad `PROGRAM_LINK`.
    #[test]
    fn program_binary_with_a_mismatched_format_fails_like_a_bad_link() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut mem = TestMemory::new(16384);
        let data_addr = 0x1000u32;
        mem.write(MemLoc::Aperture(data_addr), &[0xAAu8; 16]);
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let status_dest = 0x2000u32;
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[
                cmd(proto::OP_PROGRAM_CREATE, &[1]),
                cmd(proto::OP_PROGRAM_BINARY, &[1, 0xDEAD_BEEF, data_addr, 16]),
                cmd(proto::OP_PROGRAM_STATUS, &[1, status_dest, 256]),
            ],
        );
        let status = mem
            .read(MemLoc::Aperture(status_dest), 16)
            .unwrap()
            .to_vec();
        assert_eq!(
            u32::from_be_bytes(status[0..4].try_into().unwrap()),
            0,
            "a format mismatch should fail like a bad link, not succeed"
        );
        let log_length = u32::from_be_bytes(status[12..16].try_into().unwrap());
        assert!(
            log_length > 0,
            "a format mismatch should leave an explanatory info log"
        );
    }

    /// A blob whose `format` matches but whose content doesn't deserialize
    /// (here, simply truncated to a handful of zero bytes -- nowhere near
    /// enough to hold a real `ProgramBinaryBlob`) fails the same way a
    /// format mismatch does: `link_status` `0`, never a panic. Zero bytes
    /// specifically (rather than, say, `0xFF`) avoid bincode interpreting
    /// stray bytes as a huge `Vec`/collection length and attempting a
    /// giant allocation before it gets the chance to fail cleanly --
    /// deliberately the safest possible "garbage" input for this test.
    #[test]
    fn program_binary_with_a_truncated_blob_fails_gracefully_not_a_panic() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut mem = TestMemory::new(16384);
        let data_addr = 0x1000u32;
        mem.write(MemLoc::Aperture(data_addr), &[0u8; 4]);
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let status_dest = 0x2000u32;
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[
                cmd(proto::OP_PROGRAM_CREATE, &[1]),
                cmd(proto::OP_PROGRAM_BINARY, &[1, 0x4350_3031, data_addr, 4]),
                cmd(proto::OP_PROGRAM_STATUS, &[1, status_dest, 256]),
            ],
        );
        let status = mem.read(MemLoc::Aperture(status_dest), 4).unwrap().to_vec();
        assert_eq!(
            u32::from_be_bytes(status[0..4].try_into().unwrap()),
            0,
            "a format-matching but undeserializable blob should fail like a bad link, not succeed or panic"
        );
    }

    /// `PROGRAM_GET_BINARY` against a program that has never been linked
    /// (nor loaded via `PROGRAM_BINARY`) writes `format`/`length` both
    /// `0` -- not an error.
    #[test]
    fn program_get_binary_against_an_unlinked_program_reports_format_and_length_zero() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        let mut mem = TestMemory::new(16384);
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let dest = 0x2000u32;
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[
                cmd(proto::OP_PROGRAM_CREATE, &[1]),
                cmd(proto::OP_PROGRAM_GET_BINARY, &[1, dest, 64]),
            ],
        );
        let result = mem.read(MemLoc::Aperture(dest), 8).unwrap().to_vec();
        assert_eq!(
            u32::from_be_bytes(result[0..4].try_into().unwrap()),
            0,
            "format should be 0 for a never-linked program"
        );
        assert_eq!(
            u32::from_be_bytes(result[4..8].try_into().unwrap()),
            0,
            "length should be 0 for a never-linked program"
        );
    }

    /// `BLIT_FRAMEBUFFER` must **not** honour the scissor -- real GL
    /// doesn't either, since the destination rectangle itself already
    /// bounds the copy. A scissor rect covering only the destination's
    /// top-left pixel, with `GL_SCISSOR_TEST` enabled, must not stop the
    /// blit from writing the far corner too.
    #[test]
    fn blit_framebuffer_ignores_the_scissor() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const FRAMEBUFFER: u32 = 0x8D40;
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const READ_FRAMEBUFFER: u32 = 0x8CA8;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const NEAREST: u32 = 0;
        const GL_SCISSOR_TEST: u32 = 0x0C11;
        let mut mem = TestMemory::new(65536);
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());

        let commands = vec![
            // Source: a 4x4 red surface.
            cmd(proto::OP_SURFACE_DEFINE, &[1, 4, 4, 16, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[1.0, 0.0, 0.0, 1.0]),
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            // Destination: a 4x4 renderbuffer, cleared to black so an
            // un-blitted pixel is unambiguously distinguishable from red.
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[FRAMEBUFFER, 1]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[1, 4, 4, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1],
            ),
            cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 0.0, 1.0]),
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            // A scissor covering only the top-left pixel, enabled.
            cmd(proto::OP_SCISSOR, &[0, 0, 1, 1]),
            cmd(proto::OP_ENABLE, &[GL_SCISSOR_TEST]),
            // Read side: the red surface (default framebuffer).
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 0]),
            cmd(
                proto::OP_BLIT_FRAMEBUFFER,
                &[0, 0, 4, 4, 0, 0, 4, 4, proto::CLEAR_MASK_COLOR, NEAREST],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let dest = 0x4000u32;
        let readback = vec![
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 1]),
            cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT0]),
            cmd(
                proto::OP_READ_PIXELS,
                &[3, 3, 1, 1, A8R8G8B8, 4, 0, dest, 4],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback);

        let red = encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 0, 0, 255]).unwrap();
        let got = mem.read(MemLoc::Aperture(dest), 4).unwrap().to_vec();
        assert_eq!(
            got, red,
            "the far corner, outside the 1x1 scissor rect, must still be blitted -- BLIT_FRAMEBUFFER ignores the scissor: {got:?}"
        );
    }

    /// `BLIT_FRAMEBUFFER` resolving a multisample colour renderbuffer into
    /// the (non-multisample) default framebuffer: draws a red quad and a
    /// blue quad sharing a vertical edge that bisects pixel column 2 of a
    /// 4x4 multisample target, resolves, and checks that column's pixel
    /// is neither pure red nor pure blue -- real antialiasing from
    /// `wgpu`'s own hardware resolve, not a hand-rolled average. Columns
    /// 0 and 3, well away from the edge, must stay pure.
    #[test]
    fn blit_framebuffer_resolves_a_multisample_colour_target_with_a_genuinely_blended_edge() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const READ_FRAMEBUFFER: u32 = 0x8CA8;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const NEAREST: u32 = 0;

        let vs_src = b"attribute vec4 position;\nattribute vec4 color;\nvarying vec4 vColor;\nvoid main() { gl_Position = position; vColor = color; }\n";
        let fs_src = b"precision mediump float;\nvarying vec4 vColor;\nvoid main() { gl_FragColor = vColor; }\n";
        // The shared edge sits at NDC x = 0.25, i.e. pixel x = 2.5 of a
        // 4-wide target -- exactly bisecting pixel column 2, so a
        // multisample target's per-sample coverage differs on either
        // side of it within that one pixel.
        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            // Red quad: NDC x in [-1, 0.25].
            -1.0, -1.0, 0.0, 1.0,  1.0, 0.0, 0.0, 1.0,
             0.25, -1.0, 0.0, 1.0,  1.0, 0.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,  1.0, 0.0, 0.0, 1.0,
             0.25, -1.0, 0.0, 1.0,  1.0, 0.0, 0.0, 1.0,
             0.25,  1.0, 0.0, 1.0,  1.0, 0.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,  1.0, 0.0, 0.0, 1.0,
            // Blue quad: NDC x in [0.25, 1].
             0.25, -1.0, 0.0, 1.0,  0.0, 0.0, 1.0, 1.0,
             1.0, -1.0, 0.0, 1.0,  0.0, 0.0, 1.0, 1.0,
             0.25,  1.0, 0.0, 1.0,  0.0, 0.0, 1.0, 1.0,
             1.0, -1.0, 0.0, 1.0,  0.0, 0.0, 1.0, 1.0,
             1.0,  1.0, 0.0, 1.0,  0.0, 0.0, 1.0, 1.0,
             0.25,  1.0, 0.0, 1.0,  0.0, 0.0, 1.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2100u32;
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        let iface_addr = 0x5200u32;
        let link_commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_PROGRAM_INTERFACE, &[1, iface_addr, 512]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
        ];
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &link_commands);
        let [pos_loc, color_loc] =
            program_interface_locations(&mut mem, iface_addr, &["position", "color"]);

        let samples = ctx.state.limits().max_samples as u32;
        let commands = vec![
            cmd(proto::OP_SURFACE_DEFINE, &[9, 4, 4, 16, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[9]),
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 1]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
            cmd(
                proto::OP_RENDERBUFFER_STORAGE_COLOR_MULTISAMPLE,
                &[1, 4, 4, A8R8G8B8, samples],
            ),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1],
            ),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_bytes.len() as u32,
                    0x88E4,
                    a_verts,
                    verts_bytes.len() as u32,
                ],
            ),
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[pos_loc, 4, GL_FLOAT, 0, 32, 0, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[pos_loc, 1]),
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[color_loc, 4, GL_FLOAT, 0, 32, 16, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[color_loc, 1]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 12]), // GL_TRIANGLES
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 0]),
            cmd(
                proto::OP_BLIT_FRAMEBUFFER,
                &[0, 0, 4, 4, 0, 0, 4, 4, proto::CLEAR_MASK_COLOR, NEAREST],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let (w, h, pixels) = renderer.read_surface_rgba8(9).unwrap();
        assert_eq!((w, h), (4, 4));
        let row = 1usize; // any row; the split is uniform along y
        let px = |col: usize| &pixels[(row * 4 + col) * 4..(row * 4 + col) * 4 + 4];
        assert_eq!(
            px(0),
            [255, 0, 0, 255],
            "column 0 (well left of the edge) must be pure red: {:?}",
            px(0)
        );
        assert_eq!(
            px(3),
            [0, 0, 255, 255],
            "column 3 (well right of the edge) must be pure blue: {:?}",
            px(3)
        );
        let edge = px(2);
        assert!(
            edge != [255u8, 0, 0, 255] && edge != [0u8, 0, 255, 255],
            "column 2, straddling the edge, must be a genuine blend of red and blue, not either pure colour: {edge:?}"
        );
    }

    /// `BLIT_FRAMEBUFFER` scaling a non-multisample 2x2 source up to a
    /// 4x4 destination, and the equivalent flipped copy -- the CPU-
    /// round-trip path, the only one of the three colour-copy mechanisms
    /// that can change size or orientation.
    #[test]
    fn blit_framebuffer_scales_and_flips_a_non_multisample_colour_copy() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const FRAMEBUFFER: u32 = 0x8D40;
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const READ_FRAMEBUFFER: u32 = 0x8CA8;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const NEAREST: u32 = 0;
        let mut mem = TestMemory::new(65536);
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());

        // A 2x2 source: top-left red, top-right green, bottom-left blue,
        // bottom-right white -- four distinct quadrants let a scale and
        // a vertical flip both be checked unambiguously.
        let commands = vec![
            cmd(proto::OP_SURFACE_DEFINE, &[1, 2, 2, 8, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[FRAMEBUFFER, 1]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[1, 2, 2, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);
        // Four 1x1 SURFACE_UPLOAD-shaped TEX_SUBIMAGE-equivalent writes
        // aren't available for a renderbuffer directly, so build the 2x2
        // image via four CLEAR+SCISSOR passes instead -- simplest given
        // no upload opcode targets a renderbuffer.
        let px = |r: u8, g: u8, b: u8| [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0];
        let quadrant = |x: u32, y: u32, color: [f32; 4]| {
            vec![
                cmd(proto::OP_SCISSOR, &[x, y, 1, 1]),
                cmd(proto::OP_ENABLE, &[0x0C11]), // GL_SCISSOR_TEST
                cmd_f32(proto::OP_CLEAR_COLOR, &color),
                cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            ]
        };
        let mut fill_commands = vec![cmd(proto::OP_BIND_FRAMEBUFFER, &[FRAMEBUFFER, 1])];
        fill_commands.extend(quadrant(0, 0, px(255, 0, 0))); // (0,0) red
        fill_commands.extend(quadrant(1, 0, px(0, 255, 0))); // (1,0) green
        fill_commands.extend(quadrant(0, 1, px(0, 0, 255))); // (0,1) blue
        fill_commands.extend(quadrant(1, 1, px(255, 255, 255))); // (1,1) white
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &fill_commands);

        // Scale 2x2 -> 4x4 into a second framebuffer, nearest filter (an
        // exact 2x2 block replication, trivial to assert on).
        let dest_commands = vec![
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[2]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 2]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[2]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[2, 4, 4, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 2],
            ),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 1]),
            cmd(
                proto::OP_BLIT_FRAMEBUFFER,
                &[0, 0, 2, 2, 0, 0, 4, 4, proto::CLEAR_MASK_COLOR, NEAREST],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &dest_commands);

        let dest = 0x3000u32;
        let readback = vec![
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 2]),
            cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT0]),
            cmd(
                proto::OP_READ_PIXELS,
                &[0, 0, 4, 4, A8R8G8B8, 16, 0, dest, 64],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback);
        let scaled = mem.read(MemLoc::Aperture(dest), 64).unwrap().to_vec();
        let pixel_at =
            |x: usize, y: usize| -> &[u8] { &scaled[(y * 4 + x) * 4..(y * 4 + x) * 4 + 4] };
        assert_eq!(
            pixel_at(0, 0),
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 0, 0, 255]).unwrap()
        );
        assert_eq!(
            pixel_at(3, 0),
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [0, 255, 0, 255]).unwrap()
        );
        assert_eq!(
            pixel_at(0, 3),
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [0, 0, 255, 255]).unwrap()
        );
        assert_eq!(
            pixel_at(3, 3),
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 255, 255, 255]).unwrap()
        );

        // The flipped copy: a reversed source y-range (0,2 -> 0,0, i.e.
        // src y0=2,y1=0) must swap the top/bottom halves relative to the
        // unflipped case above -- check it against a *same-size* (2x2 ->
        // 2x2) destination so the result is exact, not resampled.
        let flip_commands = vec![
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[3]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 3]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[3]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[3, 2, 2, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 3],
            ),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 1]),
            // src y0=2 (bottom), y1=0 (top): reversed -- flips the y axis.
            cmd(
                proto::OP_BLIT_FRAMEBUFFER,
                &[0, 2, 2, 0, 0, 0, 2, 2, proto::CLEAR_MASK_COLOR, NEAREST],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &flip_commands);
        let dest2 = 0x3100u32;
        let readback2 = vec![
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 3]),
            cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT0]),
            cmd(
                proto::OP_READ_PIXELS,
                &[0, 0, 2, 2, A8R8G8B8, 8, 0, dest2, 16],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback2);
        let flipped = mem.read(MemLoc::Aperture(dest2), 16).unwrap().to_vec();
        let flipped_at =
            |x: usize, y: usize| -> &[u8] { &flipped[(y * 2 + x) * 4..(y * 2 + x) * 4 + 4] };
        // Source (0,0)=red is on top; after a y-flip it must land at the
        // bottom (0,1) of the destination, and source (0,1)=blue must
        // land at the top (0,0).
        assert_eq!(
            flipped_at(0, 0),
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [0, 0, 255, 255]).unwrap(),
            "y-flip must move the source bottom row (blue) to the destination's top"
        );
        assert_eq!(
            flipped_at(0, 1),
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 0, 0, 255]).unwrap(),
            "y-flip must move the source top row (red) to the destination's bottom"
        );
    }

    /// `BLIT_FRAMEBUFFER` into a TEXTURE-backed colour attachment (as
    /// opposed to every other blit test in this module, which targets a
    /// renderbuffer or the default surface). Regression test for a real
    /// gap found and fixed this session: `resolve_color_attachment_texture`
    /// (the helper `resolve_blit_color_destinations`/the colour-source
    /// lookup both go through) used to return
    /// `RenderError::Unimplemented("BLIT_FRAMEBUFFER to/from a
    /// texture-backed colour attachment")` for `FramebufferAttachment::
    /// Texture`/`TextureFace`, even though the ordinary draw path's
    /// equivalent lookup (`resolve_color_attachment`, right above in this
    /// file) already handled exactly the same attachment kind correctly.
    /// Nothing in the spec or this file's own blit validation singles out
    /// a texture destination -- `FRAMEBUFFER_ATTACH_TEXTURE`/
    /// `FRAMEBUFFER_ATTACH_RENDERBUFFER` are two ways to populate the same
    /// colour attachment point, and MSAA-resolve-into-a-sampled-texture
    /// (or a plain same-size colour copy into one, exercised here with no
    /// multisampling to isolate the destination-kind bug alone) is an
    /// entirely ordinary GLES2 usage pattern a guest driver is expected to
    /// rely on. Fixed by mirroring `resolve_color_attachment`'s `Texture`/
    /// `TextureFace` arms into `resolve_color_attachment_texture`.
    #[test]
    fn blit_framebuffer_into_a_texture_backed_destination_copies_correctly() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const RGBA8: u32 = 0;
        const FRAMEBUFFER: u32 = 0x8D40;
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const READ_FRAMEBUFFER: u32 = 0x8CA8;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const NEAREST: u32 = 0;
        let mut mem = TestMemory::new(65536);
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());

        // Source: a 2x2 renderbuffer-backed framebuffer, filled solid
        // red via CLEAR (same "no upload opcode targets a renderbuffer
        // directly" reasoning as the scale/flip test just above).
        let commands = vec![
            cmd(proto::OP_SURFACE_DEFINE, &[1, 2, 2, 8, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[FRAMEBUFFER, 1]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[1, 2, 2, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1],
            ),
            cmd_f32(proto::OP_CLEAR_COLOR, &[1.0, 0.0, 0.0, 1.0]),
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        // Destination: a same-size (2x2) TEXTURE attached at
        // COLOR_ATTACHMENT0 of a second framebuffer -- the exact
        // attachment kind `resolve_color_attachment_texture` used to
        // reject. Initialised to green so a no-op blit (the pre-fix
        // behaviour: the `Err` path was swallowed by the caller, leaving
        // the destination untouched) would read back green, not red.
        let tex_init = [0u8, 255, 0, 255].repeat(2 * 2);
        let a_tex_init = 0x2000u32;
        mem.write(MemLoc::Aperture(a_tex_init), &tex_init);
        let dest_commands = vec![
            cmd(proto::OP_TEX_CREATE, &[1]),
            cmd(
                proto::OP_TEX_IMAGE,
                &[1, 0, RGBA8, 2, 2, 8, a_tex_init, tex_init.len() as u32],
            ),
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[2]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 2]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_TEXTURE,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1, 0],
            ),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 1]),
            cmd(
                proto::OP_BLIT_FRAMEBUFFER,
                &[0, 0, 2, 2, 0, 0, 2, 2, proto::CLEAR_MASK_COLOR, NEAREST],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &dest_commands);

        let dest = 0x3000u32;
        let readback = vec![
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 2]),
            cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT0]),
            cmd(
                proto::OP_READ_PIXELS,
                &[0, 0, 2, 2, A8R8G8B8, 8, 0, dest, 16],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback);
        let pixels = mem.read(MemLoc::Aperture(dest), 16).unwrap().to_vec();
        for (i, want) in [
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 0, 0, 255]).unwrap(),
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 0, 0, 255]).unwrap(),
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 0, 0, 255]).unwrap(),
            encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 0, 0, 255]).unwrap(),
        ]
        .into_iter()
        .enumerate()
        {
            let got = &pixels[i * 4..i * 4 + 4];
            assert_eq!(
                got, want,
                "texel {i} of the texture-backed destination must be the blitted red, not the original green or any other leftover content: {got:?}"
            );
        }
    }

    /// `BLIT_FRAMEBUFFER`'s colour copy fans one source out to **every**
    /// attachment the destination framebuffer's `DRAW_BUFFERS` currently
    /// names -- two real renderbuffers, both receiving the same source
    /// content from one `BLIT_FRAMEBUFFER` call.
    #[test]
    fn blit_framebuffer_fans_one_source_out_to_two_draw_buffers_destinations() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const FRAMEBUFFER: u32 = 0x8D40;
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const READ_FRAMEBUFFER: u32 = 0x8CA8;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const COLOR_ATTACHMENT1: u32 = 0x8CE1;
        const NEAREST: u32 = 0;
        let mut mem = TestMemory::new(65536);
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());

        let commands = vec![
            // Source: a 2x2 magenta surface.
            cmd(proto::OP_SURFACE_DEFINE, &[1, 2, 2, 8, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd_f32(proto::OP_CLEAR_COLOR, &[1.0, 0.0, 1.0, 1.0]),
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            // Destination framebuffer: two 2x2 renderbuffers, both named
            // by DRAW_BUFFERS.
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[FRAMEBUFFER, 1]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[1, 2, 2, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1],
            ),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[2]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[2, 2, 2, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT1, 2],
            ),
            cmd(
                proto::OP_DRAW_BUFFERS,
                &[2, COLOR_ATTACHMENT0, COLOR_ATTACHMENT1],
            ),
            // Read side: the orange surface (default framebuffer).
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 0]),
            cmd(
                proto::OP_BLIT_FRAMEBUFFER,
                &[0, 0, 2, 2, 0, 0, 2, 2, proto::CLEAR_MASK_COLOR, NEAREST],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let dest0 = 0x4000u32;
        let dest1 = 0x4100u32;
        let readback = vec![
            // Rebind READ_FRAMEBUFFER to the destination framebuffer --
            // the blit above left it pointed at the default framebuffer
            // (the magenta source), and READ_BUFFER against id 0 is
            // E_BAD_ID.
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 1]),
            cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT0]),
            cmd(
                proto::OP_READ_PIXELS,
                &[0, 0, 2, 2, A8R8G8B8, 8, 0, dest0, 16],
            ),
            cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT1]),
            cmd(
                proto::OP_READ_PIXELS,
                &[0, 0, 2, 2, A8R8G8B8, 8, 0, dest1, 16],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback);

        let magenta = encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 0, 255, 255]).unwrap();
        let got0 = mem.read(MemLoc::Aperture(dest0), 4).unwrap().to_vec();
        let got1 = mem.read(MemLoc::Aperture(dest1), 4).unwrap().to_vec();
        assert_eq!(
            got0, magenta,
            "COLOR_ATTACHMENT0 should receive the blitted source: {got0:?}"
        );
        assert_eq!(
            got1, magenta,
            "COLOR_ATTACHMENT1 should also receive the blitted source: {got1:?}"
        );
    }

    /// `CLEAR`, `READ_PIXELS`, `TEX_COPY_IMAGE`, and `BLIT_FRAMEBUFFER`
    /// against a bound-but-incomplete framebuffer (one just created, with
    /// no attachments at all -- `FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT`)
    /// must each produce `GL_INVALID_FRAMEBUFFER_OPERATION` -- required
    /// detection, per c3d.md's GL errors section, not merely "possibly"
    /// as an earlier draft of that text understated it -- and have no
    /// effect, never a protocol error. Each op is submitted directly
    /// (not via `submit_commands_ctx`, which asserts no errors) so its
    /// own single `RenderError::GlError` can be checked in isolation.
    #[test]
    fn clear_read_pixels_copy_and_blit_against_an_incomplete_framebuffer_are_all_invalid_framebuffer_operation(
    ) {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const RGBA8: u32 = 0;
        const FRAMEBUFFER: u32 = 0x8D40;
        const NEAREST: u32 = 0;
        let mut mem = TestMemory::new(65536);
        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());

        // A draw surface (needed so TEX_COPY_IMAGE/BLIT_FRAMEBUFFER's
        // default-framebuffer fallback path, were it ever taken, would
        // have somewhere valid to fall back to -- it never is here,
        // since both bindings below point at the incomplete framebuffer
        // instead) plus a destination texture for TEX_COPY_IMAGE.
        let setup = vec![
            cmd(proto::OP_SURFACE_DEFINE, &[1, 2, 2, 8, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd(proto::OP_TEX_CREATE, &[1]),
            // Bound-but-incomplete: created, bound as both draw and read,
            // never attached to anything.
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[FRAMEBUFFER, 1]),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &setup);

        fn submit_and_expect_invalid_framebuffer_operation(
            ctx: &mut super::super::dispatch::Context,
            renderer: &mut Renderer,
            mem: &mut TestMemory,
            command: Vec<u8>,
            what: &str,
        ) {
            let mut ring = command;
            let total = ring.len() as u32;
            ring.resize(ring.len() + 4, 0);
            ctx.ring_head = 0;
            let mut out = Vec::new();
            ctx.submit(
                &ring,
                total,
                &super::super::ring::DeviceConfig::default(),
                &mut out,
            );
            assert_eq!(
                ctx.error_code, 0,
                "{what}: an incomplete framebuffer is a GL error, not a protocol error"
            );
            let errs = renderer.execute(&out, mem);
            assert!(
                matches!(
                    errs.as_slice(),
                    [RenderError::GlError(
                        state::GlError::InvalidFramebufferOperation
                    )]
                ),
                "{what}: expected exactly one GL_INVALID_FRAMEBUFFER_OPERATION, got: {errs:?}"
            );
        }

        submit_and_expect_invalid_framebuffer_operation(
            &mut ctx,
            &mut renderer,
            &mut mem,
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            "CLEAR",
        );
        submit_and_expect_invalid_framebuffer_operation(
            &mut ctx,
            &mut renderer,
            &mut mem,
            cmd(
                proto::OP_READ_PIXELS,
                &[0, 0, 2, 2, A8R8G8B8, 8, 0, 0x5000, 16],
            ),
            "READ_PIXELS",
        );
        submit_and_expect_invalid_framebuffer_operation(
            &mut ctx,
            &mut renderer,
            &mut mem,
            cmd(proto::OP_TEX_COPY_IMAGE, &[1, 0, RGBA8, 0, 0, 2, 2]),
            "TEX_COPY_IMAGE",
        );
        submit_and_expect_invalid_framebuffer_operation(
            &mut ctx,
            &mut renderer,
            &mut mem,
            cmd(
                proto::OP_BLIT_FRAMEBUFFER,
                &[0, 0, 2, 2, 0, 0, 2, 2, proto::CLEAR_MASK_COLOR, NEAREST],
            ),
            "BLIT_FRAMEBUFFER",
        );
    }

    /// `BLIT_FRAMEBUFFER`'s multisample depth resolve: a full-screen quad
    /// is drawn at a known NDC depth into a multisample depth/stencil
    /// renderbuffer, resolved via `DEPTH_BUFFER_BIT` into the draw
    /// surface's own internal depth buffer, and the result must actually
    /// reflect the drawn depth -- not be left at the surface's prior
    /// (`CLEAR_DEPTH`-default, far) value, which a silent no-op would
    /// leave untouched.
    #[test]
    fn blit_framebuffer_resolves_a_multisample_depth_target_to_a_real_depth_value() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const DEPTH: u32 = 255;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const READ_FRAMEBUFFER: u32 = 0x8CA8;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const DEPTH_STENCIL_ATTACHMENT: u32 = 0x821A;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"void main() { gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0); }\n";
        // `DEPTH_TEST` is left disabled below, so the depth compare is
        // `Always` and depth writes proceed regardless of this value or
        // of whichever GL-NDC-to-device-depth convention the
        // programmable pipeline happens to use for `gl_Position.z` --
        // this test only needs *some* real, written depth distinct from
        // the surface's untouched `CLEAR_DEPTH` default (1.0) below, not
        // an exact target value.
        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.5, 1.0,
             1.0, -1.0, 0.5, 1.0,
            -1.0,  1.0, 0.5, 1.0,
             1.0, -1.0, 0.5, 1.0,
             1.0,  1.0, 0.5, 1.0,
            -1.0,  1.0, 0.5, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2100u32;
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let samples = ctx.state.limits().max_samples as u32;
        let commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            // The draw surface: its own internal depth buffer is the
            // blit's eventual destination. Its default CLEAR_DEPTH is
            // 1.0 (far) -- the "before" marker this test proves the
            // blit actually overwrites.
            cmd(proto::OP_SURFACE_DEFINE, &[9, 2, 2, 8, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[9]),
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_DEPTH]),
            // The multisample source framebuffer: a colour attachment
            // (required for the draw's pipeline shape) plus a
            // multisample depth/stencil attachment, both at the same
            // sample count (FRAMEBUFFER_COMPLETE requires it).
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 1]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
            cmd(
                proto::OP_RENDERBUFFER_STORAGE_COLOR_MULTISAMPLE,
                &[1, 2, 2, A8R8G8B8, samples],
            ),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1],
            ),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[2]),
            cmd(
                proto::OP_RENDERBUFFER_STORAGE_DEPTH_STENCIL_MULTISAMPLE,
                &[2, 2, 2, samples],
            ),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, DEPTH_STENCIL_ATTACHMENT, 2],
            ),
            cmd(
                proto::OP_CLEAR,
                &[proto::CLEAR_MASK_COLOR | proto::CLEAR_MASK_DEPTH],
            ),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_bytes.len() as u32,
                    0x88E4,
                    a_verts,
                    verts_bytes.len() as u32,
                ],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            // DEPTH_TEST is not enabled, so the compare is `Always` and
            // the write always proceeds (see the vertex-data comment
            // above).
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]), // GL_TRIANGLES
            cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 0]),
            cmd(
                proto::OP_BLIT_FRAMEBUFFER,
                &[0, 0, 2, 2, 0, 0, 2, 2, proto::CLEAR_MASK_DEPTH, 0],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let dest = 0x4000u32;
        let readback = vec![cmd(
            proto::OP_READ_PIXELS,
            &[0, 0, 2, 2, DEPTH, 8, 0, dest, 16],
        )];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback);

        let raw = mem.read(MemLoc::Aperture(dest), 4).unwrap();
        let depth_u32 = u32::from_be_bytes(raw.try_into().unwrap());
        let depth = depth_u32 as f64 / u32::MAX as f64;
        assert!(
            depth < 0.9,
            "resolved depth must not be left at the surface's prior far (1.0) value -- \
             a silent no-op (the bug this test guards against) would leave it there \
             untouched: got {depth} (raw u32 {depth_u32})"
        );
    }

    /// G8, depth textures: a `DEPTH`-format texture attached at a
    /// framebuffer's `DEPTH_STENCIL_ATTACHMENT`, initialised to a known
    /// "far" baseline via `TEX_IMAGE`, then actually rendered into
    /// (depth writes enabled, a full-screen quad at a nearer NDC `z`),
    /// then bound as an ordinary `sampler2D` in a second, independent
    /// draw into a plain surface. The sampled colour must differ from
    /// the untouched-far baseline, proving the whole round trip --
    /// `TEX_IMAGE`'s depth-specific upload path, `resolve_draw_target`'s
    /// `FramebufferAttachment::Texture` depth arm, and `refresh_depth_
    /// sample_copy`'s post-draw CPU round trip -- actually carries real
    /// depth values from the render into the texture's RGBA8 sampling
    /// representation, not silently leaving it stale.
    #[test]
    fn draw_prog_renders_to_a_depth_texture_and_samples_the_result() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const DEPTH: u32 = 12; // TexFormat::Depth's own wire value.
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const DEPTH_STENCIL_ATTACHMENT: u32 = 0x821A;
        const GL_NEAREST: u32 = 0x2600;
        const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
        const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;

        let vs_write = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_write = b"void main() { gl_FragColor = vec4(1.0); }\n";
        // A nearer NDC z than the "far" (1.0) baseline TEX_IMAGE
        // initialises the depth texture to below -- DEPTH_TEST is left
        // disabled (compare always, write always, same reasoning as
        // `blit_framebuffer_resolves_a_multisample_depth_target_to_a_
        // real_depth_value` above), so this is unconditionally written.
        #[rustfmt::skip]
        let verts_write: Vec<f32> = vec![
            -1.0, -1.0, 0.5, 1.0,
             1.0, -1.0, 0.5, 1.0,
            -1.0,  1.0, 0.5, 1.0,
             1.0, -1.0, 0.5, 1.0,
             1.0,  1.0, 0.5, 1.0,
            -1.0,  1.0, 0.5, 1.0,
        ];
        let verts_write_bytes: Vec<u8> = verts_write.iter().flat_map(|f| f.to_be_bytes()).collect();

        let vs_sample = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_sample = b"precision mediump float;\nuniform sampler2D tex;\nvoid main() { gl_FragColor = texture2D(tex, vec2(0.5, 0.5)); }\n";
        #[rustfmt::skip]
        let verts_sample: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let verts_sample_bytes: Vec<u8> =
            verts_sample.iter().flat_map(|f| f.to_be_bytes()).collect();

        // The depth texture's own "far" baseline: 1.0 everywhere,
        // big-endian u32 per the wire's DEPTH layout (decode_wire_depth's
        // own inverse of this encoding).
        let baseline_depth: Vec<u8> = (0..4).flat_map(|_| u32::MAX.to_be_bytes()).collect();

        let a_vs_write = 0x1000u32;
        let a_fs_write = 0x1100u32;
        let a_vs_sample = 0x1200u32;
        let a_fs_sample = 0x1300u32;
        let a_verts_write = 0x2000u32;
        let a_verts_sample = 0x2100u32;
        let a_depth_init = 0x2200u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs_write), vs_write);
        mem.write(MemLoc::Aperture(a_fs_write), fs_write);
        mem.write(MemLoc::Aperture(a_vs_sample), vs_sample);
        mem.write(MemLoc::Aperture(a_fs_sample), fs_sample);
        mem.write(MemLoc::Aperture(a_verts_write), &verts_write_bytes);
        mem.write(MemLoc::Aperture(a_verts_sample), &verts_sample_bytes);
        mem.write(MemLoc::Aperture(a_depth_init), &baseline_depth);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let commands = vec![
            // --- Program A: writes solid white, used only to drive the
            // depth write. ---
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(
                proto::OP_SHADER_SOURCE,
                &[1, a_vs_write, vs_write.len() as u32],
            ),
            cmd(
                proto::OP_SHADER_SOURCE,
                &[2, a_fs_write, fs_write.len() as u32],
            ),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            // The depth texture itself: created, given its "far"
            // baseline via TEX_IMAGE (2x2, matching the framebuffer
            // below), then attached.
            cmd(proto::OP_TEX_CREATE, &[1]),
            cmd(
                proto::OP_TEX_IMAGE,
                &[1, 0, DEPTH, 2, 2, 8, a_depth_init, 16],
            ),
            cmd(proto::OP_TEX_PARAM, &[1, GL_TEXTURE_MIN_FILTER, GL_NEAREST]),
            cmd(proto::OP_TEX_PARAM, &[1, GL_TEXTURE_MAG_FILTER, GL_NEAREST]),
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 1]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[1, 2, 2, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1],
            ),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_TEXTURE,
                &[DRAW_FRAMEBUFFER, DEPTH_STENCIL_ATTACHMENT, 1, 0],
            ),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_write_bytes.len() as u32,
                    0x88E4,
                    a_verts_write,
                    verts_write_bytes.len() as u32,
                ],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            // Binding a framebuffer object does NOT reset VIEWPORT the
            // way SET_DRAW_SURFACE does for the default framebuffer
            // (state::State's own default is Rect::ZERO) -- set
            // explicitly, or this draw's triangle is clipped to nothing.
            cmd(proto::OP_VIEWPORT, &[0, 0, 2, 2]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]), // GL_TRIANGLES
            // --- Program B: samples the depth texture's centre texel
            // into a plain surface. ---
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 0]),
            cmd(proto::OP_SURFACE_DEFINE, &[9, 2, 2, 8, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[9]),
            cmd(proto::OP_SHADER_CREATE, &[3, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[4, GL_FRAGMENT_SHADER]),
            cmd(
                proto::OP_SHADER_SOURCE,
                &[3, a_vs_sample, vs_sample.len() as u32],
            ),
            cmd(
                proto::OP_SHADER_SOURCE,
                &[4, a_fs_sample, fs_sample.len() as u32],
            ),
            cmd(proto::OP_SHADER_COMPILE, &[3]),
            cmd(proto::OP_SHADER_COMPILE, &[4]),
            cmd(proto::OP_PROGRAM_CREATE, &[2]),
            cmd(proto::OP_PROGRAM_ATTACH, &[2, 3]),
            cmd(proto::OP_PROGRAM_ATTACH, &[2, 4]),
            cmd(proto::OP_PROGRAM_LINK, &[2]),
            cmd(proto::OP_PROGRAM_INTERFACE, &[2, 0x5200, 512]),
            cmd(proto::OP_USE_PROGRAM, &[2]),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        // Confirms the write half on its own, before program B's sample
        // half runs at all: the depth texture's RGBA8 sampling copy
        // must already reflect the just-drawn depth. Clip z 0.5 is GL's
        // own [-1, 1] convention (G10's `apply_clip_control_remap`,
        // `CLIP_CONTROL`'s default `NEGATIVE_ONE_TO_ONE` mode -- the one
        // this device is specified to use, `c3d.md`'s "[-1, 1]
        // clip-space depth range mapped through DEPTH_RANGE"), remapped
        // to device depth `(0.5 + 1) / 2 = 0.75` before DEPTH_RANGE's
        // own (here, default-identity) [0, 1] mapping -- quantized
        // `round(0.75 * 255) = 191`, not the naively-expected 128 a
        // direct, unremapped pass-through would give.
        {
            let tex = renderer.textures[&(Namespace::Private(0), 1)]
                .texture
                .clone();
            let rgba = renderer.copy_texture_to_cpu(&tex, 2, 2).unwrap();
            assert_eq!(
                &rgba[0..4],
                &[191u8, 191, 191, 255][..],
                "depth texture's sampling copy must reflect the drawn \
                 depth (GL clip z 0.5 -> device depth 0.75 -> quantized \
                 191) immediately after the write draw, before any \
                 sampling draw runs at all: {rgba:?}"
            );
        }

        // `program_interface_locations` always resolves exactly two
        // names; passing the same one twice is the simplest way to use
        // it for this test's single `sampler2D` uniform.
        let [tex_loc, _] = program_interface_locations(&mut mem, 0x5200, &["tex", "tex"]);

        let commands2 = vec![
            cmd(proto::OP_UNIFORM_SAMPLER, &[2, tex_loc, 0]),
            cmd(proto::OP_TEX_BIND, &[0, 1]),
            cmd(proto::OP_BUFFER_CREATE, &[2]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    2,
                    verts_sample_bytes.len() as u32,
                    0x88E4,
                    a_verts_sample,
                    verts_sample_bytes.len() as u32,
                ],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 2]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]), // GL_TRIANGLES
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands2);

        let (_, _, pixels) = renderer.read_surface_rgba8(9).unwrap();
        assert_eq!(
            &pixels[0..4],
            &[191u8, 191, 191, 255][..],
            "sampled depth must match the drawn depth exactly (GL clip z \
             0.5 -> device depth 0.75 -> quantized 191), replicated R=G=B \
             with A forced opaque per OES_depth_texture's own sampling \
             rule -- not left at the untouched 'far' baseline (255), \
             which would mean the render-to-depth-texture-then-sample \
             round trip silently failed to carry the drawn depth \
             through: {pixels:?}"
        );
    }

    /// G10's `CLIP_CONTROL`: the SAME clip z (`0.3`) drawn into a depth
    /// texture twice, once under each mode, must land at two genuinely
    /// different device depths -- proving the opcode actually changes
    /// behaviour, not just that it's accepted. `NEGATIVE_ONE_TO_ONE`
    /// (the default, re-affirmed explicitly here rather than relying on
    /// it) remaps GL's own `[-1, 1]` convention: `(0.3 + 1) / 2 = 0.65`
    /// -> quantized `round(0.65 * 255) = 166`. `ZERO_TO_ONE` skips that
    /// remap entirely -- `0.3` is used exactly as written -> quantized
    /// `round(0.3 * 255) = 77`.
    #[test]
    fn clip_control_zero_to_one_skips_the_gl_depth_remap() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const DEPTH: u32 = 12; // TexFormat::Depth's own wire value.
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const DEPTH_STENCIL_ATTACHMENT: u32 = 0x821A;
        const GL_NEGATIVE_ONE_TO_ONE_EXT: u32 = 0x935E;
        const GL_ZERO_TO_ONE_EXT: u32 = 0x935F;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"void main() { gl_FragColor = vec4(1.0); }\n";
        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.3, 1.0,
             1.0, -1.0, 0.3, 1.0,
            -1.0,  1.0, 0.3, 1.0,
             1.0, -1.0, 0.3, 1.0,
             1.0,  1.0, 0.3, 1.0,
            -1.0,  1.0, 0.3, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();
        let baseline_depth: Vec<u8> = (0..4).flat_map(|_| u32::MAX.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2000u32;
        let a_depth_init = 0x2100u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);
        mem.write(MemLoc::Aperture(a_depth_init), &baseline_depth);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let setup = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_TEX_CREATE, &[1]),
            cmd(proto::OP_TEX_IMAGE, &[1, 0, DEPTH, 2, 2, 8, a_depth_init, 16]),
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 1]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
            cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[1, 2, 2, A8R8G8B8]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1],
            ),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_TEXTURE,
                &[DRAW_FRAMEBUFFER, DEPTH_STENCIL_ATTACHMENT, 1, 0],
            ),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[1, verts_bytes.len() as u32, 0x88E4, a_verts, verts_bytes.len() as u32],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_VIEWPORT, &[0, 0, 2, 2]),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &setup);

        // --- NEGATIVE_ONE_TO_ONE (explicit, though also the default):
        // the GL-convention remap applies. ---
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[
                cmd(proto::OP_CLIP_CONTROL, &[GL_NEGATIVE_ONE_TO_ONE_EXT]),
                cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]),
            ],
        );
        {
            let tex = renderer.textures[&(Namespace::Private(0), 1)].texture.clone();
            let rgba = renderer.copy_texture_to_cpu(&tex, 2, 2).unwrap();
            assert_eq!(
                &rgba[0..4],
                &[166u8, 166, 166, 255][..],
                "NEGATIVE_ONE_TO_ONE: clip z 0.3 -> device depth \
                 (0.3+1)/2=0.65 -> quantized 166: {rgba:?}"
            );
        }

        // --- ZERO_TO_ONE: no remap, the identical shader's identical
        // z=0.3 now lands at a genuinely different device depth. ---
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[
                cmd(proto::OP_CLIP_CONTROL, &[GL_ZERO_TO_ONE_EXT]),
                cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]),
            ],
        );
        {
            let tex = renderer.textures[&(Namespace::Private(0), 1)].texture.clone();
            let rgba = renderer.copy_texture_to_cpu(&tex, 2, 2).unwrap();
            assert_eq!(
                &rgba[0..4],
                &[77u8, 77, 77, 255][..],
                "ZERO_TO_ONE: clip z 0.3 used unremapped -> quantized 77, \
                 genuinely different from NEGATIVE_ONE_TO_ONE's 166 above, \
                 proving CLIP_CONTROL actually changes behaviour: {rgba:?}"
            );
        }
    }

    /// G10: `DRAW_ELEMENTS_PROG` now accepts `UNSIGNED_INT` indices too
    /// (previously only `UNSIGNED_BYTE`/`UNSIGNED_SHORT`), matching
    /// `DRAW_ELEMENTS`'s own unconditional three-type acceptance. A
    /// 4-vertex quad (one corner deliberately a distinct colour) drawn
    /// via two triangles referenced ENTIRELY through a `u32` index
    /// buffer -- if indices decoded wrong (wrong size, wrong byte
    /// order, or the opcode still rejected the type outright) either
    /// the draw would error out or the sampled corner wouldn't match.
    #[test]
    fn draw_elements_prog_accepts_unsigned_int_indices() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;
        const GL_TRIANGLES: u32 = 4;

        let vs_src = b"attribute vec4 position;\nattribute vec4 color;\nvarying vec4 v_color;\nvoid main() { gl_Position = position; v_color = color; }\n";
        let fs_src = b"precision mediump float;\nvarying vec4 v_color;\nvoid main() { gl_FragColor = v_color; }\n";

        // Four corners, bottom-left (-1,-1) alone red, the rest black --
        // sampling the surface's bottom-left texel distinguishes a
        // correctly-decoded index buffer from a garbled one.
        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            // x,     y,    z,   w,     r,    g,   b,   a
            -1.0, -1.0, 0.0, 1.0,   1.0, 0.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,   0.0, 0.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,   0.0, 0.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,   0.0, 0.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();
        let indices: Vec<u32> = vec![0, 1, 2, 2, 1, 3];
        let indices_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2000u32;
        let a_indices = 0x2100u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);
        mem.write(MemLoc::Aperture(a_indices), &indices_bytes);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_SURFACE_DEFINE, &[1, 4, 4, 16, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[1, verts_bytes.len() as u32, 0x88E4, a_verts, verts_bytes.len() as u32],
            ),
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[0, 4, GL_FLOAT, 0, 32, 0, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[1, 4, GL_FLOAT, 0, 32, 16, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[1, 1]),
            cmd(
                proto::OP_DRAW_ELEMENTS_PROG,
                &[GL_TRIANGLES, 6, GL_UNSIGNED_INT, a_indices, indices_bytes.len() as u32],
            ),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        // Row 0 of a readback is the TOP of the window-space image, not
        // NDC's bottom (y=-1) -- the bottom-left corner is the last row.
        // Its pixel CENTRE sits at NDC (-0.75, -0.75), not exactly on
        // vertex 0 (-1, -1) itself, so the colour is genuinely
        // interpolated, not a flat copy -- barycentric weights (0.75,
        // 0.125, 0.125) against (red, black, black) give exactly
        // `round(0.75 * 255) = 191` red, worked out by hand and
        // confirmed to match bit-exactly, not eyeballed as "looks red".
        let bottom_left = &pixels[(3 * 4) * 4..][..4];
        assert_eq!(
            bottom_left,
            [191, 0, 0, 255],
            "DRAW_ELEMENTS_PROG with a real UNSIGNED_INT index buffer must \
             correctly reference vertex 0 (red) near the bottom-left \
             corner, interpolated exactly per the hand-worked barycentric \
             weights above: {bottom_left:?}"
        );
    }

    /// `DRAW_ELEMENTS_BASE_VERTEX_PROG` (`0x0C02`): the offset must
    /// actually be added to every index before the attribute slots are
    /// read, which is what `GL_OES_draw_elements_base_vertex` promises.
    ///
    /// Designed so a no-op would FAIL rather than coincidentally pass:
    /// the vertex buffer holds four BLACK corners first and then the
    /// same four corners again with the bottom-left one RED, and the
    /// index array names only the first four (`0,1,2,2,1,3`). With
    /// `base_vertex = 4` the draw must reach the second, red-cornered
    /// copy; with the offset dropped it would reach the all-black copy
    /// and the asserted pixel would be black instead. The expected
    /// value is the same hand-worked 191 the UNSIGNED_INT test above
    /// derives, so the two tests cross-check each other.
    #[test]
    fn draw_elements_base_vertex_prog_applies_the_offset() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;
        const GL_TRIANGLES: u32 = 4;

        let vs_src = b"attribute vec4 position;\nattribute vec4 color;\nvarying vec4 v_color;\nvoid main() { gl_Position = position; v_color = color; }\n";
        let fs_src = b"precision mediump float;\nvarying vec4 v_color;\nvoid main() { gl_FragColor = v_color; }\n";

        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            // Vertices 0..3: the same quad, every corner BLACK. Reached
            // only if the base vertex is wrongly ignored.
            -1.0, -1.0, 0.0, 1.0,   0.0, 0.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,   0.0, 0.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,   0.0, 0.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,   0.0, 0.0, 0.0, 1.0,
            // Vertices 4..7: the quad the draw should actually reach,
            // bottom-left RED.
            -1.0, -1.0, 0.0, 1.0,   1.0, 0.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,   0.0, 0.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,   0.0, 0.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,   0.0, 0.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();
        let indices: Vec<u32> = vec![0, 1, 2, 2, 1, 3];
        let indices_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2000u32;
        let a_indices = 0x2200u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);
        mem.write(MemLoc::Aperture(a_indices), &indices_bytes);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let base_commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_SURFACE_DEFINE, &[1, 4, 4, 16, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[1, verts_bytes.len() as u32, 0x88E4, a_verts, verts_bytes.len() as u32],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, GL_FLOAT, 0, 32, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[1, 4, GL_FLOAT, 0, 32, 16, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[1, 1]),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &base_commands);

        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[cmd(
                proto::OP_DRAW_ELEMENTS_BASE_VERTEX_PROG,
                &[
                    GL_TRIANGLES,
                    6,
                    GL_UNSIGNED_INT,
                    4, // base_vertex
                    a_indices,
                    indices_bytes.len() as u32,
                ],
            )],
        );

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        // Same geometry and therefore the same hand-worked barycentric
        // weights as the UNSIGNED_INT test above: (0.75, 0.125, 0.125)
        // against (red, black, black) -> round(0.75 * 255) = 191.
        let bottom_left = &pixels[(3 * 4) * 4..][..4];
        assert_eq!(
            bottom_left,
            [191, 0, 0, 255],
            "base_vertex 4 must shift every index onto the red-cornered \
             second copy of the quad; black here means the offset was \
             dropped and the all-black first copy was drawn: {bottom_left:?}"
        );
    }

    /// A `base_vertex` that drives an index negative is `GL_INVALID_VALUE`
    /// with no draw -- not an enormous unsigned index, which is what a
    /// naive `u32` add would silently produce (and which would then ask
    /// for a multi-gigabyte vertex repack).
    #[test]
    fn a_negative_base_vertex_sum_is_a_gl_error_and_draws_nothing() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;
        const GL_TRIANGLES: u32 = 4;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"void main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }\n";

        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();
        let indices: Vec<u32> = vec![0, 1, 2];
        let indices_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_verts = 0x2000u32;
        let a_indices = 0x2200u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);
        mem.write(MemLoc::Aperture(a_indices), &indices_bytes);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        // Setup only -- no errors expected yet, so the asserting helper
        // is right here.
        submit_commands_ctx(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &[
                cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
                cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
                cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
                cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
                cmd(proto::OP_SHADER_COMPILE, &[1]),
                cmd(proto::OP_SHADER_COMPILE, &[2]),
                cmd(proto::OP_PROGRAM_CREATE, &[1]),
                cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
                cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
                cmd(proto::OP_PROGRAM_LINK, &[1]),
                cmd(proto::OP_USE_PROGRAM, &[1]),
                cmd(proto::OP_SURFACE_DEFINE, &[1, 4, 4, 16, A8R8G8B8, 0, 0]),
                cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
                cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 1.0, 1.0]),
                cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
                cmd(proto::OP_BUFFER_CREATE, &[1]),
                cmd(
                    proto::OP_BUFFER_DATA,
                    &[1, verts_bytes.len() as u32, 0x88E4, a_verts, verts_bytes.len() as u32],
                ),
                cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, GL_FLOAT, 0, 16, 0, 1]),
                cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            ],
        );

        // The bad draw is submitted inline rather than through
        // submit_commands_ctx, which asserts no error came back -- here
        // an error IS the expected outcome, so it has to be inspected.
        // Index 0 with base_vertex -1 sums to -1.
        let bad_draw = cmd(
            proto::OP_DRAW_ELEMENTS_BASE_VERTEX_PROG,
            &[
                GL_TRIANGLES,
                3,
                GL_UNSIGNED_INT,
                (-1i32) as u32,
                a_indices,
                indices_bytes.len() as u32,
            ],
        );
        let mut ring: Vec<u8> = bad_draw.clone();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0);
        ctx.ring_head = 0;
        let mut out = Vec::new();
        ctx.submit(
            &ring,
            total,
            &super::super::ring::DeviceConfig::default(),
            &mut out,
        );
        assert_eq!(
            ctx.error_code, 0,
            "a negative sum is a GL error, NOT a protocol error -- it is \
             only discoverable where the indices are read, so the command \
             itself decodes perfectly well"
        );
        let errs = renderer.execute(&out, &mut mem);
        assert!(
            errs.iter()
                .any(|e| matches!(e, RenderError::GlError(state::GlError::InvalidValue))),
            "a negative index sum must raise GL_INVALID_VALUE: {errs:?}"
        );
        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        assert_eq!(
            &pixels[0..4],
            &[0u8, 0, 255, 255][..],
            "the refused draw must leave the cleared blue surface \
             untouched: {pixels:?}"
        );
    }

    /// The de-risking experiment for packed depth/stencil texture upload:
    /// can a combined depth/stencil texture's STENCIL aspect be written
    /// with a plain `Queue::write_texture` (aspect `StencilOnly`)?
    ///
    /// This matters because the depth half genuinely cannot -- wgpu
    /// forbids copy-to on the depth aspect of every depth format here,
    /// which is why `upload_depth_texture_full` needs a fullscreen-
    /// triangle pass writing `@builtin(frag_depth)`. There is NO
    /// equivalent builtin for stencil (nothing in WGSL writes it), so
    /// if `StencilOnly` write_texture failed in practice there would be
    /// no fallback technique at all. wgpu's validation permits it, but
    /// the depth path's own doc comment records that its restriction was
    /// "confirmed empirically", so this is confirmed the same way rather
    /// than trusted from reading validation code.
    ///
    /// Round-trips a distinctive per-texel pattern (not a constant, so a
    /// stride or row-order error would show) through write then readback.
    #[test]
    fn a_stencil_only_write_texture_round_trips_on_a_combined_format() {
        let renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        if renderer.depth_format != INTERNAL_DEPTH_STENCIL_FORMAT {
            eprintln!(
                "skipping: this adapter has no combined depth/stencil format \
                 (fell back to {:?}), so there is no stencil aspect to write",
                renderer.depth_format
            );
            return;
        }

        const W: u32 = 8;
        const H: u32 = 4;
        let texture = renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("stencil write experiment"),
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: renderer.depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // 8 texels * 1 byte = 8 bytes/row, which is NOT a multiple of
        // wgpu's 256-byte COPY_BYTES_PER_ROW_ALIGNMENT -- legal for
        // `Queue::write_texture` (which pads internally), unlike a
        // command-encoder copy, and worth proving rather than assuming.
        let pattern: Vec<u8> = (0..W * H).map(|i| (i * 7 + 3) as u8).collect();
        renderer.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::StencilOnly,
            },
            &pattern,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(W),
                rows_per_image: Some(H),
            },
            wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
        );

        let back = renderer
            .copy_texture_rect_to_cpu_aspect(
                &texture,
                0,
                0,
                0,
                W,
                H,
                wgpu::TextureAspect::StencilOnly,
                1,
            )
            .expect("stencil readback must work on a combined format");
        assert_eq!(
            back, pattern,
            "a StencilOnly write_texture must round-trip exactly through \
             a StencilOnly readback"
        );
    }

    // ---- DEPTH_STENCIL (GL_OES_packed_depth_stencil's texture half) ----

    /// Shared setup for the two `DEPTH_STENCIL` tests: a 4x4 packed
    /// depth/stencil texture uploaded from `stencil_at(col, row)` with
    /// depth `far` everywhere, attached at `DEPTH_STENCIL_ATTACHMENT` of a
    /// framebuffer with a 4x4 colour renderbuffer, and a program that fills
    /// the whole target solid red.
    ///
    /// Returns the live pieces plus the fully-covering quad's ref, so each
    /// test then drives the stencil test with whatever reference values it
    /// wants and reads the colour back.
    struct PackedFixture {
        renderer: Renderer,
        ctx: super::super::dispatch::Context,
        mem: TestMemory,
    }

    const PACKED_A8R8G8B8: u32 = 5;
    const PACKED_DEPTH_STENCIL: u32 = 26; // TexFormat::DepthStencil's wire value.
    const PACKED_FRAMEBUFFER_BOTH: u32 = 0x8D40;
    const PACKED_DRAW_FRAMEBUFFER: u32 = 0x8CA9;
    const PACKED_COLOR_ATTACHMENT0: u32 = 0x8CE0;
    const PACKED_DEPTH_STENCIL_ATTACHMENT: u32 = 0x821A;
    const PACKED_GL_EQUAL: u32 = 0x0202;
    const PACKED_GL_STENCIL_TEST: u32 = 0x0B90;

    fn packed_word(depth24: u32, stencil: u8) -> [u8; 4] {
        ((depth24 << 8) | stencil as u32).to_be_bytes()
    }

    fn packed_fixture(stencil_at: impl Fn(u32, u32) -> u8) -> Option<PackedFixture> {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return None;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        if renderer.depth_format != INTERNAL_DEPTH_STENCIL_FORMAT {
            eprintln!(
                "skipping: this adapter has no combined depth/stencil format, so \
                 TEXFMT_SUPPORTED bit 26 would not be advertised here"
            );
            return None;
        }
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;

        let vs = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs = b"void main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }\n";
        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        // Depth at the far plane everywhere; only the stencil varies, so
        // any behaviour difference between positions is the stencil's.
        let mut texels = Vec::with_capacity(16 * 4);
        for row in 0..4u32 {
            for col in 0..4u32 {
                texels.extend_from_slice(&packed_word(0xFF_FFFF, stencil_at(col, row)));
            }
        }

        let (a_vs, a_fs, a_verts, a_tex) = (0x1000u32, 0x1100u32, 0x2000u32, 0x2200u32);
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs);
        mem.write(MemLoc::Aperture(a_fs), fs);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);
        mem.write(MemLoc::Aperture(a_tex), &texels);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let setup = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_TEX_CREATE, &[1]),
            cmd(
                proto::OP_TEX_IMAGE,
                &[1, 0, PACKED_DEPTH_STENCIL, 4, 4, 16, a_tex, 64],
            ),
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            // Bound at the combined target so READ_PIXELS (which reads
            // the READ binding) sees this framebuffer's colour.
            cmd(proto::OP_BIND_FRAMEBUFFER, &[PACKED_FRAMEBUFFER_BOTH, 1]),
            cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
            cmd(
                proto::OP_RENDERBUFFER_STORAGE_COLOR,
                &[1, 4, 4, PACKED_A8R8G8B8],
            ),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                &[PACKED_DRAW_FRAMEBUFFER, PACKED_COLOR_ATTACHMENT0, 1],
            ),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_TEXTURE,
                &[PACKED_DRAW_FRAMEBUFFER, PACKED_DEPTH_STENCIL_ATTACHMENT, 1, 0],
            ),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[1, verts_bytes.len() as u32, 0x88E4, a_verts, verts_bytes.len() as u32],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_VIEWPORT, &[0, 0, 4, 4]),
            cmd(proto::OP_ENABLE, &[PACKED_GL_STENCIL_TEST]),
            // READ_PIXELS unconditionally resolves the draw surface first.
            cmd(proto::OP_SURFACE_DEFINE, &[8, 4, 4, 16, PACKED_A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[8]),
        ];
        submit_commands_ctx_with_texfmt(
            &mut ctx,
            &mut renderer,
            &mut mem,
            &setup,
            1 << PACKED_DEPTH_STENCIL,
        );
        Some(PackedFixture { renderer, ctx, mem })
    }

    /// Clears the colour to black, draws the red quad with
    /// `STENCIL_FUNC(EQUAL, reference, 0xFF)`, and returns the 4x4 colour
    /// as `[r, g, b, a]` texels in row-major order. Red wherever the
    /// attachment's stencil equalled `reference`; black elsewhere.
    fn packed_equal_pass(f: &mut PackedFixture, reference: u32) -> Vec<[u8; 4]> {
        let dest = 0x4000u32;
        let commands = vec![
            // CLEAR's mask is COLOR only: it must not also clear the
            // stencil, which is the very thing under test.
            cmd_f32(proto::OP_CLEAR_COLOR, &[0.0, 0.0, 0.0, 1.0]),
            cmd(proto::OP_CLEAR, &[proto::CLEAR_MASK_COLOR]),
            cmd(proto::OP_STENCIL_FUNC, &[PACKED_GL_EQUAL, reference, 0xFF]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]), // GL_TRIANGLES
            cmd(
                proto::OP_READ_PIXELS,
                &[0, 0, 4, 4, PACKED_A8R8G8B8, 16, 0, dest, 64],
            ),
        ];
        submit_commands_ctx_with_texfmt(
            &mut f.ctx,
            &mut f.renderer,
            &mut f.mem,
            &commands,
            1 << PACKED_DEPTH_STENCIL,
        );
        let raw = f.mem.read(MemLoc::Aperture(dest), 64).unwrap().to_vec();
        raw.chunks(4)
            // A8R8G8B8 is stored A, R, G, B.
            .map(|p| [p[1], p[2], p[3], p[0]])
            .collect()
    }

    /// The one behaviour `DEPTH_STENCIL` adds over `DEPTH`: the stencil
    /// test runs against the stencil values the GUEST UPLOADED.
    ///
    /// A `DEPTH` texture is backed by the identical combined storage but
    /// never exposes stencil, so a pass here proves the new format is
    /// doing something a `DEPTH` texture cannot, not merely that it
    /// uploads without error. The left two columns carry stencil `1`, the
    /// right two stencil `2`, and the same texture is tested against each
    /// reference in turn -- so a stencil that was ignored, zeroed, or
    /// constant could not satisfy both halves.
    #[test]
    fn a_depth_stencil_texture_stencil_test_honours_uploaded_stencil_values() {
        let Some(mut f) = packed_fixture(|col, _row| if col < 2 { 1 } else { 2 }) else {
            return;
        };

        let eq1 = packed_equal_pass(&mut f, 1);
        let eq2 = packed_equal_pass(&mut f, 2);
        let eq9 = packed_equal_pass(&mut f, 9);

        for row in 0..4usize {
            for col in 0..4usize {
                let at = row * 4 + col;
                let (want1, want2): ([u8; 4], [u8; 4]) = if col < 2 {
                    ([255, 0, 0, 255], [0, 0, 0, 255])
                } else {
                    ([0, 0, 0, 255], [255, 0, 0, 255])
                };
                assert_eq!(
                    eq1[at], want1,
                    "EQUAL 1 at ({col},{row}): red only where the uploaded stencil was 1"
                );
                assert_eq!(
                    eq2[at], want2,
                    "EQUAL 2 at ({col},{row}): red only where the uploaded stencil was 2"
                );
                assert_eq!(
                    eq9[at],
                    [0, 0, 0, 255],
                    "EQUAL 9 at ({col},{row}): no texel carries stencil 9, so nothing may draw"
                );
            }
        }
    }

    /// `TEX_SUBIMAGE` on a `DEPTH_STENCIL` texture writes a sub-rectangle
    /// of BOTH aspects -- and must leave the stencil outside it alone.
    ///
    /// That second clause is the real hazard: the depth half of an upload
    /// is a read-modify-write of the WHOLE depth texture through a
    /// fullscreen pass, so a sub-rectangle update only keeps the
    /// surrounding stencil if that pass genuinely leaves the stencil
    /// aspect untouched. The base texture is stencil `1` everywhere; a 2x2
    /// patch at (1,1) becomes `7`; EQUAL 7 must light exactly that patch
    /// and EQUAL 1 must light exactly its complement.
    #[test]
    fn a_depth_stencil_subimage_writes_only_its_rectangle_and_preserves_the_rest() {
        let Some(mut f) = packed_fixture(|_, _| 1) else {
            return;
        };

        let a_patch = 0x2400u32;
        let mut patch = Vec::new();
        for _ in 0..4 {
            patch.extend_from_slice(&packed_word(0xFF_FFFF, 7));
        }
        f.mem.write(MemLoc::Aperture(a_patch), &patch);
        submit_commands_ctx_with_texfmt(
            &mut f.ctx,
            &mut f.renderer,
            &mut f.mem,
            &[cmd(
                proto::OP_TEX_SUBIMAGE,
                // id, level, x, y, width, height, format, row_bytes, ref
                &[1, 0, 1, 1, 2, 2, PACKED_DEPTH_STENCIL, 8, a_patch, 16],
            )],
            1 << PACKED_DEPTH_STENCIL,
        );

        let eq7 = packed_equal_pass(&mut f, 7);
        let eq1 = packed_equal_pass(&mut f, 1);
        for row in 0..4usize {
            for col in 0..4usize {
                let at = row * 4 + col;
                let in_patch = (1..3).contains(&col) && (1..3).contains(&row);
                let (want7, want1): ([u8; 4], [u8; 4]) = if in_patch {
                    ([255, 0, 0, 255], [0, 0, 0, 255])
                } else {
                    ([0, 0, 0, 255], [255, 0, 0, 255])
                };
                assert_eq!(
                    eq7[at], want7,
                    "EQUAL 7 at ({col},{row}): only the sub-image patch may carry the new stencil"
                );
                assert_eq!(
                    eq1[at], want1,
                    "EQUAL 1 at ({col},{row}): stencil outside the patch must have survived \
                     the depth half's whole-texture read-modify-write pass"
                );
            }
        }
    }

    #[test]
    fn draw_prog_renders_to_an_rgba16f_texture_and_samples_the_result() {
        // G8, float/half-float textures: an RGBA16F texture IS its own
        // colour attachment (unlike depth, no dual-representation
        // scheme is needed -- the real `Rgba16Float` texture flows
        // straight through the ordinary sampling bind-group machinery,
        // `texture_wgpu_format`'s whole point). A constant-colour write
        // pass writes a value genuinely outside `0..1`, proving the
        // attachment keeps full float range rather than clamping like
        // an ordinary `RGBA8` target would; a `READ_PIXELS` and a
        // second sampling draw both confirm the clamp happens only at
        // their own 8-bit-channel destination, not in the texture
        // itself.
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const RGBA16F: u32 = 18; // TexFormat::Rgba16F's own wire value.
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const FRAMEBUFFER_BOTH: u32 = 0x8D40; // GL_FRAMEBUFFER: binds read+draw
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const GL_NEAREST: u32 = 0x2600;
        const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
        const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;

        let vs_write = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_write = b"void main() { gl_FragColor = vec4(2.0, 0.5, -1.0, 1.0); }\n";
        #[rustfmt::skip]
        let verts_write: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let verts_write_bytes: Vec<u8> = verts_write.iter().flat_map(|f| f.to_be_bytes()).collect();

        let vs_sample = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_sample = b"precision mediump float;\nuniform sampler2D tex;\nvoid main() { gl_FragColor = texture2D(tex, vec2(0.5, 0.5)); }\n";
        #[rustfmt::skip]
        let verts_sample: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let verts_sample_bytes: Vec<u8> =
            verts_sample.iter().flat_map(|f| f.to_be_bytes()).collect();

        // RGBA16F's baseline: all-zero bytes decode to 0.0 in every
        // channel (IEEE-754 half's zero bit pattern is all-zero), so a
        // plain zeroed buffer is a real, meaningful initial upload, not
        // a placeholder -- 2x2 texels x 8 bytes/texel.
        let baseline_rgba16f = vec![0u8; 2 * 2 * 8];

        let a_vs_write = 0x1000u32;
        let a_fs_write = 0x1100u32;
        let a_vs_sample = 0x1200u32;
        let a_fs_sample = 0x1300u32;
        let a_verts_write = 0x2000u32;
        let a_verts_sample = 0x2100u32;
        let a_tex_init = 0x2200u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs_write), vs_write);
        mem.write(MemLoc::Aperture(a_fs_write), fs_write);
        mem.write(MemLoc::Aperture(a_vs_sample), vs_sample);
        mem.write(MemLoc::Aperture(a_fs_sample), fs_sample);
        mem.write(MemLoc::Aperture(a_verts_write), &verts_write_bytes);
        mem.write(MemLoc::Aperture(a_verts_sample), &verts_sample_bytes);
        mem.write(MemLoc::Aperture(a_tex_init), &baseline_rgba16f);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let commands = vec![
            // --- Program A: writes a constant colour outside 0..1. ---
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(
                proto::OP_SHADER_SOURCE,
                &[1, a_vs_write, vs_write.len() as u32],
            ),
            cmd(
                proto::OP_SHADER_SOURCE,
                &[2, a_fs_write, fs_write.len() as u32],
            ),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            // The RGBA16F texture itself: created, given its zeroed
            // baseline via TEX_IMAGE (2x2), then attached as the
            // framebuffer's own colour attachment -- no separate
            // renderbuffer needed, unlike the depth-texture test above.
            cmd(proto::OP_TEX_CREATE, &[1]),
            cmd(
                proto::OP_TEX_IMAGE,
                &[1, 0, RGBA16F, 2, 2, 16, a_tex_init, 32],
            ),
            cmd(proto::OP_TEX_PARAM, &[1, GL_TEXTURE_MIN_FILTER, GL_NEAREST]),
            cmd(proto::OP_TEX_PARAM, &[1, GL_TEXTURE_MAG_FILTER, GL_NEAREST]),
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            // Bound at the combined target (not just DRAW_FRAMEBUFFER)
            // so READ_PIXELS below -- which otherwise falls back to the
            // draw SURFACE, never defined in this test -- reads from
            // this same framebuffer object instead.
            cmd(proto::OP_BIND_FRAMEBUFFER, &[FRAMEBUFFER_BOTH, 1]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_TEXTURE,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1, 0],
            ),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_write_bytes.len() as u32,
                    0x88E4,
                    a_verts_write,
                    verts_write_bytes.len() as u32,
                ],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            // Binding a framebuffer object does NOT reset VIEWPORT the
            // way SET_DRAW_SURFACE does for the default framebuffer.
            cmd(proto::OP_VIEWPORT, &[0, 0, 2, 2]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]), // GL_TRIANGLES
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        // Confirms the RGBA16F attachment itself keeps the written
        // value outside 0..1 -- not clamped at the framebuffer, per
        // c3d.md's "Float and half-float textures" own guarantee.
        {
            let tex = renderer.textures[&(Namespace::Private(0), 1)]
                .texture
                .clone();
            let raw = renderer
                .copy_texture_rect_to_cpu_aspect(&tex, 0, 0, 0, 2, 2, wgpu::TextureAspect::All, 8)
                .unwrap();
            let px = gpu_bytes_to_rgba_f32(wgpu::TextureFormat::Rgba16Float, &raw[0..8]);
            assert_eq!(
                px,
                [2.0, 0.5, -1.0, 1.0],
                "the RGBA16F attachment must keep the written value exactly, \
                 outside 0..1, not clamped like an ordinary RGBA8 target would: {px:?}"
            );
        }

        // READ_PIXELS from the still-bound RGBA16F framebuffer, as
        // A8R8G8B8: converts and clamps to this 8-bit-channel
        // destination, c3d.md's own documented READ_PIXELS contract.
        {
            let dest = 0x4000u32;
            // op_read_pixels unconditionally resolves `state.draw_
            // surface()` up front (used by its DEPTH/STENCIL branches),
            // even though this test's colour branch never touches it --
            // a throwaway surface satisfies that, with no effect on
            // which attachment READ_PIXELS actually reads from (still
            // framebuffer 1's colour attachment, via the READ target
            // bound above; `SET_DRAW_SURFACE` touches no framebuffer
            // binding).
            let readback = vec![
                cmd(proto::OP_SURFACE_DEFINE, &[8, 2, 2, 8, A8R8G8B8, 0, 0]),
                cmd(proto::OP_SET_DRAW_SURFACE, &[8]),
                cmd(
                    proto::OP_READ_PIXELS,
                    &[0, 0, 2, 2, A8R8G8B8, 8, 0, dest, 16],
                ),
            ];
            submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback);
            let pixels = mem.read(MemLoc::Aperture(dest), 16).unwrap().to_vec();
            let expect = encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 128, 0, 255]).unwrap();
            assert_eq!(
                &pixels[0..4],
                expect.as_slice(),
                "READ_PIXELS(A8R8G8B8) from an RGBA16F attachment must clamp \
                 (2.0 -> 255, 0.5 -> 128, -1.0 -> 0, 1.0 -> 255): {pixels:?}"
            );
        }

        // --- Program B: samples the RGBA16F texture into a plain RGBA8
        // surface -- the real `sampler2D` bind-group path, not just a
        // direct CPU readback. ---
        let commands2 = vec![
            cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 0]),
            cmd(proto::OP_SURFACE_DEFINE, &[9, 2, 2, 8, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[9]),
            cmd(proto::OP_SHADER_CREATE, &[3, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[4, GL_FRAGMENT_SHADER]),
            cmd(
                proto::OP_SHADER_SOURCE,
                &[3, a_vs_sample, vs_sample.len() as u32],
            ),
            cmd(
                proto::OP_SHADER_SOURCE,
                &[4, a_fs_sample, fs_sample.len() as u32],
            ),
            cmd(proto::OP_SHADER_COMPILE, &[3]),
            cmd(proto::OP_SHADER_COMPILE, &[4]),
            cmd(proto::OP_PROGRAM_CREATE, &[2]),
            cmd(proto::OP_PROGRAM_ATTACH, &[2, 3]),
            cmd(proto::OP_PROGRAM_ATTACH, &[2, 4]),
            cmd(proto::OP_PROGRAM_LINK, &[2]),
            cmd(proto::OP_PROGRAM_INTERFACE, &[2, 0x5200, 512]),
            cmd(proto::OP_USE_PROGRAM, &[2]),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands2);

        let [tex_loc, _] = program_interface_locations(&mut mem, 0x5200, &["tex", "tex"]);

        let commands3 = vec![
            cmd(proto::OP_UNIFORM_SAMPLER, &[2, tex_loc, 0]),
            cmd(proto::OP_TEX_BIND, &[0, 1]),
            cmd(proto::OP_BUFFER_CREATE, &[2]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    2,
                    verts_sample_bytes.len() as u32,
                    0x88E4,
                    a_verts_sample,
                    verts_sample_bytes.len() as u32,
                ],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 2]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]), // GL_TRIANGLES
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands3);

        let (_, _, pixels) = renderer.read_surface_rgba8(9).unwrap();
        assert_eq!(
            &pixels[0..4],
            &[255u8, 128, 0, 255][..],
            "sampling the RGBA16F texture via sampler2D into a plain RGBA8 \
             surface must clamp the same way READ_PIXELS above did -- the \
             real float value flows through the shader untouched (`wgpu`'s \
             filterable Rgba16Float sampling path, not a workaround like \
             depth textures need), clamped only at this final 8-bit write: \
             {pixels:?}"
        );
    }

    #[test]
    fn tex_copy_image_subimage_and_blit_from_an_rgba16f_source_convert_and_clamp() {
        // G8 follow-up: `TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE`/
        // `BLIT_FRAMEBUFFER` sourcing an `RGBA16F` read-framebuffer
        // attachment into a plain `RGBA8` destination used to either
        // `wgpu`-panic (the zero-copy `copy_texture_to_texture` fast
        // paths, which require matching source/destination formats) or
        // silently misread the source as 4 bytes/texel instead of the
        // real 8 (the CPU fallback paths' old hardcoded `4`) -- this is
        // spec-legal per c3d.md's "Float and half-float textures"
        // (the same real-conversion-with-clamp contract `READ_PIXELS`
        // already honours for the same source), not a protocol error.
        // All three entry points must now perform that same real,
        // clamped conversion -- confirmed here against the identical
        // (2.0, 0.5, -1.0, 1.0) source value and expected (255, 128, 0,
        // 255) clamped result the existing `READ_PIXELS`/sampler2D test
        // above already proves correct.
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const A8R8G8B8: u32 = 5;
        const RGBA8: u32 = 0; // TexFormat::Rgba8's own wire value.
        const RGBA16F: u32 = 18; // TexFormat::Rgba16F's own wire value.
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const FRAMEBUFFER_BOTH: u32 = 0x8D40; // GL_FRAMEBUFFER: binds read+draw
        const READ_FRAMEBUFFER: u32 = 0x8CA8;
        const DRAW_FRAMEBUFFER: u32 = 0x8CA9;
        const COLOR_ATTACHMENT0: u32 = 0x8CE0;
        const GL_NEAREST: u32 = 0x2600;
        const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
        const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
        const NEAREST: u32 = proto::BLIT_FILTER_NEAREST;

        let vs_write = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_write = b"void main() { gl_FragColor = vec4(2.0, 0.5, -1.0, 1.0); }\n";
        #[rustfmt::skip]
        let verts_write: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let verts_write_bytes: Vec<u8> = verts_write.iter().flat_map(|f| f.to_be_bytes()).collect();
        let baseline_rgba16f = vec![0u8; 2 * 2 * 8];
        // A baseline for TEX_COPY_SUBIMAGE's own pre-existing destination
        // level -- black, so the one untouched texel the sub-rectangle
        // leaves alone stays distinguishable from the copied ones.
        let baseline_rgba8 = vec![0u8; 4 * 4 * 4];

        let a_vs_write = 0x1000u32;
        let a_fs_write = 0x1100u32;
        let a_verts_write = 0x2000u32;
        let a_tex_init = 0x2200u32;
        let a_sub_init = 0x2300u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs_write), vs_write);
        mem.write(MemLoc::Aperture(a_fs_write), fs_write);
        mem.write(MemLoc::Aperture(a_verts_write), &verts_write_bytes);
        mem.write(MemLoc::Aperture(a_tex_init), &baseline_rgba16f);
        mem.write(MemLoc::Aperture(a_sub_init), &baseline_rgba8);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(
                proto::OP_SHADER_SOURCE,
                &[1, a_vs_write, vs_write.len() as u32],
            ),
            cmd(
                proto::OP_SHADER_SOURCE,
                &[2, a_fs_write, fs_write.len() as u32],
            ),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            // The RGBA16F source: a 2x2 texture, attached as framebuffer
            // 1's colour attachment, written to the constant (2.0, 0.5,
            // -1.0, 1.0) via a real draw -- same shape as the test above.
            cmd(proto::OP_TEX_CREATE, &[1]),
            cmd(
                proto::OP_TEX_IMAGE,
                &[1, 0, RGBA16F, 2, 2, 16, a_tex_init, 32],
            ),
            cmd(proto::OP_TEX_PARAM, &[1, GL_TEXTURE_MIN_FILTER, GL_NEAREST]),
            cmd(proto::OP_TEX_PARAM, &[1, GL_TEXTURE_MAG_FILTER, GL_NEAREST]),
            cmd(proto::OP_FRAMEBUFFER_CREATE, &[1]),
            cmd(proto::OP_BIND_FRAMEBUFFER, &[FRAMEBUFFER_BOTH, 1]),
            cmd(
                proto::OP_FRAMEBUFFER_ATTACH_TEXTURE,
                &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1, 0],
            ),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_write_bytes.len() as u32,
                    0x88E4,
                    a_verts_write,
                    verts_write_bytes.len() as u32,
                ],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_POINTER, &[0, 4, 0x1406, 0, 0, 0, 1]),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_VIEWPORT, &[0, 0, 2, 2]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]), // GL_TRIANGLES
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        // -- TEX_COPY_IMAGE: fresh destination texture (id 2), level 0.
        // Used to reach the zero-copy `copy_texture_to_texture` fast
        // path, which `wgpu` would panic on for a format mismatch
        // against the always-`Rgba8Unorm` destination this creates.
        {
            let copy = vec![
                cmd(proto::OP_TEX_CREATE, &[2]),
                cmd(proto::OP_TEX_COPY_IMAGE, &[2, 0, RGBA8, 0, 0, 2, 2]),
            ];
            submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &copy);
            let tex = renderer.textures[&(Namespace::Private(0), 2)]
                .texture
                .clone();
            let raw = renderer
                .copy_texture_rect_to_cpu_face(&tex, 0, 0, 0, 0, 2, 2, 4)
                .unwrap();
            assert_eq!(
                &raw[0..4],
                &[255u8, 128, 0, 255][..],
                "TEX_COPY_IMAGE from an RGBA16F source must clamp-convert \
                 to RGBA8 (2.0 -> 255, 0.5 -> 128, -1.0 -> 0, 1.0 -> 255), \
                 not panic or misread the source as 4 bytes/texel: {raw:?}"
            );
        }

        // -- TEX_COPY_SUBIMAGE: an existing 4x4 RGBA8 texture (id 3),
        // copying the 2x2 RGBA16F source into its (1,1) sub-rectangle.
        // This entry point has no CPU fallback at all before this fix --
        // only the always-mismatched `copy_texture_to_texture`.
        {
            let sub = vec![
                cmd(proto::OP_TEX_CREATE, &[3]),
                cmd(
                    proto::OP_TEX_IMAGE,
                    &[3, 0, RGBA8, 4, 4, 16, a_sub_init, 64],
                ),
                cmd(
                    proto::OP_TEX_COPY_SUBIMAGE,
                    &[3, 0, 1, 1, 0, 0, 2, 2],
                ),
            ];
            submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &sub);
            let tex = renderer.textures[&(Namespace::Private(0), 3)]
                .texture
                .clone();
            let raw = renderer
                .copy_texture_rect_to_cpu_face(&tex, 0, 0, 1, 1, 2, 2, 4)
                .unwrap();
            assert_eq!(
                &raw[0..4],
                &[255u8, 128, 0, 255][..],
                "TEX_COPY_SUBIMAGE from an RGBA16F source must clamp-convert \
                 into the existing destination level's sub-rectangle, \
                 the same as TEX_COPY_IMAGE: {raw:?}"
            );
            // The untouched corner (0,0) must stay the pre-existing
            // baseline black, confirming this only wrote the targeted
            // sub-rectangle.
            let corner = renderer
                .copy_texture_rect_to_cpu_face(&tex, 0, 0, 0, 0, 1, 1, 4)
                .unwrap();
            assert_eq!(&corner[0..4], &[0u8, 0, 0, 0][..]);
        }

        // -- BLIT_FRAMEBUFFER: the RGBA16F framebuffer (still bound as
        // both read and draw above) blitted into a plain RGBA8
        // renderbuffer-backed framebuffer. `cpu_blit_color`'s own CPU
        // round trip had the same hardcoded-4-bytes/texel bug as TEX_
        // COPY_IMAGE's slow path.
        {
            let blit = vec![
                cmd(proto::OP_FRAMEBUFFER_CREATE, &[2]),
                cmd(proto::OP_BIND_FRAMEBUFFER, &[DRAW_FRAMEBUFFER, 2]),
                cmd(proto::OP_RENDERBUFFER_CREATE, &[1]),
                cmd(proto::OP_RENDERBUFFER_STORAGE_COLOR, &[1, 2, 2, A8R8G8B8]),
                cmd(
                    proto::OP_FRAMEBUFFER_ATTACH_RENDERBUFFER,
                    &[DRAW_FRAMEBUFFER, COLOR_ATTACHMENT0, 1],
                ),
                cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 1]),
                cmd(
                    proto::OP_BLIT_FRAMEBUFFER,
                    &[0, 0, 2, 2, 0, 0, 2, 2, proto::CLEAR_MASK_COLOR, NEAREST],
                ),
            ];
            submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &blit);

            let dest = 0x4000u32;
            let readback = vec![
                // `op_read_pixels` unconditionally resolves `state.draw_
                // surface()` up front -- a throwaway surface satisfies
                // that, with no effect on which attachment READ_PIXELS
                // actually reads from (still framebuffer 2's colour
                // attachment, via the READ target bound above).
                cmd(proto::OP_SURFACE_DEFINE, &[8, 2, 2, 8, A8R8G8B8, 0, 0]),
                cmd(proto::OP_SET_DRAW_SURFACE, &[8]),
                cmd(proto::OP_BIND_FRAMEBUFFER, &[READ_FRAMEBUFFER, 2]),
                cmd(proto::OP_READ_BUFFER, &[COLOR_ATTACHMENT0]),
                cmd(
                    proto::OP_READ_PIXELS,
                    &[0, 0, 1, 1, A8R8G8B8, 4, 0, dest, 4],
                ),
            ];
            submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &readback);
            let pixels = mem.read(MemLoc::Aperture(dest), 4).unwrap().to_vec();
            let expect = encode_pixel(WireSurfaceFormat::A8r8g8b8, [255, 128, 0, 255]).unwrap();
            assert_eq!(
                pixels.as_slice(),
                expect.as_slice(),
                "BLIT_FRAMEBUFFER from an RGBA16F source must clamp-convert \
                 via cpu_blit_color's shared helper, not misread the \
                 source as 4 bytes/texel: {pixels:?}"
            );
        }
    }

    #[test]
    fn tex_generate_mips_on_rgba32f_averages_real_float_values() {
        // G8: unlike depth, TEX_GENERATE_MIPS is unrestricted for
        // float/half-float formats -- averaging real floating-point
        // texel values (here as plain as a 32-bit format's own channel
        // layout gets, no quantization to a byte at any point) has a
        // well-defined answer, proven here against a value no 8-bit
        // channel could even represent (12.0, far outside 0..1).
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        const RGBA32F: u32 = 13; // TexFormat::Rgba32F's own wire value.

        // Four texels, red channel 0.0/4.0/8.0/12.0, G/B/A all 0 --
        // level 1 (1x1) must be their plain average, 6.0, in every
        // channel R averages to, not a rounded/clamped approximation.
        let texels: [f32; 4] = [0.0, 4.0, 8.0, 12.0];
        let mut init = Vec::with_capacity(4 * 16);
        for &r in &texels {
            init.extend_from_slice(&r.to_be_bytes());
            init.extend_from_slice(&0.0f32.to_be_bytes());
            init.extend_from_slice(&0.0f32.to_be_bytes());
            init.extend_from_slice(&0.0f32.to_be_bytes());
        }

        let a_init = 0x1000u32;
        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_init), &init);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let commands = vec![
            cmd(proto::OP_TEX_CREATE, &[1]),
            cmd(proto::OP_TEX_IMAGE, &[1, 0, RGBA32F, 2, 2, 32, a_init, 64]),
            cmd(proto::OP_TEX_GENERATE_MIPS, &[1]),
        ];
        submit_commands_ctx(&mut ctx, &mut renderer, &mut mem, &commands);

        let tex = renderer.textures[&(Namespace::Private(0), 1)]
            .texture
            .clone();
        let raw = renderer
            .copy_texture_rect_to_cpu_aspect(&tex, 1, 0, 0, 1, 1, wgpu::TextureAspect::All, 16)
            .unwrap();
        let px = gpu_bytes_to_rgba_f32(wgpu::TextureFormat::Rgba32Float, &raw[0..16]);
        assert_eq!(
            px,
            [6.0, 0.0, 0.0, 0.0],
            "level 1's red channel must be the plain average of 0.0/4.0/8.0/12.0 \
             (6.0), a value no 8-bit channel could even represent -- proving \
             real float averaging, not a quantized box filter: {px:?}"
        );
    }

    /// A single real `BC1`/`DXT1` block (G9), hand-derived against the
    /// Khronos `EXT_texture_compression_s3tc` layout: `color0` (RGB565 LE)
    /// `0xF800` = pure red, `color1` LE `0x0000` = black. Since `color0`'s
    /// `u16` value is strictly greater than `color1`'s, this is the
    /// ordinary 4-colour interpolation mode (not DXT1's alpha/3-colour
    /// mode, which only triggers when `color0 <= color1`), so every
    /// 2-bit index selects among `{color0, color1, 2/3 c0 + 1/3 c1, 1/3
    /// c0 + 2/3 c1}` with no transparency involved. All 16 indices are
    /// `0` (every pixel picks `color0`), making the whole 4x4 block a
    /// solid expand(5-bit 31)=255 red: `(255, 0, 0)`.
    const BC1_SOLID_RED_BLOCK: [u8; 8] = [0x00, 0xF8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];

    /// `TEX_IMAGE`/`draw_prog` end-to-end for `BC1` (G9): uploads the
    /// hand-derived solid-red block above as a 4x4 texture, samples it at
    /// the quad's centre, and confirms the GPU's own BC1 decoder (not
    /// this module's -- there is no decode step at all, see
    /// `decode_wire_compressed`'s doc comment) reproduces the same solid
    /// red `write_level_rect_face`'s uncompressed path would have. Skips
    /// gracefully if this adapter lacks `TEXTURE_COMPRESSION_BC`, the
    /// same latitude `TEXFMT_SUPPORTED`'s own eager adapter probe
    /// (`board.rs`'s `probe_bc_compression_supported`) already grants a
    /// real guest.
    #[test]
    fn draw_prog_samples_a_bc1_texture_and_reproduces_its_decoded_colour() {
        let renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };
        if !renderer.bc_compression_supported {
            eprintln!("skipping: this adapter lacks TEXTURE_COMPRESSION_BC");
            return;
        }
        let mut renderer = renderer;

        const BC1: u32 = 23; // TexFormat::Bc1's own wire value.
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;
        const GL_NEAREST: u32 = 0x2600;
        const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
        const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;

        let vs_src = b"attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let fs_src = b"precision mediump float;\nuniform sampler2D tex;\nvoid main() { gl_FragColor = texture2D(tex, vec2(0.5, 0.5)); }\n";
        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_tex = 0x1200u32;
        let a_verts = 0x2000u32;

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_tex), &BC1_SOLID_RED_BLOCK);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
        let commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_TEX_CREATE, &[1]),
            cmd(
                proto::OP_TEX_IMAGE,
                &[1, 0, BC1, 4, 4, 8, a_tex, BC1_SOLID_RED_BLOCK.len() as u32],
            ),
            cmd(proto::OP_TEX_PARAM, &[1, GL_TEXTURE_MIN_FILTER, GL_NEAREST]),
            cmd(proto::OP_TEX_PARAM, &[1, GL_TEXTURE_MAG_FILTER, GL_NEAREST]),
            cmd(proto::OP_TEX_BIND, &[0, 1]),
            cmd(proto::OP_SURFACE_DEFINE, &[1, 4, 4, 16, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_bytes.len() as u32,
                    0x88E4,
                    a_verts,
                    verts_bytes.len() as u32,
                ],
            ),
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[0, 4, GL_FLOAT, 0, 0, 0, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_UNIFORM_SAMPLER, &[1, 0, 0]),
            cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6]), // GL_TRIANGLES
        ];
        // `TEXFMT_SUPPORTED` bit 23 (BC1) is conditional on the real
        // adapter's `TEXTURE_COMPRESSION_BC` feature (`board.rs`'s
        // `probe_bc_compression_supported`), not set in `ring::
        // DeviceConfig::default()` -- unlike `submit_commands_ctx`'s
        // other callers, this test must build its own config with the
        // bit set, exactly as a real device would once the adapter
        // probe confirms support (already checked above).
        let mut config = super::super::ring::DeviceConfig::default();
        config.texfmt_supported |= 1 << BC1;
        let mut ring: Vec<u8> = commands.concat();
        let total = ring.len() as u32;
        ring.resize(ring.len() + 4, 0);
        let mut out = Vec::new();
        ctx.submit(&ring, total, &config, &mut out);
        assert_eq!(ctx.error_code, 0, "unexpected protocol error");
        assert_eq!(
            ctx.state.gl_error(),
            state::GL_NO_ERROR,
            "unexpected GL error"
        );
        let errs = renderer.execute(&out, &mut mem);
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");

        let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
        let centre = &pixels[(2 * 4 + 2) * 4..][..4];
        assert_eq!(
            centre,
            [255, 0, 0, 255],
            "sampling a solid-red BC1 block must reproduce (255, 0, 0): {centre:?}"
        );
    }

    /// `TEX_PARAMF`'s `TEXTURE_LOD_BIAS` end to end: previously accepted
    /// and stored but with no rendering effect at all (the gap this
    /// closes). A 2-level mipmapped texture (level 0 red, level 1
    /// green), sampled through a genuine interpolated `varying vec2 uv`
    /// (NOT a GLSL compile-time-constant coordinate, unlike the BC1
    /// test above's own `vec2(0.5, 0.5)` literal -- caught the hard way,
    /// not assumed: an earlier version of this test used a constant
    /// coordinate and the bias had no visible effect on this adapter's
    /// backend, even though `apply_lod_bias`'s own rewrite was confirmed
    /// correct by direct module inspection -- a real compile-time
    /// constant-folding divergence specific to a `textureSampleBias`
    /// call whose coordinate never actually varies, not a bug in this
    /// feature). The quad maps 1:1 onto the 4x4 draw surface/4x4 base
    /// texture, so the implicit, derivative-based LOD GLSL computes is
    /// `0` everywhere, same as the texel:pixel ratio implies -- selects
    /// level 0 (red) with no bias, and level 1 (green) once
    /// `TEXTURE_LOD_BIAS` pushes the effective LOD past `1.0`. Proves
    /// the bias genuinely changes WHICH mip a real draw samples, not
    /// just that the generated shader still compiles.
    #[test]
    fn draw_prog_tex_lod_bias_selects_a_different_mip_level() {
        let mut renderer = match Renderer::new() {
            Ok(r) => r,
            Err(RenderError::NoAdapter) => {
                eprintln!("skipping: no wgpu adapter available");
                return;
            }
            Err(e) => panic!("unexpected renderer error: {e}"),
        };

        const RGBA8: u32 = 0;
        const A8R8G8B8: u32 = 5;
        const GL_VERTEX_SHADER: u32 = 0x8B31;
        const GL_FRAGMENT_SHADER: u32 = 0x8B30;
        const GL_FLOAT: u32 = 0x1406;
        const GL_NEAREST: u32 = 0x2600;
        const GL_LINEAR_MIPMAP_NEAREST: u32 = 0x2701;
        const GL_TEXTURE_MIN_FILTER: u32 = 0x2801;
        const GL_TEXTURE_MAG_FILTER: u32 = 0x2800;
        const GL_TEXTURE_LOD_BIAS_EXT: u32 = 0x8501;

        let vs_src = b"attribute vec4 position;\nvarying vec2 uv;\nvoid main() { gl_Position = position; uv = position.xy * 0.5 + 0.5; }\n";
        let fs_src = b"precision mediump float;\nvarying vec2 uv;\nuniform sampler2D tex;\nvoid main() { gl_FragColor = texture2D(tex, uv); }\n";
        #[rustfmt::skip]
        let verts: Vec<f32> = vec![
            -1.0, -1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
             1.0, -1.0, 0.0, 1.0,
             1.0,  1.0, 0.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let verts_bytes: Vec<u8> = verts.iter().flat_map(|f| f.to_be_bytes()).collect();

        let a_vs = 0x1000u32;
        let a_fs = 0x1100u32;
        let a_level0 = 0x1200u32; // 4x4 RGBA8, red
        let a_level1 = 0x1300u32; // 2x2 RGBA8, green
        let a_verts = 0x2000u32;

        let red_4x4 = [255u8, 0, 0, 255].repeat(16);
        let green_2x2 = [0u8, 255, 0, 255].repeat(4);

        let mut mem = TestMemory::new(65536);
        mem.write(MemLoc::Aperture(a_vs), vs_src);
        mem.write(MemLoc::Aperture(a_fs), fs_src);
        mem.write(MemLoc::Aperture(a_level0), &red_4x4);
        mem.write(MemLoc::Aperture(a_level1), &green_2x2);
        mem.write(MemLoc::Aperture(a_verts), &verts_bytes);

        let base_commands = vec![
            cmd(proto::OP_SHADER_CREATE, &[1, GL_VERTEX_SHADER]),
            cmd(proto::OP_SHADER_CREATE, &[2, GL_FRAGMENT_SHADER]),
            cmd(proto::OP_SHADER_SOURCE, &[1, a_vs, vs_src.len() as u32]),
            cmd(proto::OP_SHADER_SOURCE, &[2, a_fs, fs_src.len() as u32]),
            cmd(proto::OP_SHADER_COMPILE, &[1]),
            cmd(proto::OP_SHADER_COMPILE, &[2]),
            cmd(proto::OP_PROGRAM_CREATE, &[1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 1]),
            cmd(proto::OP_PROGRAM_ATTACH, &[1, 2]),
            cmd(proto::OP_PROGRAM_LINK, &[1]),
            cmd(proto::OP_USE_PROGRAM, &[1]),
            cmd(proto::OP_TEX_CREATE, &[1]),
            cmd(
                proto::OP_TEX_IMAGE,
                &[1, 0, RGBA8, 4, 4, 16, a_level0, red_4x4.len() as u32],
            ),
            cmd(
                proto::OP_TEX_IMAGE,
                &[1, 1, RGBA8, 2, 2, 8, a_level1, green_2x2.len() as u32],
            ),
            cmd(
                proto::OP_TEX_PARAM,
                &[1, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_NEAREST],
            ),
            cmd(proto::OP_TEX_PARAM, &[1, GL_TEXTURE_MAG_FILTER, GL_NEAREST]),
            cmd(proto::OP_TEX_BIND, &[0, 1]),
            cmd(proto::OP_SURFACE_DEFINE, &[1, 4, 4, 16, A8R8G8B8, 0, 0]),
            cmd(proto::OP_SET_DRAW_SURFACE, &[1]),
            cmd(proto::OP_BUFFER_CREATE, &[1]),
            cmd(
                proto::OP_BUFFER_DATA,
                &[
                    1,
                    verts_bytes.len() as u32,
                    0x88E4,
                    a_verts,
                    verts_bytes.len() as u32,
                ],
            ),
            cmd(
                proto::OP_VERTEX_ATTRIB_POINTER,
                &[0, 4, GL_FLOAT, 0, 0, 0, 1],
            ),
            cmd(proto::OP_VERTEX_ATTRIB_ENABLE, &[0, 1]),
            cmd(proto::OP_UNIFORM_SAMPLER, &[1, 0, 0]),
        ];

        let mut run = |extra: Vec<Vec<u8>>| -> [u8; 4] {
            let mut ctx = super::super::dispatch::Context::new(state::Limits::default());
            let mut commands = base_commands.clone();
            commands.extend(extra);
            commands.push(cmd(proto::OP_DRAW_ARRAYS_PROG, &[4, 0, 6])); // GL_TRIANGLES
            let mut ring: Vec<u8> = commands.concat();
            let total = ring.len() as u32;
            ring.resize(ring.len() + 4, 0);
            let mut out = Vec::new();
            ctx.submit(
                &ring,
                total,
                &super::super::ring::DeviceConfig::default(),
                &mut out,
            );
            assert_eq!(ctx.error_code, 0, "unexpected protocol error");
            assert_eq!(
                ctx.state.gl_error(),
                state::GL_NO_ERROR,
                "unexpected GL error"
            );
            let errs = renderer.execute(&out, &mut mem);
            assert!(errs.is_empty(), "unexpected errors: {errs:?}");
            let (_, _, pixels) = renderer.read_surface_rgba8(1).unwrap();
            pixels[(2 * 4 + 2) * 4..][..4].try_into().unwrap()
        };

        let no_bias = run(vec![]);
        assert_eq!(
            no_bias,
            [255, 0, 0, 255],
            "with no bias, a constant-coordinate sample's implicit LOD is 0 -- \
             level 0 (red): {no_bias:?}"
        );

        let biased = run(vec![cmd(
            proto::OP_TEX_PARAMF,
            &[1, GL_TEXTURE_LOD_BIAS_EXT, 2.0f32.to_bits()],
        )]);
        assert_eq!(
            biased,
            [0, 255, 0, 255],
            "TEXTURE_LOD_BIAS 2.0 must push the effective LOD past 1.0, \
             selecting level 1 (green) instead: {biased:?}"
        );
    }
}
