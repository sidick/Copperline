// SPDX-License-Identifier: GPL-3.0-or-later

//! The per-context OpenGL 1.x state machine for C3D. See
//! `docs/internals/c3d.md` -- the contract this module implements exactly
//! -- in particular "Context register pages", "Raster state", "Matrix",
//! "Lighting, clipping and texgen", "Textures", "Current vertex state" and
//! "Surfaces". This module holds nothing but plain, typed device state: no
//! GPU types, no rasterisation, no pixel data, no ring decoding and no
//! wire parsing.
//!
//! ## Interface boundary
//!
//! `proto.rs` owns the wire encoding (opcodes, raw payload words);
//! `ring.rs` decodes commands off that wire and calls the typed setters
//! here. Every enumerant this module accepts is therefore a **typed**
//! value, not a raw `u32` -- the wire-to-type conversion lives in each
//! enum's `from_gl`/`from_wire` constructor, and a caller (`ring.rs`) turns
//! a `None` from one of those into `GL_INVALID_ENUM` itself by calling
//! [`State::raise_gl_error`]. This module never parses a command payload.
//! It imports exactly one thing from `proto`: [`proto::ErrorCode`], for
//! the two *protocol* errors (`E_NO_SURFACE`, `E_BAD_RECT`) that depend on
//! live context state only this module has -- see "Protocol errors this
//! module raises" below. It never imports `ring`.
//!
//! `from_gl` values are the public Khronos OpenGL registry's enumerants
//! (`GL_LESS` = `0x0203` and so on -- these are the wire values a real GL
//! driver would use, and are cited in comments next to each arm).
//! `from_wire` is used instead for enums that are this device's own
//! numbering (texture/surface pixel formats), which are not GL enumerants
//! at all.
//!
//! ## Protocol errors this module raises
//!
//! Almost every protocol error (`docs/internals/c3d.md`'s "Protocol
//! errors" table) is a framing or decode concern that belongs to
//! `ring.rs` alone. Two are not: `E_NO_SURFACE` (a draw, `CLEAR`,
//! `SURFACE_READBACK` or `SURFACE_UPLOAD` with no draw surface bound) and
//! `E_BAD_RECT` (a rectangle not wholly inside the surface it acts on, for
//! `SURFACE_UPLOAD`, `SURFACE_READBACK` and `READ_PIXELS`) both depend on
//! the current draw surface's existence and shape, which is exactly the
//! state this module owns and `ring.rs` does not. [`State::require_draw_surface`]
//! and [`State::check_rect`]/[`State::check_draw_surface_rect`] expose
//! those checks as a plain `Result<_, proto::ErrorCode>` -- a return path
//! entirely separate from the `GlError` first-error-wins latch, per the
//! spec's "Errors" section keeping the two classes apart (different
//! acknowledgement registers, `ERROR_ACK` vs `GL_ERROR_ACK`, and different
//! consumers). `SCISSOR`/`VIEWPORT` are deliberately not rectangle-checked
//! this way: GL clamps those instead of erroring.
//!
//! ## Fixed enumerant counts vs. board-configured limits
//!
//! GL 1.1 defines exactly eight lights (`GL_LIGHT0`..`GL_LIGHT7`) and six
//! user clip planes (`GL_CLIP_PLANE0`..`GL_CLIP_PLANE5`) as enumerants, so
//! [`LightId`] and [`ClipPlaneId`] (the wire-decoded selectors) cap out
//! there regardless of what a board advertises -- `GL_LIGHT0 + 8` is
//! simply not a value GL defines. The board's `MAX_LIGHTS`/
//! `MAX_CLIP_PLANES` registers are nonetheless genuine per-board limits on
//! how many of those are actually backed by storage (a device is free to
//! report fewer, though the spec requires at least 8/6 under
//! `CAP_TRANSFORM`), so [`Limits::max_lights`]/[`Limits::max_clip_planes`]
//! size [`Lights`]/[`ClipPlanes`] and [`Enables`]'s per-light/per-plane
//! vectors at construction; an index at or past the configured count is a
//! silent no-op here (the `E_LIMIT` protocol error for it is `ring.rs`'s
//! job, mirroring how out-of-range texture units are already handled).
//! Texture units and matrix stack depths are configured the same way via
//! [`Limits`], for the same reason: no GL enumerant caps them either.
//!
//! ## Determinism
//!
//! Every floating-point operation here (matrix multiply, `ROTATE`'s
//! trigonometry, plane transforms) uses plain `f32`/`f64` arithmetic with
//! no fused multiply-add (`mul_add` is not guaranteed to lower identically
//! across targets), and `ROTATE`'s `sin`/`cos` are computed in `f64` with
//! the whole rotation matrix narrowed to `f32` in a single step at the end
//! rather than per-term, so that most of a libm rounding difference is
//! absorbed before it can matter. This is **not a claim of bit-exact
//! `sin`/`cos` across targets**: they are libm calls, Rust uses the
//! system libm natively but its own implementation on
//! `wasm32-unknown-unknown`, and the two can differ in the last ulp. The
//! single narrowing step hides almost all of that difference but not
//! provably -- an `f64` result sitting exactly on an `f32` rounding
//! boundary can still round a different way per target. That is the
//! guarantee the specification states: floating-point results are
//! reproducible per implementation and per platform, not across
//! platforms, the same scope Copperline's MPEG audio decoder carries and
//! for the same reason (see `docs/internals/c3d.md`'s "Determinism and
//! timing" and `docs/internals/mhi.md`). An implementation wanting
//! cross-platform bit-exactness would have to supply its own
//! transcendentals; the specification does not require it.

use crate::c3d::proto::ErrorCode;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::rc::Rc;

/// Which namespace a context's five shareable object kinds (textures,
/// shaders, programs, buffers, renderbuffers) and sync objects currently
/// resolve `id`s against -- see c3d.md's "Cross-context sharing
/// (CAP_SHARED_CONTEXTS)". `Private` names one context by its board-slot
/// index (stable identity distinct from every other context, shared or
/// not); `Shared` names a `CTX_SHARE_GROUP` value. Two `Private` contexts
/// never alias each other even if constructed with the same `Limits`;
/// two `Shared` members with the same group id always do.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum Namespace {
    Private(u32),
    Shared(u32),
}

/// `CAP_SHARED_CONTEXTS`'s shareable sync-object kind (`FENCE_SYNC_CREATE`/
/// `WAIT_SYNC`/`SYNC_STATUS`'s wire equivalent of `glFenceSync`/
/// `glWaitSync`/`glGetSynciv`). `signalled` becomes `true` the moment the
/// creating context's `FENCE_SYNC_CREATE` is dispatched: this
/// implementation's `Context::submit`/`Renderer::execute` are fully
/// synchronous within one doorbell, so "every command this context
/// submitted before this one has taken effect" is already satisfied by
/// the time dispatch sees the opcode at all -- no deferred-fence
/// bookkeeping is needed the way a real, pipelined GPU would need.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct SyncObject {
    pub signalled: bool,
}

/// One of the five shareable object kinds' or sync objects' live storage:
/// an `Rc<RefCell<_>>` so every context in a share group aliases the
/// *same* map, while [`State::clone`] (used only to snapshot a
/// `RenderOp`'s state at its exact dispatch moment -- see
/// `dispatch.rs`'s and `render.rs`'s doc comments on why every
/// state-dependent `RenderOp` carries its own snapshot) deliberately
/// freezes a deep, independent copy of the map's *current contents*
/// rather than cloning the `Rc` handle. Losing that distinction would
/// silently reintroduce a cross-context variant of the exact staleness
/// bug that snapshot discipline exists to prevent: a RenderOp dispatched
/// before some *other* context's later mutation must never observe it.
type Shared<T> = Rc<RefCell<T>>;

// ---------------------------------------------------------------------
// GL errors (docs/internals/c3d.md, "GL errors")
// ---------------------------------------------------------------------

/// A GL-semantic error, tracked per context with first-error-wins
/// semantics (`GL_ERROR`/`GL_ERROR_ACK` in the spec's register table).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlError {
    InvalidEnum,
    InvalidValue,
    InvalidOperation,
    StackOverflow,
    StackUnderflow,
    OutOfMemory,
    /// A draw, `CLEAR`, `READ_PIXELS`, copy-to-texture command, or
    /// `BLIT_FRAMEBUFFER` against a framebuffer whose `FRAMEBUFFER_STATUS`
    /// is not `FRAMEBUFFER_COMPLETE` -- required detection, per c3d.md's
    /// GL errors section (not merely "possibly", as an earlier draft of
    /// that text understated it).
    InvalidFramebufferOperation,
}

impl GlError {
    /// The GL enumerant `GL_ERROR` reports, per the spec's `GL_ERROR`
    /// register description.
    pub fn to_gl(self) -> u32 {
        match self {
            GlError::InvalidEnum => 0x0500,
            GlError::InvalidValue => 0x0501,
            GlError::InvalidOperation => 0x0502,
            GlError::StackOverflow => 0x0503,
            GlError::StackUnderflow => 0x0504,
            GlError::OutOfMemory => 0x0505,
            GlError::InvalidFramebufferOperation => 0x0506,
        }
    }
}

/// `GL_NO_ERROR`.
pub const GL_NO_ERROR: u32 = 0x0000;

// ---------------------------------------------------------------------
// Small typed enums, one per GL enumerant group this device accepts.
// ---------------------------------------------------------------------

macro_rules! gl_enum {
    (
        $(#[$meta:meta])*
        $name:ident { $($variant:ident = $value:expr),+ $(,)? }
    ) => {
        $(#[$meta])*
        #[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
        pub enum $name {
            $($variant),+
        }

        impl $name {
            /// Decode a wire value as a Khronos OpenGL registry enumerant.
            /// `None` is what a caller (`ring.rs`) turns into
            /// `GL_INVALID_ENUM`.
            pub fn from_gl(value: u32) -> Option<Self> {
                match value {
                    $($value => Some($name::$variant)),+,
                    _ => None,
                }
            }

            /// The wire value this variant decodes from.
            pub fn to_gl(self) -> u32 {
                match self {
                    $($name::$variant => $value),+
                }
            }
        }
    };
}

gl_enum! {
    /// `BLEND_FUNC`/`BLEND_FUNC_SEPARATE` factors.
    BlendFactor {
        Zero = 0x0000,                 // GL_ZERO
        One = 0x0001,                  // GL_ONE
        SrcColor = 0x0300,             // GL_SRC_COLOR
        OneMinusSrcColor = 0x0301,     // GL_ONE_MINUS_SRC_COLOR
        SrcAlpha = 0x0302,             // GL_SRC_ALPHA
        OneMinusSrcAlpha = 0x0303,     // GL_ONE_MINUS_SRC_ALPHA
        DstAlpha = 0x0304,             // GL_DST_ALPHA
        OneMinusDstAlpha = 0x0305,     // GL_ONE_MINUS_DST_ALPHA
        DstColor = 0x0306,             // GL_DST_COLOR
        OneMinusDstColor = 0x0307,     // GL_ONE_MINUS_DST_COLOR
        SrcAlphaSaturate = 0x0308,     // GL_SRC_ALPHA_SATURATE
        // The four constant-colour factors, added alongside BLEND_COLOR
        // (spec draft 0.19, opcode 0x021E) -- see c3d.md's draft history.
        ConstantColor = 0x8001,            // GL_CONSTANT_COLOR
        OneMinusConstantColor = 0x8002,    // GL_ONE_MINUS_CONSTANT_COLOR
        ConstantAlpha = 0x8003,            // GL_CONSTANT_ALPHA
        OneMinusConstantAlpha = 0x8004,    // GL_ONE_MINUS_CONSTANT_ALPHA
    }
}

gl_enum! {
    /// `BLEND_EQUATION` modes.
    BlendEquation {
        FuncAdd = 0x8006,              // GL_FUNC_ADD
        Min = 0x8007,                  // GL_MIN
        Max = 0x8008,                  // GL_MAX
        FuncSubtract = 0x800A,         // GL_FUNC_SUBTRACT
        FuncReverseSubtract = 0x800B,  // GL_FUNC_REVERSE_SUBTRACT
    }
}

gl_enum! {
    /// `CLIP_CONTROL`'s depth-range convention (G10,
    /// `GL_EXT_clip_control`). No origin variant -- `GL_UPPER_LEFT_EXT`
    /// is out of scope, see `c3d.md`'s `CLIP_CONTROL` row.
    ClipControl {
        NegativeOneToOne = 0x935E,  // GL_NEGATIVE_ONE_TO_ONE_EXT
        ZeroToOne = 0x935F,         // GL_ZERO_TO_ONE_EXT
    }
}

gl_enum! {
    /// `DEPTH_FUNC`/`ALPHA_FUNC` comparison functions.
    CompareFunc {
        Never = 0x0200,     // GL_NEVER
        Less = 0x0201,      // GL_LESS
        Equal = 0x0202,     // GL_EQUAL
        Lequal = 0x0203,    // GL_LEQUAL
        Greater = 0x0204,   // GL_GREATER
        Notequal = 0x0205,  // GL_NOTEQUAL
        Gequal = 0x0206,    // GL_GEQUAL
        Always = 0x0207,    // GL_ALWAYS
    }
}

/// `DEPTH_FUNC`'s argument type. A separate alias from [`CompareFunc`]
/// (which also serves `ALPHA_FUNC`) purely for call-site clarity; the wire
/// values and accepted set are identical.
pub type DepthFunc = CompareFunc;
/// `ALPHA_FUNC`'s argument type; see [`DepthFunc`].
pub type AlphaFunc = CompareFunc;
/// `STENCIL_FUNC`'s `func` argument; see [`DepthFunc`]. `CAP_PROGRAMMABLE`.
pub type StencilCompareFunc = CompareFunc;

gl_enum! {
    /// `STENCIL_OP`'s `fail`/`zfail`/`zpass` arguments, `CAP_PROGRAMMABLE`.
    StencilOp {
        Zero = 0x0000,     // GL_ZERO
        Keep = 0x1E00,     // GL_KEEP
        Replace = 0x1E01,  // GL_REPLACE
        Incr = 0x1E02,     // GL_INCR
        Decr = 0x1E03,     // GL_DECR
        Invert = 0x150A,   // GL_INVERT
        IncrWrap = 0x8507, // GL_INCR_WRAP
        DecrWrap = 0x8508, // GL_DECR_WRAP
    }
}

gl_enum! {
    /// `CULL_FACE` mode, and the `face` argument of `MATERIAL`,
    /// `COLOR_MATERIAL` and `POLYGON_MODE`.
    Face {
        Front = 0x0404,         // GL_FRONT
        Back = 0x0405,          // GL_BACK
        FrontAndBack = 0x0408,  // GL_FRONT_AND_BACK
    }
}

gl_enum! {
    /// `FRONT_FACE` winding.
    FrontFace {
        Cw = 0x0900,   // GL_CW
        Ccw = 0x0901,  // GL_CCW
    }
}

gl_enum! {
    /// `SHADE_MODEL`.
    ShadeModel {
        Flat = 0x1D00,    // GL_FLAT
        Smooth = 0x1D01,  // GL_SMOOTH
    }
}

gl_enum! {
    /// `FOG_MODE`.
    FogMode {
        Exp = 0x0800,     // GL_EXP
        Exp2 = 0x0801,    // GL_EXP2
        Linear = 0x2601,  // GL_LINEAR
    }
}

gl_enum! {
    /// `TEX_ENV`'s `TEXTURE_ENV_MODE` values.
    TexEnvMode {
        Add = 0x0104,       // GL_ADD
        Replace = 0x1E01,   // GL_REPLACE
        Modulate = 0x2100,  // GL_MODULATE
        Decal = 0x2101,     // GL_DECAL
        Blend = 0x2201,     // GL_BLEND
    }
}

gl_enum! {
    /// `TEX_PARAM`'s `TEXTURE_MIN_FILTER`/`TEXTURE_MAG_FILTER` values.
    /// The four mipmap modes are only meaningful for `MIN_FILTER`; a
    /// caller that receives one for `MAG_FILTER` treats it as this
    /// device's own error (the spec doesn't separate the two argument
    /// domains, matching GL, which also technically allows it and simply
    /// specifies mipmap `MAG_FILTER` values are never sampled that way).
    TexFilter {
        Nearest = 0x2600,               // GL_NEAREST
        Linear = 0x2601,                // GL_LINEAR
        NearestMipmapNearest = 0x2700,  // GL_NEAREST_MIPMAP_NEAREST
        LinearMipmapNearest = 0x2701,   // GL_LINEAR_MIPMAP_NEAREST
        NearestMipmapLinear = 0x2702,   // GL_NEAREST_MIPMAP_LINEAR
        LinearMipmapLinear = 0x2703,    // GL_LINEAR_MIPMAP_LINEAR
    }
}

gl_enum! {
    /// `TEX_PARAM`'s `TEXTURE_WRAP_S`/`TEXTURE_WRAP_T` values. `CLAMP` is
    /// accepted on the wire but always behaves as `CLAMP_TO_EDGE` (no
    /// border colour); see [`TexWrap::effective`].
    TexWrap {
        Clamp = 0x2900,         // GL_CLAMP
        Repeat = 0x2901,        // GL_REPEAT
        ClampToEdge = 0x812F,   // GL_CLAMP_TO_EDGE
        MirroredRepeat = 0x8370, // GL_MIRRORED_REPEAT
    }
}

impl TexWrap {
    /// The wrap behaviour actually applied: the spec requires `CLAMP` to
    /// behave exactly as `CLAMP_TO_EDGE`, with no border colour ever
    /// introduced ("Textures", the paragraph after `TEX_PARAM`).
    pub fn effective(self) -> TexWrap {
        match self {
            TexWrap::Clamp => TexWrap::ClampToEdge,
            other => other,
        }
    }
}

gl_enum! {
    /// `POLYGON_MODE` mode.
    PolygonMode {
        Point = 0x1B00,  // GL_POINT
        Line = 0x1B01,   // GL_LINE
        Fill = 0x1B02,   // GL_FILL
    }
}

gl_enum! {
    /// `TEXGEN`'s mode argument.
    TexGenMode {
        EyeLinear = 0x2400,     // GL_EYE_LINEAR
        ObjectLinear = 0x2401,  // GL_OBJECT_LINEAR
        SphereMap = 0x2402,     // GL_SPHERE_MAP
    }
}

gl_enum! {
    /// `TEXGEN`/`TEXGEN_PLANE`'s `coord` argument.
    TexCoord {
        S = 0x2000,  // GL_S
        T = 0x2001,  // GL_T
    }
}

gl_enum! {
    /// `TEXGEN_PLANE`'s `plane` argument.
    TexGenPlaneKind {
        ObjectPlane = 0x2501,  // GL_OBJECT_PLANE
        EyePlane = 0x2502,     // GL_EYE_PLANE
    }
}

gl_enum! {
    /// `MATRIX_MODE`.
    MatrixMode {
        Modelview = 0x1700,   // GL_MODELVIEW
        Projection = 0x1701,  // GL_PROJECTION
        Texture = 0x1702,     // GL_TEXTURE
    }
}

gl_enum! {
    /// `LIGHT`'s `pname` argument.
    LightParam {
        Ambient = 0x1200,              // GL_AMBIENT
        Diffuse = 0x1201,              // GL_DIFFUSE
        Specular = 0x1202,             // GL_SPECULAR
        Position = 0x1203,             // GL_POSITION
        SpotDirection = 0x1204,        // GL_SPOT_DIRECTION
        SpotExponent = 0x1205,         // GL_SPOT_EXPONENT
        SpotCutoff = 0x1206,           // GL_SPOT_CUTOFF
        ConstantAttenuation = 0x1207,  // GL_CONSTANT_ATTENUATION
        LinearAttenuation = 0x1208,    // GL_LINEAR_ATTENUATION
        QuadraticAttenuation = 0x1209, // GL_QUADRATIC_ATTENUATION
    }
}

gl_enum! {
    /// `LIGHT`'s `light` argument: `GL_LIGHT0`..`GL_LIGHT7`.
    LightId {
        Light0 = 0x4000,
        Light1 = 0x4001,
        Light2 = 0x4002,
        Light3 = 0x4003,
        Light4 = 0x4004,
        Light5 = 0x4005,
        Light6 = 0x4006,
        Light7 = 0x4007,
    }
}

impl LightId {
    /// Index into [`Lights`]' fixed 8-element array.
    pub fn index(self) -> usize {
        (self.to_gl() - 0x4000) as usize
    }
}

gl_enum! {
    /// `CLIP_PLANE`'s `plane` argument: `GL_CLIP_PLANE0`..`GL_CLIP_PLANE5`.
    ClipPlaneId {
        ClipPlane0 = 0x3000,
        ClipPlane1 = 0x3001,
        ClipPlane2 = 0x3002,
        ClipPlane3 = 0x3003,
        ClipPlane4 = 0x3004,
        ClipPlane5 = 0x3005,
    }
}

impl ClipPlaneId {
    /// Index into [`ClipPlanes`]' fixed 6-element array.
    pub fn index(self) -> usize {
        (self.to_gl() - 0x3000) as usize
    }
}

gl_enum! {
    /// `LIGHT_MODEL`'s `pname` argument.
    LightModelParam {
        LocalViewer = 0x0B51,  // GL_LIGHT_MODEL_LOCAL_VIEWER
        TwoSide = 0x0B52,      // GL_LIGHT_MODEL_TWO_SIDE
        Ambient = 0x0B53,      // GL_LIGHT_MODEL_AMBIENT
    }
}

gl_enum! {
    /// `MATERIAL`'s `pname` argument.
    MaterialParam {
        Emission = 0x1600,          // GL_EMISSION
        Shininess = 0x1601,         // GL_SHININESS
        AmbientAndDiffuse = 0x1602, // GL_AMBIENT_AND_DIFFUSE
        Ambient = 0x1200,           // GL_AMBIENT
        Diffuse = 0x1201,           // GL_DIFFUSE
        Specular = 0x1202,          // GL_SPECULAR
    }
}

gl_enum! {
    /// `COLOR_MATERIAL`'s `mode` argument (the `MATERIAL` pnames that make
    /// sense as a tracked mode -- everything but `SHININESS`, which GL
    /// also excludes).
    ColorMaterialMode {
        Emission = 0x1600,          // GL_EMISSION
        AmbientAndDiffuse = 0x1602, // GL_AMBIENT_AND_DIFFUSE
        Ambient = 0x1200,           // GL_AMBIENT
        Diffuse = 0x1201,           // GL_DIFFUSE
        Specular = 0x1202,          // GL_SPECULAR
    }
}

gl_enum! {
    /// GL-space primitive type (`prim` on the draw opcodes). Not consumed
    /// by this module -- draw commands are `ring.rs`'s territory -- but
    /// defined here alongside the device's other typed wire enumerants.
    PrimitiveType {
        Points = 0x0000,        // GL_POINTS
        Lines = 0x0001,         // GL_LINES
        LineLoop = 0x0002,      // GL_LINE_LOOP
        LineStrip = 0x0003,     // GL_LINE_STRIP
        Triangles = 0x0004,     // GL_TRIANGLES
        TriangleStrip = 0x0005, // GL_TRIANGLE_STRIP
        TriangleFan = 0x0006,   // GL_TRIANGLE_FAN
        Quads = 0x0007,         // GL_QUADS
        QuadStrip = 0x0008,     // GL_QUAD_STRIP
        Polygon = 0x0009,       // GL_POLYGON
    }
}

/// `ENABLE`/`DISABLE` capabilities (`docs/internals/c3d.md`'s "Accepted
/// `ENABLE`/`DISABLE` caps" list). `Texture2D`/`TextureGenS`/
/// `TextureGenT` apply to whichever unit is currently `ACTIVE_UNIT` at the
/// time of the call, per the spec; `Light`/`ClipPlane` carry their own
/// index because the wire enumerant already encodes it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Capability {
    AlphaTest,
    Blend,
    CullFace,
    DepthTest,
    Dither,
    Fog,
    PolygonOffsetFill,
    ScissorTest,
    Texture2D,
    Lighting,
    Light(LightId),
    ColorMaterial,
    Normalize,
    RescaleNormal,
    ClipPlane(ClipPlaneId),
    TextureGenS,
    TextureGenT,
    /// `GL_STENCIL_TEST`. Decodes unconditionally here -- whether it is
    /// actually legal (`CAP_PROGRAMMABLE`) is a capability check
    /// `dispatch.rs`'s `Command::Enable`/`Disable` arms make with the
    /// `DeviceConfig` this module has no access to, exactly like every
    /// other capability-gated opcode group; this type only decodes the
    /// wire enumerant.
    StencilTest,
    /// `GL_TEXTURE_CUBE_MAP_SEAMLESS` (`ARB_seamless_cube_map`'s enumerant),
    /// `CAP_PROGRAMMABLE`, default **enabled**: a `samplerCube` lookup
    /// filters across a face edge into the adjacent face. Disabled, each
    /// face clamps to its own edge, GLES2's behaviour. Gated like
    /// `StencilTest`, in `dispatch.rs`.
    CubeMapSeamless,
}

impl Capability {
    /// Decode `cap` as a Khronos OpenGL registry enumerant. `None`
    /// covers a genuinely unknown enumerant -- `GL_INVALID_ENUM` per the
    /// spec.
    pub fn from_gl(cap: u32) -> Option<Self> {
        Some(match cap {
            0x0BC0 => Capability::AlphaTest,         // GL_ALPHA_TEST
            0x0BE2 => Capability::Blend,             // GL_BLEND
            0x0B44 => Capability::CullFace,          // GL_CULL_FACE
            0x0B71 => Capability::DepthTest,         // GL_DEPTH_TEST
            0x0BD0 => Capability::Dither,            // GL_DITHER
            0x0B60 => Capability::Fog,               // GL_FOG
            0x8037 => Capability::PolygonOffsetFill, // GL_POLYGON_OFFSET_FILL
            0x0C11 => Capability::ScissorTest,       // GL_SCISSOR_TEST
            0x0DE1 => Capability::Texture2D,         // GL_TEXTURE_2D
            0x0B50 => Capability::Lighting,          // GL_LIGHTING
            0x0B57 => Capability::ColorMaterial,     // GL_COLOR_MATERIAL
            0x0BA1 => Capability::Normalize,         // GL_NORMALIZE
            0x803A => Capability::RescaleNormal,     // GL_RESCALE_NORMAL
            0x0C60 => Capability::TextureGenS,       // GL_TEXTURE_GEN_S
            0x0C61 => Capability::TextureGenT,       // GL_TEXTURE_GEN_T
            0x0B90 => Capability::StencilTest,       // GL_STENCIL_TEST
            0x884F => Capability::CubeMapSeamless,   // GL_TEXTURE_CUBE_MAP_SEAMLESS
            v @ 0x4000..=0x4007 => Capability::Light(LightId::from_gl(v)?),
            v @ 0x3000..=0x3005 => Capability::ClipPlane(ClipPlaneId::from_gl(v)?),
            _ => return None,
        })
    }
}

/// Texture pixel formats (`docs/internals/c3d.md`'s "Texture formats").
/// This is the device's own numbering, not a GL enumerant, so it decodes
/// with [`TexFormat::from_wire`] rather than `from_gl`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TexFormat {
    Rgba8,
    Rgb8,
    Rgb565,
    Rgba4444,
    Rgba5551,
    L8,
    La8,
    A8,
    I8,
    /// Optional (`TEXFMT_SUPPORTED` bit 11, G8) -- see
    /// `proto::TextureFormat::Bgra8`'s doc comment.
    Bgra8,
    /// Optional (`TEXFMT_SUPPORTED` bit 12, G8) -- see
    /// `proto::TextureFormat::Depth`'s doc comment.
    Depth,
    /// Optional (`TEXFMT_SUPPORTED` bits 13-17, G8) -- see
    /// `proto::TextureFormat::Rgba32F`'s doc comment, and the parallel
    /// variants for the narrower channel layouts.
    Rgba32F,
    Rgb32F,
    La32F,
    L32F,
    A32F,
    /// Optional (`TEXFMT_SUPPORTED` bits 18-22, G8) -- see
    /// `proto::TextureFormat::Rgba16F`'s doc comment.
    Rgba16F,
    Rgb16F,
    La16F,
    L16F,
    A16F,
    /// Optional (`TEXFMT_SUPPORTED` bits 23-25, G9) -- see
    /// `proto::TextureFormat::Bc1`/`Bc2`/`Bc3`'s doc comments. Kept
    /// GPU-natively compressed, unlike `ETC1` (G9's other half, which
    /// never reaches this enum at all -- it is decoded guest-side to
    /// `Rgb8` before ever touching the wire).
    Bc1,
    Bc2,
    Bc3,
    /// Optional (`TEXFMT_SUPPORTED` bit 26, `GL_OES_packed_depth_stencil`'s
    /// texture half) -- see `proto::TextureFormat::DepthStencil`.
    DepthStencil,
}

impl TexFormat {
    pub fn from_wire(value: u32) -> Option<Self> {
        Some(match value {
            0 => TexFormat::Rgba8,
            1 => TexFormat::Rgb8,
            2 => TexFormat::Rgb565,
            3 => TexFormat::Rgba4444,
            4 => TexFormat::Rgba5551,
            5 => TexFormat::L8,
            6 => TexFormat::La8,
            7 => TexFormat::A8,
            8 => TexFormat::I8,
            11 => TexFormat::Bgra8,
            12 => TexFormat::Depth,
            13 => TexFormat::Rgba32F,
            14 => TexFormat::Rgb32F,
            15 => TexFormat::La32F,
            16 => TexFormat::L32F,
            17 => TexFormat::A32F,
            18 => TexFormat::Rgba16F,
            19 => TexFormat::Rgb16F,
            20 => TexFormat::La16F,
            21 => TexFormat::L16F,
            22 => TexFormat::A16F,
            23 => TexFormat::Bc1,
            24 => TexFormat::Bc2,
            25 => TexFormat::Bc3,
            26 => TexFormat::DepthStencil,
            _ => return None,
        })
    }

    /// True for both depth-bearing texture formats: [`Self::Depth`] and
    /// [`Self::DepthStencil`]. They share storage (the device's combined
    /// depth/stencil shape), the attachment point they may occupy, and
    /// every refused operation -- so this is the one predicate each
    /// "is this a depth texture" guard asks, rather than each guard
    /// naming `Depth` and silently missing the second format. The only
    /// place the two are told apart is the one place they genuinely
    /// differ: whether a stencil aspect is live (see
    /// [`Self::has_stencil`]).
    pub fn is_depth_like(self) -> bool {
        matches!(self, TexFormat::Depth | TexFormat::DepthStencil)
    }

    /// True only for [`Self::DepthStencil`]: the one depth-bearing format
    /// whose stencil aspect carries guest-supplied data and is exposed to
    /// the stencil test. A [`Self::Depth`] texture is backed by the same
    /// combined storage but never exposes it.
    pub fn has_stencil(self) -> bool {
        matches!(self, TexFormat::DepthStencil)
    }

    /// True for any of the three `S3TC`/`DXT` block-compressed formats
    /// (G9) -- `TEX_GENERATE_MIPS`/`TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE`/
    /// `TEX_PALETTE` all refuse them with `E_BAD_ARG` ("Compressed
    /// textures"), and none is ever colour-renderable (unlike `RGBA16F`
    /// among the float formats) -- unlike [`Self::is_float`],
    /// `TEX_GENERATE_MIPS` DOES call this: there is no device-side `BC`
    /// encoder, so a generated level has no coherent meaning, the same
    /// reasoning depth textures already established, not float's "box-
    /// filter averaging is well-defined" exemption.
    pub fn is_compressed(self) -> bool {
        matches!(self, TexFormat::Bc1 | TexFormat::Bc2 | TexFormat::Bc3)
    }

    /// True for any of the ten `GL_OES_texture_float`/
    /// `GL_OES_texture_half_float` formats (G8) -- `TEX_COPY_IMAGE`/
    /// `TEX_COPY_SUBIMAGE`/`TEX_PALETTE` refuse all ten with `E_BAD_ARG`
    /// (c3d.md's "Float and half-float textures"), unlike
    /// `TEX_GENERATE_MIPS`, which does not call this.
    pub fn is_float(self) -> bool {
        matches!(
            self,
            TexFormat::Rgba32F
                | TexFormat::Rgb32F
                | TexFormat::La32F
                | TexFormat::L32F
                | TexFormat::A32F
                | TexFormat::Rgba16F
                | TexFormat::Rgb16F
                | TexFormat::La16F
                | TexFormat::L16F
                | TexFormat::A16F
        )
    }

    /// True only for `Rgba16F` -- the one float format a device may
    /// accept at a **colour** `FRAMEBUFFER_ATTACH_TEXTURE` point
    /// (`GL_EXT_color_buffer_half_float`). Every other float/half-float
    /// format is `E_BAD_ARG` there, same as `Depth`.
    pub fn is_colour_renderable_float(self) -> bool {
        matches!(self, TexFormat::Rgba16F)
    }
}

/// Surface pixel formats (`docs/internals/c3d.md`'s "Surface formats").
/// The device's own numbering; see [`TexFormat`]'s note. `Depth` and
/// `Stencil` are only legal as `READ_PIXELS` destination formats
/// (`Stencil` further gated on `CAP_PROGRAMMABLE` by `ring.rs`'s
/// `check_read_pixels_format`, since there is no stencil buffer at all
/// without it) -- this module itself does not implement pixel
/// operations (out of scope), but both variants are included for
/// completeness of the wire enumeration.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SurfaceFormat {
    R5g6b5,
    R5g6b5Le,
    R5g5b5,
    R5g5b5Le,
    A8r8g8b8,
    B8g8r8a8,
    R8g8b8a8,
    R8g8b8,
    B8g8r8,
    Stencil,
    Depth,
}

impl SurfaceFormat {
    pub fn from_wire(value: u32) -> Option<Self> {
        Some(match value {
            1 => SurfaceFormat::R5g6b5,
            2 => SurfaceFormat::R5g6b5Le,
            3 => SurfaceFormat::R5g5b5,
            4 => SurfaceFormat::R5g5b5Le,
            5 => SurfaceFormat::A8r8g8b8,
            6 => SurfaceFormat::B8g8r8a8,
            7 => SurfaceFormat::R8g8b8a8,
            8 => SurfaceFormat::R8g8b8,
            9 => SurfaceFormat::B8g8r8,
            254 => SurfaceFormat::Stencil,
            255 => SurfaceFormat::Depth,
            _ => return None,
        })
    }
}

/// The device's own `TEX_ENV` pname `TEXCOORD_SPACE` (`0x0001_0000`)
/// value: normalised (`0..1` spans the texture, GL's convention) or texel
/// (post-transform clients such as Warp3D). Not a GL enumerant, hence
/// `from_wire`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TexCoordSpace {
    Normalised,
    Texel,
}

impl TexCoordSpace {
    pub fn from_wire(value: u32) -> Option<Self> {
        match value {
            0 => Some(TexCoordSpace::Normalised),
            1 => Some(TexCoordSpace::Texel),
            _ => None,
        }
    }
}

/// A `TEX_PARAM` payload, already split into the typed pname/value pair
/// `ring.rs` decoded.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TexParam {
    MinFilter(TexFilter),
    MagFilter(TexFilter),
    WrapS(TexWrap),
    WrapT(TexWrap),
}

/// A `TEX_PARAMF` payload. `f32` values, so no `Eq` (unlike [`TexParam`]
/// above) -- `PartialEq` only.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TexParamF {
    LodBias(f32),
    MaxAnisotropy(f32),
}

/// A `TEX_ENV` payload for the pnames this module tracks (`TEX_ENV_COLOR`
/// is its own setter, [`State::set_tex_env_color`], since it is not a
/// `pname, value` pair).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TexEnvParam {
    Mode(TexEnvMode),
    CoordSpace(TexCoordSpace),
}

/// Where a surface's (or, one day, a guest-address texture's) pixels
/// live: an aperture offset, or -- `CAP_SURFACE_GUESTADDR` -- a guest
/// address. Mirrors `SURFACE_DEFINE`'s `flags` bit 0.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Backing {
    Aperture(u32),
    Guest(u32),
}

// ---------------------------------------------------------------------
// 4x4 matrices
// ---------------------------------------------------------------------

/// A GL-layout 4x4 matrix: 16 `f32` in column-major order, so `m[c * 4 +
/// r]` is row `r`, column `c` -- the same flat layout `LOAD_MATRIX` and
/// `QUERY`'s matrix results carry on the wire.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mat4(pub [f32; 16]);

impl Mat4 {
    pub fn identity() -> Mat4 {
        #[rustfmt::skip]
        let m = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        Mat4(m)
    }

    #[inline]
    fn get(&self, row: usize, col: usize) -> f32 {
        self.0[col * 4 + row]
    }

    #[inline]
    fn set(&mut self, row: usize, col: usize, v: f32) {
        self.0[col * 4 + row] = v;
    }

    /// `a * b`, GL's matrix multiplication order (column vectors,
    /// applying `b` first then `a`).
    pub fn mul(a: &Mat4, b: &Mat4) -> Mat4 {
        let mut out = Mat4([0.0; 16]);
        for row in 0..4 {
            for col in 0..4 {
                let mut sum = 0.0f32;
                for k in 0..4 {
                    sum += a.get(row, k) * b.get(k, col);
                }
                out.set(row, col, sum);
            }
        }
        out
    }

    /// `self * v`, treating `v` as a column vector.
    pub fn transform_point(&self, v: [f32; 4]) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for row in 0..4 {
            let mut sum = 0.0f32;
            for col in 0..4 {
                sum += self.get(row, col) * v[col];
            }
            out[row] = sum;
        }
        out
    }

    /// The upper-left 3x3 applied to a direction, with no translation --
    /// what GL uses to transform `SPOT_DIRECTION`.
    pub fn transform_direction3(&self, v: [f32; 3]) -> [f32; 3] {
        let mut out = [0.0f32; 3];
        for row in 0..3 {
            let mut sum = 0.0f32;
            for col in 0..3 {
                sum += self.get(row, col) * v[col];
            }
            out[row] = sum;
        }
        out
    }

    /// Transforms a normal-space vector by `self`'s transpose, restricted
    /// to the upper-left 3x3 -- i.e. `transpose(self) * v` for `v`
    /// extended with an implied zero fourth component. Callers pass
    /// `modelview.inverse()` as `self`, which makes this
    /// `transpose(inverse(modelview)) * n`: GL 1.1's correct rule for
    /// transforming a normal into eye space (fixed-function pipeline,
    /// section 2.11), distinct from [`Mat4::transform_direction3`]'s
    /// plain upper-3x3 multiply -- the two only agree when the modelview's
    /// linear part is orthogonal (pure rotation, no scale). Under a
    /// non-uniform scale the two diverge; a normal transformed by the
    /// plain matrix (rather than the inverse-transpose) comes out
    /// non-perpendicular to a correspondingly-scaled surface.
    pub fn transform_normal3(&self, v: [f32; 3]) -> [f32; 3] {
        let mut out = [0.0f32; 3];
        for row in 0..3 {
            let mut sum = 0.0f32;
            for col in 0..3 {
                // `self.get(col, row)`, not `(row, col)`: this is the
                // transpose access pattern.
                sum += self.get(col, row) * v[col];
            }
            out[row] = sum;
        }
        out
    }

    /// The 4x4 inverse via Gauss-Jordan elimination with partial
    /// pivoting, or `None` if `self` is singular (GL leaves the result of
    /// transforming a clip plane or eye texgen plane by a singular
    /// modelview undefined; this module substitutes the identity so the
    /// operation is at least total -- see [`State::eye_transform`]).
    pub fn inverse(&self) -> Option<Mat4> {
        // Augmented [self | I], stored as 4 rows of 8 columns.
        let mut a = [[0.0f32; 8]; 4];
        for r in 0..4 {
            for c in 0..4 {
                a[r][c] = self.get(r, c);
            }
            a[r][4 + r] = 1.0;
        }
        for col in 0..4 {
            let mut pivot = col;
            let mut best = a[col][col].abs();
            for r in (col + 1)..4 {
                if a[r][col].abs() > best {
                    best = a[r][col].abs();
                    pivot = r;
                }
            }
            if best < 1e-12 {
                return None;
            }
            a.swap(col, pivot);
            let d = a[col][col];
            for k in 0..8 {
                a[col][k] /= d;
            }
            for r in 0..4 {
                if r == col {
                    continue;
                }
                let f = a[r][col];
                if f != 0.0 {
                    for k in 0..8 {
                        a[r][k] -= f * a[col][k];
                    }
                }
            }
        }
        let mut out = Mat4::identity();
        for r in 0..4 {
            for c in 0..4 {
                out.set(r, c, a[r][4 + c]);
            }
        }
        Some(out)
    }

    fn translation(x: f32, y: f32, z: f32) -> Mat4 {
        let mut m = Mat4::identity();
        m.set(0, 3, x);
        m.set(1, 3, y);
        m.set(2, 3, z);
        m
    }

    fn scaling(x: f32, y: f32, z: f32) -> Mat4 {
        let mut m = Mat4::identity();
        m.set(0, 0, x);
        m.set(1, 1, y);
        m.set(2, 2, z);
        m
    }

    /// The GL `glRotate` matrix for `angle_deg` about axis `(x, y, z)`
    /// (normalised internally; a zero-length axis is GL-undefined and is
    /// treated here as identity, i.e. no rotation, rather than producing
    /// NaNs). All trigonometry runs in `f64` and the whole matrix is
    /// narrowed to `f32` once at the end, per this module's determinism
    /// note.
    fn rotation(angle_deg: f32, x: f32, y: f32, z: f32) -> Mat4 {
        let len = ((x as f64).powi(2) + (y as f64).powi(2) + (z as f64).powi(2)).sqrt();
        if len < 1e-12 {
            return Mat4::identity();
        }
        let (x, y, z) = (x as f64 / len, y as f64 / len, z as f64 / len);
        let radians = (angle_deg as f64).to_radians();
        let c = radians.cos();
        let s = radians.sin();
        let t = 1.0 - c;

        #[rustfmt::skip]
        let m64: [f64; 16] = [
            t * x * x + c,       t * x * y + s * z,   t * x * z - s * y,   0.0,
            t * x * y - s * z,   t * y * y + c,        t * y * z + s * x,  0.0,
            t * x * z + s * y,   t * y * z - s * x,    t * z * z + c,      0.0,
            0.0,                 0.0,                  0.0,                1.0,
        ];
        let mut m32 = [0.0f32; 16];
        for i in 0..16 {
            m32[i] = m64[i] as f32;
        }
        Mat4(m32)
    }

    /// GL's `glFrustum` matrix.
    fn frustum(l: f32, r: f32, b: f32, t: f32, n: f32, f: f32) -> Mat4 {
        let mut m = Mat4([0.0; 16]);
        m.set(0, 0, (2.0 * n) / (r - l));
        m.set(1, 1, (2.0 * n) / (t - b));
        m.set(0, 2, (r + l) / (r - l));
        m.set(1, 2, (t + b) / (t - b));
        m.set(2, 2, -(f + n) / (f - n));
        m.set(3, 2, -1.0);
        m.set(2, 3, -(2.0 * f * n) / (f - n));
        m
    }

    /// GL's `glOrtho` matrix.
    fn ortho(l: f32, r: f32, b: f32, t: f32, n: f32, f: f32) -> Mat4 {
        let mut m = Mat4::identity();
        m.set(0, 0, 2.0 / (r - l));
        m.set(1, 1, 2.0 / (t - b));
        m.set(2, 2, -2.0 / (f - n));
        m.set(0, 3, -(r + l) / (r - l));
        m.set(1, 3, -(t + b) / (t - b));
        m.set(2, 3, -(f + n) / (f - n));
        m
    }
}

/// One GL matrix stack: `PUSH`/`POP`/`LOAD`/`MULT` per GL 1.1, bounded to
/// `limit` entries. The stack always holds at least one matrix (the
/// current one); `POP` at depth 1 is `GL_STACK_UNDERFLOW` rather than
/// emptying the stack, matching GL.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MatrixStack {
    entries: Vec<Mat4>,
    limit: usize,
}

impl MatrixStack {
    pub fn new(limit: usize) -> MatrixStack {
        MatrixStack {
            entries: vec![Mat4::identity()],
            limit: limit.max(1),
        }
    }

    pub fn top(&self) -> &Mat4 {
        self.entries.last().expect("matrix stack is never empty")
    }

    fn top_mut(&mut self) -> &mut Mat4 {
        self.entries
            .last_mut()
            .expect("matrix stack is never empty")
    }

    pub fn depth(&self) -> usize {
        self.entries.len()
    }

    /// `PUSH_MATRIX`: duplicates the top entry. `GL_STACK_OVERFLOW`, stack
    /// unchanged, past the reported depth.
    pub fn push(&mut self) -> Result<(), GlError> {
        if self.entries.len() >= self.limit {
            return Err(GlError::StackOverflow);
        }
        let top = *self.top();
        self.entries.push(top);
        Ok(())
    }

    /// `POP_MATRIX`. `GL_STACK_UNDERFLOW`, stack unchanged, at depth 1.
    pub fn pop(&mut self) -> Result<(), GlError> {
        if self.entries.len() <= 1 {
            return Err(GlError::StackUnderflow);
        }
        self.entries.pop();
        Ok(())
    }

    pub fn load_identity(&mut self) {
        *self.top_mut() = Mat4::identity();
    }

    pub fn load(&mut self, m: Mat4) {
        *self.top_mut() = m;
    }

    /// `MULT_MATRIX`: post-multiplies (`top = top * m`), per GL and per
    /// the spec's "Matrix" section.
    pub fn mult(&mut self, m: &Mat4) {
        let top = *self.top();
        *self.top_mut() = Mat4::mul(&top, m);
    }
}

// ---------------------------------------------------------------------
// Board-configured limits
// ---------------------------------------------------------------------

/// The board-configured sizes [`State`] needs but that GL 1.1 does not fix
/// an enumerant count for -- texture units and matrix stack depths.
/// Lights and clip planes are *not* here; see this module's doc comment.
// `Eq` dropped here: `max_texture_lod_bias`/`max_texture_max_anisotropy`
// below are `f32`, which has no `Eq` impl.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Limits {
    /// `MAX_TEXTURE_UNITS`. At least 1.
    pub texture_units: usize,
    /// `MAX_MATRIX_DEPTH_MV`. The spec requires >= 32 under
    /// `CAP_TRANSFORM`.
    pub modelview_depth: usize,
    /// `MAX_MATRIX_DEPTH_PROJ`. The spec requires >= 2.
    pub projection_depth: usize,
    /// `MAX_MATRIX_DEPTH_TEX`. The spec requires >= 2.
    pub texture_depth: usize,
    /// `MAX_LIGHTS`. The spec requires >= 8 under `CAP_TRANSFORM`; GL 1.1
    /// itself never names a light past `GL_LIGHT7`, so a value above 8
    /// currently has no [`LightId`] able to reach it (see this module's
    /// doc comment).
    pub max_lights: usize,
    /// `MAX_CLIP_PLANES`. The spec requires >= 6 under `CAP_TRANSFORM`;
    /// see [`Limits::max_lights`]'s note -- the same reasoning applies via
    /// [`ClipPlaneId`].
    pub max_clip_planes: usize,
    /// `MAX_VERTEX_ATTRIBS`, `CAP_PROGRAMMABLE`. The spec requires >= 8.
    pub max_vertex_attribs: usize,
    /// `MAX_COLOR_ATTACHMENTS`, `CAP_PROGRAMMABLE`. The spec requires >= 1;
    /// 4 matches GLES3 core's own `MAX_DRAW_BUFFERS` minimum, since
    /// `DRAW_BUFFERS`/`READ_BUFFER` exist precisely so both the planned
    /// OGLES2 (`EXT_draw_buffers`) and OGLES3 (core) guest libraries can
    /// reach real MRT through this device.
    pub max_color_attachments: usize,
    /// `MAX_SAMPLES`, `CAP_PROGRAMMABLE`. `2`, not a higher power of two --
    /// see `ring.rs`'s `DeviceConfig::max_samples` doc comment for why no
    /// real multisample backend can honestly advertise more than `2` under
    /// this spec's "every integer up to the limit, no rounding" rule.
    pub max_samples: usize,
    /// `PROGRAM_BINARY_FORMAT`, `CAP_PROGRAMMABLE`. Not actually a
    /// *limit* (nothing is bounded by it), but reported the same way
    /// `max_samples`/`max_color_attachments` are above: a fixed value
    /// `board.rs`'s `read_global` echoes verbatim, kept here so that
    /// register and this module's own notion of the device's
    /// capabilities can never drift apart. `0` means `PROGRAM_BINARY`/
    /// `PROGRAM_GET_BINARY` are `E_BAD_OPCODE`; nonzero is this device's
    /// one opaque binary-format id. Must match `ring::DeviceConfig::
    /// program_binary_format` and `render.rs`'s own `PROGRAM_BINARY_
    /// FORMAT` constant exactly -- independently hardcoded in all three
    /// (this module builds without the `c3d` feature, so it cannot
    /// reference `render.rs` directly), the same duplication
    /// `max_samples` already accepts.
    pub program_binary_format: u32,
    /// `MAX_TEXTURE_LOD_BIAS`. Baseline, not gated by any capability
    /// bit. `TEX_PARAMF`'s `TEXTURE_LOD_BIAS` clamps to `+-` this.
    /// Real support (closed a later session, after the register had
    /// shipped reporting the spec-legal "accepted, clamps to the no-op
    /// bound" `0.0` -- same idiom `MAX_SAMPLES == 1` already uses):
    /// both the `CAP_PROGRAMMABLE` path (`render.rs`'s `glsl::
    /// apply_lod_bias`, baking the bound texture's bias as a literal
    /// into the per-draw shader-module clone, the same trick `glsl::
    /// apply_clip_control_remap` already uses) and the baseline
    /// fixed-function path (`PipelineKey`'s `tex0_lod_bias_bits`/
    /// `tex1_lod_bias_bits`, baked into `fragment_shader_source`'s
    /// generated WGSL text as a `textureSampleBias` call) now apply it
    /// for real -- no new per-draw uniform or bind group needed either
    /// way, since the bias is a texture-OBJECT property already
    /// readable at pipeline/shader-build time, not a per-draw value.
    /// `4.0`: no hard device limit exists (the bias is baked as a
    /// literal, not bound by any `wgpu` sampler field), so this is a
    /// generous-but-sane bound matching common real desktop GL driver
    /// reports for `GL_EXT_texture_lod_bias`, not a hardware-derived
    /// number the way `max_texture_max_anisotropy` mirrors `wgpu`'s own
    /// `u16` range.
    pub max_texture_lod_bias: f32,
    /// `MAX_TEXTURE_MAX_ANISOTROPY`. Baseline, not gated by any
    /// capability bit. `TEX_PARAMF`'s `TEXTURE_MAX_ANISOTROPY_EXT`
    /// clamps to `1.0..` this. Mirrors `wgpu::SamplerDescriptor::
    /// anisotropy_clamp`'s own `u16` range as actually honoured by every
    /// wgpu backend this device runs on (`render.rs`'s `sampler` method).
    pub max_texture_max_anisotropy: f32,
}

impl Default for Limits {
    /// The spec's stated minimums, with two texture units (Copperline's
    /// first-client target is two-unit multitexture; see
    /// `docs/internals/c3d.md`'s "Implementation order").
    fn default() -> Self {
        Limits {
            texture_units: 2,
            modelview_depth: 32,
            projection_depth: 2,
            // The spec's minimum is 2, but the first client's driver
            // (v27.2) carries a real 10-deep GL_TEXTURE stack it may map
            // 1:1 onto the board's -- 16 gives it headroom without the
            // guest library having to flatten pushes client-side.
            texture_depth: 16,
            max_lights: 8,
            max_clip_planes: 6,
            max_vertex_attribs: 8,
            max_color_attachments: 4,
            max_samples: 2,
            program_binary_format: 0x4350_3031, // "CP01" -- see this field's doc comment
            // `4.0`: real support -- see `max_texture_lod_bias`'s own
            // doc comment for why this value specifically. `16.0` for
            // anisotropy, matching `wgpu::SamplerDescriptor::
            // anisotropy_clamp`'s own `u16` range as actually honoured
            // by `render.rs`'s `sampler` method.
            max_texture_lod_bias: 4.0,
            max_texture_max_anisotropy: 16.0,
        }
    }
}

// ---------------------------------------------------------------------
// Raster state
// ---------------------------------------------------------------------

/// Which capabilities are enabled. Every per-index vector here is sized by
/// [`Limits`] at construction (texture units for the texture-related
/// ones; [`Limits::max_lights`]/[`Limits::max_clip_planes`] for the
/// lighting ones).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Enables {
    pub alpha_test: bool,
    pub blend: bool,
    pub cull_face: bool,
    pub depth_test: bool,
    pub dither: bool,
    pub fog: bool,
    pub polygon_offset_fill: bool,
    pub scissor_test: bool,
    pub lighting: bool,
    pub color_material: bool,
    pub normalize: bool,
    pub rescale_normal: bool,
    /// Indexed by [`LightId::index`]; sized by [`Limits::max_lights`].
    pub light: Vec<bool>,
    /// Indexed by [`ClipPlaneId::index`]; sized by
    /// [`Limits::max_clip_planes`].
    pub clip_plane: Vec<bool>,
    /// Per texture unit.
    pub texture_2d: Vec<bool>,
    /// Per texture unit.
    pub texture_gen_s: Vec<bool>,
    /// Per texture unit.
    pub texture_gen_t: Vec<bool>,
    /// `STENCIL_TEST`, `CAP_PROGRAMMABLE`.
    pub stencil_test: bool,
    /// `TEXTURE_CUBE_MAP_SEAMLESS`, `CAP_PROGRAMMABLE`; initially enabled.
    pub cube_map_seamless: bool,
}

impl Enables {
    fn new(texture_units: usize, max_lights: usize, max_clip_planes: usize) -> Enables {
        Enables {
            alpha_test: false,
            blend: false,
            cull_face: false,
            depth_test: false,
            dither: true, // spec: "everything disabled except DITHER"
            fog: false,
            polygon_offset_fill: false,
            scissor_test: false,
            lighting: false,
            color_material: false,
            normalize: false,
            rescale_normal: false,
            light: vec![false; max_lights],
            clip_plane: vec![false; max_clip_planes],
            texture_2d: vec![false; texture_units],
            texture_gen_s: vec![false; texture_units],
            texture_gen_t: vec![false; texture_units],
            stencil_test: false,
            cube_map_seamless: true,
        }
    }
}

/// A GL rectangle in surface pixels, origin top-left (`SCISSOR`,
/// `VIEWPORT`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

impl RasterState {
    /// Whether the scissor was ever set. A save state from before the flag
    /// existed reads `false`: a non-empty rectangle is then taken as set.
    pub fn scissor_is_set(&self) -> bool {
        self.scissor_set || self.scissor != Rect::ZERO
    }

    /// [`Self::scissor_is_set`], for the viewport.
    pub fn viewport_is_set(&self) -> bool {
        self.viewport_set || self.viewport != Rect::ZERO
    }
}

impl Rect {
    pub const ZERO: Rect = Rect {
        x: 0,
        y: 0,
        w: 0,
        h: 0,
    };
}

/// `COLOR_MASK`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorMask {
    pub r: bool,
    pub g: bool,
    pub b: bool,
    pub a: bool,
}

/// A raw RGBA colour, components in `0..1` per the spec's convention for
/// float colour payloads.
pub type Rgba = [f32; 4];

/// Everything in `docs/internals/c3d.md`'s "Raster state" section that
/// isn't an `Enables` flag.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RasterState {
    pub blend_src_rgb: BlendFactor,
    pub blend_dst_rgb: BlendFactor,
    pub blend_src_alpha: BlendFactor,
    pub blend_dst_alpha: BlendFactor,
    pub blend_equation: BlendEquation,
    pub depth_func: DepthFunc,
    pub depth_mask: bool,
    pub depth_range: (f32, f32),
    pub alpha_func: AlphaFunc,
    pub alpha_ref: f32,
    pub cull_face_mode: Face,
    pub front_face: FrontFace,
    pub shade_model: ShadeModel,
    pub color_mask: ColorMask,
    pub scissor: Rect,
    pub viewport: Rect,
    /// Whether `scissor` / `viewport` have ever been set (by SCISSOR/VIEWPORT
    /// or by SET_DRAW_SURFACE). Until they are, the all-zero rectangle is not
    /// an empty one: a draw to an FBO on a context that never set a surface
    /// covers the whole target, as GL's initial window-sized values do.
    #[serde(default)]
    pub scissor_set: bool,
    #[serde(default)]
    pub viewport_set: bool,
    pub polygon_offset_factor: f32,
    pub polygon_offset_units: f32,
    pub clear_color: Rgba,
    pub clear_depth: f32,
    pub fog_mode: FogMode,
    pub fog_density: f32,
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_color: Rgba,
    pub line_width: f32,
    pub point_size: f32,
    pub polygon_mode_front: PolygonMode,
    pub polygon_mode_back: PolygonMode,
    /// `STENCIL_FUNC`'s `func`, `CAP_PROGRAMMABLE`. Front-face copy;
    /// `STENCIL_FUNC`/`STENCIL_OP`/`STENCIL_MASK` (no face argument) write
    /// both this and the `_back` copy below alike, matching
    /// `STENCIL_FUNC_SEPARATE`/`STENCIL_OP_SEPARATE`/`STENCIL_MASK_SEPARATE`
    /// (draft 0.19) called with `face` `FRONT_AND_BACK`.
    pub stencil_func: StencilCompareFunc,
    /// `STENCIL_FUNC`'s `ref`, front face. `wgpu::RenderPass::
    /// set_stencil_reference` only accepts one reference value for both
    /// faces, so a draw whose front/back references genuinely differ
    /// (via `STENCIL_FUNC_SEPARATE`) uses this front value for both at
    /// render time -- a real, documented `wgpu` backend limitation, not
    /// a guest-facing one: the shadow/query path above still answers
    /// `GL_STENCIL_REF`/`GL_STENCIL_BACK_REF` correctly either way.
    pub stencil_ref: u32,
    /// `STENCIL_FUNC`'s `mask` (the comparison read mask), front face.
    /// Same `wgpu`-shared-value caveat as `stencil_ref` applies to the
    /// actual draw (`wgpu::StencilState::read_mask` is one value, not
    /// per-face).
    pub stencil_read_mask: u32,
    /// `STENCIL_OP`'s `fail`/`zfail`/`zpass`, front face.
    pub stencil_fail_op: StencilOp,
    pub stencil_zfail_op: StencilOp,
    pub stencil_zpass_op: StencilOp,
    /// `STENCIL_MASK`: the write mask applied to every stencil-buffer
    /// write, including `CLEAR`. Front face; same `wgpu`-shared-value
    /// caveat as `stencil_ref`/`stencil_read_mask`.
    pub stencil_write_mask: u32,
    /// Back-face copies, added alongside `STENCIL_FUNC_SEPARATE`/
    /// `STENCIL_MASK_SEPARATE`/`STENCIL_OP_SEPARATE` (spec draft 0.19,
    /// opcodes 0x0220-0x0222). `func`/`fail`/`zfail`/`zpass` ARE applied
    /// separately at render time (`wgpu::StencilState::back`, which is a
    /// real per-face slot); `ref`/masks are shadowed here for correct
    /// `glGet(GL_STENCIL_BACK_*)` answers but the front-face copies above
    /// are what the active draw actually uses, per the `wgpu` caveat
    /// above.
    pub stencil_func_back: StencilCompareFunc,
    pub stencil_ref_back: u32,
    pub stencil_read_mask_back: u32,
    pub stencil_fail_op_back: StencilOp,
    pub stencil_zfail_op_back: StencilOp,
    pub stencil_zpass_op_back: StencilOp,
    pub stencil_write_mask_back: u32,
    /// `CLEAR_STENCIL`.
    pub clear_stencil: u32,
    /// `BLEND_COLOR` (spec draft 0.19, opcode `0x021E`), the constant
    /// colour the four `CONSTANT_*` blend factors read.
    pub blend_color: Rgba,
    /// `BLEND_EQUATION_SEPARATE`'s `mode_a` (spec draft 0.19, opcode
    /// `0x021F`); `blend_equation` above is `mode_rgb`. `BLEND_EQUATION`
    /// (no `_SEPARATE`) sets both alike.
    pub blend_equation_alpha: BlendEquation,
    /// `CLIP_CONTROL`'s depth-range convention (G10, opcode `0x0223`).
    /// Only consulted by a `CAP_PROGRAMMABLE` draw -- see `glsl::apply_
    /// clip_control_remap`'s doc comment.
    pub clip_control: ClipControl,
}

impl Default for RasterState {
    /// The spec's "Initial state is GL's" paragraph, plus plain GL 1.1
    /// defaults for the handful of fields it doesn't spell out
    /// (`POLYGON_OFFSET`, `LINE_WIDTH`, `POINT_SIZE`, `POLYGON_MODE`) and
    /// `BLEND_EQUATION`'s `FUNC_ADD`, confirmed against that paragraph's
    /// silence on it (added in draft 0.3 alongside `BLEND_FUNC_SEPARATE`,
    /// after the initial-state paragraph was written).
    fn default() -> Self {
        RasterState {
            blend_src_rgb: BlendFactor::One,
            blend_dst_rgb: BlendFactor::Zero,
            blend_src_alpha: BlendFactor::One,
            blend_dst_alpha: BlendFactor::Zero,
            blend_equation: BlendEquation::FuncAdd,
            depth_func: DepthFunc::Less,
            depth_mask: true,
            depth_range: (0.0, 1.0),
            alpha_func: AlphaFunc::Always,
            alpha_ref: 0.0,
            cull_face_mode: Face::Back,
            front_face: FrontFace::Ccw,
            shade_model: ShadeModel::Smooth,
            color_mask: ColorMask {
                r: true,
                g: true,
                b: true,
                a: true,
            },
            scissor: Rect::ZERO,
            viewport: Rect::ZERO,
            scissor_set: false,
            viewport_set: false,
            polygon_offset_factor: 0.0,
            polygon_offset_units: 0.0,
            clear_color: [0.0, 0.0, 0.0, 0.0],
            clear_depth: 1.0,
            fog_mode: FogMode::Exp,
            fog_density: 1.0,
            fog_start: 0.0,
            fog_end: 1.0,
            fog_color: [0.0, 0.0, 0.0, 0.0],
            line_width: 1.0,
            point_size: 1.0,
            polygon_mode_front: PolygonMode::Fill,
            polygon_mode_back: PolygonMode::Fill,
            // GL's own stencil defaults: always pass, reference 0, every
            // bit of both masks set, every op KEEP (a no-op test that
            // never writes until a guest actually configures it).
            stencil_func: StencilCompareFunc::Always,
            stencil_ref: 0,
            stencil_read_mask: 0xFFFF_FFFF,
            stencil_fail_op: StencilOp::Keep,
            stencil_zfail_op: StencilOp::Keep,
            stencil_zpass_op: StencilOp::Keep,
            stencil_write_mask: 0xFFFF_FFFF,
            // Back face starts identical to front, same GL default.
            stencil_func_back: StencilCompareFunc::Always,
            stencil_ref_back: 0,
            stencil_read_mask_back: 0xFFFF_FFFF,
            stencil_fail_op_back: StencilOp::Keep,
            stencil_zfail_op_back: StencilOp::Keep,
            stencil_zpass_op_back: StencilOp::Keep,
            stencil_write_mask_back: 0xFFFF_FFFF,
            clear_stencil: 0,
            blend_color: [0.0, 0.0, 0.0, 0.0],
            blend_equation_alpha: BlendEquation::FuncAdd,
            clip_control: ClipControl::NegativeOneToOne,
        }
    }
}

// ---------------------------------------------------------------------
// Lighting
// ---------------------------------------------------------------------

/// One light's parameters (`docs/internals/c3d.md`'s `LIGHT` opcode).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Light {
    pub ambient: Rgba,
    pub diffuse: Rgba,
    pub specular: Rgba,
    pub position: [f32; 4],
    pub spot_direction: [f32; 3],
    pub spot_exponent: f32,
    pub spot_cutoff: f32,
    pub constant_attenuation: f32,
    pub linear_attenuation: f32,
    pub quadratic_attenuation: f32,
}

impl Light {
    /// GL 1.1's default for `LIGHT1`..`LIGHT7`; `LIGHT0` overrides
    /// `diffuse`/`specular` to white (see [`Lights::new`]).
    fn default_non_zero() -> Light {
        Light {
            ambient: [0.0, 0.0, 0.0, 1.0],
            diffuse: [0.0, 0.0, 0.0, 0.0],
            specular: [0.0, 0.0, 0.0, 0.0],
            position: [0.0, 0.0, 1.0, 0.0],
            spot_direction: [0.0, 0.0, -1.0],
            spot_exponent: 0.0,
            spot_cutoff: 180.0,
            constant_attenuation: 1.0,
            linear_attenuation: 0.0,
            quadratic_attenuation: 0.0,
        }
    }
}

/// The board's lights, sized by [`Limits::max_lights`]; see this module's
/// doc comment on why the *count* is board-configured while [`LightId`]'s
/// wire range still stops at `GL_LIGHT7`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lights(pub Vec<Light>);

impl Lights {
    fn new(count: usize) -> Lights {
        let mut lights: Vec<Light> = (0..count).map(|_| Light::default_non_zero()).collect();
        // GL 1.1: LIGHT0's diffuse and specular default to white; every
        // other light defaults to black (i.e. contributes nothing until
        // configured).
        if let Some(light0) = lights.first_mut() {
            light0.diffuse = [1.0, 1.0, 1.0, 1.0];
            light0.specular = [1.0, 1.0, 1.0, 1.0];
        }
        Lights(lights)
    }
}

/// `LIGHT_MODEL`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightModel {
    pub ambient: Rgba,
    pub local_viewer: bool,
    pub two_side: bool,
}

impl Default for LightModel {
    fn default() -> Self {
        LightModel {
            ambient: [0.2, 0.2, 0.2, 1.0],
            local_viewer: false,
            two_side: false,
        }
    }
}

/// One face's `MATERIAL` parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub ambient: Rgba,
    pub diffuse: Rgba,
    pub specular: Rgba,
    pub emission: Rgba,
    pub shininess: f32,
}

impl Default for Material {
    fn default() -> Self {
        Material {
            ambient: [0.2, 0.2, 0.2, 1.0],
            diffuse: [0.8, 0.8, 0.8, 1.0],
            specular: [0.0, 0.0, 0.0, 1.0],
            emission: [0.0, 0.0, 0.0, 1.0],
            shininess: 0.0,
        }
    }
}

/// `COLOR_MATERIAL`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorMaterial {
    pub face: Face,
    pub mode: ColorMaterialMode,
}

impl Default for ColorMaterial {
    fn default() -> Self {
        ColorMaterial {
            face: Face::FrontAndBack,
            mode: ColorMaterialMode::AmbientAndDiffuse,
        }
    }
}

/// The board's user clip planes, sized by [`Limits::max_clip_planes`];
/// see this module's doc comment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClipPlanes(pub Vec<[f32; 4]>);

impl ClipPlanes {
    fn new(count: usize) -> ClipPlanes {
        ClipPlanes(vec![[0.0, 0.0, 0.0, 0.0]; count])
    }
}

/// One texture unit's `TEXGEN`/`TEXGEN_PLANE` state, for `S` and `T`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TexGenUnit {
    pub mode_s: TexGenMode,
    pub mode_t: TexGenMode,
    pub object_plane_s: [f32; 4],
    pub object_plane_t: [f32; 4],
    pub eye_plane_s: [f32; 4],
    pub eye_plane_t: [f32; 4],
}

impl Default for TexGenUnit {
    /// GL 1.1's default texgen state: `EYE_LINEAR` for both coordinates,
    /// and object/eye planes of `(1,0,0,0)` for `S` and `(0,1,0,0)` for
    /// `T` (identical at identity modelview, which is why both default to
    /// the same values).
    fn default() -> Self {
        TexGenUnit {
            mode_s: TexGenMode::EyeLinear,
            mode_t: TexGenMode::EyeLinear,
            object_plane_s: [1.0, 0.0, 0.0, 0.0],
            object_plane_t: [0.0, 1.0, 0.0, 0.0],
            eye_plane_s: [1.0, 0.0, 0.0, 0.0],
            eye_plane_t: [0.0, 1.0, 0.0, 0.0],
        }
    }
}

// ---------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------

/// One defined mip level's shape -- enough to describe the image's
/// existence for validation and queries; the pixel data itself lives on
/// the GPU side this module deliberately knows nothing about.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TexLevel {
    pub width: u32,
    pub height: u32,
    pub format: TexFormat,
}

/// A texture object's kind, fixed by whichever of `TEX_CREATE`/
/// `TEX_CREATE_CUBE` most recently (re)created it (`c3d-cmd-textures`).
/// Opcodes specific to one kind (`TEX_IMAGE` vs `TEX_IMAGE_FACE`, and so
/// on) are `E_BAD_ARG` against the other -- see [`State::check_texture_kind`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextureKind {
    Flat,
    Cube,
}

/// A texture object's device-owned parameters (`docs/internals/c3d.md`'s
/// "Textures"). `TEX_IMAGE`/`TEX_SUBIMAGE`/`TEX_COPY_IMAGE`/
/// `TEX_COPY_SUBIMAGE`'s pixel payloads are out of this module's scope;
/// only the resulting level shape is recorded, via
/// [`State::define_tex_level`]. `levels` is keyed `(face, level)`; a
/// `Flat` object only ever uses face `0`, a `Cube` object faces `0..5`
/// independently (GL-lazy: one face/level's shape never depends on any
/// other's -- see `c3d-cmd-textures`'s "Cube-map completeness").
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextureObject {
    pub kind: TextureKind,
    pub min_filter: TexFilter,
    pub mag_filter: TexFilter,
    pub wrap_s: TexWrap,
    pub wrap_t: TexWrap,
    /// `TEX_PARAMF`'s `TEXTURE_LOD_BIAS`, clamped to
    /// `+-MAX_TEXTURE_LOD_BIAS` at set time (`c3d-cmd-textures`).
    pub lod_bias: f32,
    /// `TEX_PARAMF`'s `TEXTURE_MAX_ANISOTROPY_EXT`, clamped to
    /// `1.0..MAX_TEXTURE_MAX_ANISOTROPY` at set time.
    pub max_anisotropy: f32,
    /// `TEX_PALETTE`'s bound palette entry count; `None` when unbound
    /// (`entries == 0` on the wire unbinds).
    pub palette_entries: Option<u32>,
    pub levels: BTreeMap<(u32, u32), TexLevel>,
}

impl Default for TextureObject {
    /// GL 1.1 defaults: `MIN_FILTER` is `NEAREST_MIPMAP_LINEAR`,
    /// `MAG_FILTER` is `LINEAR`, both wrap axes `REPEAT`. `kind` defaults
    /// to `Flat`; callers that want a cube object use
    /// [`State::tex_create_cube`], which overrides it. `lod_bias`/
    /// `max_anisotropy` default to `0.0`/`1.0`, each parameter's own GL
    /// default (`1.0` anisotropy is never anisotropic).
    fn default() -> Self {
        TextureObject {
            kind: TextureKind::Flat,
            min_filter: TexFilter::NearestMipmapLinear,
            mag_filter: TexFilter::Linear,
            wrap_s: TexWrap::Repeat,
            wrap_t: TexWrap::Repeat,
            lod_bias: 0.0,
            max_anisotropy: 1.0,
            palette_entries: None,
            levels: BTreeMap::new(),
        }
    }
}

impl TextureObject {
    /// GLES2 texture completeness (ES 2.0 section 3.7.10), as far as this
    /// device can see it: level 0 of every face is defined, non-empty, the
    /// same size and format (a cube map's faces also square), and, when
    /// `MIN_FILTER` is a mipmap filter, every level down to
    /// `floor(log2(max(width, height)))` is defined at its halved size and
    /// the same format. Levels beyond that are ignored. NPOT is complete
    /// (`GL_OES_texture_npot` is advertised). A sampler reading an
    /// incomplete texture in a programmable draw gets `(0, 0, 0, 1)`.
    pub fn is_complete(&self) -> bool {
        let mipmapped = matches!(
            self.min_filter,
            TexFilter::NearestMipmapNearest
                | TexFilter::LinearMipmapNearest
                | TexFilter::NearestMipmapLinear
                | TexFilter::LinearMipmapLinear
        );
        let faces: &[u32] = match self.kind {
            TextureKind::Flat => &[0],
            TextureKind::Cube => &[0, 1, 2, 3, 4, 5],
        };
        let Some(base) = self.levels.get(&(0, 0)) else {
            return false;
        };
        if base.width == 0 || base.height == 0 {
            return false;
        }
        if self.kind == TextureKind::Cube && base.width != base.height {
            return false;
        }
        let mut top = 0;
        while (base.width.max(base.height) >> (top + 1)) > 0 {
            top += 1;
        }
        for &face in faces {
            match self.levels.get(&(face, 0)) {
                Some(l) if l == base => {}
                _ => return false,
            }
            if mipmapped {
                for level in 1..=top {
                    let want = ((base.width >> level).max(1), (base.height >> level).max(1));
                    match self.levels.get(&(face, level)) {
                        Some(l) if (l.width, l.height) == want && l.format == base.format => {}
                        _ => return false,
                    }
                }
            }
        }
        true
    }
}

/// One texture unit's `TEX_ENV` state and current binding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextureUnit {
    /// `0` = unbound (the null texture; texturing disabled for the unit
    /// regardless of `TEXTURE_2D`'s enable bit).
    pub bound_texture: u32,
    /// The unit's cube-map binding, separate from `bound_texture` (GL keeps
    /// one binding per target). `TEX_BIND` of a cube-map texture sets this
    /// and leaves `bound_texture` alone, and vice versa; `0` clears both.
    #[serde(default)]
    pub bound_cube: u32,
    pub env_mode: TexEnvMode,
    pub env_color: Rgba,
    pub coord_space: TexCoordSpace,
}

impl Default for TextureUnit {
    fn default() -> Self {
        TextureUnit {
            bound_texture: 0,
            bound_cube: 0,
            env_mode: TexEnvMode::Modulate,
            env_color: [0.0, 0.0, 0.0, 0.0],
            coord_space: TexCoordSpace::Normalised,
        }
    }
}

// ---------------------------------------------------------------------
// Current vertex state
// ---------------------------------------------------------------------

/// `docs/internals/c3d.md`'s "Current vertex state" -- the value any
/// vertex component a draw command's format omits takes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurrentVertex {
    pub color: Rgba,
    pub normal: [f32; 3],
    /// Per texture unit.
    pub texcoord: Vec<(f32, f32)>,
    pub fogcoord: f32,
}

impl CurrentVertex {
    fn new(texture_units: usize) -> CurrentVertex {
        CurrentVertex {
            color: [1.0, 1.0, 1.0, 1.0],
            normal: [0.0, 0.0, 1.0],
            texcoord: vec![(0.0, 0.0); texture_units],
            fogcoord: 0.0,
        }
    }
}

// ---------------------------------------------------------------------
// Surfaces
// ---------------------------------------------------------------------

/// A defined render target (`docs/internals/c3d.md`'s "Surfaces"). No
/// pixel storage -- just the shape and backing location a device needs to
/// validate rectangles and locate memory; rasterisation and the depth
/// buffer are the board/GPU layer's concern.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Surface {
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub format: SurfaceFormat,
    pub backing: Backing,
}

// ---------------------------------------------------------------------
// Shaders and programs (CAP_PROGRAMMABLE, docs/internals/c3d.md's
// "Shaders and programs"). Exactly like a texture's pixel data, a
// shader's source text and compiled result, and a program's link result,
// live on the renderer side (`render.rs`'s `Renderer::shaders`/
// `programs`) -- this module records only the lifecycle metadata that
// doesn't need memory resolution: whether an object exists, a shader's
// kind, and which shaders a program has attached. See `dispatch.rs`'s
// `CAP_PROGRAMMABLE` doc comment for the full split.
// ---------------------------------------------------------------------

gl_enum! {
    /// `SHADER_CREATE`'s `type`.
    ShaderKind {
        Fragment = 0x8B30, // GL_FRAGMENT_SHADER
        Vertex = 0x8B31,   // GL_VERTEX_SHADER
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderObject {
    pub kind: ShaderKind,
}

/// A program object's attachment state (`docs/internals/c3d.md`'s
/// "Shaders and programs"). `link_status`/`validate_status`/the info log
/// are not here -- they are `PROGRAM_LINK`/`PROGRAM_VALIDATE`'s *result*,
/// which needs the renderer's compiled shader data to produce and so
/// lives in `render.rs`'s `Renderer::programs`, exactly like a linked
/// program's GPU-side pipeline would.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramObject {
    pub attached_vertex: Option<u32>,
    pub attached_fragment: Option<u32>,
}

// ---------------------------------------------------------------------
// Buffers and vertex attributes (CAP_PROGRAMMABLE, docs/internals/
// c3d.md's "Buffers and vertex attributes"). A buffer object's bytes
// live entirely on the renderer side (`render.rs`'s `Renderer::buffers`,
// a real `wgpu::Buffer`) -- there is no protocol-visible shape to a
// buffer beyond its existence, so unlike textures/shaders this module
// tracks it with a plain id set rather than a per-id metadata struct.
// ---------------------------------------------------------------------

gl_enum! {
    /// `VERTEX_ATTRIB_POINTER`'s `type`.
    VertexAttribType {
        Byte = 0x1400,          // GL_BYTE
        UnsignedByte = 0x1401,  // GL_UNSIGNED_BYTE
        Short = 0x1402,         // GL_SHORT
        UnsignedShort = 0x1403, // GL_UNSIGNED_SHORT
        Float = 0x1406,         // GL_FLOAT
        // 16.16 signed fixed point; the device converts it to float at draw
        // time. Never normalised, `normalized` is ignored for it.
        Fixed = 0x140C,         // GL_FIXED
    }
}

/// `VERTEX_ATTRIB_POINTER`'s state for one enabled attribute slot that
/// sources from a buffer, as opposed to its constant value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VertexAttribPointer {
    pub buffer: u32,
    /// Component count, `1..4`.
    pub size: u32,
    pub type_: VertexAttribType,
    pub normalized: bool,
    pub stride_bytes: u32,
    pub offset: u32,
}

/// One vertex attribute slot's full state (`docs/internals/c3d.md`'s
/// "Buffers and vertex attributes"): whether it's enabled, what it
/// points at when it is, and the constant value a disabled slot takes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VertexAttrib {
    pub enabled: bool,
    pub pointer: Option<VertexAttribPointer>,
    /// GLES2's initial generic-attribute value, `(0, 0, 0, 1)`.
    pub constant: [f32; 4],
}

impl Default for VertexAttrib {
    fn default() -> Self {
        VertexAttrib {
            enabled: false,
            pointer: None,
            constant: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

// ---------------------------------------------------------------------
// Framebuffers and renderbuffers (CAP_PROGRAMMABLE, docs/internals/
// c3d.md's "Framebuffers and renderbuffers"). Unlike a buffer object, a
// renderbuffer's storage shape (colour width/height/format, or
// depth/stencil width/height) is fully protocol-visible -- it is what
// `FRAMEBUFFER_STATUS`'s completeness check validates against -- so it
// lives here in full, not just as an existence marker. The actual GPU
// storage (and a render-to-texture attachment's GPU texture) lives in
// `render.rs`, exactly like a texture's pixel data never reaching this
// module.
// ---------------------------------------------------------------------

gl_enum! {
    /// `BIND_FRAMEBUFFER`/`FRAMEBUFFER_ATTACH_RENDERBUFFER`/
    /// `FRAMEBUFFER_ATTACH_TEXTURE`/`FRAMEBUFFER_STATUS`'s `target`.
    FramebufferTarget {
        Both = 0x8D40, // GL_FRAMEBUFFER
        Read = 0x8CA8, // GL_READ_FRAMEBUFFER
        Draw = 0x8CA9, // GL_DRAW_FRAMEBUFFER
    }
}

/// `GL_COLOR_ATTACHMENT0`; `GL_COLOR_ATTACHMENT0 + n` names colour
/// attachment point `n` (`n < MAX_COLOR_ATTACHMENTS`).
pub const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
/// `GL_DEPTH_STENCIL_ATTACHMENT`.
pub const GL_DEPTH_STENCIL_ATTACHMENT: u32 = 0x821A;
/// `GL_DEPTH_ATTACHMENT`: a renderbuffer's depth half only.
pub const GL_DEPTH_ATTACHMENT: u32 = 0x8D00;
/// `GL_STENCIL_ATTACHMENT`: a renderbuffer's stencil half only.
pub const GL_STENCIL_ATTACHMENT: u32 = 0x8D20;
/// `GL_NONE`, `DRAW_BUFFERS`/`READ_BUFFER`'s "discarded"/"nothing
/// selected" value.
pub const GL_NONE: u32 = 0;

/// `FRAMEBUFFER_ATTACH_RENDERBUFFER`/`FRAMEBUFFER_ATTACH_TEXTURE`/
/// `FRAMEBUFFER_ATTACH_TEXTURE_FACE`'s `attachment`. `Color`'s index is
/// `0..max_color_attachments`; not a fixed [`gl_enum!`] set (unlike every
/// other enumerant in this module) because `MAX_COLOR_ATTACHMENTS` is a
/// runtime limit, not a fixed GL enumerant count.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FramebufferAttachmentPoint {
    Color(usize),
    DepthStencil,
    /// Depth only (renderbuffers only; added draft 0.19).
    Depth,
    /// Stencil only (renderbuffers only; added draft 0.19).
    Stencil,
}

impl FramebufferAttachmentPoint {
    /// `None` (the caller's `GL_INVALID_ENUM`) for anything outside
    /// `DEPTH_STENCIL_ATTACHMENT` or `COLOR_ATTACHMENT0 ..
    /// COLOR_ATTACHMENT0 + max_color_attachments`.
    pub fn from_gl(value: u32, max_color_attachments: usize) -> Option<Self> {
        if value == GL_DEPTH_STENCIL_ATTACHMENT {
            return Some(FramebufferAttachmentPoint::DepthStencil);
        }
        if value == GL_DEPTH_ATTACHMENT {
            return Some(FramebufferAttachmentPoint::Depth);
        }
        if value == GL_STENCIL_ATTACHMENT {
            return Some(FramebufferAttachmentPoint::Stencil);
        }
        let idx = value.checked_sub(GL_COLOR_ATTACHMENT0)? as usize;
        (idx < max_color_attachments).then_some(FramebufferAttachmentPoint::Color(idx))
    }

    pub fn to_gl(self) -> u32 {
        match self {
            FramebufferAttachmentPoint::Color(i) => GL_COLOR_ATTACHMENT0 + i as u32,
            FramebufferAttachmentPoint::DepthStencil => GL_DEPTH_STENCIL_ATTACHMENT,
            FramebufferAttachmentPoint::Depth => GL_DEPTH_ATTACHMENT,
            FramebufferAttachmentPoint::Stencil => GL_STENCIL_ATTACHMENT,
        }
    }
}

/// `FRAMEBUFFER_STATUS`'s result enumerants (`docs/internals/c3d.md`'s
/// `0x0B09`).
pub const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;
pub const GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT: u32 = 0x8CD6;
pub const GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT: u32 = 0x8CD7;
pub const GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS: u32 = 0x8CD9;
pub const GL_FRAMEBUFFER_UNSUPPORTED: u32 = 0x8CDD;
/// `FRAMEBUFFER_STATUS`'s result when the framebuffer's attachments don't
/// all share one sample count (every attachment non-multisample, or every
/// multisample renderbuffer at the *same* `samples` value).
pub const GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE: u32 = 0x8D56;

/// One renderbuffer object's allocated storage (`RENDERBUFFER_STORAGE_
/// COLOR`/`RENDERBUFFER_STORAGE_DEPTH_STENCIL`, or their `_MULTISAMPLE`
/// siblings). `None` until one of those is called, per `RENDERBUFFER_
/// CREATE`'s "creates an empty renderbuffer object".
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RenderbufferStorage {
    /// Backed exactly like a [`Surface`]'s colour storage -- see this
    /// section's module doc comment. `samples` is `0` for plain
    /// `RENDERBUFFER_STORAGE_COLOR`, `>= 2` for `_MULTISAMPLE`.
    Color {
        width: u32,
        height: u32,
        format: SurfaceFormat,
        samples: u32,
    },
    /// 24-bit depth, 8-bit stencil, implementation-packed; there is no
    /// separate depth-only or stencil-only renderbuffer kind in version 1.
    /// `samples` is `0` for plain `RENDERBUFFER_STORAGE_DEPTH_STENCIL`,
    /// `>= 2` for `_MULTISAMPLE`.
    DepthStencil {
        width: u32,
        height: u32,
        samples: u32,
    },
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Renderbuffer {
    pub storage: Option<RenderbufferStorage>,
}

/// What a framebuffer attachment point names: a renderbuffer, or (colour
/// only, in version 1) a texture's mip level.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FramebufferAttachment {
    Renderbuffer(u32),
    Texture {
        id: u32,
        level: u32,
    },
    /// `FRAMEBUFFER_ATTACH_TEXTURE_FACE`: one face of a cube-map texture
    /// (render-to-cube-face).
    TextureFace {
        id: u32,
        face: u32,
        level: u32,
    },
}

/// One framebuffer object's attachment points and `DRAW_BUFFERS`/
/// `READ_BUFFER` mapping (`docs/internals/c3d.md`'s "Framebuffers and
/// renderbuffers"). `colors`/`draw_buffers` are always exactly
/// `max_color_attachments` long, matching the device's advertised
/// `MAX_COLOR_ATTACHMENTS` -- not a fixed-size array because that limit is
/// a runtime [`Limits`] value, not a compile-time constant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Framebuffer {
    pub colors: Vec<Option<FramebufferAttachment>>,
    /// What supplies the depth plane (and the stencil plane too unless
    /// [`Self::stencil_rb`] is a different renderbuffer). With only a
    /// stencil renderbuffer attached it is that renderbuffer.
    pub depth_stencil: Option<FramebufferAttachment>,
    /// The renderbuffer attached for stencil (`STENCIL_ATTACHMENT` or
    /// `DEPTH_STENCIL_ATTACHMENT`), which may differ from the depth one:
    /// the two are then merged into one storage when the second is
    /// attached (see `RenderOp::MergeStencil`).
    #[serde(default)]
    pub stencil_rb: Option<u32>,
    /// A depth image is attached (rather than only a stencil one).
    #[serde(default)]
    pub depth_attached: bool,
    /// `DRAW_BUFFERS`: `draw_buffers[slot]` is the colour-attachment
    /// index a fragment shader's `gl_FragData[slot]` (or GLSL ES 3.00's
    /// `layout(location = slot) out`) reaches, or `None` (`GL_NONE`,
    /// discarded). Defaults to slot `0` -> attachment `0`, every other
    /// slot `None` -- a version-1 single-attachment device's behaviour,
    /// unchanged for a guest that never calls `DRAW_BUFFERS`.
    pub draw_buffers: Vec<Option<usize>>,
    /// `READ_BUFFER`: the colour-attachment index `READ_PIXELS`/the
    /// copy-to-texture commands source from, or `None` (`GL_NONE`).
    /// Defaults to attachment `0`.
    pub read_buffer: Option<usize>,
}

impl Framebuffer {
    /// `FRAMEBUFFER_CREATE`'s "no attachments", at the device's current
    /// `max_color_attachments`.
    pub fn new(max_color_attachments: usize) -> Self {
        let mut draw_buffers = vec![None; max_color_attachments];
        if max_color_attachments > 0 {
            draw_buffers[0] = Some(0);
        }
        Framebuffer {
            colors: vec![None; max_color_attachments],
            depth_stencil: None,
            stencil_rb: None,
            depth_attached: false,
            draw_buffers,
            read_buffer: (max_color_attachments > 0).then_some(0),
        }
    }
}

// ---------------------------------------------------------------------
// The context state machine
// ---------------------------------------------------------------------

/// One context's full GL 1.x state: one independent state machine per the
/// spec's "one context = one command ring = one independent GL state
/// machine" -- extended, with `CAP_SHARED_CONTEXTS`, to "one *or more*
/// contexts sharing one namespace for five object kinds"; see
/// [`Namespace`]. `Clone` is implemented manually, not derived -- see
/// [`Shared`]'s doc comment for why.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
pub struct State {
    // Saved with the state: a programmable board raises the defaults (8
    // texture units), and the per-unit vectors saved beside this are sized
    // from it. Restoring the defaults instead would shrink them again on
    // the next CTX_RESET_STATE. A state saved before this was serialised
    // loads with the baseline defaults.
    #[serde(default = "Limits::default")]
    limits: Limits,

    /// This context's stable board-slot index, for [`Namespace::Private`]
    /// identity. Set once, outside `reset_state`/`reset_all` entirely
    /// (it is not GL state, the same category as `Context::ring_base`,
    /// which also survives both kinds of reset) -- see
    /// [`State::set_context_index`].
    context_index: u32,
    /// `CTX_SHARE_GROUP` (context register `0x34`): `0` = private
    /// (`Namespace::Private(context_index)`), nonzero = shared
    /// (`Namespace::Shared(share_group)`). Like `context_index`, this is
    /// deliberately outside `reset_state`/`reset_all`'s reach -- a
    /// context's group membership does not change across either kind of
    /// reset, only across the one-time pre-first-command write board.rs
    /// enforces. See [`State::namespace`].
    share_group: u32,

    pub raster: RasterState,
    pub enables: Enables,

    matrix_mode: MatrixMode,
    modelview: MatrixStack,
    projection: MatrixStack,
    /// One stack per texture unit, selected by `active_unit` when
    /// `matrix_mode` is `Texture`.
    texture: Vec<MatrixStack>,

    pub lights: Lights,
    pub light_model: LightModel,
    pub material_front: Material,
    pub material_back: Material,
    pub color_material: ColorMaterial,
    pub clip_planes: ClipPlanes,
    /// Per texture unit.
    pub texgen: Vec<TexGenUnit>,

    /// Shareable (`Namespace`-scoped) with `CAP_SHARED_CONTEXTS`; see
    /// [`Shared`].
    textures: Shared<BTreeMap<u32, TextureObject>>,
    pub texture_units: Vec<TextureUnit>,
    active_unit: u32,

    pub current: CurrentVertex,

    /// Never shareable -- always this context's own, regardless of
    /// `share_group`; see c3d.md's "Cross-context sharing" (a surface is
    /// a render target tied to one context's presentation, matching
    /// real GL's default framebuffer).
    surfaces: BTreeMap<u32, Surface>,
    draw_surface: u32,

    /// Shareable; see [`Shared`].
    shaders: Shared<BTreeMap<u32, ShaderObject>>,
    /// Shareable; see [`Shared`].
    programs: Shared<BTreeMap<u32, ProgramObject>>,
    current_program: u32,

    /// Shareable; see [`Shared`].
    buffers: Shared<BTreeSet<u32>>,
    vertex_attribs: Vec<VertexAttrib>,

    /// Never shareable -- always this context's own; a framebuffer is a
    /// container of attachment *bindings*, not shareable storage,
    /// matching real GL (see c3d.md's "Cross-context sharing").
    framebuffers: BTreeMap<u32, Framebuffer>,
    /// Shareable; see [`Shared`].
    renderbuffers: Shared<BTreeMap<u32, Renderbuffer>>,
    /// Object ids moved or dropped by the destroy commands (a texture or
    /// renderbuffer still attached to a framebuffer moves to a retired id;
    /// every other kind is simply released), in order. The renderer keys its
    /// GPU storage by id and must follow; `dispatch` drains this after each
    /// command into [`crate::c3d::dispatch::RenderOp::Rekey`]. Transient:
    /// never saved.
    #[serde(skip)]
    rekeys: Vec<Rekey>,
    /// Retired renderbuffer/texture ids this context created (see
    /// [`State::collect_retired_renderbuffers`]). The retired objects sit in
    /// the shared maps but are attached only by *this* context's
    /// framebuffers, so only this context may decide they are unreferenced.
    #[serde(default)]
    retired_renderbuffers: BTreeSet<u32>,
    #[serde(default)]
    retired_textures: BTreeSet<u32>,
    /// Level definitions seen: every [`TEXTURE_BUDGET_SUM_EVERY`]th takes the
    /// whole-namespace storage sum whatever its size. Transient.
    #[serde(skip)]
    texture_defines: u32,
    /// Set once a full storage sum found the namespace past half its
    /// budget: from then on every definition takes the sum. Transient.
    #[serde(skip)]
    texture_budget_tight: bool,
    /// A texture id a trace trigger is waiting for, and whether a `TEX_BIND`
    /// of it has happened since (see [`State::set_trace_watch`]). Transient.
    #[serde(skip)]
    trace_watch: Option<u32>,
    #[serde(skip)]
    trace_watch_hit: bool,
    draw_framebuffer: u32,
    read_framebuffer: u32,

    /// `CAP_SHARED_CONTEXTS`'s shareable sync objects
    /// (`FENCE_SYNC_CREATE`/`FENCE_SYNC_DESTROY`/`WAIT_SYNC`/
    /// `SYNC_STATUS`), scoped to a share group exactly like the five
    /// kinds above -- private, group-of-one, when `share_group` is `0`.
    sync_objects: Shared<BTreeMap<u32, SyncObject>>,

    pending_gl_error: Option<GlError>,
}

/// Deliberately not `#[derive(Clone)]` -- see [`Shared`]'s doc comment.
/// Every field clones the ordinary way *except* the six `Shared<_>`
/// fields, which snapshot their current contents into a fresh,
/// unaliased `Rc` rather than cloning the handle: the clone this
/// produces must never see a later mutation by *any* context, including
/// other members of the same share group, exactly as it must never see
/// a later mutation by this same context (the original, single-context
/// staleness bug this snapshot discipline exists to prevent).
/// Which object namespace a [`Rekey`] is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RekeyKind {
    Renderbuffer,
    Texture,
    /// Only a texture's GPU storage (not its palette): released when every
    /// level of a still-existing texture has been made undefined.
    TextureStorage,
    /// Surfaces are never shareable: the renderer keys them by the owning
    /// context, whatever the share group (see `dispatch`'s `apply`).
    Surface,
    Shader,
    Program,
    Buffer,
}

/// An object whose storage the renderer holds by id moved to a new id
/// (`new != 0`) or was dropped (`new == 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rekey {
    pub kind: RekeyKind,
    pub old: u32,
    pub new: u32,
}

/// Most texture storage, in bytes, a guest may define over every level of
/// every texture in a namespace. Counted at 4 bytes a texel (16 for the
/// float formats), without the GPU's own padding.
const MAX_TOTAL_TEXTURE_BYTES: u64 = 512 * 1024 * 1024;

/// Most mip levels a texture may define (`log2(MAX_TEXTURE_SIZE) + 1` with
/// room to spare): an unbounded level number is an unbounded map.
pub const MAX_TEXTURE_LEVELS: u32 = 12;

/// The device's `MAX_TEXTURE_SIZE` (the ring decoder's own limit): level `n`
/// of a texture can be no larger than `max(1, this >> n)`, or no base size
/// could hold it.
const MAX_TEXTURE_BASE_SIZE: u32 = super::ring::MAX_TEXTURE_SIZE;

/// Levels smaller than this skip the (whole-namespace) budget sum...
const TEXTURE_BUDGET_CHECK_MIN_BYTES: u64 = 256 * 1024;
/// ...except every this-many definitions, so a flood of just-under-threshold
/// levels is still caught within a bounded overshoot (this many x the
/// threshold, a few MiB).
const TEXTURE_BUDGET_SUM_EVERY: u32 = 32;

fn texel_bytes(format: TexFormat) -> u64 {
    if format.is_float() {
        16
    } else {
        4
    }
}

/// Bytes of level storage across `textures`, optionally leaving out one
/// `(id, face, level)` that is about to be replaced.
fn texture_storage_bytes(
    textures: &BTreeMap<u32, TextureObject>,
    skip: Option<(u32, u32, u32)>,
) -> u64 {
    textures
        .iter()
        .flat_map(|(tid, t)| {
            t.levels
                .iter()
                .filter(move |((f, l), _)| skip != Some((*tid, *f, *l)))
                .map(|(_, lv)| u64::from(lv.width) * u64::from(lv.height) * texel_bytes(lv.format))
        })
        .fold(0u64, u64::saturating_add)
}

/// Renderbuffer ids at or above this are objects deleted while still attached
/// to a framebuffer; see [`State::renderbuffer_destroy`]. The wire limit
/// (`MAX_RENDERBUFFERS`) is far below it.
const RETIRED_RENDERBUFFER_BASE: u32 = 0x8000_0000;
/// Likewise for textures; see [`State::tex_destroy`].
const RETIRED_TEXTURE_BASE: u32 = 0x8000_0000;

impl Clone for State {
    fn clone(&self) -> Self {
        State {
            limits: self.limits,
            context_index: self.context_index,
            share_group: self.share_group,
            raster: self.raster.clone(),
            enables: self.enables.clone(),
            matrix_mode: self.matrix_mode,
            modelview: self.modelview.clone(),
            projection: self.projection.clone(),
            texture: self.texture.clone(),
            lights: self.lights.clone(),
            light_model: self.light_model.clone(),
            material_front: self.material_front.clone(),
            material_back: self.material_back.clone(),
            color_material: self.color_material.clone(),
            clip_planes: self.clip_planes.clone(),
            texgen: self.texgen.clone(),
            textures: Rc::new(RefCell::new(self.textures.borrow().clone())),
            texture_units: self.texture_units.clone(),
            active_unit: self.active_unit,
            current: self.current.clone(),
            surfaces: self.surfaces.clone(),
            draw_surface: self.draw_surface,
            shaders: Rc::new(RefCell::new(self.shaders.borrow().clone())),
            programs: Rc::new(RefCell::new(self.programs.borrow().clone())),
            current_program: self.current_program,
            buffers: Rc::new(RefCell::new(self.buffers.borrow().clone())),
            vertex_attribs: self.vertex_attribs.clone(),
            framebuffers: self.framebuffers.clone(),
            renderbuffers: Rc::new(RefCell::new(self.renderbuffers.borrow().clone())),
            rekeys: Vec::new(),
            retired_renderbuffers: self.retired_renderbuffers.clone(),
            retired_textures: self.retired_textures.clone(),
            texture_defines: self.texture_defines,
            texture_budget_tight: self.texture_budget_tight,
            trace_watch: self.trace_watch,
            trace_watch_hit: self.trace_watch_hit,
            draw_framebuffer: self.draw_framebuffer,
            read_framebuffer: self.read_framebuffer,
            sync_objects: Rc::new(RefCell::new(self.sync_objects.borrow().clone())),
            pending_gl_error: self.pending_gl_error,
        }
    }
}

impl State {
    pub fn new(limits: Limits) -> State {
        let texture_units = limits.texture_units.max(1);
        State {
            limits,
            context_index: 0,
            share_group: 0,
            raster: RasterState::default(),
            enables: Enables::new(texture_units, limits.max_lights, limits.max_clip_planes),
            matrix_mode: MatrixMode::Modelview,
            modelview: MatrixStack::new(limits.modelview_depth),
            projection: MatrixStack::new(limits.projection_depth),
            texture: (0..texture_units)
                .map(|_| MatrixStack::new(limits.texture_depth))
                .collect(),
            lights: Lights::new(limits.max_lights),
            light_model: LightModel::default(),
            material_front: Material::default(),
            material_back: Material::default(),
            color_material: ColorMaterial::default(),
            clip_planes: ClipPlanes::new(limits.max_clip_planes),
            texgen: (0..texture_units).map(|_| TexGenUnit::default()).collect(),
            textures: Rc::new(RefCell::new(BTreeMap::new())),
            texture_units: (0..texture_units).map(|_| TextureUnit::default()).collect(),
            active_unit: 0,
            current: CurrentVertex::new(texture_units),
            surfaces: BTreeMap::new(),
            draw_surface: 0,
            shaders: Rc::new(RefCell::new(BTreeMap::new())),
            programs: Rc::new(RefCell::new(BTreeMap::new())),
            current_program: 0,
            buffers: Rc::new(RefCell::new(BTreeSet::new())),
            vertex_attribs: (0..limits.max_vertex_attribs)
                .map(|_| VertexAttrib::default())
                .collect(),
            framebuffers: BTreeMap::new(),
            renderbuffers: Rc::new(RefCell::new(BTreeMap::new())),
            rekeys: Vec::new(),
            retired_renderbuffers: BTreeSet::new(),
            retired_textures: BTreeSet::new(),
            texture_defines: 0,
            texture_budget_tight: false,
            trace_watch: None,
            trace_watch_hit: false,
            draw_framebuffer: 0,
            read_framebuffer: 0,
            sync_objects: Rc::new(RefCell::new(BTreeMap::new())),
            pending_gl_error: None,
        }
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// This context's `Namespace` right now: `Shared(share_group)` if
    /// nonzero, else `Private(context_index)`. Every lookup/mutation of
    /// the five shareable object kinds and sync objects, and every
    /// `E_BAD_ID` cross-group visibility check, is ultimately "does this
    /// id exist/resolve within `self.namespace()`'s map" -- but since the
    /// map itself is the aliased `Rc`, in practice nothing needs to
    /// branch on this directly except board.rs's share-group registry
    /// (which uses it only as a lookup *key*, to find or create the
    /// `Rc`s a newly-joining context should alias).
    pub fn namespace(&self) -> Namespace {
        if self.share_group != 0 {
            Namespace::Shared(self.share_group)
        } else {
            Namespace::Private(self.context_index)
        }
    }

    /// Board-assigned identity, set once right after construction and
    /// never touched again (not GL state; see the field's doc comment).
    /// `pub(crate)`: only `board.rs` -- the only layer that knows "which
    /// slot is this" -- ever calls this.
    // Called by the board and the trace runner, which a core-only build
    // leaves out.
    #[cfg_attr(not(feature = "c3d"), allow(dead_code))]
    pub fn set_context_index(&mut self, index: u32) {
        self.context_index = index;
    }

    /// `CTX_SHARE_GROUP`'s current value, for the register read path.
    pub fn share_group(&self) -> u32 {
        self.share_group
    }

    /// This context's board-slot index -- `render.rs` uses this to key
    /// its own GPU-resource maps for the never-shareable kinds
    /// (surfaces), which always resolve by context identity regardless
    /// of `namespace()`/`share_group`.
    pub fn context_index(&self) -> u32 {
        self.context_index
    }

    /// Reverts to a fresh, private (group-of-one) namespace -- `CTX_
    /// SHARE_GROUP` written back to `0` within the same pre-first-
    /// command window [`State::set_share_group`] requires. Safe for the
    /// same reason that method is: nothing could have been created yet.
    // Called only by the board, which a core-only build leaves out.
    #[cfg_attr(not(feature = "c3d"), allow(dead_code))]
    pub(crate) fn set_private(&mut self) {
        self.share_group = 0;
        self.textures = Rc::new(RefCell::new(BTreeMap::new()));
        self.shaders = Rc::new(RefCell::new(BTreeMap::new()));
        self.programs = Rc::new(RefCell::new(BTreeMap::new()));
        self.buffers = Rc::new(RefCell::new(BTreeSet::new()));
        self.renderbuffers = Rc::new(RefCell::new(BTreeMap::new()));
        self.sync_objects = Rc::new(RefCell::new(BTreeMap::new()));
    }

    /// `CTX_SHARE_GROUP`'s write path (context register `0x34`).
    /// `board.rs` enforces the "only before this context's first decoded
    /// command" immutability window (mirroring `RING_SIZE`'s own
    /// "written only while `ENABLE` is clear" rule) *before* calling
    /// this -- by the time this runs, the five shareable maps are
    /// guaranteed still empty (nothing could have been created yet), so
    /// swapping them for a different group's `Rc`s (or back to a fresh
    /// private set) never loses data. `textures`..`sync_objects` are the
    /// *target* `Rc`s to alias -- already resolved by board.rs's
    /// share-group registry (an existing group's live `Rc`s, or freshly
    /// created ones for a new group) -- not constructed here, since only
    /// board.rs has the cross-context visibility to resolve them.
    #[allow(clippy::too_many_arguments)]
    // Called only by the board, which a core-only build leaves out.
    #[cfg_attr(not(feature = "c3d"), allow(dead_code))]
    pub(crate) fn set_share_group(
        &mut self,
        group: u32,
        textures: Shared<BTreeMap<u32, TextureObject>>,
        shaders: Shared<BTreeMap<u32, ShaderObject>>,
        programs: Shared<BTreeMap<u32, ProgramObject>>,
        buffers: Shared<BTreeSet<u32>>,
        renderbuffers: Shared<BTreeMap<u32, Renderbuffer>>,
        sync_objects: Shared<BTreeMap<u32, SyncObject>>,
    ) {
        self.share_group = group;
        self.textures = textures;
        self.shaders = shaders;
        self.programs = programs;
        self.buffers = buffers;
        self.renderbuffers = renderbuffers;
        self.sync_objects = sync_objects;
    }

    // -- GL errors --------------------------------------------------

    /// Record `err` unless an error is already pending: GL's
    /// first-error-wins semantics. A caller (`ring.rs`) calls this both
    /// for errors it detects itself (an unknown enumerant, i.e. a `None`
    /// from a `from_gl`/`from_wire` call) and relies on the `Result`
    /// return of methods such as [`State::push_matrix`] for errors this
    /// module detects.
    #[track_caller]
    pub fn raise_gl_error(&mut self, err: GlError) {
        log::debug!(
            "c3d: GL error {err:?} raised at {}",
            std::panic::Location::caller()
        );
        if self.pending_gl_error.is_none() {
            self.pending_gl_error = Some(err);
        }
    }

    /// The context's `GL_ERROR` register value: the pending error's GL
    /// enumerant, or `GL_NO_ERROR`.
    pub fn gl_error(&self) -> u32 {
        self.pending_gl_error.map_or(GL_NO_ERROR, GlError::to_gl)
    }

    /// `GL_ERROR_ACK`: clears the pending error.
    pub fn ack_gl_error(&mut self) {
        self.pending_gl_error = None;
    }

    // -- Raster state (0x02xx) --------------------------------------

    pub fn enable(&mut self, cap: Capability) {
        self.set_capability(cap, true);
    }

    pub fn disable(&mut self, cap: Capability) {
        self.set_capability(cap, false);
    }

    pub fn is_enabled(&self, cap: Capability) -> bool {
        match cap {
            Capability::AlphaTest => self.enables.alpha_test,
            Capability::Blend => self.enables.blend,
            Capability::CullFace => self.enables.cull_face,
            Capability::DepthTest => self.enables.depth_test,
            Capability::Dither => self.enables.dither,
            Capability::Fog => self.enables.fog,
            Capability::PolygonOffsetFill => self.enables.polygon_offset_fill,
            Capability::ScissorTest => self.enables.scissor_test,
            Capability::Lighting => self.enables.lighting,
            Capability::ColorMaterial => self.enables.color_material,
            Capability::Normalize => self.enables.normalize,
            Capability::RescaleNormal => self.enables.rescale_normal,
            Capability::Light(id) => self.enables.light.get(id.index()).copied().unwrap_or(false),
            Capability::ClipPlane(id) => self
                .enables
                .clip_plane
                .get(id.index())
                .copied()
                .unwrap_or(false),
            Capability::Texture2D => self.per_unit_flag(&self.enables.texture_2d),
            Capability::TextureGenS => self.per_unit_flag(&self.enables.texture_gen_s),
            Capability::TextureGenT => self.per_unit_flag(&self.enables.texture_gen_t),
            Capability::StencilTest => self.enables.stencil_test,
            Capability::CubeMapSeamless => self.enables.cube_map_seamless,
        }
    }

    fn per_unit_flag(&self, flags: &[bool]) -> bool {
        flags
            .get(self.active_unit as usize)
            .copied()
            .unwrap_or(false)
    }

    fn set_capability(&mut self, cap: Capability, value: bool) {
        let unit = self.active_unit as usize;
        match cap {
            Capability::AlphaTest => self.enables.alpha_test = value,
            Capability::Blend => self.enables.blend = value,
            Capability::CullFace => self.enables.cull_face = value,
            Capability::DepthTest => self.enables.depth_test = value,
            Capability::Dither => self.enables.dither = value,
            Capability::Fog => self.enables.fog = value,
            Capability::PolygonOffsetFill => self.enables.polygon_offset_fill = value,
            Capability::ScissorTest => self.enables.scissor_test = value,
            Capability::Lighting => self.enables.lighting = value,
            Capability::ColorMaterial => self.enables.color_material = value,
            Capability::Normalize => self.enables.normalize = value,
            Capability::RescaleNormal => self.enables.rescale_normal = value,
            Capability::Light(id) => {
                if let Some(f) = self.enables.light.get_mut(id.index()) {
                    *f = value;
                }
            }
            Capability::ClipPlane(id) => {
                if let Some(f) = self.enables.clip_plane.get_mut(id.index()) {
                    *f = value;
                }
            }
            Capability::StencilTest => self.enables.stencil_test = value,
            Capability::CubeMapSeamless => self.enables.cube_map_seamless = value,
            Capability::Texture2D => {
                if let Some(f) = self.enables.texture_2d.get_mut(unit) {
                    *f = value;
                }
            }
            Capability::TextureGenS => {
                if let Some(f) = self.enables.texture_gen_s.get_mut(unit) {
                    *f = value;
                }
            }
            Capability::TextureGenT => {
                if let Some(f) = self.enables.texture_gen_t.get_mut(unit) {
                    *f = value;
                }
            }
        }
    }

    pub fn set_blend_func(&mut self, sfactor: BlendFactor, dfactor: BlendFactor) {
        self.raster.blend_src_rgb = sfactor;
        self.raster.blend_dst_rgb = dfactor;
        self.raster.blend_src_alpha = sfactor;
        self.raster.blend_dst_alpha = dfactor;
    }

    pub fn set_blend_func_separate(
        &mut self,
        src_rgb: BlendFactor,
        dst_rgb: BlendFactor,
        src_alpha: BlendFactor,
        dst_alpha: BlendFactor,
    ) {
        self.raster.blend_src_rgb = src_rgb;
        self.raster.blend_dst_rgb = dst_rgb;
        self.raster.blend_src_alpha = src_alpha;
        self.raster.blend_dst_alpha = dst_alpha;
    }

    pub fn set_blend_equation(&mut self, mode: BlendEquation) {
        self.raster.blend_equation = mode;
        self.raster.blend_equation_alpha = mode;
    }

    /// `BLEND_EQUATION_SEPARATE`, baseline (spec draft 0.19, opcode
    /// `0x021F`).
    pub fn set_blend_equation_separate(&mut self, mode_rgb: BlendEquation, mode_a: BlendEquation) {
        self.raster.blend_equation = mode_rgb;
        self.raster.blend_equation_alpha = mode_a;
    }

    /// `CLIP_CONTROL`, `CAP_PROGRAMMABLE` (G10, opcode `0x0223`).
    pub fn set_clip_control(&mut self, depth: ClipControl) {
        self.raster.clip_control = depth;
    }

    /// `BLEND_COLOR`, baseline (spec draft 0.19, opcode `0x021E`).
    pub fn set_blend_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.raster.blend_color = [r, g, b, a];
    }

    pub fn set_depth_func(&mut self, func: DepthFunc) {
        self.raster.depth_func = func;
    }

    pub fn set_depth_mask(&mut self, flag: bool) {
        self.raster.depth_mask = flag;
    }

    pub fn set_depth_range(&mut self, near: f32, far: f32) {
        self.raster.depth_range = (near, far);
    }

    pub fn set_alpha_func(&mut self, func: AlphaFunc, reference: f32) {
        self.raster.alpha_func = func;
        self.raster.alpha_ref = reference;
    }

    /// `STENCIL_FUNC`, `CAP_PROGRAMMABLE`. Sets both faces alike --
    /// equivalent to `set_stencil_func_separate(FrontAndBack, ...)`.
    pub fn set_stencil_func(&mut self, func: StencilCompareFunc, reference: u32, mask: u32) {
        self.raster.stencil_func = func;
        self.raster.stencil_ref = reference;
        self.raster.stencil_read_mask = mask;
        self.raster.stencil_func_back = func;
        self.raster.stencil_ref_back = reference;
        self.raster.stencil_read_mask_back = mask;
    }

    /// `STENCIL_OP`, `CAP_PROGRAMMABLE`. Sets both faces alike.
    pub fn set_stencil_op(&mut self, fail: StencilOp, zfail: StencilOp, zpass: StencilOp) {
        self.raster.stencil_fail_op = fail;
        self.raster.stencil_zfail_op = zfail;
        self.raster.stencil_zpass_op = zpass;
        self.raster.stencil_fail_op_back = fail;
        self.raster.stencil_zfail_op_back = zfail;
        self.raster.stencil_zpass_op_back = zpass;
    }

    /// `STENCIL_MASK`, `CAP_PROGRAMMABLE`. Sets both faces alike.
    pub fn set_stencil_mask(&mut self, mask: u32) {
        self.raster.stencil_write_mask = mask;
        self.raster.stencil_write_mask_back = mask;
    }

    /// `STENCIL_FUNC_SEPARATE`, `CAP_PROGRAMMABLE` (spec draft 0.19,
    /// opcode `0x0220`). `face` `FRONT`/`BACK` touches only that face's
    /// copy; `FRONT_AND_BACK` touches both, same as `set_stencil_func`.
    pub fn set_stencil_func_separate(
        &mut self,
        face: Face,
        func: StencilCompareFunc,
        reference: u32,
        mask: u32,
    ) {
        if face != Face::Back {
            self.raster.stencil_func = func;
            self.raster.stencil_ref = reference;
            self.raster.stencil_read_mask = mask;
        }
        if face != Face::Front {
            self.raster.stencil_func_back = func;
            self.raster.stencil_ref_back = reference;
            self.raster.stencil_read_mask_back = mask;
        }
    }

    /// `STENCIL_OP_SEPARATE`, `CAP_PROGRAMMABLE` (spec draft 0.19, opcode
    /// `0x0222`).
    pub fn set_stencil_op_separate(
        &mut self,
        face: Face,
        fail: StencilOp,
        zfail: StencilOp,
        zpass: StencilOp,
    ) {
        if face != Face::Back {
            self.raster.stencil_fail_op = fail;
            self.raster.stencil_zfail_op = zfail;
            self.raster.stencil_zpass_op = zpass;
        }
        if face != Face::Front {
            self.raster.stencil_fail_op_back = fail;
            self.raster.stencil_zfail_op_back = zfail;
            self.raster.stencil_zpass_op_back = zpass;
        }
    }

    /// `STENCIL_MASK_SEPARATE`, `CAP_PROGRAMMABLE` (spec draft 0.19,
    /// opcode `0x0221`).
    pub fn set_stencil_mask_separate(&mut self, face: Face, mask: u32) {
        if face != Face::Back {
            self.raster.stencil_write_mask = mask;
        }
        if face != Face::Front {
            self.raster.stencil_write_mask_back = mask;
        }
    }

    /// `CLEAR_STENCIL`, `CAP_PROGRAMMABLE`.
    pub fn set_clear_stencil(&mut self, value: u32) {
        self.raster.clear_stencil = value;
    }

    pub fn set_cull_face(&mut self, mode: Face) {
        self.raster.cull_face_mode = mode;
    }

    pub fn set_front_face(&mut self, mode: FrontFace) {
        self.raster.front_face = mode;
    }

    pub fn set_shade_model(&mut self, mode: ShadeModel) {
        self.raster.shade_model = mode;
    }

    pub fn set_color_mask(&mut self, r: bool, g: bool, b: bool, a: bool) {
        self.raster.color_mask = ColorMask { r, g, b, a };
    }

    pub fn set_scissor(&mut self, x: i32, y: i32, w: u32, h: u32) {
        self.raster.scissor = Rect { x, y, w, h };
        self.raster.scissor_set = true;
    }

    pub fn set_viewport(&mut self, x: i32, y: i32, w: u32, h: u32) {
        self.raster.viewport = Rect { x, y, w, h };
        self.raster.viewport_set = true;
    }

    pub fn set_polygon_offset(&mut self, factor: f32, units: f32) {
        self.raster.polygon_offset_factor = factor;
        self.raster.polygon_offset_units = units;
    }

    pub fn set_clear_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.raster.clear_color = [r, g, b, a];
    }

    pub fn set_clear_depth(&mut self, depth: f32) {
        self.raster.clear_depth = depth;
    }

    pub fn set_fog_mode(&mut self, mode: FogMode) {
        self.raster.fog_mode = mode;
    }

    pub fn set_fog_params(&mut self, density: f32, start: f32, end: f32) {
        self.raster.fog_density = density;
        self.raster.fog_start = start;
        self.raster.fog_end = end;
    }

    pub fn set_fog_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.raster.fog_color = [r, g, b, a];
    }

    pub fn set_line_width(&mut self, width: f32) {
        self.raster.line_width = width;
    }

    pub fn set_point_size(&mut self, size: f32) {
        self.raster.point_size = size;
    }

    pub fn set_polygon_mode(&mut self, face: Face, mode: PolygonMode) {
        match face {
            Face::Front => self.raster.polygon_mode_front = mode,
            Face::Back => self.raster.polygon_mode_back = mode,
            Face::FrontAndBack => {
                self.raster.polygon_mode_front = mode;
                self.raster.polygon_mode_back = mode;
            }
        }
    }

    // -- Matrix (0x03xx) ---------------------------------------------

    pub fn set_matrix_mode(&mut self, mode: MatrixMode) {
        self.matrix_mode = mode;
    }

    pub fn matrix_mode(&self) -> MatrixMode {
        self.matrix_mode
    }

    fn stack_mut(&mut self) -> Option<&mut MatrixStack> {
        match self.matrix_mode {
            MatrixMode::Modelview => Some(&mut self.modelview),
            MatrixMode::Projection => Some(&mut self.projection),
            MatrixMode::Texture => self.texture.get_mut(self.active_unit as usize),
        }
    }

    fn stack(&self, mode: MatrixMode) -> Option<&MatrixStack> {
        match mode {
            MatrixMode::Modelview => Some(&self.modelview),
            MatrixMode::Projection => Some(&self.projection),
            MatrixMode::Texture => self.texture.get(self.active_unit as usize),
        }
    }

    /// The top of `unit`'s texture matrix stack, regardless of which unit
    /// `ACTIVE_UNIT` currently selects -- [`MatrixMode::Texture`] via
    /// [`Self::top_matrix`] resolves through the *active* unit (the
    /// command-stream view), but the renderer needs every unit's matrix
    /// at draw time whatever unit happens to be active. `None` for a
    /// unit past the configured limit.
    pub fn texture_matrix(&self, unit: usize) -> Option<Mat4> {
        self.texture.get(unit).map(|s| *s.top())
    }

    /// The top of the current-mode matrix stack, i.e. what `QUERY` would
    /// read for `MODELVIEW_MATRIX`/`PROJECTION_MATRIX`/`TEXTURE_MATRIX`.
    pub fn top_matrix(&self, mode: MatrixMode) -> Option<Mat4> {
        self.stack(mode).map(|s| *s.top())
    }

    /// The modelview matrix in effect right now -- what `LIGHT`'s
    /// `POSITION`/`SPOT_DIRECTION` and `CLIP_PLANE`/`TEXGEN_PLANE`'s eye
    /// plane transform by, regardless of the current `MATRIX_MODE`.
    fn current_modelview(&self) -> Mat4 {
        *self.modelview.top()
    }

    pub fn load_matrix(&mut self, m: [f32; 16]) {
        if let Some(s) = self.stack_mut() {
            s.load(Mat4(m));
        }
    }

    pub fn load_identity(&mut self) {
        if let Some(s) = self.stack_mut() {
            s.load_identity();
        }
    }

    pub fn mult_matrix(&mut self, m: [f32; 16]) {
        if let Some(s) = self.stack_mut() {
            s.mult(&Mat4(m));
        }
    }

    pub fn push_matrix(&mut self) -> Result<(), GlError> {
        match self.stack_mut() {
            Some(s) => {
                let r = s.push();
                if let Err(e) = r {
                    self.raise_gl_error(e);
                }
                r
            }
            None => Ok(()),
        }
    }

    pub fn pop_matrix(&mut self) -> Result<(), GlError> {
        match self.stack_mut() {
            Some(s) => {
                let r = s.pop();
                if let Err(e) = r {
                    self.raise_gl_error(e);
                }
                r
            }
            None => Ok(()),
        }
    }

    pub fn translate(&mut self, x: f32, y: f32, z: f32) {
        if let Some(s) = self.stack_mut() {
            s.mult(&Mat4::translation(x, y, z));
        }
    }

    pub fn rotate(&mut self, angle_deg: f32, x: f32, y: f32, z: f32) {
        if let Some(s) = self.stack_mut() {
            s.mult(&Mat4::rotation(angle_deg, x, y, z));
        }
    }

    pub fn scale(&mut self, x: f32, y: f32, z: f32) {
        if let Some(s) = self.stack_mut() {
            s.mult(&Mat4::scaling(x, y, z));
        }
    }

    pub fn frustum(&mut self, l: f32, r: f32, b: f32, t: f32, n: f32, f: f32) {
        if let Some(s) = self.stack_mut() {
            s.mult(&Mat4::frustum(l, r, b, t, n, f));
        }
    }

    pub fn ortho(&mut self, l: f32, r: f32, b: f32, t: f32, n: f32, f: f32) {
        if let Some(s) = self.stack_mut() {
            s.mult(&Mat4::ortho(l, r, b, t, n, f));
        }
    }

    // -- Lighting, clipping and texgen (0x04xx) -----------------------

    pub fn set_light(&mut self, light: LightId, param: LightParam, v: [f32; 4]) {
        let modelview = self.current_modelview();
        // A no-op past the board's configured `MAX_LIGHTS`; `E_LIMIT` for
        // that is `ring.rs`'s job, mirroring out-of-range texture units.
        let Some(l) = self.lights.0.get_mut(light.index()) else {
            return;
        };
        match param {
            LightParam::Ambient => l.ambient = v,
            LightParam::Diffuse => l.diffuse = v,
            LightParam::Specular => l.specular = v,
            LightParam::Position => l.position = modelview.transform_point(v),
            LightParam::SpotDirection => {
                let dir3 = [v[0], v[1], v[2]];
                l.spot_direction = modelview.transform_direction3(dir3);
            }
            LightParam::SpotExponent => l.spot_exponent = v[0],
            LightParam::SpotCutoff => l.spot_cutoff = v[0],
            LightParam::ConstantAttenuation => l.constant_attenuation = v[0],
            LightParam::LinearAttenuation => l.linear_attenuation = v[0],
            LightParam::QuadraticAttenuation => l.quadratic_attenuation = v[0],
        }
    }

    pub fn set_light_model(&mut self, param: LightModelParam, v: [f32; 4]) {
        match param {
            LightModelParam::Ambient => self.light_model.ambient = v,
            LightModelParam::LocalViewer => self.light_model.local_viewer = v[0] != 0.0,
            LightModelParam::TwoSide => self.light_model.two_side = v[0] != 0.0,
        }
    }

    fn set_material_one(m: &mut Material, param: MaterialParam, v: [f32; 4]) {
        match param {
            MaterialParam::Ambient => m.ambient = v,
            MaterialParam::Diffuse => m.diffuse = v,
            MaterialParam::Specular => m.specular = v,
            MaterialParam::Emission => m.emission = v,
            MaterialParam::Shininess => m.shininess = v[0],
            MaterialParam::AmbientAndDiffuse => {
                m.ambient = v;
                m.diffuse = v;
            }
        }
    }

    pub fn set_material(&mut self, face: Face, param: MaterialParam, v: [f32; 4]) {
        match face {
            Face::Front => Self::set_material_one(&mut self.material_front, param, v),
            Face::Back => Self::set_material_one(&mut self.material_back, param, v),
            Face::FrontAndBack => {
                Self::set_material_one(&mut self.material_front, param, v);
                Self::set_material_one(&mut self.material_back, param, v);
            }
        }
    }

    pub fn set_color_material(&mut self, face: Face, mode: ColorMaterialMode) {
        self.color_material = ColorMaterial { face, mode };
    }

    /// A row-vector-by-matrix transform of a plane equation by `m`'s
    /// inverse: `plane * m^-1`, per GL's rule for transforming
    /// `CLIP_PLANE`/`TEXGEN_PLANE(EYE_PLANE)` equations by "the inverse
    /// modelview at the time of the command". A singular modelview (GL
    /// leaves this undefined) falls back to the identity rather than
    /// panicking or propagating a `NaN`-laden plane.
    fn eye_transform(m: &Mat4, plane: [f32; 4]) -> [f32; 4] {
        let inv = m.inverse().unwrap_or_else(Mat4::identity);
        let mut out = [0.0f32; 4];
        for col in 0..4 {
            let mut sum = 0.0f32;
            for row in 0..4 {
                sum += plane[row] * inv.get(row, col);
            }
            out[col] = sum;
        }
        out
    }

    pub fn set_clip_plane(&mut self, plane: ClipPlaneId, eq: [f32; 4]) {
        let transformed = Self::eye_transform(&self.current_modelview(), eq);
        // A no-op past the board's configured `MAX_CLIP_PLANES`; see
        // `set_light`'s note.
        if let Some(slot) = self.clip_planes.0.get_mut(plane.index()) {
            *slot = transformed;
        }
    }

    pub fn set_texgen_mode(&mut self, unit: u32, coord: TexCoord, mode: TexGenMode) {
        if let Some(u) = self.texgen.get_mut(unit as usize) {
            match coord {
                TexCoord::S => u.mode_s = mode,
                TexCoord::T => u.mode_t = mode,
            }
        }
    }

    pub fn set_texgen_plane(
        &mut self,
        unit: u32,
        coord: TexCoord,
        plane: TexGenPlaneKind,
        eq: [f32; 4],
    ) {
        let eq = match plane {
            TexGenPlaneKind::ObjectPlane => eq,
            TexGenPlaneKind::EyePlane => Self::eye_transform(&self.current_modelview(), eq),
        };
        if let Some(u) = self.texgen.get_mut(unit as usize) {
            match (coord, plane) {
                (TexCoord::S, TexGenPlaneKind::ObjectPlane) => u.object_plane_s = eq,
                (TexCoord::T, TexGenPlaneKind::ObjectPlane) => u.object_plane_t = eq,
                (TexCoord::S, TexGenPlaneKind::EyePlane) => u.eye_plane_s = eq,
                (TexCoord::T, TexGenPlaneKind::EyePlane) => u.eye_plane_t = eq,
            }
        }
    }

    // -- Textures (0x05xx) --------------------------------------------

    /// `TEX_CREATE`: creates an empty object with default parameters, or
    /// resets an existing one to defaults (per the spec, "Creating an
    /// existing ID resets it") without touching who has it bound.
    pub fn tex_create(&mut self, id: u32) {
        self.textures
            .borrow_mut()
            .insert(id, TextureObject::default());
    }

    /// `TEX_CREATE_CUBE`: as `TEX_CREATE`, but `id` becomes a cube-map
    /// object. `TEX_CREATE`/`TEX_CREATE_CUBE` on an existing `id`
    /// recreates it as the new kind, discarding whatever levels (2D or
    /// per-face) it previously held -- exactly `TEX_CREATE`'s own
    /// "resets its parameters and discards its images" rule, just with a
    /// different resulting kind.
    pub fn tex_create_cube(&mut self, id: u32) {
        self.textures.borrow_mut().insert(
            id,
            TextureObject {
                kind: TextureKind::Cube,
                ..TextureObject::default()
            },
        );
    }

    /// Protocol-level kind check for a texture-kind-specific opcode
    /// (`TEX_IMAGE` vs `TEX_IMAGE_FACE`, `FRAMEBUFFER_ATTACH_TEXTURE` vs
    /// `_FACE`, and so on): `E_BAD_ARG` if `id` names an existing object
    /// of the other kind. A nonexistent `id` is not this check's concern
    /// -- each caller's own GL-error-class "exists at all" check
    /// (`define_tex_level`, a `levels` lookup, `framebuffer_attach_texture`'s
    /// own early return) handles that separately, exactly like every
    /// other texture op's layering.
    pub fn check_texture_kind(&self, id: u32, want: TextureKind) -> Result<(), ErrorCode> {
        match self.textures.borrow().get(&id) {
            Some(tex) if tex.kind != want => Err(ErrorCode::BadArg),
            _ => Ok(()),
        }
    }

    /// `TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE`/`TEX_PALETTE`/`TEX_GENERATE_
    /// MIPS` all refuse a `DEPTH`-format texture outright (G8, `c3d-cmd-
    /// textures`'s "Depth textures": a colour framebuffer has nothing
    /// meaningful to copy into depth storage, and palette lookup/mipmap
    /// generation have no defined meaning for depth either). `id`'s
    /// level `0`, face `0` is the texture object's one, defining level
    /// in version 1 -- a depth texture is never a cube map and never has
    /// more than one level. Not yet having a defined level `0` at all
    /// (`None`) is `Ok`: there is nothing yet to refuse.
    pub fn check_not_depth_texture(&self, id: u32) -> Result<(), ErrorCode> {
        let is_depth = self
            .texture(id)
            .and_then(|t| t.levels.get(&(0, 0)).copied())
            .is_some_and(|l| l.format.is_depth_like());
        if is_depth {
            Err(ErrorCode::BadArg)
        } else {
            Ok(())
        }
    }

    /// `TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE`/`TEX_PALETTE` all refuse any
    /// of the ten `GL_OES_texture_float`/`GL_OES_texture_half_float`
    /// formats outright (G8, "Float and half-float textures": a colour
    /// framebuffer's own storage is always normalized, never floating-
    /// point, so there is nothing coherent to copy into float-precision
    /// storage, and indexed palette lookup has no defined meaning for it
    /// either). Deliberately a separate check from
    /// [`Self::check_not_depth_texture`] rather than one combined guard:
    /// `TEX_GENERATE_MIPS` calls only the depth one, since averaging
    /// floating-point texel values *is* well-defined, unlike depth.
    pub fn check_not_float_texture(&self, id: u32) -> Result<(), ErrorCode> {
        let is_float = self
            .texture(id)
            .and_then(|t| t.levels.get(&(0, 0)).copied())
            .is_some_and(|l| l.format.is_float());
        if is_float {
            Err(ErrorCode::BadArg)
        } else {
            Ok(())
        }
    }

    /// `TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE`/`TEX_PALETTE`/`TEX_GENERATE_
    /// MIPS` all refuse any of the three `BC1`/`BC2`/`BC3` formats (G9,
    /// "Compressed textures") -- unlike [`Self::check_not_float_texture`],
    /// called at `TEX_GENERATE_MIPS` too (there is no device-side `BC`
    /// encoder, so a generated level has no coherent meaning, the same
    /// reasoning `check_not_depth_texture` already established there).
    pub fn check_not_compressed_texture(&self, id: u32) -> Result<(), ErrorCode> {
        let is_compressed = self
            .texture(id)
            .and_then(|t| t.levels.get(&(0, 0)).copied())
            .is_some_and(|l| l.format.is_compressed());
        if is_compressed {
            Err(ErrorCode::BadArg)
        } else {
            Ok(())
        }
    }

    /// `TEX_DESTROY`: releases the object and unbinds it from every unit.
    /// `TEX_DESTROY`: unbinds it from every unit, and -- matching
    /// `RENDERBUFFER_DESTROY`'s identical rule, and real GL's "deleting
    /// an attached object detaches it" behaviour -- detaches it from any
    /// framebuffer colour attachment point, or (G8, depth textures) the
    /// depth/stencil attachment point, that held it. Without this,
    /// `FRAMEBUFFER_STATUS` on a framebuffer whose attached texture was
    /// just destroyed would read `FRAMEBUFFER_INCOMPLETE_ATTACHMENT` (a
    /// dangling reference) rather than the correct `FRAMEBUFFER_
    /// INCOMPLETE_MISSING_ATTACHMENT` (no attachment at all).
    pub fn tex_destroy(&mut self, id: u32) {
        for unit in &mut self.texture_units {
            if unit.bound_texture == id {
                unit.bound_texture = 0;
            }
            if unit.bound_cube == id {
                unit.bound_cube = 0;
            }
        }
        // Same GL rule as `renderbuffer_destroy`: only the bound
        // framebuffers lose it; any other keeps the storage alive under a
        // retired id.
        let bound = [self.draw_framebuffer, self.read_framebuffer];
        let holds = |a: &Option<FramebufferAttachment>| {
            matches!(a, Some(FramebufferAttachment::Texture { id: t, .. }) if *t == id)
                || matches!(a, Some(FramebufferAttachment::TextureFace { id: t, .. }) if *t == id)
        };
        let mut kept = false;
        for (fb_id, fb) in self.framebuffers.iter_mut() {
            let is_bound = bound.contains(fb_id);
            for slot in fb
                .colors
                .iter_mut()
                .chain(std::iter::once(&mut fb.depth_stencil))
            {
                if holds(slot) {
                    if is_bound {
                        *slot = None;
                    } else {
                        kept = true;
                    }
                }
            }
        }
        if kept {
            let retired = {
                let mut textures = self.textures.borrow_mut();
                let retired = textures
                    .keys()
                    .next_back()
                    .copied()
                    .unwrap_or(0)
                    .max(RETIRED_TEXTURE_BASE - 1)
                    + 1;
                if let Some(object) = textures.remove(&id) {
                    textures.insert(retired, object);
                }
                retired
            };
            for fb in self.framebuffers.values_mut() {
                for slot in fb
                    .colors
                    .iter_mut()
                    .chain(std::iter::once(&mut fb.depth_stencil))
                {
                    match slot {
                        Some(FramebufferAttachment::Texture { id: t, .. })
                        | Some(FramebufferAttachment::TextureFace { id: t, .. })
                            if *t == id =>
                        {
                            *t = retired;
                        }
                        _ => {}
                    }
                }
            }
            self.retired_textures.insert(retired);
            self.rekeys.push(Rekey {
                kind: RekeyKind::Texture,
                old: id,
                new: retired,
            });
        } else {
            self.textures.borrow_mut().remove(&id);
            self.rekeys.push(Rekey {
                kind: RekeyKind::Texture,
                old: id,
                new: 0,
            });
        }
        self.collect_retired_renderbuffers();
    }

    /// [`TextureObject::is_complete`] for texture `id`, `None` if there is
    /// no such texture. Borrows rather than cloning, for the draw path.
    pub fn texture_is_complete(&self, id: u32) -> Option<bool> {
        self.textures
            .borrow()
            .get(&id)
            .map(TextureObject::is_complete)
    }

    /// Texture `id`'s kind and completeness, `None` if it does not exist.
    pub fn texture_kind_and_completeness(&self, id: u32) -> Option<(TextureKind, bool)> {
        self.textures
            .borrow()
            .get(&id)
            .map(|t| (t.kind, t.is_complete()))
    }

    /// `TEX_GENERATE_MIPS`: records the shape of every level the renderer
    /// is about to generate, for each face whose level 0 is defined (the
    /// halved sizes, down to 1x1, in level 0's format), so completeness
    /// sees the chain.
    pub fn tex_generate_mip_shapes(&mut self, id: u32) -> bool {
        // The chain adds about a third again to each face; refuse it (as
        // GL_OUT_OF_MEMORY) if that would pass the storage budget.
        let over_budget = {
            let textures = self.textures.borrow();
            textures.get(&id).is_some_and(|tex| {
                // The levels >= 1 being regenerated are replaced, not added
                // to: count everything else, then the chain's own size.
                let others = textures
                    .iter()
                    .filter(|(tid, _)| **tid != id)
                    .map(|(_, t)| t)
                    .flat_map(|t| t.levels.values())
                    .map(|lv| u64::from(lv.width) * u64::from(lv.height) * texel_bytes(lv.format))
                    .fold(0u64, u64::saturating_add);
                let mut own = 0u64;
                for ((_, level), lv) in &tex.levels {
                    if *level == 0 && lv.width != 0 && lv.height != 0 {
                        let (mut w, mut h) = (u64::from(lv.width), u64::from(lv.height));
                        let bytes = texel_bytes(lv.format);
                        loop {
                            own = own.saturating_add(w * h * bytes);
                            if w == 1 && h == 1 {
                                break;
                            }
                            (w, h) = ((w / 2).max(1), (h / 2).max(1));
                        }
                    }
                }
                others.saturating_add(own) > MAX_TOTAL_TEXTURE_BYTES
            })
        };
        if over_budget {
            self.raise_gl_error(GlError::OutOfMemory);
            return false;
        }
        let mut textures = self.textures.borrow_mut();
        let Some(tex) = textures.get_mut(&id) else {
            return true;
        };
        let faces: &[u32] = match tex.kind {
            TextureKind::Flat => &[0],
            TextureKind::Cube => &[0, 1, 2, 3, 4, 5],
        };
        for &face in faces {
            let Some(base) = tex.levels.get(&(face, 0)).copied() else {
                continue;
            };
            if base.width == 0 || base.height == 0 {
                continue;
            }
            let mut level = 1;
            loop {
                let (w, h) = ((base.width >> level).max(1), (base.height >> level).max(1));
                tex.levels.insert(
                    (face, level),
                    TexLevel {
                        width: w,
                        height: h,
                        format: base.format,
                    },
                );
                if w == 1 && h == 1 {
                    break;
                }
                level += 1;
            }
        }
        true
    }

    /// Returns a clone, not a reference: `textures` is shareable
    /// (`Rc<RefCell<_>>`, see [`Shared`]) with `CAP_SHARED_CONTEXTS`, so
    /// a borrowed reference could not outlive the temporary `Ref` guard
    /// `RefCell::borrow` returns. `TextureObject` is already `Clone`
    /// (the map it lives in always has been); every caller already only
    /// reads a field or two and drops the result immediately.
    pub fn texture(&self, id: u32) -> Option<TextureObject> {
        self.textures.borrow().get(&id).cloned()
    }

    /// `TEX_BIND`. A no-op if `unit` is out of range or `id` is not a
    /// created object -- both are protocol-level (`E_LIMIT`/`E_BAD_ID`)
    /// concerns the ring decoder is expected to have already rejected;
    /// this is a defensive fallback, not a second error path.
    pub fn tex_bind(&mut self, unit: u32, id: u32) {
        let kind = self.textures.borrow().get(&id).map(|t| t.kind);
        if id != 0 && kind.is_none() {
            return;
        }
        if let Some(u) = self.texture_units.get_mut(unit as usize) {
            if self.trace_watch == Some(id) {
                self.trace_watch_hit = true;
            }
            match kind {
                None => {
                    u.bound_texture = 0;
                    u.bound_cube = 0;
                }
                Some(TextureKind::Flat) => u.bound_texture = id,
                Some(TextureKind::Cube) => u.bound_cube = id,
            }
        }
    }

    /// Watches for a `TEX_BIND` of `id` (`None`: stop watching). A bind event,
    /// not the texture merely being bound, is what a trace trigger waits for:
    /// every successful bind of it sets the hit flag, however many other
    /// binds follow in the same batch.
    pub fn set_trace_watch(&mut self, id: Option<u32>) {
        if self.trace_watch != id {
            self.trace_watch = id;
            self.trace_watch_hit = false;
        }
    }

    /// Whether the watched texture was bound since the last call.
    pub fn take_trace_watch_hit(&mut self) -> bool {
        std::mem::take(&mut self.trace_watch_hit)
    }

    /// `TEX_PARAM`. `Err(GL_INVALID_OPERATION)` if `id` was never
    /// created (or has been destroyed).
    pub fn set_tex_param(&mut self, id: u32, param: TexParam) -> Result<(), GlError> {
        // Checked (and any error raised) before taking the mutable
        // borrow below: `raise_gl_error` takes `&mut self` as a whole,
        // which a live `RefMut` derived from `self.textures` (one field)
        // would conflict with -- `Rc<RefCell<_>>`'s price for being
        // shareable across contexts, see `Shared`'s doc comment.
        if !self.textures.borrow().contains_key(&id) {
            self.raise_gl_error(GlError::InvalidOperation);
            return Err(GlError::InvalidOperation);
        }
        let mut textures = self.textures.borrow_mut();
        let tex = textures
            .get_mut(&id)
            .expect("just checked contains_key above");
        match param {
            TexParam::MinFilter(f) => tex.min_filter = f,
            TexParam::MagFilter(f) => tex.mag_filter = f,
            TexParam::WrapS(w) => tex.wrap_s = w,
            TexParam::WrapT(w) => tex.wrap_t = w,
        }
        Ok(())
    }

    /// `TEX_PARAMF`. `Err(GL_INVALID_OPERATION)` if `id` was never
    /// created (or has been destroyed) -- same contract as
    /// [`State::set_tex_param`]. Clamps to `self.limits`' matching
    /// `MAX_TEXTURE_LOD_BIAS`/`MAX_TEXTURE_MAX_ANISOTROPY` at set time,
    /// rather than at sampling time, so every later reader (the renderer,
    /// a future `glGetTexParameterfv`-style query) sees the already-
    /// clamped value with no clamp logic of its own to duplicate.
    pub fn set_tex_param_f(&mut self, id: u32, param: TexParamF) -> Result<(), GlError> {
        if !self.textures.borrow().contains_key(&id) {
            self.raise_gl_error(GlError::InvalidOperation);
            return Err(GlError::InvalidOperation);
        }
        let mut textures = self.textures.borrow_mut();
        let tex = textures
            .get_mut(&id)
            .expect("just checked contains_key above");
        match param {
            TexParamF::LodBias(v) => {
                let max = self.limits.max_texture_lod_bias;
                tex.lod_bias = v.clamp(-max, max);
            }
            TexParamF::MaxAnisotropy(v) => {
                tex.max_anisotropy = v.clamp(1.0, self.limits.max_texture_max_anisotropy);
            }
        }
        Ok(())
    }

    /// Records `TEX_IMAGE`/`TEX_COPY_IMAGE`'s resulting level shape (the
    /// pixels themselves are the board/GPU layer's concern). `face` is
    /// always `0` for these two (2D-only) opcodes; `TEX_IMAGE_FACE`/
    /// `TEX_COPY_IMAGE_FACE` go through [`State::define_tex_level_face`]
    /// instead, which also accepts `1..5`.
    pub fn define_tex_level(
        &mut self,
        id: u32,
        level: u32,
        format: TexFormat,
        width: u32,
        height: u32,
    ) -> Result<(), GlError> {
        self.define_tex_level_face(id, 0, level, format, width, height)
    }

    /// `TEX_IMAGE_FACE`/`TEX_COPY_IMAGE_FACE`'s resulting level shape, for
    /// one face independently of every other face or level -- GL-lazy,
    /// per `c3d-cmd-textures`'s "Cube-map completeness": this never
    /// fails because of another face's or level's shape.
    pub fn define_tex_level_face(
        &mut self,
        id: u32,
        face: u32,
        level: u32,
        format: TexFormat,
        width: u32,
        height: u32,
    ) -> Result<(), GlError> {
        if !self.textures.borrow().contains_key(&id) {
            self.raise_gl_error(GlError::InvalidOperation);
            return Err(GlError::InvalidOperation);
        }
        // A level number is a guest u32 and every one adds a map entry: a
        // chain never needs more than log2(MAX_TEXTURE_SIZE) + 1.
        // A level sent before level 0 sizes the GPU allocation as
        // `size << level`, so a level must also fit under its own shift of
        // the largest base.
        let level_cap = (MAX_TEXTURE_BASE_SIZE >> level.min(31)).max(1);
        if level >= MAX_TEXTURE_LEVELS || width > level_cap || height > level_cap {
            self.raise_gl_error(GlError::InvalidValue);
            return Err(GlError::InvalidValue);
        }
        let mut textures = self.textures.borrow_mut();
        // Total storage budget over every texture in the namespace: each is
        // within its own size limit, but thousands of them together would
        // exhaust the host's GPU/host memory (and abort on allocation
        // failure).
        // The full sum walks every level of every texture, so it is taken for
        // levels big enough to matter and, whatever the size, every
        // `TEXTURE_BUDGET_SUM_EVERY`th definition.
        let this = u64::from(width) * u64::from(height) * texel_bytes(format);
        self.texture_defines = self.texture_defines.wrapping_add(1);
        let others = if this >= TEXTURE_BUDGET_CHECK_MIN_BYTES
            || self.texture_budget_tight
            || self
                .texture_defines
                .is_multiple_of(TEXTURE_BUDGET_SUM_EVERY)
        {
            let others = texture_storage_bytes(&textures, Some((id, face, level)));
            // Near the limit every definition is summed, so the sampling
            // cannot be used to creep past it 31 small levels at a time.
            self.texture_budget_tight = others.saturating_add(this) > MAX_TOTAL_TEXTURE_BYTES / 2;
            others
        } else {
            0
        };
        if others.saturating_add(this) > MAX_TOTAL_TEXTURE_BYTES {
            drop(textures);
            self.raise_gl_error(GlError::OutOfMemory);
            return Err(GlError::OutOfMemory);
        }
        let tex = textures
            .get_mut(&id)
            .expect("just checked contains_key above");
        tex.levels.insert(
            (face, level),
            TexLevel {
                width,
                height,
                format,
            },
        );
        Ok(())
    }

    /// `TEX_IMAGE`/`TEX_IMAGE_FACE` with a zero size: GL's zero-size image
    /// makes the level undefined, so its recorded shape is dropped and the
    /// texture's completeness sees it as missing. The pixels the GPU still
    /// holds are overwritten when the level is next defined.
    pub fn undefine_tex_level(&mut self, id: u32, face: u32, level: u32) -> Result<(), GlError> {
        if !self.textures.borrow().contains_key(&id) {
            self.raise_gl_error(GlError::InvalidOperation);
            return Err(GlError::InvalidOperation);
        }
        if let Some(tex) = self.textures.borrow_mut().get_mut(&id) {
            tex.levels.remove(&(face, level));
        }
        Ok(())
    }

    /// Forgets every recorded level of texture `id`, on every face: the
    /// renderer's allocation (sized by level 0) has been released, so no
    /// level it held exists any more. A no-op for an unknown texture.
    pub fn undefine_all_tex_levels(&mut self, id: u32) {
        if let Some(tex) = self.textures.borrow_mut().get_mut(&id) {
            tex.levels.clear();
        }
    }

    /// `TEX_PALETTE`. `entries == 0` unbinds, per the spec.
    pub fn set_tex_palette(&mut self, id: u32, entries: u32) -> Result<(), GlError> {
        if !self.textures.borrow().contains_key(&id) {
            self.raise_gl_error(GlError::InvalidOperation);
            return Err(GlError::InvalidOperation);
        }
        let mut textures = self.textures.borrow_mut();
        let tex = textures
            .get_mut(&id)
            .expect("just checked contains_key above");
        tex.palette_entries = if entries == 0 { None } else { Some(entries) };
        Ok(())
    }

    pub fn set_tex_env(&mut self, unit: u32, param: TexEnvParam) {
        if let Some(u) = self.texture_units.get_mut(unit as usize) {
            match param {
                TexEnvParam::Mode(m) => u.env_mode = m,
                TexEnvParam::CoordSpace(s) => u.coord_space = s,
            }
        }
    }

    pub fn set_tex_env_color(&mut self, unit: u32, r: f32, g: f32, b: f32, a: f32) {
        if let Some(u) = self.texture_units.get_mut(unit as usize) {
            u.env_color = [r, g, b, a];
        }
    }

    pub fn set_active_unit(&mut self, unit: u32) {
        self.active_unit = unit;
    }

    pub fn active_unit(&self) -> u32 {
        self.active_unit
    }

    // -- Current vertex state (0x06xx) ---------------------------------

    pub fn set_current_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.current.color = [r, g, b, a];
    }

    pub fn set_current_normal(&mut self, x: f32, y: f32, z: f32) {
        self.current.normal = [x, y, z];
    }

    pub fn set_current_texcoord(&mut self, unit: u32, s: f32, t: f32) {
        if let Some(tc) = self.current.texcoord.get_mut(unit as usize) {
            *tc = (s, t);
        }
    }

    pub fn set_current_fogcoord(&mut self, f: f32) {
        self.current.fogcoord = f;
    }

    // -- Surfaces (0x01xx) ----------------------------------------------

    /// `SURFACE_DEFINE`: creates or redefines `id`.
    pub fn surface_define(&mut self, id: u32, surface: Surface) {
        self.surfaces.insert(id, surface);
    }

    /// `SURFACE_DESTROY`. If `id` was the draw surface, the draw surface
    /// becomes `0` (subsequent draws are `E_NO_SURFACE`, per the spec --
    /// enforced by the ring/board layer, not this module).
    pub fn surface_destroy(&mut self, id: u32) {
        self.surfaces.remove(&id);
        self.rekeys.push(Rekey {
            kind: RekeyKind::Surface,
            old: id,
            new: 0,
        });
        if self.draw_surface == id {
            self.draw_surface = 0;
        }
    }

    pub fn surface(&self, id: u32) -> Option<&Surface> {
        self.surfaces.get(&id)
    }

    /// `SET_DRAW_SURFACE`. When `id` names a defined surface, the scissor
    /// and viewport reset to the full surface, per the spec's initial
    /// raster state ("scissor and viewport the full draw surface at
    /// `SET_DRAW_SURFACE` time").
    pub fn set_draw_surface(&mut self, id: u32) {
        self.draw_surface = id;
        if let Some(s) = self.surfaces.get(&id) {
            let full = Rect {
                x: 0,
                y: 0,
                w: s.width,
                h: s.height,
            };
            self.raster.scissor = full;
            self.raster.viewport = full;
            self.raster.scissor_set = true;
            self.raster.viewport_set = true;
        }
    }

    pub fn draw_surface(&self) -> u32 {
        self.draw_surface
    }

    // -- Shaders and programs (CAP_PROGRAMMABLE) -------------------------

    /// `SHADER_CREATE`. Re-creating an existing id discards its previous
    /// kind, source and compile result (the latter two live in
    /// `render.rs`, which the caller is responsible for re-initialising
    /// alongside this -- see `dispatch.rs`'s `Command::ShaderCreate` arm).
    pub fn shader_create(&mut self, id: u32, kind: ShaderKind) {
        self.shaders.borrow_mut().insert(id, ShaderObject { kind });
        // Re-creating an id starts from nothing on the renderer side too.
        self.rekeys.push(Rekey {
            kind: RekeyKind::Shader,
            old: id,
            new: 0,
        });
    }

    /// `SHADER_DESTROY`: releases the object and detaches it from every
    /// program that had it attached.
    pub fn shader_destroy(&mut self, id: u32) {
        self.shaders.borrow_mut().remove(&id);
        self.rekeys.push(Rekey {
            kind: RekeyKind::Shader,
            old: id,
            new: 0,
        });
        for program in self.programs.borrow_mut().values_mut() {
            if program.attached_vertex == Some(id) {
                program.attached_vertex = None;
            }
            if program.attached_fragment == Some(id) {
                program.attached_fragment = None;
            }
        }
    }

    /// Returns a clone, not a reference -- see [`State::texture`]'s
    /// identical reasoning.
    pub fn shader(&self, id: u32) -> Option<ShaderObject> {
        self.shaders.borrow().get(&id).cloned()
    }

    /// `PROGRAM_CREATE`. Re-creating an existing id discards its previous
    /// attachments (and, in `render.rs`, its previous link result),
    /// exactly as `SHADER_CREATE` does for a shader.
    pub fn program_create(&mut self, id: u32) {
        self.programs
            .borrow_mut()
            .insert(id, ProgramObject::default());
        self.rekeys.push(Rekey {
            kind: RekeyKind::Program,
            old: id,
            new: 0,
        });
    }

    /// `PROGRAM_DESTROY`: releases the object. If it was the current
    /// program, the current program becomes `0`, per `PROGRAM_DESTROY`'s
    /// spec (mirroring `SURFACE_DESTROY`'s effect on the draw surface).
    pub fn program_destroy(&mut self, id: u32) {
        self.programs.borrow_mut().remove(&id);
        self.rekeys.push(Rekey {
            kind: RekeyKind::Program,
            old: id,
            new: 0,
        });
        if self.current_program == id {
            self.current_program = 0;
        }
    }

    /// Returns a clone, not a reference -- see [`State::texture`]'s
    /// identical reasoning.
    pub fn program(&self, id: u32) -> Option<ProgramObject> {
        self.programs.borrow().get(&id).cloned()
    }

    /// `PROGRAM_ATTACH`. `Ok(())` and a no-op if `program` or `shader` was
    /// never created (a defensive fallback, not a second error path --
    /// see [`State::tex_bind`]'s identical reasoning). `Err(GL_INVALID_
    /// OPERATION)` if a shader of the same kind is already attached, per
    /// the spec.
    pub fn program_attach(&mut self, program: u32, shader: u32) -> Result<(), GlError> {
        let Some(kind) = self.shaders.borrow().get(&shader).map(|s| s.kind) else {
            return Ok(());
        };
        // Read-only pass first, and any error raised here, before taking
        // the mutable borrow below -- `raise_gl_error` needs `&mut self`
        // as a whole, which a live `RefMut` from `self.programs` (one
        // field) would conflict with. See `set_tex_param`'s identical
        // reasoning.
        let already_attached = {
            let programs = self.programs.borrow();
            let Some(prog) = programs.get(&program) else {
                return Ok(());
            };
            match kind {
                ShaderKind::Vertex => prog.attached_vertex.is_some(),
                ShaderKind::Fragment => prog.attached_fragment.is_some(),
            }
        };
        if already_attached {
            self.raise_gl_error(GlError::InvalidOperation);
            return Err(GlError::InvalidOperation);
        }
        let mut programs = self.programs.borrow_mut();
        let prog = programs.get_mut(&program).expect("checked above");
        let slot = match kind {
            ShaderKind::Vertex => &mut prog.attached_vertex,
            ShaderKind::Fragment => &mut prog.attached_fragment,
        };
        *slot = Some(shader);
        Ok(())
    }

    /// `PROGRAM_DETACH`. A no-op if `shader` was not attached to
    /// `program` (including if either was never created).
    pub fn program_detach(&mut self, program: u32, shader: u32) {
        let mut programs = self.programs.borrow_mut();
        if let Some(prog) = programs.get_mut(&program) {
            if prog.attached_vertex == Some(shader) {
                prog.attached_vertex = None;
            }
            if prog.attached_fragment == Some(shader) {
                prog.attached_fragment = None;
            }
        }
    }

    /// `USE_PROGRAM`. A no-op if `program` is nonzero and was never
    /// created (defensive fallback, as above); `0` always succeeds
    /// (clears the current program).
    pub fn use_program(&mut self, program: u32) {
        if program != 0 && !self.programs.borrow().contains_key(&program) {
            return;
        }
        self.current_program = program;
    }

    pub fn current_program(&self) -> u32 {
        self.current_program
    }

    /// `E_NO_PROGRAM`: a programmable draw issued with no current
    /// program bound (`USE_PROGRAM 0`, or never set). Mirrors
    /// [`State::require_draw_surface`]'s shape exactly.
    pub fn require_current_program(&self) -> Result<u32, ErrorCode> {
        if self.current_program == 0 {
            Err(ErrorCode::NoProgram)
        } else {
            Ok(self.current_program)
        }
    }

    // -- Cross-context sync objects (CAP_SHARED_CONTEXTS) ----------------

    /// `FENCE_SYNC_CREATE`: creates (or replaces) sync object `id` in
    /// the unsignalled state, then immediately marks it signalled --
    /// see [`SyncObject`]'s doc comment for why this implementation's
    /// synchronous execution model makes that correct, not a shortcut.
    /// Scoped to `self.namespace()`, exactly like the five shareable
    /// object kinds.
    pub fn fence_sync_create(&mut self, id: u32) {
        self.sync_objects
            .borrow_mut()
            .insert(id, SyncObject { signalled: true });
    }

    /// `FENCE_SYNC_DESTROY`: releases the guest's claim on `id`. Real
    /// `glDeleteSync`'s "stays alive for anyone still referencing it"
    /// half has no counterpart to implement here: nothing in this
    /// synchronous model can be "still referencing" a sync object across
    /// a `FENCE_SYNC_DESTROY` call the way a pipelined real GPU's
    /// already-submitted `glWaitSync` can.
    pub fn fence_sync_destroy(&mut self, id: u32) {
        self.sync_objects.borrow_mut().remove(&id);
    }

    /// Whether sync object `id` exists *in this context's current
    /// namespace* and, if so, whether it is signalled -- `None` for
    /// `WAIT_SYNC`'s/`FENCE_SYNC_CREATE`'s `E_BAD_ID` case (unknown, or
    /// belongs to a different share group -- indistinguishable, and
    /// correctly so: a different group's sync object simply isn't in
    /// `self.sync_objects` at all, the same way a different group's
    /// texture id isn't in `self.textures`).
    pub fn sync_signalled(&self, id: u32) -> Option<bool> {
        self.sync_objects.borrow().get(&id).map(|s| s.signalled)
    }

    // -- Buffers and vertex attributes (CAP_PROGRAMMABLE) ----------------

    /// `BUFFER_CREATE`. Re-creating an existing id is a no-op here: unlike
    /// a texture or shader, a buffer has no protocol-visible parameters
    /// this module tracks to reset -- its storage (which `BUFFER_DATA`
    /// replaces wholesale, per the spec) lives only in `render.rs`.
    pub fn buffer_create(&mut self, id: u32) {
        self.buffers.borrow_mut().insert(id);
    }

    /// `BUFFER_DESTROY`: releases the object and disables (reverting to
    /// its constant value) any vertex attribute slot still pointing at
    /// it, per the spec.
    pub fn buffer_destroy(&mut self, id: u32) {
        self.buffers.borrow_mut().remove(&id);
        self.rekeys.push(Rekey {
            kind: RekeyKind::Buffer,
            old: id,
            new: 0,
        });
        for attrib in &mut self.vertex_attribs {
            if attrib.pointer.as_ref().is_some_and(|p| p.buffer == id) {
                attrib.pointer = None;
            }
        }
    }

    pub fn buffer_exists(&self, id: u32) -> bool {
        self.buffers.borrow().contains(&id)
    }

    /// `BUFFER_DATA`/`BUFFER_SUBDATA` on a buffer that was never created
    /// (or has been destroyed) is `GL_INVALID_OPERATION`, exactly as
    /// `TEX_IMAGE` on an unknown texture is (`State::define_tex_level`).
    pub fn check_buffer_exists(&mut self, id: u32) -> Result<(), GlError> {
        if self.buffers.borrow().contains(&id) {
            Ok(())
        } else {
            self.raise_gl_error(GlError::InvalidOperation);
            Err(GlError::InvalidOperation)
        }
    }

    pub fn vertex_attrib(&self, index: u32) -> Option<&VertexAttrib> {
        self.vertex_attribs.get(index as usize)
    }

    /// `VERTEX_ATTRIB_ENABLE`. A no-op if `index` is out of range -- a
    /// defensive fallback, as `ring.rs` is expected to have already
    /// rejected it with `E_LIMIT`.
    pub fn vertex_attrib_enable(&mut self, index: u32, enabled: bool) {
        if let Some(a) = self.vertex_attribs.get_mut(index as usize) {
            a.enabled = enabled;
        }
    }

    /// `VERTEX_ATTRIB_POINTER`. Does not itself check that `buffer`
    /// exists -- a pointer may legally be recorded against a buffer
    /// `BUFFER_DATA` has not yet sized, and existence is only meaningful
    /// at draw time (`render.rs`'s concern then, same as a texture unit
    /// bound to a never-created texture).
    pub fn vertex_attrib_pointer(&mut self, index: u32, pointer: VertexAttribPointer) {
        if let Some(a) = self.vertex_attribs.get_mut(index as usize) {
            a.pointer = Some(pointer);
        }
    }

    /// `VERTEX_ATTRIB_CONSTANT`.
    pub fn vertex_attrib_constant(&mut self, index: u32, value: [f32; 4]) {
        if let Some(a) = self.vertex_attribs.get_mut(index as usize) {
            a.constant = value;
        }
    }

    // -- Framebuffers and renderbuffers (CAP_PROGRAMMABLE) ---------------

    /// Whether texture `id` is attached to any framebuffer, as a colour or
    /// depth/stencil attachment (a texture that gets rendered into).
    pub fn texture_is_render_target(&self, id: u32) -> bool {
        self.framebuffers.values().any(|fb| {
            fb.colors
                .iter()
                .flatten()
                .chain(fb.depth_stencil.iter())
                .any(|a| {
                    matches!(a,
                    FramebufferAttachment::Texture { id: t, .. }
                    | FramebufferAttachment::TextureFace { id: t, .. } if *t == id)
                })
        })
    }

    pub fn framebuffer(&self, id: u32) -> Option<&Framebuffer> {
        self.framebuffers.get(&id)
    }

    /// Returns a clone, not a reference -- see [`State::texture`]'s
    /// identical reasoning.
    pub fn renderbuffer(&self, id: u32) -> Option<Renderbuffer> {
        self.renderbuffers.borrow().get(&id).cloned()
    }

    /// The default framebuffer (`0`) is always complete -- a draw/clear
    /// against it has always targeted the current draw surface directly,
    /// outside this object model entirely.
    pub fn draw_framebuffer(&self) -> u32 {
        self.draw_framebuffer
    }

    pub fn read_framebuffer(&self) -> u32 {
        self.read_framebuffer
    }

    fn framebuffer_binding(&self, target: FramebufferTarget) -> u32 {
        match target {
            FramebufferTarget::Both | FramebufferTarget::Draw => self.draw_framebuffer,
            FramebufferTarget::Read => self.read_framebuffer,
        }
    }

    /// `FRAMEBUFFER_CREATE`: creates an object with no attachments, or
    /// resets an existing one to that state, mirroring `tex_create`'s
    /// "creating an existing ID discards" behaviour.
    pub fn framebuffer_create(&mut self, id: u32) {
        self.framebuffers
            .insert(id, Framebuffer::new(self.limits.max_color_attachments));
    }

    /// `FRAMEBUFFER_DESTROY`: if it is the bound draw/read framebuffer,
    /// that binding becomes `0`, per the spec.
    pub fn framebuffer_destroy(&mut self, id: u32) {
        self.framebuffers.remove(&id);
        if self.draw_framebuffer == id {
            self.draw_framebuffer = 0;
        }
        if self.read_framebuffer == id {
            self.read_framebuffer = 0;
        }
        self.collect_retired_renderbuffers();
    }

    /// `BIND_FRAMEBUFFER`. A no-op (leaving the previous binding in
    /// place) if `id` is nonzero and unknown -- `ring.rs`'s `check_id_or_
    /// none` against `MAX_FRAMEBUFFERS` already rejects anything above
    /// the limit, but a mid-range id that was never created is not a
    /// protocol error either, matching `tex_bind`'s identical fallback.
    pub fn bind_framebuffer(&mut self, target: FramebufferTarget, id: u32) {
        if id != 0 && !self.framebuffers.contains_key(&id) {
            return;
        }
        match target {
            FramebufferTarget::Both => {
                self.draw_framebuffer = id;
                self.read_framebuffer = id;
            }
            FramebufferTarget::Draw => self.draw_framebuffer = id,
            FramebufferTarget::Read => self.read_framebuffer = id,
        }
    }

    pub fn renderbuffer_create(&mut self, id: u32) {
        self.renderbuffers
            .borrow_mut()
            .insert(id, Renderbuffer::default());
    }

    /// `RENDERBUFFER_DESTROY`: detaches it from every framebuffer
    /// attachment point that held it, per the spec.
    pub fn renderbuffer_destroy(&mut self, id: u32) {
        // GL: deleting a renderbuffer detaches it from the *currently
        // bound* framebuffers only; any other framebuffer keeps using the
        // storage until it is detached or deleted. The object is moved to
        // a retired id for that, which frees `id` for a new object.
        let bound = [self.draw_framebuffer, self.read_framebuffer];
        let target = FramebufferAttachment::Renderbuffer(id);
        let mut kept = false;
        for (fb_id, fb) in self.framebuffers.iter_mut() {
            let is_bound = bound.contains(fb_id);
            for color in &mut fb.colors {
                if *color == Some(target) {
                    if is_bound {
                        *color = None;
                    } else {
                        kept = true;
                    }
                }
            }
            let was_depth = fb.depth_stencil == Some(target);
            let was_stencil = fb.stencil_rb == Some(id);
            if was_depth || was_stencil {
                if is_bound {
                    if was_stencil {
                        fb.stencil_rb = None;
                    }
                    if was_depth {
                        fb.depth_attached = false;
                        fb.depth_stencil = fb.stencil_rb.map(FramebufferAttachment::Renderbuffer);
                    } else if !fb.depth_attached {
                        fb.depth_stencil = None;
                    }
                } else {
                    kept = true;
                }
            }
        }
        if kept {
            let retired = {
                let mut renderbuffers = self.renderbuffers.borrow_mut();
                let retired = renderbuffers
                    .keys()
                    .next_back()
                    .copied()
                    .unwrap_or(0)
                    .max(RETIRED_RENDERBUFFER_BASE - 1)
                    + 1;
                if let Some(object) = renderbuffers.remove(&id) {
                    renderbuffers.insert(retired, object);
                }
                retired
            };
            let moved = FramebufferAttachment::Renderbuffer(retired);
            for fb in self.framebuffers.values_mut() {
                for color in &mut fb.colors {
                    if *color == Some(target) {
                        *color = Some(moved);
                    }
                }
                if fb.depth_stencil == Some(target) {
                    fb.depth_stencil = Some(moved);
                }
                if fb.stencil_rb == Some(id) {
                    fb.stencil_rb = Some(retired);
                }
            }
            self.retired_renderbuffers.insert(retired);
            self.rekeys.push(Rekey {
                kind: RekeyKind::Renderbuffer,
                old: id,
                new: retired,
            });
        } else {
            self.renderbuffers.borrow_mut().remove(&id);
            self.rekeys.push(Rekey {
                kind: RekeyKind::Renderbuffer,
                old: id,
                new: 0,
            });
        }
        self.collect_retired_renderbuffers();
    }

    /// Drops every retired renderbuffer and texture no framebuffer attaches
    /// any more.
    fn collect_retired_renderbuffers(&mut self) {
        let mut referenced_rb = BTreeSet::new();
        let mut referenced_tex = BTreeSet::new();
        for fb in self.framebuffers.values() {
            if let Some(id) = fb.stencil_rb {
                referenced_rb.insert(id);
            }
            for attachment in fb.colors.iter().chain(std::iter::once(&fb.depth_stencil)) {
                match attachment {
                    Some(FramebufferAttachment::Renderbuffer(id)) => {
                        referenced_rb.insert(*id);
                    }
                    Some(FramebufferAttachment::Texture { id, .. })
                    | Some(FramebufferAttachment::TextureFace { id, .. }) => {
                        referenced_tex.insert(*id);
                    }
                    None => {}
                }
            }
        }
        let dead_rb: Vec<u32> = self
            .renderbuffers
            .borrow()
            .keys()
            .copied()
            .filter(|&k| {
                k >= RETIRED_RENDERBUFFER_BASE
                    && self.retired_renderbuffers.contains(&k)
                    && !referenced_rb.contains(&k)
            })
            .collect();
        for key in dead_rb {
            self.retired_renderbuffers.remove(&key);
            self.renderbuffers.borrow_mut().remove(&key);
            self.rekeys.push(Rekey {
                kind: RekeyKind::Renderbuffer,
                old: key,
                new: 0,
            });
        }
        let dead_tex: Vec<u32> = self
            .textures
            .borrow()
            .keys()
            .copied()
            .filter(|&k| {
                k >= RETIRED_TEXTURE_BASE
                    && self.retired_textures.contains(&k)
                    && !referenced_tex.contains(&k)
            })
            .collect();
        for key in dead_tex {
            self.retired_textures.remove(&key);
            self.textures.borrow_mut().remove(&key);
            self.rekeys.push(Rekey {
                kind: RekeyKind::Texture,
                old: key,
                new: 0,
            });
        }
    }

    /// Drops every retired texture/renderbuffer this context created from
    /// the shared maps, whether or not a framebuffer still attaches it, and
    /// returns the renderer-side releases. For a context that is going
    /// away (freed, or reset with its framebuffers): nobody else can ever
    /// decide those objects are unreferenced.
    pub fn release_retired(&mut self) -> Vec<Rekey> {
        let mut out = Vec::new();
        for key in std::mem::take(&mut self.retired_renderbuffers) {
            self.renderbuffers.borrow_mut().remove(&key);
            out.push(Rekey {
                kind: RekeyKind::Renderbuffer,
                old: key,
                new: 0,
            });
        }
        for key in std::mem::take(&mut self.retired_textures) {
            self.textures.borrow_mut().remove(&key);
            out.push(Rekey {
                kind: RekeyKind::Texture,
                old: key,
                new: 0,
            });
        }
        out
    }

    /// Takes the id moves recorded since the last call (see the `rekeys`
    /// field).
    pub fn take_rekeys(&mut self) -> Vec<Rekey> {
        std::mem::take(&mut self.rekeys)
    }

    pub fn renderbuffer_storage_color(
        &mut self,
        id: u32,
        width: u32,
        height: u32,
        format: SurfaceFormat,
    ) {
        if let Some(rb) = self.renderbuffers.borrow_mut().get_mut(&id) {
            rb.storage = Some(RenderbufferStorage::Color {
                width,
                height,
                format,
                samples: 0,
            });
        }
    }

    pub fn renderbuffer_storage_depth_stencil(&mut self, id: u32, width: u32, height: u32) {
        if let Some(rb) = self.renderbuffers.borrow_mut().get_mut(&id) {
            rb.storage = Some(RenderbufferStorage::DepthStencil {
                width,
                height,
                samples: 0,
            });
        }
    }

    /// `RENDERBUFFER_STORAGE_COLOR_MULTISAMPLE`. `samples < 2` or
    /// `samples > max_samples` is `E_LIMIT` -- already checked by
    /// `ring.rs`'s `check_samples` at decode time for the structural case,
    /// but re-checked here too since this is also the authoritative place
    /// `state.rs`'s own `Limits::max_samples` lives, matching how
    /// `max_color_attachments` is enforced in both `draw_buffers`/
    /// `read_buffer` here and at decode time.
    pub fn renderbuffer_storage_color_multisample(
        &mut self,
        id: u32,
        width: u32,
        height: u32,
        format: SurfaceFormat,
        samples: u32,
    ) -> Result<(), ErrorCode> {
        if !(2..=self.limits.max_samples as u32).contains(&samples) {
            return Err(ErrorCode::Limit);
        }
        if let Some(rb) = self.renderbuffers.borrow_mut().get_mut(&id) {
            rb.storage = Some(RenderbufferStorage::Color {
                width,
                height,
                format,
                samples,
            });
        }
        Ok(())
    }

    /// `RENDERBUFFER_STORAGE_DEPTH_STENCIL_MULTISAMPLE`. Same `samples`
    /// rule as [`Self::renderbuffer_storage_color_multisample`].
    pub fn renderbuffer_storage_depth_stencil_multisample(
        &mut self,
        id: u32,
        width: u32,
        height: u32,
        samples: u32,
    ) -> Result<(), ErrorCode> {
        if !(2..=self.limits.max_samples as u32).contains(&samples) {
            return Err(ErrorCode::Limit);
        }
        if let Some(rb) = self.renderbuffers.borrow_mut().get_mut(&id) {
            rb.storage = Some(RenderbufferStorage::DepthStencil {
                width,
                height,
                samples,
            });
        }
        Ok(())
    }

    /// `FRAMEBUFFER_ATTACH_RENDERBUFFER`. `E_BAD_ID` against the default
    /// framebuffer (its storage is the draw surface, not an attachment
    /// list); `E_BAD_ARG` if `renderbuffer`'s allocated storage kind
    /// doesn't match `attachment`'s (or it has none allocated yet).
    pub fn framebuffer_attach_renderbuffer(
        &mut self,
        target: FramebufferTarget,
        attachment: FramebufferAttachmentPoint,
        renderbuffer: u32,
    ) -> Result<(), ErrorCode> {
        let fb_id = self.framebuffer_binding(target);
        if fb_id == 0 {
            return Err(ErrorCode::BadId);
        }
        if renderbuffer != 0 {
            let storage = self
                .renderbuffers
                .borrow()
                .get(&renderbuffer)
                .and_then(|rb| rb.storage);
            let matches = matches!(
                (attachment, storage),
                (
                    FramebufferAttachmentPoint::Color(_),
                    Some(RenderbufferStorage::Color { .. })
                ) | (
                    FramebufferAttachmentPoint::DepthStencil
                        | FramebufferAttachmentPoint::Depth
                        | FramebufferAttachmentPoint::Stencil,
                    Some(RenderbufferStorage::DepthStencil { .. })
                )
            );
            if !matches {
                return Err(ErrorCode::BadArg);
            }
        }
        let Some(fb) = self.framebuffers.get_mut(&fb_id) else {
            return Ok(());
        };
        let value =
            (renderbuffer != 0).then_some(FramebufferAttachment::Renderbuffer(renderbuffer));
        match attachment {
            FramebufferAttachmentPoint::Color(i) => {
                if let Some(slot) = fb.colors.get_mut(i) {
                    *slot = value;
                }
            }
            FramebufferAttachmentPoint::DepthStencil => {
                fb.depth_stencil = value;
                fb.stencil_rb = (renderbuffer != 0).then_some(renderbuffer);
                fb.depth_attached = value.is_some();
            }
            FramebufferAttachmentPoint::Depth => {
                fb.depth_attached = value.is_some();
                fb.depth_stencil = if value.is_some() {
                    value
                } else {
                    fb.stencil_rb.map(FramebufferAttachment::Renderbuffer)
                };
            }
            FramebufferAttachmentPoint::Stencil => {
                fb.stencil_rb = (renderbuffer != 0).then_some(renderbuffer);
                if !fb.depth_attached {
                    fb.depth_stencil = value;
                }
            }
        }
        self.collect_retired_renderbuffers();
        Ok(())
    }

    /// The pair of renderbuffers `(stencil, depth)` whose storage must be
    /// merged after an attach: a depth renderbuffer and a *different*
    /// stencil renderbuffer are attached together.
    pub fn framebuffer_stencil_merge(&self, target: FramebufferTarget) -> Option<(u32, u32)> {
        let fb = self.framebuffers.get(&self.framebuffer_binding(target))?;
        match (fb.depth_attached, fb.stencil_rb, fb.depth_stencil) {
            (true, Some(s), Some(FramebufferAttachment::Renderbuffer(d))) if s != d => Some((s, d)),
            _ => None,
        }
    }

    /// `FRAMEBUFFER_ATTACH_TEXTURE`. A colour attachment point accepts
    /// any (2D) texture except a non-`Rgba16F` float/half-float one (G8,
    /// "Float and half-float textures" -- only `Rgba16F` is colour-
    /// renderable, `GL_EXT_color_buffer_half_float`'s guarantee) and
    /// except any `BC1`/`BC2`/`BC3` compressed one (G9, "Compressed
    /// textures" -- never colour-renderable, no exception);
    /// `DEPTH_STENCIL_ATTACHMENT` additionally accepts a `DEPTH`-format
    /// one (G8, depth textures -- `c3d-cmd-framebuffers`'s own "Depth
    /// textures" paragraph), any other attachment point or texture
    /// format there is `E_BAD_ARG`. `texture` a cube-map object is also
    /// `E_BAD_ARG` -- use `FRAMEBUFFER_ATTACH_TEXTURE_FACE` instead.
    pub fn framebuffer_attach_texture(
        &mut self,
        target: FramebufferTarget,
        attachment: FramebufferAttachmentPoint,
        texture: u32,
        level: u32,
    ) -> Result<(), ErrorCode> {
        let fb_id = self.framebuffer_binding(target);
        if fb_id == 0 {
            return Err(ErrorCode::BadId);
        }
        let format = (texture != 0)
            .then(|| self.texture(texture))
            .flatten()
            .and_then(|t| t.levels.get(&(0, 0)).copied())
            .map(|l| l.format);
        let is_depth = format.is_some_and(TexFormat::is_depth_like);
        let is_non_renderable_float =
            format.is_some_and(|f| f.is_float() && !f.is_colour_renderable_float());
        // G9: none of BC1/BC2/BC3 is ever colour-renderable -- no
        // exception analogous to RGBA16F exists for a compressed
        // format, on this device or on real hardware.
        let is_compressed = format.is_some_and(|f| f.is_compressed());
        let i = match attachment {
            FramebufferAttachmentPoint::Color(i) => {
                // A DEPTH-format texture, a float/half-float format
                // other than `Rgba16F`, or any compressed format, at a
                // colour attachment point is `E_BAD_ARG` -- see this
                // function's doc comment.
                if is_depth || is_non_renderable_float || is_compressed {
                    return Err(ErrorCode::BadArg);
                }
                Some(i)
            }
            FramebufferAttachmentPoint::DepthStencil => {
                if texture != 0 && !is_depth {
                    return Err(ErrorCode::BadArg);
                }
                None
            }
            // Depth-only and stencil-only points take renderbuffers only.
            FramebufferAttachmentPoint::Depth | FramebufferAttachmentPoint::Stencil => {
                if texture != 0 {
                    return Err(ErrorCode::BadArg);
                }
                return Ok(());
            }
        };
        self.check_texture_kind(texture, TextureKind::Flat)?;
        let Some(fb) = self.framebuffers.get_mut(&fb_id) else {
            return Ok(());
        };
        let value = (texture != 0).then_some(FramebufferAttachment::Texture { id: texture, level });
        match i {
            Some(i) => {
                if let Some(slot) = fb.colors.get_mut(i) {
                    *slot = value;
                }
            }
            None => {
                fb.depth_stencil = value;
                fb.stencil_rb = None;
                fb.depth_attached = value.is_some();
            }
        }
        self.collect_retired_renderbuffers();
        Ok(())
    }

    /// `FRAMEBUFFER_ATTACH_TEXTURE_FACE`: as `FRAMEBUFFER_ATTACH_TEXTURE`,
    /// but names one face (render-to-cube-face). `texture` a 2D object is
    /// `E_BAD_ARG`. Unlike `FRAMEBUFFER_ATTACH_TEXTURE`, every float/
    /// half-float format is `E_BAD_ARG` here too (G8, "Float and
    /// half-float textures") -- including `RGBA16F`, which IS
    /// colour-renderable at the plain 2D point: render-to-float-texture
    /// is a 2D object's own privilege only in this draft.
    pub fn framebuffer_attach_texture_face(
        &mut self,
        target: FramebufferTarget,
        attachment: FramebufferAttachmentPoint,
        texture: u32,
        face: u32,
        level: u32,
    ) -> Result<(), ErrorCode> {
        let fb_id = self.framebuffer_binding(target);
        if fb_id == 0 {
            return Err(ErrorCode::BadId);
        }
        let FramebufferAttachmentPoint::Color(i) = attachment else {
            if texture != 0 {
                return Err(ErrorCode::BadArg);
            }
            return Ok(());
        };
        if texture != 0
            && self
                .texture(texture)
                .and_then(|t| t.levels.get(&(0, 0)).copied())
                .is_some_and(|l| l.format.is_float() || l.format.is_compressed())
        {
            return Err(ErrorCode::BadArg);
        }
        self.check_texture_kind(texture, TextureKind::Cube)?;
        let Some(fb) = self.framebuffers.get_mut(&fb_id) else {
            return Ok(());
        };
        if let Some(slot) = fb.colors.get_mut(i) {
            *slot = (texture != 0).then_some(FramebufferAttachment::TextureFace {
                id: texture,
                face,
                level,
            });
        }
        self.collect_retired_renderbuffers();
        Ok(())
    }

    /// `DRAW_BUFFERS`: `bufs[slot]` is `GL_NONE` or `GL_COLOR_ATTACHMENT0
    /// + k` (`k < max_color_attachments`) for each fragment-shader output
    /// slot in turn. `E_BAD_ID` against the default framebuffer;
    /// `E_BAD_ARG` for a value outside that range.
    ///
    /// A non-`NONE` value repeated across two slots is `GL_INVALID_
    /// OPERATION`, per GL, and leaves the mapping unchanged (not a
    /// protocol error -- the command is well-formed, just semantically
    /// invalid against this framebuffer's current limit).
    pub fn draw_buffers(&mut self, bufs: &[u32]) -> Result<(), ErrorCode> {
        let fb_id = self.draw_framebuffer;
        if fb_id == 0 {
            return Err(ErrorCode::BadId);
        }
        let max = self.limits.max_color_attachments;
        let mut resolved: Vec<Option<usize>> = Vec::with_capacity(bufs.len());
        for &v in bufs {
            if v == GL_NONE {
                resolved.push(None);
                continue;
            }
            match v.checked_sub(GL_COLOR_ATTACHMENT0).map(|i| i as usize) {
                Some(i) if i < max => resolved.push(Some(i)),
                _ => return Err(ErrorCode::BadArg),
            }
        }
        let mut seen = vec![false; max];
        for slot in resolved.iter().flatten() {
            if seen[*slot] {
                self.raise_gl_error(GlError::InvalidOperation);
                return Ok(());
            }
            seen[*slot] = true;
        }
        let Some(fb) = self.framebuffers.get_mut(&fb_id) else {
            return Ok(());
        };
        fb.draw_buffers = vec![None; max];
        for (slot, value) in resolved.into_iter().enumerate() {
            if slot < max {
                fb.draw_buffers[slot] = value;
            }
        }
        Ok(())
    }

    /// `READ_BUFFER`: `buf` is `GL_NONE` or `GL_COLOR_ATTACHMENT0 + k`
    /// (`k < max_color_attachments`). `E_BAD_ID` against the default
    /// framebuffer; `E_BAD_ARG` for a value outside that range.
    pub fn read_buffer(&mut self, buf: u32) -> Result<(), ErrorCode> {
        let fb_id = self.read_framebuffer;
        if fb_id == 0 {
            return Err(ErrorCode::BadId);
        }
        let max = self.limits.max_color_attachments;
        let value = if buf == GL_NONE {
            None
        } else {
            match buf.checked_sub(GL_COLOR_ATTACHMENT0).map(|i| i as usize) {
                Some(i) if i < max => Some(i),
                _ => return Err(ErrorCode::BadArg),
            }
        };
        if let Some(fb) = self.framebuffers.get_mut(&fb_id) {
            fb.read_buffer = value;
        }
        Ok(())
    }

    /// An attachment's declared size, from this module's own records (not
    /// any GPU resource) -- shared by [`Self::framebuffer_status`] across
    /// every colour attachment index, not just `0`, and by the
    /// `blit_*_source_info`/`_dest_info` helpers for depth/stencil too
    /// (both `RenderbufferStorage` variants carry a size, so this is not
    /// colour-specific despite the colour-only call sites that happened
    /// to be its only callers before `BLIT_FRAMEBUFFER`).
    pub fn attachment_size(&self, attachment: FramebufferAttachment) -> Option<(u32, u32)> {
        match attachment {
            FramebufferAttachment::Renderbuffer(id) => match self
                .renderbuffers
                .borrow()
                .get(&id)
                .and_then(|rb| rb.storage)
            {
                Some(RenderbufferStorage::Color { width, height, .. }) => Some((width, height)),
                Some(RenderbufferStorage::DepthStencil { width, height, .. }) => {
                    Some((width, height))
                }
                None => None,
            },
            FramebufferAttachment::Texture { id, level } => self
                .textures
                .borrow()
                .get(&id)
                .and_then(|t| t.levels.get(&(0, level)))
                .map(|l| (l.width, l.height)),
            FramebufferAttachment::TextureFace { id, face, level } => self
                .textures
                .borrow()
                .get(&id)
                .and_then(|t| t.levels.get(&(face, level)))
                .map(|l| (l.width, l.height)),
        }
    }

    /// An attachment's sample count, `0` for non-multisample -- always `0`
    /// for a texture/cube-face attachment (this draft has no render-to-
    /// multisample-texture extension), the renderbuffer's own `samples`
    /// otherwise. Shared by [`Self::framebuffer_status`]'s `FRAMEBUFFER_
    /// INCOMPLETE_MULTISAMPLE` check.
    fn attachment_samples(&self, attachment: FramebufferAttachment) -> u32 {
        match attachment {
            FramebufferAttachment::Renderbuffer(id) => match self
                .renderbuffers
                .borrow()
                .get(&id)
                .and_then(|rb| rb.storage)
            {
                Some(RenderbufferStorage::Color { samples, .. }) => samples,
                Some(RenderbufferStorage::DepthStencil { samples, .. }) => samples,
                None => 0,
            },
            FramebufferAttachment::Texture { .. } | FramebufferAttachment::TextureFace { .. } => 0,
        }
    }

    /// `FRAMEBUFFER_STATUS`: the framebuffer's GLES2 completeness
    /// enumerant, computed entirely from this module's own records (an
    /// attachment's declared size, not any GPU resource) -- completeness
    /// is protocol-visible state, not a rendering concern. Requires at
    /// least one colour attachment (at any index, not just `0`) and every
    /// attached colour (plus depth/stencil, if attached) to agree in size.
    pub fn framebuffer_status(&self, target: FramebufferTarget) -> u32 {
        let fb_id = self.framebuffer_binding(target);
        let Some(fb) = self.framebuffers.get(&fb_id) else {
            return GL_FRAMEBUFFER_COMPLETE;
        };
        let mut size: Option<(u32, u32)> = None;
        let mut samples: Option<u32> = None;
        for color in fb.colors.iter().flatten() {
            let Some((width, height)) = self.attachment_size(*color) else {
                return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
            };
            if width == 0 || height == 0 {
                return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
            }
            match size {
                None => size = Some((width, height)),
                Some((w, h)) if w == width && h == height => {}
                Some(_) => return GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS,
            }
            let s = self.attachment_samples(*color);
            match samples {
                None => samples = Some(s),
                Some(prev) if prev == s => {}
                Some(_) => return GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE,
            }
        }
        let Some((width, height)) = size else {
            // Something attached, but no colour image: complete in GLES2, yet
            // this device only renders to a colour attachment, which GLES2
            // lets an implementation refuse as unsupported.
            return if fb.depth_stencil.is_some() {
                GL_FRAMEBUFFER_UNSUPPORTED
            } else {
                GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT
            };
        };
        match fb.depth_stencil {
            Some(FramebufferAttachment::Renderbuffer(id)) => {
                match self
                    .renderbuffers
                    .borrow()
                    .get(&id)
                    .and_then(|rb| rb.storage)
                {
                    Some(RenderbufferStorage::DepthStencil {
                        width: dw,
                        height: dh,
                        samples: ds,
                    }) => {
                        if dw != width || dh != height {
                            return GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS;
                        }
                        if let Some(prev) = samples {
                            if prev != ds {
                                return GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE;
                            }
                        }
                    }
                    _ => return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT,
                }
            }
            // G8, depth textures: a `DEPTH`-format texture at
            // `DEPTH_STENCIL_ATTACHMENT`. `attachment_size` already
            // handles `Texture { .. }` generically (shared with colour
            // attachments); `attachment_samples` reports `0` for any
            // texture, matching a depth texture never being multisample
            // in version 1.
            Some(attachment @ FramebufferAttachment::Texture { .. }) => {
                let Some((dw, dh)) = self.attachment_size(attachment) else {
                    return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
                };
                if dw != width || dh != height {
                    return GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS;
                }
                if let Some(prev) = samples {
                    if prev != self.attachment_samples(attachment) {
                        return GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE;
                    }
                }
            }
            Some(FramebufferAttachment::TextureFace { .. }) | None => {}
        }
        GL_FRAMEBUFFER_COMPLETE
    }

    /// `BLIT_FRAMEBUFFER`'s colour-copy source: size and sample count of
    /// the bound read framebuffer's `READ_BUFFER`-selected attachment, or
    /// the draw surface when the default framebuffer is bound as read --
    /// the same resolution rule `READ_PIXELS`/`TEX_COPY_IMAGE` already
    /// follow. `None` for an incomplete read framebuffer, a `READ_BUFFER`
    /// of `NONE`, or a selection naming an attachment point with nothing
    /// attached -- the caller treats that as "nothing to copy", matching
    /// how an incomplete framebuffer already silently no-ops a draw/
    /// `CLEAR` rather than setting `GL_ERROR` (see this struct's module
    /// doc comment on this family's known gap).
    pub fn blit_color_source_info(&self) -> Option<(u32, u32, u32)> {
        let fb_id = self.read_framebuffer;
        if fb_id == 0 {
            let s = self.surfaces.get(&self.draw_surface)?;
            return Some((s.width, s.height, 0));
        }
        if self.framebuffer_status(FramebufferTarget::Read) != GL_FRAMEBUFFER_COMPLETE {
            return None;
        }
        let fb = self.framebuffers.get(&fb_id)?;
        let idx = fb.read_buffer?;
        let attachment = (*fb.colors.get(idx)?)?;
        let (w, h) = self.attachment_size(attachment)?;
        Some((w, h, self.attachment_samples(attachment)))
    }

    /// `BLIT_FRAMEBUFFER`'s colour-copy destination(s): one entry per
    /// colour attachment the bound draw framebuffer's `DRAW_BUFFERS`
    /// currently names (or the single draw surface, for the default
    /// framebuffer), each `(width, height, samples)`. Empty, not `None`,
    /// when there is nowhere to write -- `BLIT_FRAMEBUFFER` with no active
    /// draw buffer simply copies nothing, like `CLEAR`'s colour bit would.
    /// `None` only for an incomplete bound draw framebuffer.
    pub fn blit_color_dest_info(&self) -> Option<Vec<(u32, u32, u32)>> {
        let fb_id = self.draw_framebuffer;
        if fb_id == 0 {
            let s = self.surfaces.get(&self.draw_surface)?;
            return Some(vec![(s.width, s.height, 0)]);
        }
        if self.framebuffer_status(FramebufferTarget::Draw) != GL_FRAMEBUFFER_COMPLETE {
            return None;
        }
        let fb = self.framebuffers.get(&fb_id)?;
        let mut out = Vec::new();
        for slot in &fb.draw_buffers {
            let Some(idx) = slot else { continue };
            let Some(Some(attachment)) = fb.colors.get(*idx) else {
                continue;
            };
            if let Some((w, h)) = self.attachment_size(*attachment) {
                out.push((w, h, self.attachment_samples(*attachment)));
            }
        }
        Some(out)
    }

    /// `BLIT_FRAMEBUFFER`'s depth/stencil-copy source: size and sample
    /// count of the bound read framebuffer's `DEPTH_STENCIL_ATTACHMENT`
    /// renderbuffer, or the draw surface's own (always non-multisample)
    /// internal depth/stencil buffer when the default framebuffer is
    /// bound as read. `None` for an incomplete read framebuffer or no
    /// depth/stencil attached -- the caller treats that as "nothing to
    /// copy", the same no-op precedent as the colour-plane helpers above.
    pub fn blit_depth_stencil_source_info(&self) -> Option<(u32, u32, u32)> {
        let fb_id = self.read_framebuffer;
        if fb_id == 0 {
            let s = self.surfaces.get(&self.draw_surface)?;
            return Some((s.width, s.height, 0));
        }
        if self.framebuffer_status(FramebufferTarget::Read) != GL_FRAMEBUFFER_COMPLETE {
            return None;
        }
        let fb = self.framebuffers.get(&fb_id)?;
        let attachment = fb.depth_stencil?;
        let (w, h) = self.attachment_size(attachment)?;
        Some((w, h, self.attachment_samples(attachment)))
    }

    /// [`Self::blit_depth_stencil_source_info`], for the bound **draw**
    /// framebuffer instead.
    pub fn blit_depth_stencil_dest_info(&self) -> Option<(u32, u32, u32)> {
        let fb_id = self.draw_framebuffer;
        if fb_id == 0 {
            let s = self.surfaces.get(&self.draw_surface)?;
            return Some((s.width, s.height, 0));
        }
        if self.framebuffer_status(FramebufferTarget::Draw) != GL_FRAMEBUFFER_COMPLETE {
            return None;
        }
        let fb = self.framebuffers.get(&fb_id)?;
        let attachment = fb.depth_stencil?;
        let (w, h) = self.attachment_size(attachment)?;
        Some((w, h, self.attachment_samples(attachment)))
    }

    // -- Protocol errors this module is in a position to detect ---------
    //
    // Everything else in `docs/internals/c3d.md`'s "Protocol errors"
    // table is `ring.rs`'s job (framing, refs, opcodes, IDs). These two
    // depend on live context state -- the current draw surface's
    // existence and shape -- that only this module has, so `ring.rs`
    // calls back into these rather than duplicating that state. They
    // return `proto::ErrorCode` directly, deliberately not through
    // `GlError`/`raise_gl_error`: protocol and GL errors are two separate
    // latches with two separate acknowledgement registers (`ERROR_ACK`
    // vs `GL_ERROR_ACK`), and `ring.rs` owns the offset that goes with
    // `ERROR_CODE`/`ERROR_OFFSET`, which this module never sees.

    /// `E_NO_SURFACE`: whether a draw, `CLEAR`, `SURFACE_READBACK` or
    /// `SURFACE_UPLOAD` may proceed. Returns the bound surface on success
    /// so a caller that also needs its shape (for [`State::check_rect`])
    /// doesn't look it up twice.
    pub fn require_draw_surface(&self) -> Result<&Surface, ErrorCode> {
        self.surfaces
            .get(&self.draw_surface)
            .ok_or(ErrorCode::NoSurface)
    }

    /// `E_BAD_RECT`: whether rectangle `(x, y, w, h)` lies wholly inside a
    /// surface of `width` x `height` pixels. A negative origin, or a
    /// rectangle whose far edge overflows or exceeds the surface, is
    /// rejected; an empty rectangle (`w == 0` or `h == 0`) at an in-bounds
    /// origin is not an error -- it trivially lies within the surface,
    /// same as GL's own empty-rectangle calls. Deliberately not used for
    /// `SCISSOR`/`VIEWPORT`: GL clamps those rather than erroring.
    pub fn check_rect(
        width: u32,
        height: u32,
        x: i32,
        y: i32,
        w: u32,
        h: u32,
    ) -> Result<(), ErrorCode> {
        let (Ok(x), Ok(y)) = (u32::try_from(x), u32::try_from(y)) else {
            return Err(ErrorCode::BadRect);
        };
        match (x.checked_add(w), y.checked_add(h)) {
            (Some(right), Some(bottom)) if right <= width && bottom <= height => Ok(()),
            _ => Err(ErrorCode::BadRect),
        }
    }

    /// [`State::require_draw_surface`] followed by [`State::check_rect`]
    /// against it -- the combined check `SURFACE_UPLOAD`,
    /// `SURFACE_READBACK` and `READ_PIXELS` need.
    pub fn check_draw_surface_rect(&self, x: i32, y: i32, w: u32, h: u32) -> Result<(), ErrorCode> {
        let surface = self.require_draw_surface()?;
        Self::check_rect(surface.width, surface.height, x, y, w, h)
    }

    /// `E_BAD_RECT` for `READ_PIXELS`/the copy-to-texture commands
    /// (`TEX_COPY_IMAGE`/`TEX_COPY_SUBIMAGE` and their `_FACE` siblings):
    /// resolves the same source `render.rs`'s `resolve_read_source` does
    /// at render time -- the draw surface when the default framebuffer
    /// (`0`) is bound as read, otherwise the bound read framebuffer's
    /// `READ_BUFFER`-selected colour attachment -- and checks the
    /// rectangle against *that* source's actual size, not always the
    /// draw surface's. This is the fix for a real gap: before this, every
    /// one of these opcodes checked the rectangle against the draw
    /// surface even when `CAP_PROGRAMMABLE` had a differently-sized read
    /// framebuffer bound, which could both wrongly reject a rectangle
    /// valid against the real source and wrongly accept one that wasn't.
    ///
    /// An incomplete read framebuffer, or one whose `READ_BUFFER` is
    /// `NONE` or names an attachment point with nothing attached, is not
    /// rejected here -- like the render-time no-op those cases already
    /// get (see `resolve_read_source`'s doc comment), there is nothing to
    /// check a rectangle against, so the command is simply let through
    /// and has no effect.
    pub fn check_read_source_rect(&self, x: i32, y: i32, w: u32, h: u32) -> Result<(), ErrorCode> {
        let fb_id = self.read_framebuffer;
        if fb_id == 0 {
            return self.check_draw_surface_rect(x, y, w, h);
        }
        if self.framebuffer_status(FramebufferTarget::Read) != GL_FRAMEBUFFER_COMPLETE {
            return Ok(());
        }
        let fb = self
            .framebuffers
            .get(&fb_id)
            .expect("FRAMEBUFFER_COMPLETE implies the framebuffer exists");
        let Some(color_idx) = fb.read_buffer else {
            return Ok(());
        };
        let Some(Some(attachment)) = fb.colors.get(color_idx) else {
            return Ok(());
        };
        let Some((width, height)) = self.attachment_size(*attachment) else {
            return Ok(());
        };
        Self::check_rect(width, height, x, y, w, h)
    }

    // -- Reset ------------------------------------------------------

    /// `CTX_RESET_STATE` (opcode `0x0004`): "return this context's GL
    /// state (not its objects, not its ring) to initial values". Texture
    /// objects, surfaces and the pending GL error are left untouched.
    /// Leaving `GL_ERROR` alone is deliberate and is what the spec
    /// requires of this opcode: it is a command in the stream, so
    /// discarding an error the guest has not yet read would lose it.
    /// `CTX_CONTROL.RESET` is the one that clears it -- see
    /// [`State::reset_all`].
    pub fn reset_state(&mut self) {
        let texture_units = self.limits.texture_units.max(1);
        self.raster = RasterState::default();
        self.enables = Enables::new(
            texture_units,
            self.limits.max_lights,
            self.limits.max_clip_planes,
        );
        self.matrix_mode = MatrixMode::Modelview;
        self.modelview = MatrixStack::new(self.limits.modelview_depth);
        self.projection = MatrixStack::new(self.limits.projection_depth);
        self.texture = (0..texture_units)
            .map(|_| MatrixStack::new(self.limits.texture_depth))
            .collect();
        self.lights = Lights::new(self.limits.max_lights);
        self.light_model = LightModel::default();
        self.material_front = Material::default();
        self.material_back = Material::default();
        self.color_material = ColorMaterial::default();
        self.clip_planes = ClipPlanes::new(self.limits.max_clip_planes);
        self.texgen = (0..texture_units).map(|_| TexGenUnit::default()).collect();
        self.texture_units = (0..texture_units).map(|_| TextureUnit::default()).collect();
        self.active_unit = 0;
        self.current = CurrentVertex::new(texture_units);
        self.draw_surface = 0;
        self.current_program = 0;
        self.vertex_attribs = (0..self.limits.max_vertex_attribs)
            .map(|_| VertexAttrib::default())
            .collect();
        self.draw_framebuffer = 0;
        self.read_framebuffer = 0;
    }

    /// `CTX_CONTROL.RESET` (the register bit, not the ring opcode): GL
    /// state plus every texture and surface object for this context, and
    /// the pending GL error with them. Clearing `GL_ERROR` here is the
    /// difference from [`State::reset_state`]: this is the guest asking
    /// for a clean slate through a register write, and an error surviving
    /// it would outlive the state that produced it. The protocol-error
    /// latch is cleared alongside it by the caller, which owns that
    /// latch.
    ///
    /// `surfaces`/`framebuffers` are never shareable and always cleared
    /// unconditionally. The five shareable kinds (`textures`..
    /// `renderbuffers`) and `sync_objects` are cleared only while this
    /// context is actually `Private` right now: with `CAP_SHARED_
    /// CONTEXTS`, c3d.md's "a shared object outlives this one context's
    /// release as long as another member exists" means a RESET on one
    /// member of a live share group must not destroy objects the other
    /// members still use. `CTX_SHARE_GROUP` itself does not change here
    /// (not GL state -- see its field doc comment), so a context stays
    /// exactly as shared after RESET as it was before; a guest wanting
    /// to actually delete a specific shared object still has the
    /// ordinary `*_DESTROY` opcodes for that, same as it always did.
    pub fn reset_all(&mut self) {
        self.reset_state();
        if matches!(self.namespace(), Namespace::Private(_)) {
            self.textures.borrow_mut().clear();
            self.shaders.borrow_mut().clear();
            self.programs.borrow_mut().clear();
            self.buffers.borrow_mut().clear();
            self.renderbuffers.borrow_mut().clear();
            self.sync_objects.borrow_mut().clear();
        }
        self.surfaces.clear();
        self.framebuffers.clear();
        self.pending_gl_error = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> State {
        State::new(Limits::default())
    }

    // -- Initial state, field by field against the spec --------------

    #[test]
    fn initial_state_disables_everything_except_dither() {
        let s = state();
        assert!(!s.enables.alpha_test);
        assert!(!s.enables.blend);
        assert!(!s.enables.cull_face);
        assert!(!s.enables.depth_test);
        assert!(s.enables.dither);
        assert!(!s.enables.fog);
        assert!(!s.enables.polygon_offset_fill);
        assert!(!s.enables.scissor_test);
        assert!(!s.enables.lighting);
        assert!(!s.enables.color_material);
        assert!(!s.enables.normalize);
        assert!(!s.enables.rescale_normal);
        assert!(s.enables.light.iter().all(|&e| !e));
        assert!(s.enables.clip_plane.iter().all(|&e| !e));
        assert!(s.enables.texture_2d.iter().all(|&e| !e));
        assert!(s.enables.texture_gen_s.iter().all(|&e| !e));
        assert!(s.enables.texture_gen_t.iter().all(|&e| !e));
    }

    #[test]
    fn initial_state_matches_the_spec_raster_defaults() {
        let s = state();
        assert_eq!(s.raster.blend_src_rgb, BlendFactor::One);
        assert_eq!(s.raster.blend_dst_rgb, BlendFactor::Zero);
        assert_eq!(s.raster.blend_src_alpha, BlendFactor::One);
        assert_eq!(s.raster.blend_dst_alpha, BlendFactor::Zero);
        assert_eq!(s.raster.depth_func, DepthFunc::Less);
        assert!(s.raster.depth_mask);
        assert_eq!(s.raster.depth_range, (0.0, 1.0));
        assert_eq!(s.raster.alpha_func, AlphaFunc::Always);
        assert_eq!(s.raster.alpha_ref, 0.0);
        assert_eq!(s.raster.cull_face_mode, Face::Back);
        assert_eq!(s.raster.front_face, FrontFace::Ccw);
        assert_eq!(s.raster.shade_model, ShadeModel::Smooth);
        assert_eq!(
            s.raster.color_mask,
            ColorMask {
                r: true,
                g: true,
                b: true,
                a: true
            }
        );
        assert_eq!(s.raster.clear_color, [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(s.raster.clear_depth, 1.0);
        assert_eq!(s.raster.fog_mode, FogMode::Exp);
        assert_eq!(s.raster.fog_density, 1.0);
        assert_eq!(s.raster.fog_start, 0.0);
        assert_eq!(s.raster.fog_end, 1.0);
        assert_eq!(s.raster.fog_color, [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn initial_scissor_and_viewport_are_zero_before_any_draw_surface_is_set() {
        let s = state();
        assert_eq!(s.raster.scissor, Rect::ZERO);
        assert_eq!(s.raster.viewport, Rect::ZERO);
    }

    #[test]
    fn set_draw_surface_resets_scissor_and_viewport_to_the_full_surface() {
        let mut s = state();
        s.set_scissor(1, 2, 3, 4);
        s.set_viewport(1, 2, 3, 4);
        s.surface_define(
            1,
            Surface {
                width: 640,
                height: 480,
                stride_bytes: 1280,
                format: SurfaceFormat::R5g6b5,
                backing: Backing::Aperture(0),
            },
        );
        s.set_draw_surface(1);
        assert_eq!(
            s.raster.scissor,
            Rect {
                x: 0,
                y: 0,
                w: 640,
                h: 480
            }
        );
        assert_eq!(
            s.raster.viewport,
            Rect {
                x: 0,
                y: 0,
                w: 640,
                h: 480
            }
        );
    }

    #[test]
    fn surface_destroy_of_the_draw_surface_clears_the_draw_surface_to_zero() {
        let mut s = state();
        s.surface_define(
            5,
            Surface {
                width: 4,
                height: 4,
                stride_bytes: 8,
                format: SurfaceFormat::R5g6b5,
                backing: Backing::Aperture(0),
            },
        );
        s.set_draw_surface(5);
        assert_eq!(s.draw_surface(), 5);
        s.surface_destroy(5);
        assert_eq!(s.draw_surface(), 0);
    }

    #[test]
    fn initial_current_vertex_state_matches_the_spec() {
        let s = state();
        assert_eq!(s.current.color, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(s.current.normal, [0.0, 0.0, 1.0]);
        assert!(s.current.texcoord.iter().all(|&tc| tc == (0.0, 0.0)));
        assert_eq!(s.current.fogcoord, 0.0);
    }

    #[test]
    fn initial_texture_object_defaults_match_gl() {
        let mut s = state();
        s.tex_create(1);
        let tex = s.texture(1).unwrap();
        assert_eq!(tex.min_filter, TexFilter::NearestMipmapLinear);
        assert_eq!(tex.mag_filter, TexFilter::Linear);
        assert_eq!(tex.wrap_s, TexWrap::Repeat);
        assert_eq!(tex.wrap_t, TexWrap::Repeat);
        assert_eq!(tex.palette_entries, None);
    }

    #[test]
    fn initial_texture_unit_state_matches_gl() {
        let s = state();
        for u in &s.texture_units {
            assert_eq!(u.bound_texture, 0);
            assert_eq!(u.env_mode, TexEnvMode::Modulate);
            assert_eq!(u.env_color, [0.0, 0.0, 0.0, 0.0]);
            assert_eq!(u.coord_space, TexCoordSpace::Normalised);
        }
    }

    #[test]
    fn initial_matrices_are_identity_on_every_stack() {
        let s = state();
        assert_eq!(s.top_matrix(MatrixMode::Modelview), Some(Mat4::identity()));
        assert_eq!(s.top_matrix(MatrixMode::Projection), Some(Mat4::identity()));
        assert_eq!(s.top_matrix(MatrixMode::Texture), Some(Mat4::identity()));
    }

    #[test]
    fn initial_matrix_mode_is_modelview() {
        let s = state();
        assert_eq!(s.matrix_mode(), MatrixMode::Modelview);
    }

    #[test]
    fn initial_light0_is_white_and_other_lights_are_black() {
        let s = state();
        assert_eq!(s.lights.0[0].diffuse, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(s.lights.0[0].specular, [1.0, 1.0, 1.0, 1.0]);
        for i in 1..8 {
            assert_eq!(s.lights.0[i].diffuse, [0.0, 0.0, 0.0, 0.0]);
            assert_eq!(s.lights.0[i].specular, [0.0, 0.0, 0.0, 0.0]);
        }
        for l in &s.lights.0 {
            assert_eq!(l.ambient, [0.0, 0.0, 0.0, 1.0]);
            assert_eq!(l.position, [0.0, 0.0, 1.0, 0.0]);
            assert_eq!(l.spot_direction, [0.0, 0.0, -1.0]);
            assert_eq!(l.spot_exponent, 0.0);
            assert_eq!(l.spot_cutoff, 180.0);
            assert_eq!(l.constant_attenuation, 1.0);
            assert_eq!(l.linear_attenuation, 0.0);
            assert_eq!(l.quadratic_attenuation, 0.0);
        }
    }

    #[test]
    fn initial_light_model_matches_gl() {
        let s = state();
        assert_eq!(s.light_model.ambient, [0.2, 0.2, 0.2, 1.0]);
        assert!(!s.light_model.local_viewer);
        assert!(!s.light_model.two_side);
    }

    #[test]
    fn initial_material_matches_gl_on_both_faces() {
        let s = state();
        for m in [&s.material_front, &s.material_back] {
            assert_eq!(m.ambient, [0.2, 0.2, 0.2, 1.0]);
            assert_eq!(m.diffuse, [0.8, 0.8, 0.8, 1.0]);
            assert_eq!(m.specular, [0.0, 0.0, 0.0, 1.0]);
            assert_eq!(m.emission, [0.0, 0.0, 0.0, 1.0]);
            assert_eq!(m.shininess, 0.0);
        }
    }

    #[test]
    fn initial_color_material_is_front_and_back_ambient_and_diffuse() {
        let s = state();
        assert_eq!(s.color_material.face, Face::FrontAndBack);
        assert_eq!(s.color_material.mode, ColorMaterialMode::AmbientAndDiffuse);
    }

    #[test]
    fn initial_clip_planes_are_all_zero() {
        let s = state();
        assert!(s.clip_planes.0.iter().all(|p| *p == [0.0, 0.0, 0.0, 0.0]));
    }

    #[test]
    fn initial_texgen_matches_gl_defaults_per_unit() {
        let s = state();
        for u in &s.texgen {
            assert_eq!(u.mode_s, TexGenMode::EyeLinear);
            assert_eq!(u.mode_t, TexGenMode::EyeLinear);
            assert_eq!(u.object_plane_s, [1.0, 0.0, 0.0, 0.0]);
            assert_eq!(u.object_plane_t, [0.0, 1.0, 0.0, 0.0]);
            assert_eq!(u.eye_plane_s, [1.0, 0.0, 0.0, 0.0]);
            assert_eq!(u.eye_plane_t, [0.0, 1.0, 0.0, 0.0]);
        }
    }

    // -- Matrix ops, hand-computed -------------------------------------

    #[test]
    fn translate_produces_the_gl_translation_matrix() {
        let mut s = state();
        s.translate(1.0, 2.0, 3.0);
        let m = s.top_matrix(MatrixMode::Modelview).unwrap();
        #[rustfmt::skip]
        let expected = Mat4([
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            1.0, 2.0, 3.0, 1.0,
        ]);
        assert_eq!(m, expected);
    }

    #[test]
    fn scale_produces_the_gl_scale_matrix() {
        let mut s = state();
        s.scale(2.0, 3.0, 4.0);
        let m = s.top_matrix(MatrixMode::Modelview).unwrap();
        #[rustfmt::skip]
        let expected = Mat4([
            2.0, 0.0, 0.0, 0.0,
            0.0, 3.0, 0.0, 0.0,
            0.0, 0.0, 4.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]);
        assert_eq!(m, expected);
    }

    #[test]
    fn rotate_90_degrees_about_z_maps_x_to_y() {
        let mut s = state();
        s.rotate(90.0, 0.0, 0.0, 1.0);
        let m = s.top_matrix(MatrixMode::Modelview).unwrap();
        let p = m.transform_point([1.0, 0.0, 0.0, 1.0]);
        assert!((p[0]).abs() < 1e-5);
        assert!((p[1] - 1.0).abs() < 1e-5);
        assert!((p[2]).abs() < 1e-5);
    }

    #[test]
    fn rotate_by_a_zero_length_axis_is_a_no_op() {
        let mut s = state();
        s.rotate(45.0, 0.0, 0.0, 0.0);
        assert_eq!(s.top_matrix(MatrixMode::Modelview), Some(Mat4::identity()));
    }

    #[test]
    fn mult_matrix_post_multiplies() {
        let mut s = state();
        // Load a scale of 2 as the base, then MULT_MATRIX a translation.
        // Post-multiplying means the translation happens in the
        // pre-scale (object) frame, so transforming (1,0,0,1) by the
        // result scales *after* translating: (1+1)*2 = 4.
        s.load_matrix(Mat4::scaling(2.0, 2.0, 2.0).0);
        s.mult_matrix(Mat4::translation(1.0, 0.0, 0.0).0);
        let m = s.top_matrix(MatrixMode::Modelview).unwrap();
        let p = m.transform_point([1.0, 0.0, 0.0, 1.0]);
        assert_eq!(p[0], 4.0);
    }

    #[test]
    fn frustum_matches_the_gl_frustum_matrix() {
        let mut s = state();
        s.set_matrix_mode(MatrixMode::Projection);
        s.frustum(-1.0, 1.0, -1.0, 1.0, 1.0, 10.0);
        let m = s.top_matrix(MatrixMode::Projection).unwrap();
        assert_eq!(m.get(0, 0), 1.0); // 2n/(r-l) = 2/2
        assert_eq!(m.get(1, 1), 1.0); // 2n/(t-b) = 2/2
        assert!((m.get(2, 2) - (-11.0 / 9.0)).abs() < 1e-6); // -(f+n)/(f-n)
        assert_eq!(m.get(3, 2), -1.0);
        assert!((m.get(2, 3) - (-20.0 / 9.0)).abs() < 1e-6); // -2fn/(f-n)
    }

    #[test]
    fn ortho_matches_the_gl_ortho_matrix() {
        let mut s = state();
        s.set_matrix_mode(MatrixMode::Projection);
        s.ortho(-2.0, 2.0, -1.0, 1.0, 1.0, 5.0);
        let m = s.top_matrix(MatrixMode::Projection).unwrap();
        assert_eq!(m.get(0, 0), 0.5); // 2/(r-l) = 2/4
        assert_eq!(m.get(1, 1), 1.0); // 2/(t-b) = 2/2
        assert_eq!(m.get(2, 2), -0.5); // -2/(f-n) = -2/4
        assert_eq!(m.get(0, 3), 0.0); // -(r+l)/(r-l) = 0
        assert_eq!(m.get(1, 3), 0.0); // -(t+b)/(t-b) = 0
        assert!((m.get(2, 3) - (-1.5)).abs() < 1e-6); // -(f+n)/(f-n)
    }

    #[test]
    fn load_identity_resets_the_top_of_the_current_stack_only() {
        let mut s = state();
        s.push_matrix().unwrap();
        s.translate(5.0, 0.0, 0.0);
        s.load_identity();
        assert_eq!(s.top_matrix(MatrixMode::Modelview), Some(Mat4::identity()));
        s.pop_matrix().unwrap();
        // The matrix below is untouched by the top's load_identity.
        assert_eq!(s.top_matrix(MatrixMode::Modelview), Some(Mat4::identity()));
    }

    // -- Stack overflow/underflow ---------------------------------------

    #[test]
    fn push_matrix_overflows_at_the_reported_depth_and_leaves_the_stack_unchanged() {
        let mut s = State::new(Limits {
            modelview_depth: 3,
            ..Limits::default()
        });
        s.translate(1.0, 0.0, 0.0);
        s.push_matrix().unwrap();
        s.push_matrix().unwrap();
        assert_eq!(s.top_matrix(MatrixMode::Modelview).unwrap().0[12], 1.0);
        // Depth is now 3 (1 base + 2 pushes), at the configured limit.
        assert_eq!(s.push_matrix(), Err(GlError::StackOverflow));
        assert_eq!(s.gl_error(), GlError::StackOverflow.to_gl());
        // Unchanged: still at the same depth and top value.
        assert_eq!(s.top_matrix(MatrixMode::Modelview).unwrap().0[12], 1.0);
    }

    #[test]
    fn pop_matrix_underflows_at_depth_one_and_leaves_the_stack_unchanged() {
        let mut s = state();
        s.translate(7.0, 0.0, 0.0);
        assert_eq!(s.pop_matrix(), Err(GlError::StackUnderflow));
        assert_eq!(s.gl_error(), GlError::StackUnderflow.to_gl());
        // Unchanged: the sole matrix is still there with its value intact.
        assert_eq!(s.top_matrix(MatrixMode::Modelview).unwrap().0[12], 7.0);
    }

    #[test]
    fn projection_stack_overflows_past_its_own_smaller_default_depth() {
        let mut s = state(); // default projection_depth is 2
        s.set_matrix_mode(MatrixMode::Projection);
        s.push_matrix().unwrap(); // depth 2, at the limit
        assert_eq!(s.push_matrix(), Err(GlError::StackOverflow));
    }

    #[test]
    fn texture_stack_depth_covers_the_first_clients_ten_deep_stack() {
        // The driver (v27.2) carries a real 10-deep GL_TEXTURE stack; the
        // board's default must accept at least that many levels so a
        // guest library can map its stack 1:1. Default is 16: 15 pushes
        // (16 levels) succeed, the 16th push overflows.
        let mut s = state();
        s.set_matrix_mode(MatrixMode::Texture);
        for _ in 0..15 {
            s.push_matrix().unwrap();
        }
        assert_eq!(s.push_matrix(), Err(GlError::StackOverflow));
    }

    #[test]
    fn texture_matrix_reads_any_units_stack_regardless_of_active_unit() {
        let mut s = state();
        s.set_matrix_mode(MatrixMode::Texture);
        s.set_active_unit(0);
        s.translate(1.0, 0.0, 0.0);
        s.set_active_unit(1);
        s.translate(2.0, 0.0, 0.0);
        // Active unit is 1, but the renderer-facing accessor must still
        // see unit 0's own matrix.
        assert_eq!(s.texture_matrix(0).unwrap().0[12], 1.0);
        assert_eq!(s.texture_matrix(1).unwrap().0[12], 2.0);
        assert_eq!(s.texture_matrix(99), None);
    }

    #[test]
    fn each_texture_unit_has_its_own_independent_stack() {
        let mut s = state();
        s.set_matrix_mode(MatrixMode::Texture);
        s.set_active_unit(0);
        s.translate(1.0, 0.0, 0.0);
        s.set_active_unit(1);
        s.translate(2.0, 0.0, 0.0);
        assert_eq!(s.top_matrix(MatrixMode::Texture).unwrap().0[12], 2.0);
        s.set_active_unit(0);
        assert_eq!(s.top_matrix(MatrixMode::Texture).unwrap().0[12], 1.0);
    }

    // -- from_gl: every legal value, and a bogus one -------------------

    #[test]
    fn blend_factor_from_gl_accepts_every_legal_value() {
        let all = [
            (0x0000, BlendFactor::Zero),
            (0x0001, BlendFactor::One),
            (0x0300, BlendFactor::SrcColor),
            (0x0301, BlendFactor::OneMinusSrcColor),
            (0x0302, BlendFactor::SrcAlpha),
            (0x0303, BlendFactor::OneMinusSrcAlpha),
            (0x0304, BlendFactor::DstAlpha),
            (0x0305, BlendFactor::OneMinusDstAlpha),
            (0x0306, BlendFactor::DstColor),
            (0x0307, BlendFactor::OneMinusDstColor),
            (0x0308, BlendFactor::SrcAlphaSaturate),
        ];
        for (wire, expected) in all {
            assert_eq!(BlendFactor::from_gl(wire), Some(expected));
            assert_eq!(expected.to_gl(), wire);
        }
        assert_eq!(BlendFactor::from_gl(0xDEAD_BEEF), None);
    }

    #[test]
    fn blend_equation_from_gl_accepts_every_legal_value_and_rejects_a_bogus_one() {
        for (wire, expected) in [
            (0x8006, BlendEquation::FuncAdd),
            (0x8007, BlendEquation::Min),
            (0x8008, BlendEquation::Max),
            (0x800A, BlendEquation::FuncSubtract),
            (0x800B, BlendEquation::FuncReverseSubtract),
        ] {
            assert_eq!(BlendEquation::from_gl(wire), Some(expected));
        }
        assert_eq!(BlendEquation::from_gl(0x1234), None);
    }

    #[test]
    fn compare_func_from_gl_accepts_never_through_always_and_rejects_a_bogus_one() {
        for (wire, expected) in [
            (0x0200, CompareFunc::Never),
            (0x0201, CompareFunc::Less),
            (0x0202, CompareFunc::Equal),
            (0x0203, CompareFunc::Lequal),
            (0x0204, CompareFunc::Greater),
            (0x0205, CompareFunc::Notequal),
            (0x0206, CompareFunc::Gequal),
            (0x0207, CompareFunc::Always),
        ] {
            assert_eq!(CompareFunc::from_gl(wire), Some(expected));
        }
        assert_eq!(CompareFunc::from_gl(0x0208), None);
    }

    #[test]
    fn face_from_gl_accepts_front_back_and_front_and_back_and_rejects_a_bogus_one() {
        assert_eq!(Face::from_gl(0x0404), Some(Face::Front));
        assert_eq!(Face::from_gl(0x0405), Some(Face::Back));
        assert_eq!(Face::from_gl(0x0408), Some(Face::FrontAndBack));
        assert_eq!(Face::from_gl(0x0406), None);
    }

    #[test]
    fn front_face_from_gl_accepts_cw_and_ccw_and_rejects_a_bogus_one() {
        assert_eq!(FrontFace::from_gl(0x0900), Some(FrontFace::Cw));
        assert_eq!(FrontFace::from_gl(0x0901), Some(FrontFace::Ccw));
        assert_eq!(FrontFace::from_gl(0x0902), None);
    }

    #[test]
    fn shade_model_from_gl_accepts_flat_and_smooth_and_rejects_a_bogus_one() {
        assert_eq!(ShadeModel::from_gl(0x1D00), Some(ShadeModel::Flat));
        assert_eq!(ShadeModel::from_gl(0x1D01), Some(ShadeModel::Smooth));
        assert_eq!(ShadeModel::from_gl(0x1D02), None);
    }

    #[test]
    fn fog_mode_from_gl_accepts_linear_exp_and_exp2_and_rejects_a_bogus_one() {
        assert_eq!(FogMode::from_gl(0x0800), Some(FogMode::Exp));
        assert_eq!(FogMode::from_gl(0x0801), Some(FogMode::Exp2));
        assert_eq!(FogMode::from_gl(0x2601), Some(FogMode::Linear));
        assert_eq!(FogMode::from_gl(0x0802), None);
    }

    #[test]
    fn tex_env_mode_from_gl_accepts_every_legal_value_and_rejects_a_bogus_one() {
        for (wire, expected) in [
            (0x2100, TexEnvMode::Modulate),
            (0x1E01, TexEnvMode::Replace),
            (0x2101, TexEnvMode::Decal),
            (0x2201, TexEnvMode::Blend),
            (0x0104, TexEnvMode::Add),
        ] {
            assert_eq!(TexEnvMode::from_gl(wire), Some(expected));
        }
        assert_eq!(TexEnvMode::from_gl(0x2102), None);
    }

    #[test]
    fn tex_filter_from_gl_accepts_every_legal_value_and_rejects_a_bogus_one() {
        for (wire, expected) in [
            (0x2600, TexFilter::Nearest),
            (0x2601, TexFilter::Linear),
            (0x2700, TexFilter::NearestMipmapNearest),
            (0x2701, TexFilter::LinearMipmapNearest),
            (0x2702, TexFilter::NearestMipmapLinear),
            (0x2703, TexFilter::LinearMipmapLinear),
        ] {
            assert_eq!(TexFilter::from_gl(wire), Some(expected));
        }
        assert_eq!(TexFilter::from_gl(0x2704), None);
    }

    #[test]
    fn tex_wrap_from_gl_accepts_repeat_clamp_and_clamp_to_edge_and_rejects_a_bogus_one() {
        assert_eq!(TexWrap::from_gl(0x2901), Some(TexWrap::Repeat));
        assert_eq!(TexWrap::from_gl(0x2900), Some(TexWrap::Clamp));
        assert_eq!(TexWrap::from_gl(0x812F), Some(TexWrap::ClampToEdge));
        assert_eq!(TexWrap::from_gl(0x8370), Some(TexWrap::MirroredRepeat));
        assert_eq!(TexWrap::from_gl(0x2902), None);
    }

    #[test]
    fn tex_wrap_clamp_behaves_as_clamp_to_edge() {
        assert_eq!(TexWrap::Clamp.effective(), TexWrap::ClampToEdge);
        assert_eq!(TexWrap::ClampToEdge.effective(), TexWrap::ClampToEdge);
        assert_eq!(TexWrap::Repeat.effective(), TexWrap::Repeat);
    }

    #[test]
    fn polygon_mode_from_gl_accepts_point_line_fill_and_rejects_a_bogus_one() {
        assert_eq!(PolygonMode::from_gl(0x1B00), Some(PolygonMode::Point));
        assert_eq!(PolygonMode::from_gl(0x1B01), Some(PolygonMode::Line));
        assert_eq!(PolygonMode::from_gl(0x1B02), Some(PolygonMode::Fill));
        assert_eq!(PolygonMode::from_gl(0x1B03), None);
    }

    #[test]
    fn tex_gen_mode_from_gl_accepts_every_legal_value_and_rejects_a_bogus_one() {
        assert_eq!(TexGenMode::from_gl(0x2400), Some(TexGenMode::EyeLinear));
        assert_eq!(TexGenMode::from_gl(0x2401), Some(TexGenMode::ObjectLinear));
        assert_eq!(TexGenMode::from_gl(0x2402), Some(TexGenMode::SphereMap));
        assert_eq!(TexGenMode::from_gl(0x2403), None);
    }

    #[test]
    fn matrix_mode_from_gl_accepts_every_legal_value_and_rejects_a_bogus_one() {
        assert_eq!(MatrixMode::from_gl(0x1700), Some(MatrixMode::Modelview));
        assert_eq!(MatrixMode::from_gl(0x1701), Some(MatrixMode::Projection));
        assert_eq!(MatrixMode::from_gl(0x1702), Some(MatrixMode::Texture));
        assert_eq!(MatrixMode::from_gl(0x1703), None);
    }

    #[test]
    fn light_id_from_gl_accepts_light0_through_light7_and_rejects_a_bogus_one() {
        for n in 0..8u32 {
            assert_eq!(
                LightId::from_gl(0x4000 + n).map(|l| l.index()),
                Some(n as usize)
            );
        }
        assert_eq!(LightId::from_gl(0x4008), None);
    }

    #[test]
    fn clip_plane_id_from_gl_accepts_plane0_through_plane5_and_rejects_a_bogus_one() {
        for n in 0..6u32 {
            assert_eq!(
                ClipPlaneId::from_gl(0x3000 + n).map(|p| p.index()),
                Some(n as usize)
            );
        }
        assert_eq!(ClipPlaneId::from_gl(0x3006), None);
    }

    #[test]
    fn primitive_type_from_gl_accepts_points_through_polygon_and_rejects_a_bogus_one() {
        for (wire, expected) in [
            (0x0000, PrimitiveType::Points),
            (0x0001, PrimitiveType::Lines),
            (0x0002, PrimitiveType::LineLoop),
            (0x0003, PrimitiveType::LineStrip),
            (0x0004, PrimitiveType::Triangles),
            (0x0005, PrimitiveType::TriangleStrip),
            (0x0006, PrimitiveType::TriangleFan),
            (0x0007, PrimitiveType::Quads),
            (0x0008, PrimitiveType::QuadStrip),
            (0x0009, PrimitiveType::Polygon),
        ] {
            assert_eq!(PrimitiveType::from_gl(wire), Some(expected));
        }
        assert_eq!(PrimitiveType::from_gl(0x000A), None);
    }

    #[test]
    fn capability_from_gl_accepts_every_baseline_and_transform_cap() {
        assert_eq!(Capability::from_gl(0x0BC0), Some(Capability::AlphaTest));
        assert_eq!(Capability::from_gl(0x0BE2), Some(Capability::Blend));
        assert_eq!(Capability::from_gl(0x0B44), Some(Capability::CullFace));
        assert_eq!(Capability::from_gl(0x0B71), Some(Capability::DepthTest));
        assert_eq!(Capability::from_gl(0x0BD0), Some(Capability::Dither));
        assert_eq!(Capability::from_gl(0x0B60), Some(Capability::Fog));
        assert_eq!(
            Capability::from_gl(0x8037),
            Some(Capability::PolygonOffsetFill)
        );
        assert_eq!(Capability::from_gl(0x0C11), Some(Capability::ScissorTest));
        assert_eq!(Capability::from_gl(0x0DE1), Some(Capability::Texture2D));
        assert_eq!(Capability::from_gl(0x0B50), Some(Capability::Lighting));
        assert_eq!(
            Capability::from_gl(0x4003),
            Some(Capability::Light(LightId::from_gl(0x4003).unwrap()))
        );
        assert_eq!(
            Capability::from_gl(0x3002),
            Some(Capability::ClipPlane(ClipPlaneId::from_gl(0x3002).unwrap()))
        );
        assert_eq!(Capability::from_gl(0x0B57), Some(Capability::ColorMaterial));
        assert_eq!(Capability::from_gl(0x0BA1), Some(Capability::Normalize));
        assert_eq!(Capability::from_gl(0x803A), Some(Capability::RescaleNormal));
        assert_eq!(Capability::from_gl(0x0C60), Some(Capability::TextureGenS));
        assert_eq!(Capability::from_gl(0x0C61), Some(Capability::TextureGenT));
    }

    #[test]
    fn capability_from_gl_decodes_stencil_test() {
        // GL_STENCIL_TEST = 0x0B90. Whether it is actually legal
        // (`CAP_PROGRAMMABLE`) is `dispatch.rs`'s job, not this decode --
        // see `Capability::StencilTest`'s doc comment.
        assert_eq!(Capability::from_gl(0x0B90), Some(Capability::StencilTest));
    }

    #[test]
    fn tex_format_from_wire_accepts_every_legal_value_and_rejects_a_bogus_one() {
        for (wire, expected) in [
            (0, TexFormat::Rgba8),
            (1, TexFormat::Rgb8),
            (2, TexFormat::Rgb565),
            (3, TexFormat::Rgba4444),
            (4, TexFormat::Rgba5551),
            (5, TexFormat::L8),
            (6, TexFormat::La8),
            (7, TexFormat::A8),
            (8, TexFormat::I8),
        ] {
            assert_eq!(TexFormat::from_wire(wire), Some(expected));
        }
        assert_eq!(TexFormat::from_wire(9), None);
    }

    #[test]
    fn surface_format_from_wire_accepts_every_legal_value_and_rejects_a_bogus_one() {
        for (wire, expected) in [
            (1, SurfaceFormat::R5g6b5),
            (2, SurfaceFormat::R5g6b5Le),
            (3, SurfaceFormat::R5g5b5),
            (4, SurfaceFormat::R5g5b5Le),
            (5, SurfaceFormat::A8r8g8b8),
            (6, SurfaceFormat::B8g8r8a8),
            (7, SurfaceFormat::R8g8b8a8),
            (8, SurfaceFormat::R8g8b8),
            (9, SurfaceFormat::B8g8r8),
            (254, SurfaceFormat::Stencil),
            (255, SurfaceFormat::Depth),
        ] {
            assert_eq!(SurfaceFormat::from_wire(wire), Some(expected));
        }
        assert_eq!(SurfaceFormat::from_wire(10), None);
        assert_eq!(SurfaceFormat::from_wire(0), None);
    }

    #[test]
    fn tex_coord_space_from_wire_accepts_zero_and_one_and_rejects_a_bogus_one() {
        assert_eq!(TexCoordSpace::from_wire(0), Some(TexCoordSpace::Normalised));
        assert_eq!(TexCoordSpace::from_wire(1), Some(TexCoordSpace::Texel));
        assert_eq!(TexCoordSpace::from_wire(2), None);
    }

    // -- GL error: first-error-wins --------------------------------------

    #[test]
    fn no_error_initially() {
        let s = state();
        assert_eq!(s.gl_error(), GL_NO_ERROR);
    }

    #[test]
    fn first_error_wins_until_acked() {
        let mut s = state();
        s.raise_gl_error(GlError::InvalidEnum);
        s.raise_gl_error(GlError::InvalidValue);
        assert_eq!(s.gl_error(), GlError::InvalidEnum.to_gl());
        s.ack_gl_error();
        assert_eq!(s.gl_error(), GL_NO_ERROR);
        s.raise_gl_error(GlError::OutOfMemory);
        assert_eq!(s.gl_error(), GlError::OutOfMemory.to_gl());
    }

    #[test]
    fn a_stack_overflow_is_reported_through_gl_error_and_does_not_clobber_an_earlier_error() {
        let mut s = State::new(Limits {
            modelview_depth: 1,
            ..Limits::default()
        });
        s.raise_gl_error(GlError::InvalidEnum);
        assert_eq!(s.push_matrix(), Err(GlError::StackOverflow));
        // The earlier InvalidEnum still wins.
        assert_eq!(s.gl_error(), GlError::InvalidEnum.to_gl());
    }

    // -- Independent S/T wrap, per-unit texenv and texgen ----------------

    #[test]
    fn wrap_s_and_wrap_t_are_independently_settable() {
        let mut s = state();
        s.tex_create(1);
        s.set_tex_param(1, TexParam::WrapS(TexWrap::Repeat))
            .unwrap();
        s.set_tex_param(1, TexParam::WrapT(TexWrap::Clamp)).unwrap();
        let tex = s.texture(1).unwrap();
        assert_eq!(tex.wrap_s, TexWrap::Repeat);
        assert_eq!(tex.wrap_t, TexWrap::Clamp);
    }

    #[test]
    fn tex_env_is_independent_per_unit() {
        let mut s = state();
        s.set_tex_env(0, TexEnvParam::Mode(TexEnvMode::Decal));
        s.set_tex_env(1, TexEnvParam::Mode(TexEnvMode::Replace));
        assert_eq!(s.texture_units[0].env_mode, TexEnvMode::Decal);
        assert_eq!(s.texture_units[1].env_mode, TexEnvMode::Replace);
    }

    #[test]
    fn tex_env_color_is_independent_per_unit() {
        let mut s = state();
        s.set_tex_env_color(0, 1.0, 0.0, 0.0, 1.0);
        s.set_tex_env_color(1, 0.0, 1.0, 0.0, 1.0);
        assert_eq!(s.texture_units[0].env_color, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(s.texture_units[1].env_color, [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn texcoord_space_is_independent_per_unit() {
        let mut s = state();
        s.set_tex_env(0, TexEnvParam::CoordSpace(TexCoordSpace::Texel));
        assert_eq!(s.texture_units[0].coord_space, TexCoordSpace::Texel);
        assert_eq!(s.texture_units[1].coord_space, TexCoordSpace::Normalised);
    }

    #[test]
    fn texgen_mode_is_independent_per_unit_and_per_coordinate() {
        let mut s = state();
        s.set_texgen_mode(0, TexCoord::S, TexGenMode::ObjectLinear);
        s.set_texgen_mode(0, TexCoord::T, TexGenMode::SphereMap);
        s.set_texgen_mode(1, TexCoord::S, TexGenMode::SphereMap);
        assert_eq!(s.texgen[0].mode_s, TexGenMode::ObjectLinear);
        assert_eq!(s.texgen[0].mode_t, TexGenMode::SphereMap);
        assert_eq!(s.texgen[1].mode_s, TexGenMode::SphereMap);
        // Unit 1's T coordinate is untouched.
        assert_eq!(s.texgen[1].mode_t, TexGenMode::EyeLinear);
    }

    #[test]
    fn texture_2d_enable_applies_to_the_active_unit_only() {
        let mut s = state();
        s.set_active_unit(0);
        s.enable(Capability::Texture2D);
        s.set_active_unit(1);
        assert!(!s.is_enabled(Capability::Texture2D));
        s.set_active_unit(0);
        assert!(s.is_enabled(Capability::Texture2D));
    }

    // -- Lighting/clipping transforms ------------------------------------

    #[test]
    fn light_position_is_transformed_by_the_modelview_at_the_time_of_the_command() {
        let mut s = state();
        s.translate(1.0, 0.0, 0.0);
        s.set_light(LightId::Light0, LightParam::Position, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(s.lights.0[0].position, [1.0, 0.0, 0.0, 1.0]);
        // A later modelview change does not retroactively move it.
        s.translate(5.0, 0.0, 0.0);
        assert_eq!(s.lights.0[0].position, [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn spot_direction_ignores_translation_but_applies_rotation() {
        let mut s = state();
        s.translate(9.0, 9.0, 9.0);
        s.rotate(90.0, 0.0, 0.0, 1.0);
        s.set_light(
            LightId::Light0,
            LightParam::SpotDirection,
            [1.0, 0.0, 0.0, 0.0],
        );
        let d = s.lights.0[0].spot_direction;
        assert!(d[0].abs() < 1e-5);
        assert!((d[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn clip_plane_at_identity_modelview_is_unchanged() {
        let mut s = state();
        s.set_clip_plane(ClipPlaneId::ClipPlane0, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(s.clip_planes.0[0], [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn clip_plane_is_transformed_by_the_inverse_modelview() {
        let mut s = state();
        s.translate(1.0, 0.0, 0.0);
        // Plane x = 0 in object space, at object-space translation +1.
        s.set_clip_plane(ClipPlaneId::ClipPlane0, [1.0, 0.0, 0.0, 0.0]);
        let eq = s.clip_planes.0[0];
        // The eye-space plane must still pass through the transformed
        // origin (1,0,0): a*1 + b*0 + c*0 + d == 0.
        assert!((eq[0] * 1.0 + eq[3]).abs() < 1e-5);
    }

    // -- Reset semantics --------------------------------------------------

    #[test]
    fn reset_state_restores_gl_state_but_keeps_texture_and_surface_objects() {
        let mut s = state();
        s.tex_create(1);
        s.surface_define(
            1,
            Surface {
                width: 4,
                height: 4,
                stride_bytes: 8,
                format: SurfaceFormat::R5g6b5,
                backing: Backing::Aperture(0),
            },
        );
        s.translate(1.0, 0.0, 0.0);
        s.enable(Capability::Blend);
        s.raise_gl_error(GlError::InvalidEnum);

        s.reset_state();

        assert_eq!(s.top_matrix(MatrixMode::Modelview), Some(Mat4::identity()));
        assert!(!s.enables.blend);
        assert!(s.texture(1).is_some());
        assert!(s.surface(1).is_some());
        // GL_ERROR is documented as its own independent mechanism, never
        // touched by CTX_RESET_STATE.
        assert_eq!(s.gl_error(), GlError::InvalidEnum.to_gl());
    }

    #[test]
    fn reset_all_also_destroys_every_texture_and_surface_object() {
        let mut s = state();
        s.tex_create(1);
        s.surface_define(
            1,
            Surface {
                width: 4,
                height: 4,
                stride_bytes: 8,
                format: SurfaceFormat::R5g6b5,
                backing: Backing::Aperture(0),
            },
        );
        s.reset_all();
        assert!(s.texture(1).is_none());
        assert!(s.surface(1).is_none());
    }

    // -- Textures: creation, destruction, binding -------------------------

    #[test]
    fn tex_destroy_unbinds_the_texture_from_every_unit() {
        let mut s = state();
        s.tex_create(1);
        s.tex_bind(0, 1);
        s.tex_bind(1, 1);
        s.tex_destroy(1);
        assert_eq!(s.texture_units[0].bound_texture, 0);
        assert_eq!(s.texture_units[1].bound_texture, 0);
        assert!(s.texture(1).is_none());
    }

    #[test]
    fn tex_create_on_an_existing_id_resets_its_parameters() {
        let mut s = state();
        s.tex_create(1);
        s.set_tex_param(1, TexParam::WrapS(TexWrap::Clamp)).unwrap();
        s.tex_create(1);
        assert_eq!(s.texture(1).unwrap().wrap_s, TexWrap::Repeat);
    }

    #[test]
    fn set_tex_param_on_an_undefined_texture_is_invalid_operation() {
        let mut s = state();
        assert_eq!(
            s.set_tex_param(42, TexParam::WrapS(TexWrap::Repeat)),
            Err(GlError::InvalidOperation)
        );
        assert_eq!(s.gl_error(), GlError::InvalidOperation.to_gl());
    }

    #[test]
    fn tex_param_f_defaults_match_gl() {
        let mut s = state();
        s.tex_create(1);
        let tex = s.texture(1).unwrap();
        assert_eq!(tex.lod_bias, 0.0);
        assert_eq!(tex.max_anisotropy, 1.0);
    }

    #[test]
    fn tex_param_f_lod_bias_clamps_to_plus_minus_the_limit() {
        let mut s = state();
        s.tex_create(1);
        let max = s.limits.max_texture_lod_bias;
        s.set_tex_param_f(1, TexParamF::LodBias(max + 100.0))
            .unwrap();
        assert_eq!(s.texture(1).unwrap().lod_bias, max);
        s.set_tex_param_f(1, TexParamF::LodBias(-(max + 100.0)))
            .unwrap();
        assert_eq!(s.texture(1).unwrap().lod_bias, -max);
    }

    #[test]
    fn tex_param_f_max_anisotropy_clamps_to_one_and_the_limit() {
        let mut s = state();
        s.tex_create(1);
        let max = s.limits.max_texture_max_anisotropy;
        s.set_tex_param_f(1, TexParamF::MaxAnisotropy(0.0)).unwrap();
        assert_eq!(s.texture(1).unwrap().max_anisotropy, 1.0);
        s.set_tex_param_f(1, TexParamF::MaxAnisotropy(max + 100.0))
            .unwrap();
        assert_eq!(s.texture(1).unwrap().max_anisotropy, max);
    }

    #[test]
    fn set_tex_param_f_on_an_undefined_texture_is_invalid_operation() {
        let mut s = state();
        assert_eq!(
            s.set_tex_param_f(42, TexParamF::LodBias(1.0)),
            Err(GlError::InvalidOperation)
        );
        assert_eq!(s.gl_error(), GlError::InvalidOperation.to_gl());
    }

    #[test]
    fn tex_palette_of_zero_entries_unbinds() {
        let mut s = state();
        s.tex_create(1);
        s.set_tex_palette(1, 256).unwrap();
        assert_eq!(s.texture(1).unwrap().palette_entries, Some(256));
        s.set_tex_palette(1, 0).unwrap();
        assert_eq!(s.texture(1).unwrap().palette_entries, None);
    }

    #[test]
    fn define_tex_level_records_shape_for_later_levels_independently() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Rgba8, 64, 64).unwrap();
        s.define_tex_level(1, 1, TexFormat::Rgba8, 32, 32).unwrap();
        let tex = s.texture(1).unwrap();
        assert_eq!(
            tex.levels[&(0, 0)],
            TexLevel {
                width: 64,
                height: 64,
                format: TexFormat::Rgba8
            }
        );
        assert_eq!(
            tex.levels[&(0, 1)],
            TexLevel {
                width: 32,
                height: 32,
                format: TexFormat::Rgba8
            }
        );
    }

    // -- Determinism: 4x4 inverse round trip -----------------------------

    #[test]
    fn matrix_inverse_of_a_composed_transform_round_trips_to_identity() {
        let mut s = state();
        s.translate(3.0, -2.0, 1.0);
        s.rotate(37.0, 0.3, 0.6, 0.7);
        s.scale(2.0, 0.5, 3.0);
        let m = s.top_matrix(MatrixMode::Modelview).unwrap();
        let inv = m.inverse().unwrap();
        let identity = Mat4::mul(&m, &inv);
        for i in 0..16 {
            let expected = Mat4::identity().0[i];
            assert!(
                (identity.0[i] - expected).abs() < 1e-4,
                "index {i}: {identity:?}"
            );
        }
    }

    #[test]
    fn singular_matrix_has_no_inverse() {
        let m = Mat4([0.0; 16]);
        assert_eq!(m.inverse(), None);
    }

    /// `Mat4::transform_normal3` must apply the *inverse-transpose*, not
    /// the plain matrix -- GL 1.1's correct rule for transforming a
    /// normal (section 2.11), which only coincides with the plain matrix
    /// when the linear part is orthogonal (pure rotation, no scale). A
    /// non-uniform scale of `2x` in `x` (and `1x` elsewhere) is the
    /// simplest case where the two rules diverge and diverge in opposite
    /// *directions*: the correct inverse-transpose scales an `x`-aligned
    /// normal by `0.5` (the object got wider in `x`, so its surface
    /// normal must lean *less* in `x` to stay perpendicular), while the
    /// plain matrix -- the naive, wrong approach a render-side caller
    /// could accidentally use instead -- would scale it by `2.0`, the
    /// same direction a position transforms.
    #[test]
    fn transform_normal3_uses_inverse_transpose_not_the_plain_matrix() {
        #[rustfmt::skip]
        let modelview = Mat4([
            2.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]);
        let inv = modelview.inverse().unwrap();

        let correct = inv.transform_normal3([1.0, 0.0, 0.0]);
        assert_eq!(correct, [0.5, 0.0, 0.0]);

        let wrong = modelview.transform_direction3([1.0, 0.0, 0.0]);
        assert_eq!(wrong, [2.0, 0.0, 0.0]);
        assert_ne!(
            correct, wrong,
            "the inverse-transpose and the plain matrix must diverge under non-uniform scale"
        );
    }

    // -- max_lights/max_clip_planes as construction parameters ----------

    #[test]
    fn light_and_clip_plane_counts_follow_limits_not_a_hardcoded_eight_and_six() {
        let s = State::new(Limits {
            max_lights: 3,
            max_clip_planes: 2,
            ..Limits::default()
        });
        assert_eq!(s.lights.0.len(), 3);
        assert_eq!(s.clip_planes.0.len(), 2);
        assert_eq!(s.enables.light.len(), 3);
        assert_eq!(s.enables.clip_plane.len(), 2);
        assert_eq!(s.limits().max_lights, 3);
        assert_eq!(s.limits().max_clip_planes, 2);
    }

    #[test]
    fn a_light_or_clip_plane_past_the_configured_count_is_a_silent_no_op() {
        let mut s = State::new(Limits {
            max_lights: 1,
            max_clip_planes: 1,
            ..Limits::default()
        });
        // LIGHT1 and CLIP_PLANE1 both exist as wire enumerants (GL 1.1
        // always defines LIGHT0..7/CLIP_PLANE0..5) but this board only
        // backs the first of each.
        s.set_light(
            LightId::Light1,
            LightParam::SpotExponent,
            [7.0, 0.0, 0.0, 0.0],
        );
        s.enable(Capability::Light(LightId::Light1));
        s.set_clip_plane(ClipPlaneId::ClipPlane1, [1.0, 1.0, 1.0, 1.0]);
        s.enable(Capability::ClipPlane(ClipPlaneId::ClipPlane1));
        // No panic, and nothing observable changed for the in-range ones.
        assert_eq!(s.lights.0.len(), 1);
        assert_eq!(s.clip_planes.0.len(), 1);
        assert!(!s.is_enabled(Capability::Light(LightId::Light1)));
        assert!(!s.is_enabled(Capability::ClipPlane(ClipPlaneId::ClipPlane1)));
    }

    #[test]
    fn light0_is_still_white_when_max_lights_is_reduced() {
        let s = State::new(Limits {
            max_lights: 1,
            ..Limits::default()
        });
        assert_eq!(s.lights.0[0].diffuse, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(s.lights.0[0].specular, [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn a_board_with_zero_lights_has_no_light_and_does_not_panic() {
        let s = State::new(Limits {
            max_lights: 0,
            max_clip_planes: 0,
            ..Limits::default()
        });
        assert!(s.lights.0.is_empty());
        assert!(s.clip_planes.0.is_empty());
    }

    // -- E_NO_SURFACE / E_BAD_RECT: the protocol errors state.rs raises --

    fn defined_surface(s: &mut State, id: u32, width: u32, height: u32) {
        s.surface_define(
            id,
            Surface {
                width,
                height,
                stride_bytes: width * 2,
                format: SurfaceFormat::R5g6b5,
                backing: Backing::Aperture(0),
            },
        );
    }

    #[test]
    fn require_draw_surface_is_no_surface_when_none_is_bound() {
        let s = state();
        assert_eq!(s.require_draw_surface().err(), Some(ErrorCode::NoSurface));
    }

    #[test]
    fn require_draw_surface_is_no_surface_after_the_bound_surface_is_destroyed() {
        let mut s = state();
        defined_surface(&mut s, 1, 4, 4);
        s.set_draw_surface(1);
        assert!(s.require_draw_surface().is_ok());
        s.surface_destroy(1);
        assert_eq!(s.require_draw_surface().err(), Some(ErrorCode::NoSurface));
    }

    #[test]
    fn require_draw_surface_succeeds_once_a_surface_is_bound() {
        let mut s = state();
        defined_surface(&mut s, 1, 4, 4);
        s.set_draw_surface(1);
        assert_eq!(s.require_draw_surface().unwrap().width, 4);
    }

    #[test]
    fn check_rect_accepts_a_rectangle_wholly_inside_the_surface() {
        assert_eq!(State::check_rect(640, 480, 0, 0, 640, 480), Ok(()));
        assert_eq!(State::check_rect(640, 480, 100, 200, 50, 50), Ok(()));
    }

    #[test]
    fn check_rect_accepts_an_empty_rectangle_at_an_in_bounds_origin() {
        assert_eq!(State::check_rect(640, 480, 640, 480, 0, 0), Ok(()));
    }

    #[test]
    fn check_rect_rejects_a_negative_origin() {
        assert_eq!(
            State::check_rect(640, 480, -1, 0, 10, 10),
            Err(ErrorCode::BadRect)
        );
        assert_eq!(
            State::check_rect(640, 480, 0, -1, 10, 10),
            Err(ErrorCode::BadRect)
        );
    }

    #[test]
    fn check_rect_rejects_a_rectangle_extending_past_the_surface() {
        assert_eq!(
            State::check_rect(640, 480, 630, 0, 20, 10),
            Err(ErrorCode::BadRect)
        );
        assert_eq!(
            State::check_rect(640, 480, 0, 470, 10, 20),
            Err(ErrorCode::BadRect)
        );
    }

    #[test]
    fn check_rect_rejects_an_overflowing_width_or_height() {
        assert_eq!(
            State::check_rect(640, 480, 10, 0, u32::MAX, 10),
            Err(ErrorCode::BadRect)
        );
        assert_eq!(
            State::check_rect(640, 480, 0, 10, 10, u32::MAX),
            Err(ErrorCode::BadRect)
        );
    }

    #[test]
    fn check_draw_surface_rect_is_no_surface_before_bad_rect_when_both_would_apply() {
        // No draw surface at all: must report NoSurface, not BadRect,
        // even though the rectangle given is also nonsensical.
        let s = state();
        assert_eq!(
            s.check_draw_surface_rect(-5, -5, 1_000_000, 1_000_000),
            Err(ErrorCode::NoSurface)
        );
    }

    #[test]
    fn check_draw_surface_rect_reports_bad_rect_against_the_bound_surfaces_own_shape() {
        let mut s = state();
        defined_surface(&mut s, 1, 64, 32);
        s.set_draw_surface(1);
        assert_eq!(s.check_draw_surface_rect(0, 0, 64, 32), Ok(()));
        assert_eq!(
            s.check_draw_surface_rect(0, 0, 65, 32),
            Err(ErrorCode::BadRect)
        );
    }

    #[test]
    fn scissor_and_viewport_are_not_rect_checked_gl_clamps_them_instead() {
        // SCISSOR/VIEWPORT accept any values, in or out of surface
        // bounds; only SURFACE_UPLOAD/SURFACE_READBACK/READ_PIXELS go
        // through check_rect. This test documents that set_scissor and
        // set_viewport never consult the draw surface at all.
        let mut s = state();
        s.set_scissor(-100, -100, 1_000_000, 1_000_000);
        s.set_viewport(-100, -100, 1_000_000, 1_000_000);
        assert_eq!(
            s.raster.scissor,
            Rect {
                x: -100,
                y: -100,
                w: 1_000_000,
                h: 1_000_000
            }
        );
        assert_eq!(
            s.raster.viewport,
            Rect {
                x: -100,
                y: -100,
                w: 1_000_000,
                h: 1_000_000
            }
        );
    }

    // -- Shaders and programs (CAP_PROGRAMMABLE) -------------------------

    #[test]
    fn program_attach_rejects_a_second_shader_of_the_same_kind() {
        let mut s = state();
        s.shader_create(1, ShaderKind::Vertex);
        s.shader_create(2, ShaderKind::Vertex);
        s.program_create(1);
        assert_eq!(s.program_attach(1, 1), Ok(()));
        assert_eq!(s.program_attach(1, 2), Err(GlError::InvalidOperation));
        assert_eq!(s.gl_error(), GlError::InvalidOperation.to_gl());
        // The first attachment is unchanged by the rejected second one.
        assert_eq!(s.program(1).unwrap().attached_vertex, Some(1));
    }

    #[test]
    fn program_attach_accepts_one_of_each_kind() {
        let mut s = state();
        s.shader_create(1, ShaderKind::Vertex);
        s.shader_create(2, ShaderKind::Fragment);
        s.program_create(1);
        assert_eq!(s.program_attach(1, 1), Ok(()));
        assert_eq!(s.program_attach(1, 2), Ok(()));
        assert_eq!(s.program(1).unwrap().attached_vertex, Some(1));
        assert_eq!(s.program(1).unwrap().attached_fragment, Some(2));
    }

    #[test]
    fn shader_destroy_detaches_it_from_every_program() {
        let mut s = state();
        s.shader_create(1, ShaderKind::Vertex);
        s.program_create(1);
        s.program_create(2);
        s.program_attach(1, 1).unwrap();
        s.program_attach(2, 1).unwrap();
        s.shader_destroy(1);
        assert_eq!(s.program(1).unwrap().attached_vertex, None);
        assert_eq!(s.program(2).unwrap().attached_vertex, None);
        assert!(s.shader(1).is_none());
    }

    #[test]
    fn program_destroy_clears_the_current_program() {
        let mut s = state();
        s.program_create(1);
        s.use_program(1);
        assert_eq!(s.current_program(), 1);
        s.program_destroy(1);
        assert_eq!(s.current_program(), 0);
    }

    #[test]
    fn use_program_on_a_never_created_id_is_a_defensive_no_op() {
        let mut s = state();
        s.use_program(1);
        assert_eq!(s.current_program(), 0);
    }

    #[test]
    fn reset_state_clears_the_current_program_but_not_the_objects() {
        let mut s = state();
        s.program_create(1);
        s.use_program(1);
        s.reset_state();
        assert_eq!(s.current_program(), 0);
        assert!(s.program(1).is_some());
    }

    #[test]
    fn reset_all_destroys_every_shader_and_program_object() {
        let mut s = state();
        s.shader_create(1, ShaderKind::Vertex);
        s.program_create(1);
        s.use_program(1);
        s.reset_all();
        assert!(s.shader(1).is_none());
        assert!(s.program(1).is_none());
        assert_eq!(s.current_program(), 0);
    }

    // -- Buffers and vertex attributes (CAP_PROGRAMMABLE) -----------------

    #[test]
    fn vertex_attrib_defaults_to_disabled_with_the_gles2_initial_constant() {
        let s = state();
        let a = s.vertex_attrib(0).unwrap();
        assert!(!a.enabled);
        assert!(a.pointer.is_none());
        assert_eq!(a.constant, [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn buffer_destroy_disables_any_vertex_attribute_pointing_at_it() {
        let mut s = state();
        s.buffer_create(1);
        s.vertex_attrib_pointer(
            0,
            VertexAttribPointer {
                buffer: 1,
                size: 4,
                type_: VertexAttribType::Float,
                normalized: false,
                stride_bytes: 0,
                offset: 0,
            },
        );
        s.vertex_attrib_enable(0, true);
        s.buffer_destroy(1);
        let a = s.vertex_attrib(0).unwrap();
        assert!(a.pointer.is_none());
        // Destroying the buffer reverts the *source*, not the enable bit
        // itself -- the spec's "reverting to its constant value" means
        // the slot now reads its constant while still enabled.
        assert!(a.enabled);
        assert!(!s.buffer_exists(1));
    }

    #[test]
    fn check_buffer_exists_raises_invalid_operation_for_an_unknown_id() {
        let mut s = state();
        assert_eq!(s.check_buffer_exists(1), Err(GlError::InvalidOperation));
        assert_eq!(s.gl_error(), GlError::InvalidOperation.to_gl());
    }

    #[test]
    fn reset_state_clears_vertex_attrib_arrays_but_reset_all_destroys_buffers() {
        let mut s = state();
        s.buffer_create(1);
        s.vertex_attrib_enable(0, true);
        s.vertex_attrib_constant(0, [1.0, 2.0, 3.0, 4.0]);
        s.reset_state();
        assert!(s.buffer_exists(1), "reset_state keeps objects");
        let a = s.vertex_attrib(0).unwrap();
        assert!(!a.enabled, "reset_state clears GL-state attrib arrays");
        assert_eq!(a.constant, [0.0, 0.0, 0.0, 1.0]);
        s.reset_all();
        assert!(!s.buffer_exists(1), "reset_all destroys objects too");
    }

    // -- Framebuffers and renderbuffers (CAP_PROGRAMMABLE) ---------------

    #[test]
    fn a_fresh_framebuffer_is_incomplete_missing_attachment() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT
        );
    }

    #[test]
    fn a_framebuffer_with_only_depth_stencil_is_unsupported() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        s.renderbuffer_storage_depth_stencil(1, 16, 16);
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::DepthStencil,
            1,
        )
        .unwrap();
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_UNSUPPORTED
        );
    }

    #[test]
    fn the_default_framebuffer_is_always_complete() {
        let s = state();
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_COMPLETE
        );
    }

    #[test]
    fn attaching_a_colour_renderbuffer_with_storage_makes_the_framebuffer_complete() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color(1, 64, 64, SurfaceFormat::A8r8g8b8);
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
        )
        .unwrap();
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_COMPLETE
        );
    }

    #[test]
    fn attaching_a_renderbuffer_with_no_storage_allocated_is_incomplete_attachment() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        // No RENDERBUFFER_STORAGE_COLOR call: `storage` is still `None`,
        // so attach-time validation (needing *some* colour storage to
        // compare against) can't reject it, but completeness still
        // must.
        let fb = s.framebuffers.get_mut(&1).unwrap();
        fb.colors[0] = Some(FramebufferAttachment::Renderbuffer(1));
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT
        );
    }

    #[test]
    fn mismatched_depth_stencil_and_colour_sizes_are_incomplete_dimensions() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color(1, 64, 64, SurfaceFormat::A8r8g8b8);
        s.renderbuffer_create(2);
        s.renderbuffer_storage_depth_stencil(2, 32, 32);
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
        )
        .unwrap();
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::DepthStencil,
            2,
        )
        .unwrap();
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS
        );
    }

    // -- G8, depth textures -------------------------------------------------

    #[test]
    fn framebuffer_attach_texture_accepts_a_depth_texture_at_depth_stencil() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Depth, 32, 32).unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::DepthStencil,
                1,
                0,
            ),
            Ok(())
        );
        assert_eq!(
            s.framebuffers.get(&1).unwrap().depth_stencil,
            Some(FramebufferAttachment::Texture { id: 1, level: 0 })
        );
    }

    #[test]
    fn framebuffer_attach_texture_rejects_a_depth_texture_at_a_colour_point() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Depth, 32, 32).unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::Color(0),
                1,
                0,
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn framebuffer_attach_texture_rejects_a_non_depth_texture_at_depth_stencil() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Rgba8, 32, 32).unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::DepthStencil,
                1,
                0,
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn tex_destroy_detaches_a_depth_texture_from_depth_stencil() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Depth, 32, 32).unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.framebuffer_attach_texture(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::DepthStencil,
            1,
            0,
        )
        .unwrap();
        s.tex_destroy(1);
        assert_eq!(s.framebuffers.get(&1).unwrap().depth_stencil, None);
    }

    #[test]
    fn check_not_depth_texture_rejects_a_depth_texture_and_accepts_everything_else() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Depth, 32, 32).unwrap();
        s.tex_create(2);
        s.define_tex_level(2, 0, TexFormat::Rgba8, 32, 32).unwrap();
        assert_eq!(s.check_not_depth_texture(1), Err(ErrorCode::BadArg));
        assert_eq!(s.check_not_depth_texture(2), Ok(()));
        // No level 0 defined yet at all: nothing to refuse.
        s.tex_create(3);
        assert_eq!(s.check_not_depth_texture(3), Ok(()));
    }

    // -- DEPTH_STENCIL (GL_OES_packed_depth_stencil's texture half) -----

    #[test]
    fn depth_stencil_decodes_from_wire_value_26_and_depth_like_covers_both() {
        assert_eq!(TexFormat::from_wire(26), Some(TexFormat::DepthStencil));
        // The one predicate every "is this a depth texture" guard asks.
        assert!(TexFormat::Depth.is_depth_like());
        assert!(TexFormat::DepthStencil.is_depth_like());
        assert!(!TexFormat::Rgba8.is_depth_like());
        assert!(!TexFormat::Rgba16F.is_depth_like());
        assert!(!TexFormat::Bc1.is_depth_like());
        // Only the packed format exposes a stencil aspect -- the single
        // place the two depth-bearing formats genuinely differ.
        assert!(TexFormat::DepthStencil.has_stencil());
        assert!(!TexFormat::Depth.has_stencil());
        // 27 is reserved, not silently aliased onto the new format.
        assert_eq!(TexFormat::from_wire(27), None);
    }

    #[test]
    fn framebuffer_attach_texture_accepts_a_depth_stencil_texture_at_depth_stencil() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::DepthStencil, 32, 32)
            .unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::DepthStencil,
                1,
                0,
            ),
            Ok(())
        );
        assert_eq!(
            s.framebuffers.get(&1).unwrap().depth_stencil,
            Some(FramebufferAttachment::Texture { id: 1, level: 0 })
        );
    }

    #[test]
    fn framebuffer_attach_texture_rejects_a_depth_stencil_texture_at_a_colour_point() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::DepthStencil, 32, 32)
            .unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::Color(0),
                1,
                0,
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn check_not_depth_texture_also_rejects_a_depth_stencil_texture() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::DepthStencil, 32, 32)
            .unwrap();
        // This single guard is what refuses TEX_PALETTE, TEX_COPY_IMAGE,
        // TEX_COPY_SUBIMAGE and TEX_GENERATE_MIPS against the format --
        // widening it to `is_depth_like` is the whole mechanism, so a
        // regression to `== Depth` would silently reopen all four.
        assert_eq!(s.check_not_depth_texture(1), Err(ErrorCode::BadArg));
    }

    #[test]
    fn tex_destroy_detaches_a_depth_stencil_texture_from_depth_stencil() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::DepthStencil, 32, 32)
            .unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.framebuffer_attach_texture(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::DepthStencil,
            1,
            0,
        )
        .unwrap();
        s.tex_destroy(1);
        assert_eq!(s.framebuffers.get(&1).unwrap().depth_stencil, None);
    }

    #[test]
    fn framebuffer_status_with_a_depth_texture_checks_its_size_against_colour() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Depth, 32, 32).unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color(1, 64, 64, SurfaceFormat::A8r8g8b8);
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
        )
        .unwrap();
        s.framebuffer_attach_texture(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::DepthStencil,
            1,
            0,
        )
        .unwrap();
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS,
            "colour is 64x64, the depth texture is 32x32 -- must disagree"
        );
    }

    // -- G8, float/half-float textures ---------------------------------------

    #[test]
    fn check_not_float_texture_rejects_every_float_format_and_accepts_everything_else() {
        let mut s = state();
        let float_formats = [
            TexFormat::Rgba32F,
            TexFormat::Rgb32F,
            TexFormat::La32F,
            TexFormat::L32F,
            TexFormat::A32F,
            TexFormat::Rgba16F,
            TexFormat::Rgb16F,
            TexFormat::La16F,
            TexFormat::L16F,
            TexFormat::A16F,
        ];
        for (i, fmt) in float_formats.iter().enumerate() {
            let id = i as u32 + 1;
            s.tex_create(id);
            s.define_tex_level(id, 0, *fmt, 4, 4).unwrap();
            assert_eq!(s.check_not_float_texture(id), Err(ErrorCode::BadArg));
        }
        let rgba8_id = float_formats.len() as u32 + 1;
        s.tex_create(rgba8_id);
        s.define_tex_level(rgba8_id, 0, TexFormat::Rgba8, 4, 4)
            .unwrap();
        assert_eq!(s.check_not_float_texture(rgba8_id), Ok(()));
        let depth_id = rgba8_id + 1;
        s.tex_create(depth_id);
        s.define_tex_level(depth_id, 0, TexFormat::Depth, 4, 4)
            .unwrap();
        assert_eq!(s.check_not_float_texture(depth_id), Ok(()));
    }

    #[test]
    fn framebuffer_attach_texture_accepts_rgba16f_at_a_colour_point() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Rgba16F, 32, 32)
            .unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::Color(0),
                1,
                0,
            ),
            Ok(())
        );
        assert_eq!(
            s.framebuffers.get(&1).unwrap().colors[0],
            Some(FramebufferAttachment::Texture { id: 1, level: 0 })
        );
    }

    #[test]
    fn framebuffer_attach_texture_rejects_rgba32f_at_a_colour_point() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Rgba32F, 32, 32)
            .unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::Color(0),
                1,
                0,
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn framebuffer_attach_texture_rejects_rgb16f_at_a_colour_point() {
        // RGB16F is still a half-float format, but narrower than RGBA --
        // only RGBA16F is colour-renderable, per c3d.md's "Float and
        // half-float textures".
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Rgb16F, 32, 32).unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::Color(0),
                1,
                0,
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn framebuffer_attach_texture_rejects_rgba16f_at_depth_stencil() {
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Rgba16F, 32, 32)
            .unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::DepthStencil,
                1,
                0,
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn check_not_compressed_texture_rejects_bc1_bc2_bc3_and_accepts_everything_else() {
        let mut s = state();
        let compressed_formats = [TexFormat::Bc1, TexFormat::Bc2, TexFormat::Bc3];
        for (i, fmt) in compressed_formats.iter().enumerate() {
            let id = i as u32 + 1;
            s.tex_create(id);
            s.define_tex_level(id, 0, *fmt, 4, 4).unwrap();
            assert_eq!(s.check_not_compressed_texture(id), Err(ErrorCode::BadArg));
        }
        let rgba8_id = compressed_formats.len() as u32 + 1;
        s.tex_create(rgba8_id);
        s.define_tex_level(rgba8_id, 0, TexFormat::Rgba8, 4, 4)
            .unwrap();
        assert_eq!(s.check_not_compressed_texture(rgba8_id), Ok(()));
    }

    #[test]
    fn framebuffer_attach_texture_rejects_bc1_at_a_colour_point() {
        // BC1/BC2/BC3 are never colour-renderable, no exception (G9,
        // "Compressed textures") -- unlike RGBA16F, there is no colour
        // point that accepts a compressed texture at all.
        let mut s = state();
        s.tex_create(1);
        s.define_tex_level(1, 0, TexFormat::Bc1, 32, 32).unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::Color(0),
                1,
                0,
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn framebuffer_attach_texture_face_rejects_bc1_even_though_it_was_never_created() {
        // There is no compressed cube-map texture in version 1 at all
        // (TEX_IMAGE_FACE already refuses BC1/BC2/BC3 outright), but
        // framebuffer_attach_texture_face's own compressed check is
        // exercised directly here for defense-in-depth parity with the
        // float-format test above.
        let mut s = state();
        s.tex_create_cube(1);
        s.define_tex_level_face(1, 0, 0, TexFormat::Bc1, 32, 32)
            .unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture_face(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::Color(0),
                1,
                0,
                0,
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn framebuffer_attach_texture_face_rejects_rgba16f_even_though_it_is_colour_renderable() {
        // Unlike the plain 2D FRAMEBUFFER_ATTACH_TEXTURE above, the
        // cube-face point refuses RGBA16F too -- render-to-float-
        // texture is a 2D object's own privilege only in this draft.
        let mut s = state();
        s.tex_create_cube(1);
        s.define_tex_level_face(1, 0, 0, TexFormat::Rgba16F, 32, 32)
            .unwrap();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        assert_eq!(
            s.framebuffer_attach_texture_face(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::Color(0),
                1,
                0,
                0,
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn attach_renderbuffer_rejects_the_default_framebuffer_with_bad_id() {
        let mut s = state();
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color(1, 64, 64, SurfaceFormat::A8r8g8b8);
        assert_eq!(
            s.framebuffer_attach_renderbuffer(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::Color(0),
                1
            ),
            Err(ErrorCode::BadId)
        );
    }

    #[test]
    fn attach_renderbuffer_rejects_a_storage_kind_mismatch_with_bad_arg() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        s.renderbuffer_storage_depth_stencil(1, 64, 64);
        assert_eq!(
            s.framebuffer_attach_renderbuffer(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::Color(0),
                1
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn attach_texture_rejects_a_depth_stencil_attachment_point_with_bad_arg() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.tex_create(1);
        assert_eq!(
            s.framebuffer_attach_texture(
                FramebufferTarget::Draw,
                FramebufferAttachmentPoint::DepthStencil,
                1,
                0
            ),
            Err(ErrorCode::BadArg)
        );
    }

    #[test]
    fn separate_depth_and_stencil_renderbuffers_are_tracked_and_merged() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        for id in [1, 2] {
            s.renderbuffer_create(id);
            s.renderbuffer_storage_depth_stencil(id, 16, 16);
        }
        let attach = |s: &mut State, p, rb| {
            s.framebuffer_attach_renderbuffer(FramebufferTarget::Draw, p, rb)
                .unwrap()
        };
        attach(&mut s, FramebufferAttachmentPoint::Depth, 1);
        assert_eq!(s.framebuffer_stencil_merge(FramebufferTarget::Draw), None);
        attach(&mut s, FramebufferAttachmentPoint::Stencil, 2);
        assert_eq!(
            s.framebuffer_stencil_merge(FramebufferTarget::Draw),
            Some((2, 1))
        );
        // Detaching depth leaves the stencil renderbuffer as the only image.
        attach(&mut s, FramebufferAttachmentPoint::Depth, 0);
        let fb = s.framebuffer(1).unwrap();
        assert_eq!(
            fb.depth_stencil,
            Some(FramebufferAttachment::Renderbuffer(2))
        );
        assert!(!fb.depth_attached);
        // Re-attaching depth, then deleting the depth renderbuffer, keeps stencil.
        attach(&mut s, FramebufferAttachmentPoint::Depth, 1);
        s.renderbuffer_destroy(1);
        let fb = s.framebuffer(1).unwrap();
        assert_eq!(
            fb.depth_stencil,
            Some(FramebufferAttachment::Renderbuffer(2))
        );
        assert_eq!(fb.stencil_rb, Some(2));
        assert!(!fb.depth_attached);
        // Detaching stencil too leaves nothing.
        attach(&mut s, FramebufferAttachmentPoint::Stencil, 0);
        assert_eq!(s.framebuffer(1).unwrap().depth_stencil, None);
    }

    #[test]
    fn destroying_a_renderbuffer_attached_to_the_bound_framebuffer_detaches_it() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color(1, 64, 64, SurfaceFormat::A8r8g8b8);
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
        )
        .unwrap();
        s.renderbuffer_destroy(1);
        assert_eq!(s.framebuffer(1).unwrap().colors[0], None);
    }

    #[test]
    fn destroying_a_renderbuffer_attached_to_an_unbound_framebuffer_keeps_it_alive() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color(1, 64, 64, SurfaceFormat::A8r8g8b8);
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
        )
        .unwrap();
        s.bind_framebuffer(FramebufferTarget::Both, 0);
        s.renderbuffer_destroy(1);
        // The framebuffer still has storage, under a retired id, and id 1 is free.
        let Some(FramebufferAttachment::Renderbuffer(kept)) = s.framebuffer(1).unwrap().colors[0]
        else {
            panic!("the attachment must survive");
        };
        assert_ne!(kept, 1);
        assert!(s.renderbuffer(kept).is_some());
        assert!(s.renderbuffer(1).is_none());
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color(1, 8, 8, SurfaceFormat::A8r8g8b8);
        assert_eq!(
            s.framebuffer(1).unwrap().colors[0],
            Some(FramebufferAttachment::Renderbuffer(kept))
        );
        assert!(matches!(
            s.renderbuffer(kept).unwrap().storage,
            Some(RenderbufferStorage::Color { width: 64, .. })
        ));
        // The move is reported once.
        assert_eq!(
            s.take_rekeys(),
            vec![Rekey {
                kind: RekeyKind::Renderbuffer,
                old: 1,
                new: kept
            }]
        );
        assert!(s.take_rekeys().is_empty());
        // Detaching releases the retired object.
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            0,
        )
        .unwrap();
        assert!(s.renderbuffer(kept).is_none());
    }

    #[test]
    fn a_zero_size_image_undefines_the_level_and_breaks_completeness() {
        let mut s = state();
        s.tex_create(1);
        s.set_tex_param(1, TexParam::MinFilter(TexFilter::Linear))
            .unwrap();
        s.define_tex_level(1, 0, TexFormat::Rgba8, 4, 4).unwrap();
        assert_eq!(s.texture_is_complete(1), Some(true));
        s.undefine_tex_level(1, 0, 0).unwrap();
        assert_eq!(s.texture_is_complete(1), Some(false));
        s.tex_create_cube(2);
        for face in 0..6 {
            s.define_tex_level_face(2, face, 0, TexFormat::Rgba8, 4, 4)
                .unwrap();
        }
        s.set_tex_param(2, TexParam::MinFilter(TexFilter::Nearest))
            .unwrap();
        assert_eq!(s.texture_is_complete(2), Some(true));
        s.undefine_tex_level(2, 3, 0).unwrap();
        assert_eq!(s.texture_is_complete(2), Some(false));
    }

    #[test]
    fn texture_completeness_follows_the_gles2_rules() {
        let mut s = state();
        s.tex_create(1);
        assert_eq!(s.texture_is_complete(1), Some(false), "no images");
        s.define_tex_level(1, 0, TexFormat::Rgba8, 16, 16).unwrap();
        s.set_tex_param(1, TexParam::MinFilter(TexFilter::Linear))
            .unwrap();
        assert_eq!(
            s.texture_is_complete(1),
            Some(true),
            "level 0 alone, no mipmap filter"
        );
        s.set_tex_param(1, TexParam::MinFilter(TexFilter::LinearMipmapLinear))
            .unwrap();
        assert_eq!(
            s.texture_is_complete(1),
            Some(false),
            "mipmap filter, chain missing"
        );
        for (l, size) in [(1, 8), (2, 4), (3, 2), (4, 1)] {
            s.define_tex_level(1, l, TexFormat::Rgba8, size, size)
                .unwrap();
        }
        assert_eq!(s.texture_is_complete(1), Some(true));
        s.define_tex_level(1, 2, TexFormat::Rgba8, 3, 3).unwrap();
        assert_eq!(s.texture_is_complete(1), Some(false), "wrong level size");
        s.define_tex_level(1, 2, TexFormat::Rgb8, 4, 4).unwrap();
        assert_eq!(s.texture_is_complete(1), Some(false), "wrong level format");
        s.define_tex_level(1, 2, TexFormat::Rgba8, 4, 4).unwrap();
        s.define_tex_level(1, 9, TexFormat::Rgba8, 3, 3).unwrap();
        assert_eq!(
            s.texture_is_complete(1),
            Some(true),
            "an extra level is ignored"
        );
    }

    #[test]
    fn cube_completeness_needs_every_face_to_agree() {
        let mut s = state();
        s.tex_create_cube(1);
        s.set_tex_param(1, TexParam::MinFilter(TexFilter::Linear))
            .unwrap();
        for face in 0..5 {
            s.define_tex_level_face(1, face, 0, TexFormat::Rgba8, 8, 8)
                .unwrap();
        }
        assert_eq!(s.texture_is_complete(1), Some(false), "a face is missing");
        s.define_tex_level_face(1, 5, 0, TexFormat::Rgba8, 7, 7)
            .unwrap();
        assert_eq!(
            s.texture_is_complete(1),
            Some(false),
            "a face differs in size"
        );
        s.define_tex_level_face(1, 5, 0, TexFormat::Rgba8, 8, 8)
            .unwrap();
        assert_eq!(s.texture_is_complete(1), Some(true));
        s.set_tex_param(1, TexParam::MinFilter(TexFilter::NearestMipmapNearest))
            .unwrap();
        assert_eq!(s.texture_is_complete(1), Some(false), "no mip levels");
        s.tex_generate_mip_shapes(1);
        assert_eq!(
            s.texture_is_complete(1),
            Some(true),
            "generated chain on every face"
        );
    }

    #[test]
    fn destroying_a_texture_attached_to_an_unbound_framebuffer_keeps_it_alive() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.tex_create(1);
        s.framebuffer_attach_texture(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
            0,
        )
        .unwrap();
        s.bind_framebuffer(FramebufferTarget::Both, 0);
        s.tex_destroy(1);
        let Some(FramebufferAttachment::Texture { id: kept, level: 0 }) =
            s.framebuffer(1).unwrap().colors[0]
        else {
            panic!("the attachment must survive");
        };
        assert_ne!(kept, 1);
        assert!(s.texture(kept).is_some());
        assert!(s.texture(1).is_none());
        assert_eq!(
            s.take_rekeys(),
            vec![Rekey {
                kind: RekeyKind::Texture,
                old: 1,
                new: kept
            }]
        );
        // Bound framebuffer: the same delete detaches instead.
        s.tex_create(2);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.framebuffer_attach_texture(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            2,
            0,
        )
        .unwrap();
        assert!(
            s.texture(kept).is_none(),
            "replacing the attachment releases the retired texture"
        );
        s.tex_destroy(2);
        assert_eq!(s.framebuffer(1).unwrap().colors[0], None);
    }

    /// Defining levels (or growing a mip chain) past the namespace's total
    /// texture storage budget is GL_OUT_OF_MEMORY, not an unbounded
    /// allocation.
    #[test]
    fn defining_levels_past_the_total_texel_budget_is_out_of_memory() {
        let mut s = state();
        for id in 1..=33 {
            s.tex_create(id);
        }
        // 32 x 16 MiB = the whole 512 MiB budget...
        for id in 1..=32 {
            s.define_tex_level(id, 0, TexFormat::Rgba8, 2048, 2048)
                .unwrap();
        }
        // ...so one more texel's worth is refused, replacing a level is not,
        // and neither is growing a chain past it.
        s.tex_create(34);
        s.define_tex_level(1, 0, TexFormat::Rgba8, 2048, 2048)
            .unwrap();
        assert!(!s.tex_generate_mip_shapes(1), "mip chain over budget");
        assert_eq!(s.gl_error(), GlError::OutOfMemory.to_gl());
        s.ack_gl_error();
        // (A level too small to matter skips the whole-namespace sum.)
        assert_eq!(
            s.define_tex_level(33, 0, TexFormat::Rgba8, 512, 512),
            Err(GlError::OutOfMemory)
        );
        assert_eq!(s.gl_error(), GlError::OutOfMemory.to_gl());
        s.define_tex_level(1, 0, TexFormat::Rgba8, 2048, 2048)
            .unwrap();
        s.define_tex_level(1, 0, TexFormat::Rgba8, 4, 4).unwrap();
        s.define_tex_level(33, 0, TexFormat::Rgba8, 512, 512)
            .unwrap();
    }

    /// Levels each just under the per-level check threshold still trip the
    /// budget: every 32nd definition takes the whole sum.
    #[test]
    fn a_flood_of_just_under_threshold_levels_still_hits_the_budget() {
        let mut s = state();
        let mut refused_at = None;
        for id in 1..=3000u32 {
            s.tex_create(id);
            if s.define_tex_level(id, 0, TexFormat::Rgba8, 256, 240)
                .is_err()
            {
                refused_at = Some(id);
                break;
            }
        }
        let at =
            refused_at.expect("3000 x 240 KiB (700 MB) must pass the 512 MiB budget somewhere");
        assert!((2000..=2300).contains(&at), "refused at {at}");
    }

    /// A level number is bounded (every one adds a map entry), and once the
    /// namespace is past half its storage budget every definition is summed,
    /// so small levels cannot creep past the limit between the sampled sums.
    #[test]
    fn level_numbers_are_bounded_and_the_budget_cannot_be_crept_past() {
        let mut s = state();
        s.tex_create(1);
        assert_eq!(
            s.define_tex_level(1, 12, TexFormat::Rgba8, 1, 1),
            Err(GlError::InvalidValue)
        );
        // A level can be no bigger than the largest base's own chain allows:
        // level 11 of a 2048 base is 1x1; level 1 is at most 1024.
        assert_eq!(
            s.define_tex_level(1, 11, TexFormat::Rgba8, 2, 2),
            Err(GlError::InvalidValue)
        );
        assert_eq!(
            s.define_tex_level(1, 1, TexFormat::Rgba8, 2048, 2048),
            Err(GlError::InvalidValue)
        );
        assert!(s.define_tex_level(1, 11, TexFormat::Rgba8, 1, 1).is_ok());
        s.ack_gl_error();
        // Fill past the half-budget mark with big levels, then try to creep.
        for id in 2..=20u32 {
            s.tex_create(id);
            s.define_tex_level(id, 0, TexFormat::Rgba8, 2048, 2048)
                .unwrap();
        }
        let mut accepted_small = 0;
        for id in 21..=2000u32 {
            s.tex_create(id);
            if s.define_tex_level(id, 0, TexFormat::Rgba8, 256, 240)
                .is_ok()
            {
                accepted_small += 1;
            } else {
                break;
            }
        }
        // 19 x 16 MiB = 304 MiB in; only the remaining 208 MiB (887 levels
        // of 240 KiB) fit: no creeping past it between sampled sums.
        assert!(
            (880..=888).contains(&accepted_small),
            "accepted {accepted_small}"
        );
    }

    /// Regenerating a mip chain replaces the old levels rather than adding to
    /// them, and succeeds near the budget as long as the new chain fits.
    #[test]
    fn regenerating_a_mip_chain_near_the_budget_is_not_double_counted() {
        let mut s = state();
        for id in 1..=30 {
            s.tex_create(id);
            s.define_tex_level(id, 0, TexFormat::Rgba8, 2048, 2048)
                .unwrap();
        }
        s.tex_create(31);
        s.define_tex_level(31, 0, TexFormat::Rgba8, 1024, 1024)
            .unwrap();
        assert!(s.tex_generate_mip_shapes(31));
        assert!(
            s.tex_generate_mip_shapes(31),
            "again, over its own old chain"
        );
        assert_eq!(s.gl_error(), 0);
    }

    /// The scissor and viewport start "never set": an all-zero rectangle that
    /// is not an empty one, until SCISSOR/VIEWPORT/SET_DRAW_SURFACE say so.
    #[test]
    fn scissor_and_viewport_know_whether_they_were_ever_set() {
        let mut s = state();
        assert!(!s.raster.scissor_set && !s.raster.viewport_set);
        s.set_viewport(0, 0, 0, 0);
        assert!(s.raster.viewport_set, "an explicit empty viewport is set");
        s.reset_state();
        assert!(!s.raster.viewport_set, "reset returns to never-set");
        s.set_scissor(1, 2, 3, 4);
        assert!(s.raster.scissor_set);
    }

    /// A retired texture sits in the shared map but is attached only by its
    /// owner's framebuffers: another context in the group, whose own
    /// framebuffers never reference it, must not collect it.
    #[test]
    fn another_contexts_retired_texture_is_not_collected_by_a_share_group_member() {
        let mut a = state();
        let mut b = state();
        b.set_share_group(
            1,
            Rc::clone(&a.textures),
            Rc::clone(&a.shaders),
            Rc::clone(&a.programs),
            Rc::clone(&a.buffers),
            Rc::clone(&a.renderbuffers),
            Rc::clone(&a.sync_objects),
        );
        a.share_group = 1;
        a.framebuffer_create(1);
        a.bind_framebuffer(FramebufferTarget::Both, 1);
        a.tex_create(1);
        a.framebuffer_attach_texture(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
            0,
        )
        .unwrap();
        a.bind_framebuffer(FramebufferTarget::Both, 0);
        a.tex_destroy(1);
        let Some(FramebufferAttachment::Texture { id: kept, .. }) =
            a.framebuffer(1).unwrap().colors[0]
        else {
            panic!("the attachment must survive");
        };
        b.tex_create(7);
        b.tex_destroy(7);
        assert!(
            b.take_rekeys().iter().all(|r| r.old != kept),
            "not b's to collect"
        );
        assert!(
            a.texture(kept).is_some(),
            "still attached by a's framebuffer"
        );
        // When the owner goes away nobody else can collect it: it releases
        // its retired objects itself.
        let released = a.release_retired();
        assert_eq!(
            released,
            vec![Rekey {
                kind: RekeyKind::Texture,
                old: kept,
                new: 0
            }]
        );
        assert!(b.texture(kept).is_none());
    }

    #[test]
    fn destroying_an_attached_texture_detaches_it_and_leaves_the_framebuffer_missing_attachment() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.tex_create(1);
        s.framebuffer_attach_texture(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
            0,
        )
        .unwrap();
        s.tex_destroy(1);
        assert_eq!(s.framebuffer(1).unwrap().colors[0], None);
        // Not GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT (a dangling
        // reference) -- the attachment is cleanly gone.
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT
        );
    }

    #[test]
    fn a_newly_created_framebuffer_defaults_to_slot_zero_mapped_to_attachment_zero() {
        let mut s = state();
        s.framebuffer_create(1);
        let fb = s.framebuffer(1).unwrap();
        assert_eq!(fb.draw_buffers[0], Some(0));
        assert!(fb.draw_buffers[1..].iter().all(|slot| slot.is_none()));
        assert_eq!(fb.read_buffer, Some(0));
    }

    #[test]
    fn draw_buffers_against_the_default_framebuffer_is_bad_id() {
        let mut s = state();
        assert_eq!(
            s.draw_buffers(&[GL_COLOR_ATTACHMENT0]),
            Err(ErrorCode::BadId)
        );
    }

    #[test]
    fn read_buffer_against_the_default_framebuffer_is_bad_id() {
        let mut s = state();
        assert_eq!(s.read_buffer(GL_COLOR_ATTACHMENT0), Err(ErrorCode::BadId));
    }

    #[test]
    fn draw_buffers_rejects_a_value_past_max_color_attachments() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        let past = GL_COLOR_ATTACHMENT0 + s.limits.max_color_attachments as u32;
        assert_eq!(s.draw_buffers(&[past]), Err(ErrorCode::BadArg));
    }

    #[test]
    fn read_buffer_rejects_a_value_past_max_color_attachments() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        let past = GL_COLOR_ATTACHMENT0 + s.limits.max_color_attachments as u32;
        assert_eq!(s.read_buffer(past), Err(ErrorCode::BadArg));
    }

    #[test]
    fn renderbuffer_storage_color_multisample_rejects_samples_below_two() {
        let mut s = state();
        s.renderbuffer_create(1);
        assert_eq!(
            s.renderbuffer_storage_color_multisample(1, 64, 64, SurfaceFormat::A8r8g8b8, 1),
            Err(ErrorCode::Limit)
        );
        assert_eq!(
            s.renderbuffer_storage_color_multisample(1, 64, 64, SurfaceFormat::A8r8g8b8, 0),
            Err(ErrorCode::Limit)
        );
    }

    #[test]
    fn renderbuffer_storage_color_multisample_rejects_samples_above_max_samples() {
        let mut s = state();
        s.renderbuffer_create(1);
        let past = s.limits.max_samples as u32 + 1;
        assert_eq!(
            s.renderbuffer_storage_color_multisample(1, 64, 64, SurfaceFormat::A8r8g8b8, past),
            Err(ErrorCode::Limit)
        );
    }

    #[test]
    fn renderbuffer_storage_color_multisample_accepts_max_samples() {
        let mut s = state();
        s.renderbuffer_create(1);
        let max = s.limits.max_samples as u32;
        assert_eq!(
            s.renderbuffer_storage_color_multisample(1, 64, 64, SurfaceFormat::A8r8g8b8, max),
            Ok(())
        );
        assert_eq!(
            s.renderbuffers.borrow().get(&1).unwrap().storage,
            Some(RenderbufferStorage::Color {
                width: 64,
                height: 64,
                format: SurfaceFormat::A8r8g8b8,
                samples: max,
            })
        );
    }

    #[test]
    fn renderbuffer_storage_depth_stencil_multisample_rejects_samples_below_two() {
        let mut s = state();
        s.renderbuffer_create(1);
        assert_eq!(
            s.renderbuffer_storage_depth_stencil_multisample(1, 64, 64, 1),
            Err(ErrorCode::Limit)
        );
    }

    /// A multisample colour attachment paired with a non-multisample
    /// depth/stencil attachment (or one at a different `samples` value)
    /// must be `FRAMEBUFFER_INCOMPLETE_MULTISAMPLE`, not `COMPLETE` --
    /// the two attachment kinds are already size-matched, so only the
    /// new sample-count check catches this.
    #[test]
    fn mismatched_sample_counts_between_colour_and_depth_stencil_are_incomplete_multisample() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color_multisample(
            1,
            64,
            64,
            SurfaceFormat::A8r8g8b8,
            s.limits.max_samples as u32,
        )
        .unwrap();
        s.renderbuffer_create(2);
        s.renderbuffer_storage_depth_stencil(2, 64, 64); // samples: 0
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
        )
        .unwrap();
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::DepthStencil,
            2,
        )
        .unwrap();
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE
        );
    }

    /// Two colour attachments at the *same* `samples` value, with no
    /// depth/stencil attached, must stay `COMPLETE` -- the multisample
    /// check must not fire just because a renderbuffer happens to be
    /// multisample; only a *mismatch* is incomplete.
    #[test]
    fn matching_multisample_colour_attachments_stay_complete() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        let samples = s.limits.max_samples as u32;
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color_multisample(1, 64, 64, SurfaceFormat::A8r8g8b8, samples)
            .unwrap();
        s.renderbuffer_create(2);
        s.renderbuffer_storage_color_multisample(2, 64, 64, SurfaceFormat::A8r8g8b8, samples)
            .unwrap();
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
        )
        .unwrap();
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(1),
            2,
        )
        .unwrap();
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_COMPLETE
        );
    }

    #[test]
    fn draw_buffers_sets_a_real_mapping_for_two_slots() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.draw_buffers(&[GL_COLOR_ATTACHMENT0 + 1, GL_NONE, GL_COLOR_ATTACHMENT0])
            .unwrap();
        let fb = s.framebuffer(1).unwrap();
        assert_eq!(fb.draw_buffers[0], Some(1));
        assert_eq!(fb.draw_buffers[1], None);
        assert_eq!(fb.draw_buffers[2], Some(0));
        assert_eq!(fb.draw_buffers[3], None);
    }

    #[test]
    fn draw_buffers_naming_the_same_attachment_twice_is_invalid_operation_and_keeps_the_old_mapping(
    ) {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.draw_buffers(&[GL_COLOR_ATTACHMENT0 + 1]).unwrap();
        s.draw_buffers(&[GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT0])
            .unwrap(); // not a protocol error
        assert_eq!(s.gl_error(), GlError::InvalidOperation.to_gl());
        // Unchanged: still the mapping from the first, successful call.
        assert_eq!(s.framebuffer(1).unwrap().draw_buffers[0], Some(1));
    }

    #[test]
    fn read_buffer_sets_which_attachment_is_selected() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.read_buffer(GL_COLOR_ATTACHMENT0 + 2).unwrap();
        assert_eq!(s.framebuffer(1).unwrap().read_buffer, Some(2));
        s.read_buffer(GL_NONE).unwrap();
        assert_eq!(s.framebuffer(1).unwrap().read_buffer, None);
    }

    #[test]
    fn framebuffer_status_is_complete_with_a_colour_attachment_at_a_nonzero_index() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color(1, 64, 64, SurfaceFormat::A8r8g8b8);
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(2),
            1,
        )
        .unwrap();
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_COMPLETE
        );
    }

    #[test]
    fn framebuffer_status_rejects_two_colour_attachments_of_different_sizes() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.renderbuffer_create(1);
        s.renderbuffer_storage_color(1, 64, 64, SurfaceFormat::A8r8g8b8);
        s.renderbuffer_create(2);
        s.renderbuffer_storage_color(2, 32, 32, SurfaceFormat::A8r8g8b8);
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(0),
            1,
        )
        .unwrap();
        s.framebuffer_attach_renderbuffer(
            FramebufferTarget::Draw,
            FramebufferAttachmentPoint::Color(1),
            2,
        )
        .unwrap();
        assert_eq!(
            s.framebuffer_status(FramebufferTarget::Draw),
            GL_FRAMEBUFFER_INCOMPLETE_DIMENSIONS
        );
    }

    #[test]
    fn destroying_the_bound_draw_framebuffer_resets_the_binding_to_zero() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.framebuffer_destroy(1);
        assert_eq!(s.draw_framebuffer(), 0);
        assert_eq!(s.read_framebuffer(), 0);
    }

    #[test]
    fn bind_framebuffer_distinguishes_draw_and_read_targets() {
        let mut s = state();
        s.framebuffer_create(1);
        s.framebuffer_create(2);
        s.bind_framebuffer(FramebufferTarget::Draw, 1);
        s.bind_framebuffer(FramebufferTarget::Read, 2);
        assert_eq!(s.draw_framebuffer(), 1);
        assert_eq!(s.read_framebuffer(), 2);
    }

    #[test]
    fn reset_state_unbinds_framebuffers_but_reset_all_destroys_them() {
        let mut s = state();
        s.framebuffer_create(1);
        s.bind_framebuffer(FramebufferTarget::Both, 1);
        s.reset_state();
        assert_eq!(s.draw_framebuffer(), 0, "reset_state unbinds");
        assert!(s.framebuffer(1).is_some(), "reset_state keeps objects");
        s.reset_all();
        assert!(s.framebuffer(1).is_none(), "reset_all destroys objects too");
    }
}
