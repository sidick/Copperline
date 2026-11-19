// SPDX-License-Identifier: GPL-3.0-or-later

//! C3D wire-level constants and decoded command types.
//!
//! Everything in this file is a direct transcription of `docs/internals/
//! c3d.md` -- the device specification and the sole source of truth for
//! every numeric value here. Section references in the doc comments below
//! (`c3d-global-registers`, `c3d-cmd-draw`, ...) are that document's anchor
//! names. This module has no emulator or GPU dependency and performs no
//! decoding itself; [`super::ring`] is the decoder that turns ring bytes
//! into the [`Command`] values defined here.
//!
//! Raw GL enumerant values (blend factors, depth funcs, texenv modes,
//! primitive types, and so on) are carried through [`Command`] payloads as
//! plain `u32`s, never as typed Rust enums: deciding whether an enumerant is
//! legal is a *GL error*, which belongs to the per-context state machine
//! ([`super::state`]), not to this wire layer. The two format enumerations
//! that *are* typed here ([`SurfaceFormat`], [`TextureFormat`]) are the
//! device's own vocabulary, not GL's, and exist so callers don't have to
//! repeat the numbering from the spec's tables by hand.

/// `ID` register's magic value, ASCII `"C3D "` (see `c3d-global-registers`).
pub const ID_MAGIC: u32 = 0x4333_4420;

/// `VERSION` register reset value: `major << 16 | minor`. This is the
/// protocol draft Copperline implements (0.19 as of this writing, the
/// unreleased `programmable-gpu-protocol` draft published at the
/// specification's own repository), not the eventual 1.0 release; see
/// `c3d-versioning`. Bump this whenever a change here catches Copperline
/// up to a newer draft.
pub const PROTOCOL_VERSION: u32 = 0x0000_0013;

// ---------------------------------------------------------------------
// Global registers (`c3d-global-registers`). Offsets are bytes from the
// window base, within the first 64 KiB.
// ---------------------------------------------------------------------

pub const GLOBAL_ID: u32 = 0x000;
pub const GLOBAL_VERSION: u32 = 0x004;
pub const GLOBAL_CAPS0: u32 = 0x008;
pub const GLOBAL_CAPS1: u32 = 0x00C;
pub const GLOBAL_STATUS: u32 = 0x010;
pub const GLOBAL_CONTROL: u32 = 0x014;
pub const GLOBAL_IRQ_STATUS: u32 = 0x018;
pub const GLOBAL_IRQ_ENABLE: u32 = 0x01C;
pub const GLOBAL_APERTURE_OFFSET: u32 = 0x020;
pub const GLOBAL_APERTURE_SIZE: u32 = 0x024;
pub const GLOBAL_MAX_CONTEXTS: u32 = 0x028;
pub const GLOBAL_MAX_RING_SIZE: u32 = 0x02C;
pub const GLOBAL_MAX_TEXTURE_SIZE: u32 = 0x040;
pub const GLOBAL_MAX_TEXTURE_UNITS: u32 = 0x044;
pub const GLOBAL_MAX_TEXTURES: u32 = 0x048;
pub const GLOBAL_MAX_SURFACES: u32 = 0x04C;
pub const GLOBAL_MAX_LIGHTS: u32 = 0x050;
pub const GLOBAL_MAX_CLIP_PLANES: u32 = 0x054;
pub const GLOBAL_MAX_MATRIX_DEPTH_MV: u32 = 0x058;
pub const GLOBAL_MAX_MATRIX_DEPTH_PROJ: u32 = 0x05C;
pub const GLOBAL_MAX_MATRIX_DEPTH_TEX: u32 = 0x060;
pub const GLOBAL_TEXFMT_SUPPORTED: u32 = 0x064;
pub const GLOBAL_SURFFMT_SUPPORTED_LO: u32 = 0x068;
pub const GLOBAL_SURFFMT_SUPPORTED_HI: u32 = 0x06C;
pub const GLOBAL_MAX_SURFACE_WIDTH: u32 = 0x070;
pub const GLOBAL_MAX_SURFACE_HEIGHT: u32 = 0x074;
/// `CAP_PROGRAMMABLE` (`c3d-programmable-tier`). The shader/program,
/// buffer, vertex-attribs and framebuffer/renderbuffer object limits are
/// implemented (see this tier's doc comment in `dispatch.rs`), as are
/// the uniform/varying vector-count registers below -- fixed values
/// comfortably above the spec's stated minimums, not shader-compile-time
/// enforcement: real GPU hardware (via `wgpu`/`naga`) trivially exceeds
/// GLES2's tiny minimums (128/16/8 `vec4` slots), so there is nothing to
/// actually enforce against compilation. These registers exist so a
/// guest library can query truthful limits, per the porting guidance's
/// "meets the GLES2-derived minimums" requirement for setting
/// `CAP_PROGRAMMABLE` at all.
pub const GLOBAL_MAX_SHADERS: u32 = 0x078;
pub const GLOBAL_MAX_PROGRAMS: u32 = 0x07C;
pub const GLOBAL_MAX_BUFFERS: u32 = 0x080;
pub const GLOBAL_MAX_FRAMEBUFFERS: u32 = 0x084;
pub const GLOBAL_MAX_RENDERBUFFERS: u32 = 0x088;
pub const GLOBAL_MAX_VERTEX_ATTRIBS: u32 = 0x08C;
pub const GLOBAL_MAX_VERTEX_UNIFORM_VECTORS: u32 = 0x090;
pub const GLOBAL_MAX_FRAGMENT_UNIFORM_VECTORS: u32 = 0x094;
pub const GLOBAL_MAX_VARYING_VECTORS: u32 = 0x098;
pub const GLOBAL_MAX_COLOR_ATTACHMENTS: u32 = 0x09C;
pub const GLOBAL_MAX_RENDERBUFFER_SIZE: u32 = 0x0A0;

/// The `CAP_PROGRAMMABLE` limit values this device reports in the registers
/// above, and that GLSL's `gl_Max*` built-in constants must equal (a shader
/// reading `gl_MaxVaryingVectors` has to see what `glGetIntegerv` returns).
pub const LIMIT_MAX_VERTEX_UNIFORM_VECTORS: u32 = 256;
pub const LIMIT_MAX_FRAGMENT_UNIFORM_VECTORS: u32 = 64;
pub const LIMIT_MAX_VARYING_VECTORS: u32 = 16;
pub const LIMIT_MAX_TEXTURE_UNITS_PROGRAMMABLE: u32 = 8;

/// `APERTURE_OFFSET`'s fixed reset value (`c3d-zorro-identity`'s window
/// layout table): the data aperture always starts here.
pub const APERTURE_OFFSET_DEFAULT: u32 = 0x0010_0000;

/// The Z3 profile's default `APERTURE_SIZE` (`c3d-zorro-identity`'s bus
/// profile table: "one window, default 32 MiB"). Copperline ships this
/// profile; a Z2 board would default to 4 or 8 MiB instead.
pub const APERTURE_SIZE_DEFAULT: u32 = 32 * 1024 * 1024;

/// `STATUS` bits (`c3d-global-registers`).
pub const STATUS_READY: u32 = 1 << 0;
pub const STATUS_RESETTING: u32 = 1 << 1;
pub const STATUS_FATAL: u32 = 1 << 2;

/// `CONTROL` bits (`c3d-global-registers`).
pub const CONTROL_ENABLE: u32 = 1 << 0;
pub const CONTROL_RESET: u32 = 1 << 1;

/// `CAPS0` bits (`c3d-tiers`). `CAPS1` is reserved and always reads `0`.
pub const CAP_GUESTMEM: u32 = 1 << 0;
pub const CAP_IRQ: u32 = 1 << 1;
pub const CAP_TRANSFORM: u32 = 1 << 2;
pub const CAP_MULTITEXTURE: u32 = 1 << 3;
pub const CAP_SURFACE_GUESTADDR: u32 = 1 << 4;
// Bit 5 is reserved (withdrawn present-layer capability); always 0.
pub const CAP_REF_SYNC: u32 = 1 << 6;
/// The programmable (GLES2-shaped) tier (`c3d-programmable-tier`): shader
/// and program objects, buffer-backed vertex attributes, framebuffer and
/// renderbuffer objects, programmable draw, and the stencil test.
///
/// Set in `board.rs`'s fitted `CAPS0`: the full object model this doc
/// comment names is implemented -- `0x09xx`'s shader/program lifecycle,
/// `0x0Axx`'s buffers and vertex attributes, `0x0Bxx`'s framebuffer/
/// renderbuffer objects, `0x0Cxx`'s programmable draw, `0x0Dxx`'s status
/// queries, and `STENCIL_TEST`/`STENCIL_FUNC`/`STENCIL_OP`/`STENCIL_MASK`/
/// `CLEAR_STENCIL` (shared raster state, `c3d-raster-state`) -- matching
/// the spec's porting guidance ("set `CAP_PROGRAMMABLE` only if it
/// implements the full ... object model").
pub const CAP_PROGRAMMABLE: u32 = 1 << 7;

/// Cross-context object sharing (`c3d-cross-context-sharing`): a
/// context may join a share group (`CTX_SHARE_GROUP`, context register
/// `0x34`), giving every member one namespace for textures, buffers,
/// shaders, programs and renderbuffers, plus a shareable sync-object
/// kind and opcode group `0x0Exx` for explicit cross-context ordering.
/// Independent of every other bit, including `CAP_PROGRAMMABLE`.
pub const CAP_SHARED_CONTEXTS: u32 = 1 << 8;

/// The `IRQ_STATUS`/`IRQ_ENABLE` bit for context `n`'s fence interrupt.
pub const fn irq_fence_bit(context: u32) -> u32 {
    1 << context
}

/// The `IRQ_STATUS`/`IRQ_ENABLE` bit for context `n`'s latched protocol
/// error.
pub const fn irq_error_bit(context: u32) -> u32 {
    1 << (16 + context)
}

// ---------------------------------------------------------------------
// Context register pages (`c3d-context-registers`). Offsets are bytes
// within a 256-byte page at `0x0001_0000 + n * 0x100`.
// ---------------------------------------------------------------------

pub const CTX_CONTROL: u32 = 0x00;
pub const CTX_STATUS: u32 = 0x04;
pub const CTX_RING_BASE: u32 = 0x08;
pub const CTX_RING_SIZE: u32 = 0x0C;
pub const CTX_RING_TAIL: u32 = 0x10;
pub const CTX_RING_HEAD: u32 = 0x14;
pub const CTX_FENCE_COMPLETED: u32 = 0x18;
pub const CTX_ERROR_CODE: u32 = 0x1C;
pub const CTX_ERROR_OFFSET: u32 = 0x20;
pub const CTX_ERROR_ACK: u32 = 0x24;
pub const CTX_GL_ERROR: u32 = 0x28;
pub const CTX_GL_ERROR_ACK: u32 = 0x2C;
pub const CTX_FENCE_IRQ_TARGET: u32 = 0x30;

/// `CTX_CONTROL` bits.
pub const CTX_CONTROL_ALLOC: u32 = 1 << 0;
pub const CTX_CONTROL_ENABLE: u32 = 1 << 1;
pub const CTX_CONTROL_RESET: u32 = 1 << 2;

/// `CTX_STATUS` bits.
pub const CTX_STATUS_BUSY: u32 = 1 << 0;
pub const CTX_STATUS_HALTED: u32 = 1 << 1;
pub const CTX_STATUS_IDLE_RING: u32 = 1 << 2;

/// `RING_SIZE` bit 31: `RING_BASE` names a guest address rather than an
/// aperture offset (`CAP_GUESTMEM`). Bits 30:0 are the ring's byte size.
pub const RING_SIZE_GUEST_ADDR: u32 = 1 << 31;
pub const RING_SIZE_BYTES_MASK: u32 = 0x7FFF_FFFF;

/// `SURFACE_DEFINE`'s `flags` bit 0: `address` is a guest address
/// (`CAP_SURFACE_GUESTADDR`) rather than an aperture offset.
pub const SURFACE_DEFINE_FLAG_GUEST_ADDR: u32 = 1 << 0;

/// `READ_PIXELS`'s `flags` bit 0: the first row written is the rectangle's
/// bottom row.
pub const READ_PIXELS_FLAG_ROWS_BOTTOM_UP: u32 = 1 << 0;

/// `CLEAR`'s `mask` bits.
pub const CLEAR_MASK_COLOR: u32 = 1 << 0;
pub const CLEAR_MASK_DEPTH: u32 = 1 << 1;
/// `CAP_PROGRAMMABLE` only: ignored (no stencil buffer to clear) without
/// it, per `CLEAR`'s own doc comment.
pub const CLEAR_MASK_STENCIL: u32 = 1 << 2;

/// `BLIT_FRAMEBUFFER`'s `filter`: a literal `0`/`1` flag, not a GL
/// enumerant (unlike `TEX_PARAM`'s `TEXTURE_MIN_FILTER`/`_MAG_FILTER`).
pub const BLIT_FILTER_NEAREST: u32 = 0;
pub const BLIT_FILTER_LINEAR: u32 = 1;

// ---------------------------------------------------------------------
// Opcodes (`c3d-command-stream`'s opcode map). Each constant is the full
// 16-bit `opcode[31:16]` field of word 0, grouped exactly as the spec's
// section headings group them.
// ---------------------------------------------------------------------

// Control (0x00xx) -- `c3d-cmd-control`.
pub const OP_NOP: u16 = 0x0000;
pub const OP_FENCE: u16 = 0x0001;
pub const OP_FLUSH: u16 = 0x0002;
pub const OP_FINISH: u16 = 0x0003;
pub const OP_CTX_RESET_STATE: u16 = 0x0004;
/// `CALL` (draft 0.14): replay the commands found at a [`Ref`] as if they
/// appeared in the ring at the `CALL` site, then resume after it. Baseline
/// tier -- purely a decode-side addressing mode, not a rendering feature --
/// so it needs no capability bit; see [`super::dispatch`]'s nested-decode
/// handling and this crate's `docs/internals/c3d.md` for the one-level
/// nesting/error-offset rules `c3d-cmd-control` documents.
pub const OP_CALL: u16 = 0x0005;

// Surfaces (0x01xx) -- `c3d-cmd-surfaces`.
pub const OP_SURFACE_DEFINE: u16 = 0x0100;
pub const OP_SURFACE_DESTROY: u16 = 0x0101;
pub const OP_SET_DRAW_SURFACE: u16 = 0x0102;
pub const OP_SURFACE_UPLOAD: u16 = 0x0103;
pub const OP_SURFACE_READBACK: u16 = 0x0104;
pub const OP_CLEAR: u16 = 0x0105;

// Raster state (0x02xx) -- `c3d-cmd-raster`.
pub const OP_ENABLE: u16 = 0x0200;
pub const OP_DISABLE: u16 = 0x0201;
pub const OP_BLEND_FUNC: u16 = 0x0202;
pub const OP_DEPTH_FUNC: u16 = 0x0203;
pub const OP_DEPTH_MASK: u16 = 0x0204;
pub const OP_DEPTH_RANGE: u16 = 0x0205;
pub const OP_ALPHA_FUNC: u16 = 0x0206;
pub const OP_CULL_FACE: u16 = 0x0207;
pub const OP_FRONT_FACE: u16 = 0x0208;
pub const OP_SHADE_MODEL: u16 = 0x0209;
pub const OP_COLOR_MASK: u16 = 0x020A;
pub const OP_SCISSOR: u16 = 0x020B;
pub const OP_VIEWPORT: u16 = 0x020C;
pub const OP_POLYGON_OFFSET: u16 = 0x020D;
pub const OP_CLEAR_COLOR: u16 = 0x020E;
pub const OP_CLEAR_DEPTH: u16 = 0x020F;
pub const OP_FOG_MODE: u16 = 0x0210;
pub const OP_FOG_PARAMS: u16 = 0x0211;
pub const OP_FOG_COLOR: u16 = 0x0212;
pub const OP_HINT: u16 = 0x0213;
pub const OP_LINE_WIDTH: u16 = 0x0214;
pub const OP_POINT_SIZE: u16 = 0x0215;
/// Reserved: GL logic ops are not part of this device. `docs/internals/
/// c3d.md` states this opcode is `E_BAD_OPCODE` in version 1 unconditionally
/// (unlike a tier- or capability-gated opcode, which decodes structurally
/// and is rejected by [`super::state`]), so the decoder in [`super::ring`]
/// treats it exactly like an opcode outside the map: see that module's docs
/// for the reasoning.
pub const OP_LOGIC_OP: u16 = 0x0216;
pub const OP_POLYGON_MODE: u16 = 0x0217;
pub const OP_BLEND_EQUATION: u16 = 0x0218;
pub const OP_BLEND_FUNC_SEPARATE: u16 = 0x0219;
/// Shared raster state's stencil opcodes, `CAP_PROGRAMMABLE`: a stencil
/// buffer only exists per surface once that capability is set (`c3d-
/// raster-state`'s stencil prose), but the test and this state are
/// shared machinery with the fixed-function tier once it does.
pub const OP_STENCIL_FUNC: u16 = 0x021A;
pub const OP_STENCIL_OP: u16 = 0x021B;
pub const OP_STENCIL_MASK: u16 = 0x021C;
pub const OP_CLEAR_STENCIL: u16 = 0x021D;
/// `BLEND_COLOR`/`BLEND_EQUATION_SEPARATE`: baseline, same tier as
/// `BLEND_FUNC`/`BLEND_EQUATION` -- blending carries no capability bit.
/// Added to close real `glBlendColor`/`glBlendEquationSeparate` gaps found
/// by the OGLES2 guest library's binary-compatibility dispatch-table work
/// (`docs/internals/c3d.md`'s draft-0.19 entry).
pub const OP_BLEND_COLOR: u16 = 0x021E;
pub const OP_BLEND_EQUATION_SEPARATE: u16 = 0x021F;
/// `STENCIL_FUNC_SEPARATE`/`STENCIL_MASK_SEPARATE`/`STENCIL_OP_SEPARATE`:
/// `CAP_PROGRAMMABLE`, same gating as their non-`_SEPARATE` siblings above.
/// Each takes an explicit `face` (`FRONT`/`BACK`/`FRONT_AND_BACK`); the
/// non-`_SEPARATE` opcodes keep setting both faces alike.
pub const OP_STENCIL_FUNC_SEPARATE: u16 = 0x0220;
pub const OP_STENCIL_MASK_SEPARATE: u16 = 0x0221;
pub const OP_STENCIL_OP_SEPARATE: u16 = 0x0222;
/// `CLIP_CONTROL` (G10, `GL_EXT_clip_control`): `CAP_PROGRAMMABLE`.
/// `depth_mode` is the raw GL enum value, same convention every other
/// enum-carrying opcode on this wire already uses: `GL_NEGATIVE_ONE_TO_
/// ONE_EXT` (`0x935E`, the default -- GL's own clip-space `z`
/// convention) or `GL_ZERO_TO_ONE_EXT` (`0x935F` -- the vertex shader's
/// `gl_Position.z` is already in `wgpu`'s native `[0, 1]` range, needing
/// no further remap). No origin parameter --
/// `GL_UPPER_LEFT_EXT` is a separate, much larger coordinate-flip
/// feature, out of scope here; this opcode controls only the depth-range
/// convention. Has no effect on `CAP_TRANSFORM`'s own GL-space draws,
/// which always use GL's native convention via their own CPU-side
/// remap regardless of this opcode (`c3d.md`'s `CLIP_CONTROL` row).
pub const OP_CLIP_CONTROL: u16 = 0x0223;

// Matrix (0x03xx) -- `c3d-cmd-matrix`, `CAP_TRANSFORM`.
pub const OP_MATRIX_MODE: u16 = 0x0300;
pub const OP_LOAD_MATRIX: u16 = 0x0301;
pub const OP_LOAD_IDENTITY: u16 = 0x0302;
pub const OP_MULT_MATRIX: u16 = 0x0303;
pub const OP_PUSH_MATRIX: u16 = 0x0304;
pub const OP_POP_MATRIX: u16 = 0x0305;
pub const OP_TRANSLATE: u16 = 0x0306;
pub const OP_ROTATE: u16 = 0x0307;
pub const OP_SCALE: u16 = 0x0308;
pub const OP_FRUSTUM: u16 = 0x0309;
pub const OP_ORTHO: u16 = 0x030A;

// Lighting, clipping and texgen (0x04xx) -- `c3d-cmd-lighting`,
// `CAP_TRANSFORM`.
pub const OP_LIGHT: u16 = 0x0400;
pub const OP_LIGHT_MODEL: u16 = 0x0401;
pub const OP_MATERIAL: u16 = 0x0402;
pub const OP_COLOR_MATERIAL: u16 = 0x0403;
pub const OP_CLIP_PLANE: u16 = 0x0404;
pub const OP_TEXGEN: u16 = 0x0405;
pub const OP_TEXGEN_PLANE: u16 = 0x0406;

// Textures (0x05xx) -- `c3d-cmd-textures`.
pub const OP_TEX_CREATE: u16 = 0x0500;
pub const OP_TEX_DESTROY: u16 = 0x0501;
pub const OP_TEX_BIND: u16 = 0x0502;
pub const OP_TEX_IMAGE: u16 = 0x0503;
pub const OP_TEX_SUBIMAGE: u16 = 0x0504;
pub const OP_TEX_PARAM: u16 = 0x0505;
pub const OP_TEX_ENV: u16 = 0x0506;
pub const OP_TEX_ENV_COLOR: u16 = 0x0507;
pub const OP_ACTIVE_UNIT: u16 = 0x0508;
pub const OP_TEX_PALETTE: u16 = 0x0509;
pub const OP_TEX_COPY_IMAGE: u16 = 0x050A;
pub const OP_TEX_COPY_SUBIMAGE: u16 = 0x050B;
/// Spec-optional, gated by `TEXFMT_SUPPORTED` bit 10 (`MipgenSupported`)
/// rather than by tier, exactly like `TEX_PALETTE`/`I8Indexed`'s bit 9 --
/// see [`TextureFormat::MipgenSupported`] and this opcode's `ring.rs`
/// gating.
pub const OP_TEX_GENERATE_MIPS: u16 = 0x050C;
/// `CAP_PROGRAMMABLE`. Cube-map texture opcodes (`c3d-cmd-textures`'s
/// "Cube-map completeness"/"Binding" subsections): a texture object is
/// either 2D (`TEX_CREATE`) or, from here, a cube map (`TEX_CREATE_CUBE`)
/// -- six independently-defined faces per level, GL-lazy (never an error
/// for one face's shape disagreeing with another's). `0x0510` is reserved
/// for a future `TEX_BIND_TARGET` and is not decoded.
pub const OP_TEX_CREATE_CUBE: u16 = 0x050D;
pub const OP_TEX_IMAGE_FACE: u16 = 0x050E;
pub const OP_TEX_SUBIMAGE_FACE: u16 = 0x050F;
pub const OP_TEX_COPY_IMAGE_FACE: u16 = 0x0511;
pub const OP_TEX_COPY_SUBIMAGE_FACE: u16 = 0x0512;
/// Baseline, no capability bit. `TEX_PARAM`'s `value` is `u32`; this
/// sibling carries an `f32` value for `GL_TEXTURE_LOD_BIAS`/
/// `GL_TEXTURE_MAX_ANISOTROPY_EXT`, mirroring real GL's own
/// `glTexParameteri`/`glTexParameterf` split.
pub const OP_TEX_PARAMF: u16 = 0x0513;

/// `TEX_ENV`'s device-own `pname` for texcoord scaling (`c3d-cmd-textures`),
/// not a GL enumerant: `TEXCOORD_SPACE`, value `0` normalised / `1` texel.
pub const TEX_ENV_TEXCOORD_SPACE: u32 = 0x0001_0000;

// Current vertex state (0x06xx) -- `c3d-cmd-current`.
pub const OP_CURRENT_COLOR: u16 = 0x0600;
pub const OP_CURRENT_NORMAL: u16 = 0x0601;
pub const OP_CURRENT_TEXCOORD: u16 = 0x0602;
pub const OP_CURRENT_FOGCOORD: u16 = 0x0603;

// Draw (0x07xx) -- `c3d-cmd-draw`.
pub const OP_DRAW_INLINE: u16 = 0x0700;
pub const OP_DRAW_INLINE_WIN: u16 = 0x0701;
pub const OP_DRAW_ARRAYS: u16 = 0x0702;
pub const OP_DRAW_ARRAYS_WIN: u16 = 0x0703;
pub const OP_DRAW_ELEMENTS: u16 = 0x0704;
pub const OP_DRAW_ELEMENTS_WIN: u16 = 0x0705;

// Queries (0x08xx) -- `c3d-cmd-queries`.
pub const OP_QUERY: u16 = 0x0800;
pub const OP_READ_PIXELS: u16 = 0x0801;

// Shaders and programs (0x09xx) -- `c3d-cmd-shaders-and-programs`,
// `CAP_PROGRAMMABLE`. `UNIFORM`/`UNIFORM_SAMPLER` (`0x090C`/`0x090D`) take
// locations handed out by `PROGRAM_INTERFACE` (`0x0D02`); all three are
// implemented (`ring.rs`'s `OP_UNIFORM`, `OP_UNIFORM_SAMPLER` and
// `OP_PROGRAM_INTERFACE` arms).
pub const OP_SHADER_CREATE: u16 = 0x0900;
pub const OP_SHADER_DESTROY: u16 = 0x0901;
pub const OP_SHADER_SOURCE: u16 = 0x0902;
pub const OP_SHADER_COMPILE: u16 = 0x0903;
pub const OP_PROGRAM_CREATE: u16 = 0x0904;
pub const OP_PROGRAM_DESTROY: u16 = 0x0905;
pub const OP_PROGRAM_ATTACH: u16 = 0x0906;
pub const OP_PROGRAM_DETACH: u16 = 0x0907;
pub const OP_PROGRAM_BIND_ATTRIB_LOCATION: u16 = 0x0908;
pub const OP_PROGRAM_LINK: u16 = 0x0909;
pub const OP_PROGRAM_VALIDATE: u16 = 0x090A;
pub const OP_USE_PROGRAM: u16 = 0x090B;
pub const OP_UNIFORM: u16 = 0x090C;
pub const OP_UNIFORM_SAMPLER: u16 = 0x090D;
/// `CAP_PROGRAMMABLE`, optional (`PROGRAM_BINARY_FORMAT` nonzero;
/// `E_BAD_OPCODE` otherwise). `glProgramBinary`'s wire equivalent: loads
/// `program`'s linked state directly from an opaque blob, bypassing
/// compiling/linking from attached shaders.
pub const OP_PROGRAM_BINARY: u16 = 0x090E;

// Buffers and vertex attributes (0x0Axx) -- `c3d-cmd-buffers-and-vertex-
// attributes`, `CAP_PROGRAMMABLE`.
pub const OP_BUFFER_CREATE: u16 = 0x0A00;
pub const OP_BUFFER_DESTROY: u16 = 0x0A01;
pub const OP_BUFFER_DATA: u16 = 0x0A02;
pub const OP_BUFFER_SUBDATA: u16 = 0x0A03;
pub const OP_VERTEX_ATTRIB_ENABLE: u16 = 0x0A04;
pub const OP_VERTEX_ATTRIB_POINTER: u16 = 0x0A05;
pub const OP_VERTEX_ATTRIB_CONSTANT: u16 = 0x0A06;

// Framebuffers and renderbuffers (0x0Bxx) -- `c3d-cmd-framebuffers-and-
// renderbuffers`, `CAP_PROGRAMMABLE`.
pub const OP_FRAMEBUFFER_CREATE: u16 = 0x0B00;
pub const OP_FRAMEBUFFER_DESTROY: u16 = 0x0B01;
pub const OP_BIND_FRAMEBUFFER: u16 = 0x0B02;
pub const OP_RENDERBUFFER_CREATE: u16 = 0x0B03;
pub const OP_RENDERBUFFER_DESTROY: u16 = 0x0B04;
pub const OP_RENDERBUFFER_STORAGE_COLOR: u16 = 0x0B05;
pub const OP_RENDERBUFFER_STORAGE_DEPTH_STENCIL: u16 = 0x0B06;
pub const OP_FRAMEBUFFER_ATTACH_RENDERBUFFER: u16 = 0x0B07;
pub const OP_FRAMEBUFFER_ATTACH_TEXTURE: u16 = 0x0B08;
pub const OP_FRAMEBUFFER_STATUS: u16 = 0x0B09;
/// `CAP_PROGRAMMABLE`. Render-to-cube-face: as `FRAMEBUFFER_ATTACH_TEXTURE`,
/// but names one face of a cube-map texture.
pub const OP_FRAMEBUFFER_ATTACH_TEXTURE_FACE: u16 = 0x0B0A;
/// `CAP_PROGRAMMABLE`. `glDrawBuffers`/`glDrawBuffersEXT`'s wire
/// equivalent: maps fragment-shader output slots to colour attachments of
/// the bound draw framebuffer.
pub const OP_DRAW_BUFFERS: u16 = 0x0B0B;
/// `CAP_PROGRAMMABLE`. `glReadBuffer`'s wire equivalent: selects which
/// colour attachment of the bound read framebuffer `READ_PIXELS`/the
/// copy-to-texture commands source from.
pub const OP_READ_BUFFER: u16 = 0x0B0C;
/// `CAP_PROGRAMMABLE`. `glRenderbufferStorageMultisample`'s wire
/// equivalent for colour storage.
pub const OP_RENDERBUFFER_STORAGE_COLOR_MULTISAMPLE: u16 = 0x0B0D;
/// `CAP_PROGRAMMABLE`. `glRenderbufferStorageMultisample`'s wire
/// equivalent for combined depth/stencil storage.
pub const OP_RENDERBUFFER_STORAGE_DEPTH_STENCIL_MULTISAMPLE: u16 = 0x0B0E;
/// `CAP_PROGRAMMABLE`. `glBlitFramebuffer`'s wire equivalent: copies
/// between the bound read and draw framebuffers, including MSAA resolve
/// as one case of it.
pub const OP_BLIT_FRAMEBUFFER: u16 = 0x0B0F;

// Programmable draw (0x0Cxx) -- `c3d-cmd-programmable-draw`,
// `CAP_PROGRAMMABLE`.
pub const OP_DRAW_ARRAYS_PROG: u16 = 0x0C00;
pub const OP_DRAW_ELEMENTS_PROG: u16 = 0x0C01;
pub const OP_DRAW_ELEMENTS_BASE_VERTEX_PROG: u16 = 0x0C02;

// Programmable queries (0x0Dxx) -- `c3d-cmd-programmable-queries`,
// `CAP_PROGRAMMABLE`.
pub const OP_SHADER_STATUS: u16 = 0x0D00;
pub const OP_PROGRAM_STATUS: u16 = 0x0D01;
pub const OP_PROGRAM_INTERFACE: u16 = 0x0D02;
/// `CAP_PROGRAMMABLE`, optional (`PROGRAM_BINARY_FORMAT` nonzero;
/// `E_BAD_OPCODE` otherwise). `glGetProgramBinary`'s wire equivalent.
pub const OP_PROGRAM_GET_BINARY: u16 = 0x0D03;

// Cross-context sharing (0x0Exx) -- `c3d-cross-context-sharing`,
// `CAP_SHARED_CONTEXTS`. Scoped to the calling context's current share
// group (`CTX_SHARE_GROUP`, a context-page register, not a ring opcode).
/// `glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0)`'s wire equivalent.
pub const OP_FENCE_SYNC_CREATE: u16 = 0x0E00;
/// `glDeleteSync`'s wire equivalent.
pub const OP_FENCE_SYNC_DESTROY: u16 = 0x0E01;
/// `glWaitSync`'s wire equivalent -- a device-side wait; see
/// `c3d-cross-context-sharing`.
pub const OP_WAIT_SYNC: u16 = 0x0E02;
/// `glGetSynciv(..., GL_SYNC_STATUS, ...)`'s wire equivalent.
pub const OP_SYNC_STATUS: u16 = 0x0E03;

// ---------------------------------------------------------------------
// Protocol errors (`c3d-errors`'s "Protocol errors" table).
// ---------------------------------------------------------------------

/// A protocol error's numeric code, exactly as latched in `ERROR_CODE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ErrorCode {
    /// `length` was `0`, or the command extends past `RING_TAIL` (or, in
    /// this decoder, past the physical ring end without a `NOP` -- see
    /// [`super::ring`]'s framing docs).
    BadLength = 1,
    /// `RING_TAIL` passed `RING_HEAD`.
    RingOverrun = 2,
    /// Unknown opcode, or an opcode of a tier the device lacks.
    BadOpcode = 3,
    /// A payload word outside its documented range, a `length`
    /// inconsistent with `count`/`format`, or a non-zero reserved field.
    BadArg = 4,
    /// A ref outside the aperture, outside reachable guest memory,
    /// misaligned, or in space `1` without `CAP_GUESTMEM`.
    BadRef = 5,
    /// A texture or surface ID of `0` or above its limit.
    BadId = 6,
    /// A draw, clear, readback or upload with no draw surface.
    NoSurface = 7,
    /// A rectangle outside its surface.
    BadRect = 8,
    /// A surface or texture format the device does not report.
    UnsupportedFormat = 9,
    /// Beyond a reported limit (texture size, unit, light, plane).
    Limit = 10,
    /// A programmable draw (`DRAW_ARRAYS_PROG`/`DRAW_ELEMENTS_PROG`) with
    /// no current program bound, `CAP_PROGRAMMABLE`.
    NoProgram = 11,
}

impl ErrorCode {
    /// Whether this error halts the context (`CTX_STATUS.HALTED`, decoding
    /// stops until `ERROR_ACK`) rather than skipping the offending command.
    /// Per `c3d-errors`'s table, only the two framing errors halt.
    pub const fn halts(self) -> bool {
        matches!(self, ErrorCode::BadLength | ErrorCode::RingOverrun)
    }
}

// ---------------------------------------------------------------------
// Surface formats (`c3d-surface-formats`). The device's own enum, distinct
// from any window-system pixel format and from GL.
// ---------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum SurfaceFormat {
    R5G6B5 = 1,
    R5G6B5Le = 2,
    R5G5B5 = 3,
    R5G5B5Le = 4,
    A8R8G8B8 = 5,
    B8G8R8A8 = 6,
    R8G8B8A8 = 7,
    R8G8B8 = 8,
    B8G8R8 = 9,
    /// Reserved: 8-bit indexed, not implemented in version 1.
    Clut8 = 32,
    /// Only legal as a `READ_PIXELS` format, and only with
    /// `CAP_PROGRAMMABLE`: 8-bit stencil value, one byte per pixel.
    Stencil = 254,
    /// Only legal as a `READ_PIXELS` format: 32-bit unsigned depth.
    Depth = 255,
}

impl SurfaceFormat {
    /// Bytes per pixel. Used to validate `SURFACE_DEFINE`'s `stride_bytes`
    /// against the row's byte length and, for an aperture-backed surface,
    /// the whole backing extent against `APERTURE_SIZE` (`c3d-cmd-
    /// surfaces`'s `stride_bytes >= the row's byte length` and the
    /// aperture-bound rule `E_BAD_REF` shares with a `Ref`).
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            SurfaceFormat::R5G6B5
            | SurfaceFormat::R5G6B5Le
            | SurfaceFormat::R5G5B5
            | SurfaceFormat::R5G5B5Le => 2,
            SurfaceFormat::A8R8G8B8 | SurfaceFormat::B8G8R8A8 | SurfaceFormat::R8G8B8A8 => 4,
            SurfaceFormat::R8G8B8 | SurfaceFormat::B8G8R8 => 3,
            // Reserved 8-bit indexed format.
            SurfaceFormat::Clut8 => 1,
            // 8-bit stencil; only legal as a READ_PIXELS format, so this
            // value never actually feeds a stride/extent check either,
            // same reasoning as Depth below.
            SurfaceFormat::Stencil => 1,
            // 32-bit unsigned depth; only legal as a READ_PIXELS format, so
            // this value never actually feeds a stride/extent check, but
            // the number is correct if it ever does.
            SurfaceFormat::Depth => 4,
        }
    }
}

impl TryFrom<u32> for SurfaceFormat {
    type Error = ();

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Ok(match value {
            1 => SurfaceFormat::R5G6B5,
            2 => SurfaceFormat::R5G6B5Le,
            3 => SurfaceFormat::R5G5B5,
            4 => SurfaceFormat::R5G5B5Le,
            5 => SurfaceFormat::A8R8G8B8,
            6 => SurfaceFormat::B8G8R8A8,
            7 => SurfaceFormat::R8G8B8A8,
            8 => SurfaceFormat::R8G8B8,
            9 => SurfaceFormat::B8G8R8,
            32 => SurfaceFormat::Clut8,
            254 => SurfaceFormat::Stencil,
            255 => SurfaceFormat::Depth,
            _ => return Err(()),
        })
    }
}

// ---------------------------------------------------------------------
// Texture formats (`c3d-texture-formats`).
// ---------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum TextureFormat {
    Rgba8 = 0,
    Rgb8 = 1,
    Rgb565 = 2,
    Rgba4444 = 3,
    Rgba5551 = 4,
    L8 = 5,
    La8 = 6,
    A8 = 7,
    /// Intensity; sampled as indices into the bound palette when one is
    /// bound with `TEX_PALETTE`.
    I8 = 8,
    /// Not an image format: `TEXFMT_SUPPORTED` bit 9 reports whether
    /// `TEX_PALETTE` is implemented.
    I8Indexed = 9,
    /// Not an image format: `TEXFMT_SUPPORTED` bit 10 reports whether
    /// `TEX_GENERATE_MIPS` is implemented.
    MipgenSupported = 10,
    /// Optional (`TEXFMT_SUPPORTED` bit 11, G8): the native pixel order
    /// of the RTG screens this device's guest hosts are commonly paired
    /// with, same layout `SURFFMT_SUPPORTED`'s own `B8G8R8A8` already
    /// names for surfaces.
    Bgra8 = 11,
    /// Optional (`TEXFMT_SUPPORTED` bit 12, G8, `GL_OES_depth_texture`):
    /// 32-bit unsigned depth, `0` = near, `0xFFFF_FFFF` = far -- the
    /// identical layout `READ_PIXELS`'s own `DEPTH` destination format
    /// already uses. Reuses the existing combined depth/stencil storage
    /// shape (`RENDERBUFFER_STORAGE_DEPTH_STENCIL`) rather than a second
    /// depth-only kind; attachable only at `DEPTH_STENCIL_ATTACHMENT`,
    /// never a colour point, never a cube-map face. `TEX_COPY_IMAGE`/
    /// `TEX_PALETTE`/`TEX_GENERATE_MIPS` all refuse it with `E_BAD_ARG`.
    Depth = 12,
    /// Optional (`TEXFMT_SUPPORTED` bit 13, G8, `GL_OES_texture_float`):
    /// 4x`f32` `R G B A`, IEEE-754 single precision, big-endian per
    /// component. Never a **colour** `FRAMEBUFFER_ATTACH_TEXTURE` target
    /// (c3d.md's "Float and half-float textures"); `TEX_COPY_IMAGE`/
    /// `TEX_COPY_SUBIMAGE`/`TEX_PALETTE` refuse it with `E_BAD_ARG`, but
    /// `TEX_GENERATE_MIPS` does not. A device may sample it nearest-only
    /// regardless of the bound filter.
    Rgba32F = 13,
    /// Optional (bit 14): 3x`f32` `R G B`, same rules as [`Self::Rgba32F`].
    Rgb32F = 14,
    /// Optional (bit 15): 2x`f32` `L A`, same rules as [`Self::Rgba32F`].
    La32F = 15,
    /// Optional (bit 16): 1x`f32` luminance, same rules as [`Self::Rgba32F`].
    L32F = 16,
    /// Optional (bit 17): 1x`f32` alpha, same rules as [`Self::Rgba32F`].
    A32F = 17,
    /// Optional (`TEXFMT_SUPPORTED` bit 18, G8,
    /// `GL_OES_texture_half_float`): 4x`f16` `R G B A`, IEEE-754 half
    /// precision, big-endian per component. The one float format a
    /// device may accept at a **colour** `FRAMEBUFFER_ATTACH_TEXTURE`
    /// point (`GL_EXT_color_buffer_half_float`); `TEX_COPY_IMAGE`/
    /// `TEX_COPY_SUBIMAGE`/`TEX_PALETTE` still refuse it with
    /// `E_BAD_ARG`. Sampled with whatever filter is bound, unlike the
    /// 32-bit formats.
    Rgba16F = 18,
    /// Optional (bit 19): 3x`f16` `R G B`. Never colour-renderable,
    /// unlike [`Self::Rgba16F`]; otherwise same rules.
    Rgb16F = 19,
    /// Optional (bit 20): 2x`f16` `L A`. Never colour-renderable.
    La16F = 20,
    /// Optional (bit 21): 1x`f16` luminance. Never colour-renderable.
    L16F = 21,
    /// Optional (bit 22): 1x`f16` alpha. Never colour-renderable.
    A16F = 22,
    /// Optional (`TEXFMT_SUPPORTED` bit 23, G9, `S3TC`/`DXT1`): 4x4
    /// texel blocks, 8 bytes/block, kept GPU-natively compressed and
    /// sampled directly by the TMU -- unlike `ETC1` (G9's other half,
    /// decoded guest-side, no wire format of its own at all), this
    /// genuinely needs a real device-side compressed-format storage
    /// kind, the reason this half of G9 was the expensive one.
    /// `GL_COMPRESSED_RGB_S3TC_DXT1_EXT` and `GL_COMPRESSED_RGBA_
    /// S3TC_DXT1_EXT` are the identical wire bytes. Never colour-
    /// renderable, never a `TEX_GENERATE_MIPS`/`TEX_COPY_IMAGE`/
    /// `TEX_COPY_SUBIMAGE`/`TEX_PALETTE` target, never a cube-map face.
    Bc1 = 23,
    /// Optional (bit 24, `S3TC`/`DXT3`): 4x4 blocks, 16 bytes/block (64
    /// bits uncompressed alpha, then 64 bits compressed colour). Same
    /// restrictions as [`Self::Bc1`].
    Bc2 = 24,
    /// Optional (bit 25, `S3TC`/`DXT5`): 4x4 blocks, 16 bytes/block (64
    /// bits compressed alpha, then 64 bits compressed colour). Same
    /// restrictions as [`Self::Bc1`].
    Bc3 = 25,
    /// Optional (`TEXFMT_SUPPORTED` bit 26, `GL_OES_packed_depth_stencil`'s
    /// texture half): 24-bit unsigned depth in the high three bytes, then
    /// an 8-bit stencil value in the low byte, as one big-endian 32-bit
    /// word -- `GL_UNSIGNED_INT_24_8_OES`'s own packing, so a guest passes
    /// a client buffer through unconverted. Depth is `0` = near,
    /// `0xFF_FFFF` = far, and deliberately NOT [`Self::Depth`]'s 32-bit
    /// layout. Follows `Depth`'s rules in every respect except one: both
    /// aspects are live, so the stencil test runs against the texture's
    /// stencil when it is attached at `DEPTH_STENCIL_ATTACHMENT`.
    /// Software-only like [`Self::Depth`], NOT adapter-gated like the
    /// compressed formats: every host has a combined depth/stencil format
    /// to back it (`Depth24PlusStencil8` is core in wgpu, the 32-bit float
    /// variant merely optional), so a stencil aspect always exists. Depth
    /// precision is therefore the device's own -- 24 bits on the narrower
    /// format.
    DepthStencil = 26,
}

impl TryFrom<u32> for TextureFormat {
    type Error = ();

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Ok(match value {
            0 => TextureFormat::Rgba8,
            1 => TextureFormat::Rgb8,
            2 => TextureFormat::Rgb565,
            3 => TextureFormat::Rgba4444,
            4 => TextureFormat::Rgba5551,
            5 => TextureFormat::L8,
            6 => TextureFormat::La8,
            7 => TextureFormat::A8,
            8 => TextureFormat::I8,
            9 => TextureFormat::I8Indexed,
            11 => TextureFormat::Bgra8,
            12 => TextureFormat::Depth,
            13 => TextureFormat::Rgba32F,
            14 => TextureFormat::Rgb32F,
            15 => TextureFormat::La32F,
            16 => TextureFormat::L32F,
            17 => TextureFormat::A32F,
            18 => TextureFormat::Rgba16F,
            19 => TextureFormat::Rgb16F,
            20 => TextureFormat::La16F,
            21 => TextureFormat::L16F,
            22 => TextureFormat::A16F,
            23 => TextureFormat::Bc1,
            24 => TextureFormat::Bc2,
            25 => TextureFormat::Bc3,
            26 => TextureFormat::DepthStencil,
            _ => return Err(()),
        })
    }
}

// ---------------------------------------------------------------------
// References (`c3d-refs`).
// ---------------------------------------------------------------------

/// Which address space a [`Ref`] names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefSpace {
    /// An aperture offset (space `0`).
    Aperture,
    /// A guest address (space `1`); requires `CAP_GUESTMEM`.
    Guest,
}

/// A decoded two-word reference: `word A` (address) and `word B`
/// (`space[31] | length[30:0]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ref {
    pub address: u32,
    pub space: RefSpace,
    pub length: u32,
}

impl Ref {
    /// Decodes a ref from its two wire words, exactly as `c3d-refs` lays
    /// them out. This performs no validation -- see [`super::ring`] for
    /// the aperture-bound, reachability and alignment checks that turn an
    /// invalid ref into `E_BAD_REF`.
    pub const fn decode(word_a: u32, word_b: u32) -> Ref {
        let space = if word_b & 0x8000_0000 != 0 {
            RefSpace::Guest
        } else {
            RefSpace::Aperture
        };
        Ref {
            address: word_a,
            space,
            length: word_b & 0x7FFF_FFFF,
        }
    }
}

// ---------------------------------------------------------------------
// Vertex format (`c3d-cmd-draw`'s "Vertex format" table).
// ---------------------------------------------------------------------

/// A draw command's `format` word: which optional vertex components are
/// present, in the spec's fixed order, plus the 2-bit `POS_COUNT` field.
/// Bits 10 (`TEXCOORD_STQ`) and 11-31 are reserved and must be zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexFormat(pub u32);

impl VertexFormat {
    pub const COLOR: u32 = 1 << 0;
    pub const NORMAL: u32 = 1 << 1;
    pub const TEXCOORD0: u32 = 1 << 2;
    pub const TEXCOORD1: u32 = 1 << 3;
    pub const TEXCOORD2: u32 = 1 << 4;
    pub const TEXCOORD3: u32 = 1 << 5;
    pub const FOGCOORD: u32 = 1 << 6;
    pub const COLOR_PACKED: u32 = 1 << 7;
    pub const POS_COUNT_SHIFT: u32 = 8;
    pub const POS_COUNT_MASK: u32 = 0b11 << Self::POS_COUNT_SHIFT;
    /// Reserved: an explicit projective `q` per texcoord. Not in version 1
    /// -- a non-zero bit here is `E_BAD_ARG` like any other reserved field.
    pub const TEXCOORD_STQ: u32 = 1 << 10;
    /// Bits 10-31: `TEXCOORD_STQ` plus the fully reserved tail.
    const RESERVED_MASK: u32 = !0u32 << 10;

    /// Every optional per-vertex component bit that adds a fixed number of
    /// words, in format-table order. `COLOR` and `COLOR_PACKED` are
    /// mutually exclusive (checked separately) rather than both appearing
    /// here. `pub(crate)` (not private) so `render.rs`'s `DRAW_ARRAYS*`/
    /// `DRAW_ELEMENTS*` array-descriptor walk can share this exact order
    /// with `vertex_words`/`descriptor_count` rather than duplicating it
    /// and risking the two falling out of sync.
    pub(crate) const OPTIONAL_BITS: [u32; 8] = [
        Self::COLOR,
        Self::NORMAL,
        Self::TEXCOORD0,
        Self::TEXCOORD1,
        Self::TEXCOORD2,
        Self::TEXCOORD3,
        Self::FOGCOORD,
        Self::COLOR_PACKED,
    ];

    pub const fn has(self, bit: u32) -> bool {
        self.0 & bit != 0
    }

    /// The raw 2-bit `POS_COUNT` field (bits 9:8), before validating it's
    /// one of the three defined values.
    pub const fn pos_count_field(self) -> u32 {
        (self.0 & Self::POS_COUNT_MASK) >> Self::POS_COUNT_SHIFT
    }

    pub const fn reserved_bits_set(self) -> bool {
        self.0 & Self::RESERVED_MASK != 0
    }

    /// `POS`'s word count per `POS_COUNT`: `4`/`3`/`2`. `None` for the
    /// reserved field value `3`.
    pub const fn pos_words(self) -> Option<u32> {
        match self.pos_count_field() {
            0 => Some(4),
            1 => Some(3),
            2 => Some(2),
            _ => None,
        }
    }

    /// Structural well-formedness shared by every draw shape: no reserved
    /// bit set, `POS_COUNT` not the reserved value, and `COLOR`/
    /// `COLOR_PACKED` not both set.
    const fn is_well_formed(self) -> bool {
        !self.reserved_bits_set()
            && self.pos_count_field() != 0b11
            && !(self.has(Self::COLOR) && self.has(Self::COLOR_PACKED))
    }

    /// Total `f32`/`u32` words per vertex for `DRAW_INLINE`/
    /// `DRAW_INLINE_WIN`. `None` if the format is structurally invalid.
    pub const fn vertex_words(self) -> Option<u32> {
        if !self.is_well_formed() {
            return None;
        }
        // `pos_words` cannot be `None` here: `is_well_formed` already
        // excluded the reserved `POS_COUNT` value.
        let mut words = match self.pos_words() {
            Some(w) => w,
            None => return None,
        };
        let mut i = 0;
        while i < Self::OPTIONAL_BITS.len() {
            let bit = Self::OPTIONAL_BITS[i];
            let contribution = match bit {
                Self::COLOR => 4,
                Self::NORMAL => 3,
                Self::TEXCOORD0 | Self::TEXCOORD1 | Self::TEXCOORD2 | Self::TEXCOORD3 => 2,
                Self::FOGCOORD => 1,
                Self::COLOR_PACKED => 1,
                _ => 0,
            };
            if self.has(bit) {
                words += contribution;
            }
            i += 1;
        }
        Some(words)
    }

    /// Number of array descriptors for `DRAW_ARRAYS*`/`DRAW_ELEMENTS*`: the
    /// position descriptor (always first) plus one per set optional-bit.
    /// `None` if the format is structurally invalid.
    pub const fn descriptor_count(self) -> Option<u32> {
        if !self.is_well_formed() {
            return None;
        }
        let mut n = 1u32;
        let mut i = 0;
        while i < Self::OPTIONAL_BITS.len() {
            if self.has(Self::OPTIONAL_BITS[i]) {
                n += 1;
            }
            i += 1;
        }
        Some(n)
    }
}

/// One array descriptor from `DRAW_ARRAYS*`/`DRAW_ELEMENTS*`: `type,
/// stride_bytes, ref`. `array_type` is a raw GL enumerant (component count
/// in bits 31:28, element type in the low bits per `c3d-cmd-draw`) passed
/// through unvalidated, same as every other GL enumerant in this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArrayDescriptor {
    pub array_type: u32,
    pub stride_bytes: u32,
    pub data: Ref,
}

/// Word count of one array descriptor (`type`, `stride_bytes`, `ref[2]`).
pub const DESCRIPTOR_WORDS: u32 = 4;

impl ArrayDescriptor {
    /// Decodes one descriptor from its 16 raw bytes, as packed
    /// `DESCRIPTOR_WORDS` (4) words apart in a `DrawArrays`/`DrawElements`
    /// command's `descriptors` slice. [`super::ring`] validates the
    /// slice's overall length against `format`'s descriptor count but
    /// leaves decoding the individual descriptors to the caller (typically
    /// [`super::state`], walking them in format-bit order); this is the
    /// shared decode step for that walk.
    pub fn decode(words: &[u8; 16]) -> ArrayDescriptor {
        let w = |i: usize| {
            u32::from_be_bytes([
                words[i * 4],
                words[i * 4 + 1],
                words[i * 4 + 2],
                words[i * 4 + 3],
            ])
        };
        ArrayDescriptor {
            array_type: w(0),
            stride_bytes: w(1),
            data: Ref::decode(w(2), w(3)),
        }
    }
}

// ---------------------------------------------------------------------
// Decoded commands (`c3d-command-stream` and every `c3dxxx` opcode group).
// ---------------------------------------------------------------------

/// One decoded command, borrowed from the ring bytes it came from. Draw
/// commands' bulk payload (vertices, array descriptors) is a borrowed byte
/// slice rather than a parsed-out `Vec`, so decoding a submission costs no
/// allocation; [`super::state`] walks that slice itself using the `format`/
/// `count` already decoded alongside it.
///
/// There is one variant per opcode (matching the spec's per-opcode payload
/// tables exactly) grouped by the spec's own section order, rather than one
/// variant per group: the payload shapes differ enough opcode to opcode
/// (fixed scalars here, a matrix there, a ref, a variable-length tail) that
/// a per-group wrapper would just push the same match back a level without
/// saving any code.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Command<'a> {
    // Control (0x00xx).
    /// Padding or an ignored command; `length` may be anything >= 1.
    Nop,
    Fence {
        id: u32,
    },
    Flush,
    Finish,
    CtxResetState,
    /// `CALL`: replay the linear command buffer at `data` in place. See
    /// [`OP_CALL`] and [`super::dispatch`]'s nested-decode handling.
    Call {
        data: Ref,
    },

    // Surfaces (0x01xx).
    SurfaceDefine {
        id: u32,
        width: u32,
        height: u32,
        stride_bytes: u32,
        format: u32,
        flags: u32,
        address: u32,
    },
    SurfaceDestroy {
        id: u32,
    },
    SetDrawSurface {
        id: u32,
    },
    SurfaceUpload {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    },
    SurfaceReadback {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    },
    Clear {
        mask: u32,
    },

    // Raster state (0x02xx).
    Enable {
        cap: u32,
    },
    Disable {
        cap: u32,
    },
    BlendFunc {
        sfactor: u32,
        dfactor: u32,
    },
    DepthFunc {
        func: u32,
    },
    DepthMask {
        flag: u32,
    },
    DepthRange {
        near: f32,
        far: f32,
    },
    AlphaFunc {
        func: u32,
        reference: f32,
    },
    CullFace {
        mode: u32,
    },
    FrontFace {
        mode: u32,
    },
    ShadeModel {
        mode: u32,
    },
    ColorMask {
        r: u32,
        g: u32,
        b: u32,
        a: u32,
    },
    Scissor {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    },
    Viewport {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    },
    PolygonOffset {
        factor: f32,
        units: f32,
    },
    ClearColor {
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    },
    ClearDepth {
        depth: f32,
    },
    FogMode {
        mode: u32,
    },
    FogParams {
        density: f32,
        start: f32,
        end: f32,
    },
    FogColor {
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    },
    Hint {
        target: u32,
        mode: u32,
    },
    LineWidth {
        width: f32,
    },
    PointSize {
        size: f32,
    },
    PolygonMode {
        face: u32,
        mode: u32,
    },
    BlendEquation {
        mode: u32,
    },
    BlendFuncSeparate {
        src_rgb: u32,
        dst_rgb: u32,
        src_a: u32,
        dst_a: u32,
    },
    /// `STENCIL_FUNC`, `CAP_PROGRAMMABLE`.
    StencilFunc {
        func: u32,
        reference: u32,
        mask: u32,
    },
    /// `STENCIL_OP`, `CAP_PROGRAMMABLE`.
    StencilOp {
        fail: u32,
        zfail: u32,
        zpass: u32,
    },
    /// `STENCIL_MASK`, `CAP_PROGRAMMABLE`.
    StencilMask {
        mask: u32,
    },
    /// `CLEAR_STENCIL`, `CAP_PROGRAMMABLE`.
    ClearStencil {
        value: u32,
    },
    /// `BLEND_COLOR`, baseline (same tier as `BLEND_FUNC`).
    BlendColor {
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    },
    /// `BLEND_EQUATION_SEPARATE`, baseline.
    BlendEquationSeparate {
        mode_rgb: u32,
        mode_a: u32,
    },
    /// `STENCIL_FUNC_SEPARATE`, `CAP_PROGRAMMABLE`. `face` is
    /// `FRONT`/`BACK`/`FRONT_AND_BACK`.
    StencilFuncSeparate {
        face: u32,
        func: u32,
        reference: u32,
        mask: u32,
    },
    /// `STENCIL_MASK_SEPARATE`, `CAP_PROGRAMMABLE`.
    StencilMaskSeparate {
        face: u32,
        mask: u32,
    },
    /// `STENCIL_OP_SEPARATE`, `CAP_PROGRAMMABLE`.
    StencilOpSeparate {
        face: u32,
        fail: u32,
        zfail: u32,
        zpass: u32,
    },
    /// `CLIP_CONTROL` (G10), `CAP_PROGRAMMABLE`. `depth_mode` is the raw
    /// GL enum, `GL_NEGATIVE_ONE_TO_ONE_EXT` (default) or
    /// `GL_ZERO_TO_ONE_EXT`.
    ClipControl {
        depth_mode: u32,
    },

    // Matrix (0x03xx) -- CAP_TRANSFORM.
    MatrixMode {
        mode: u32,
    },
    LoadMatrix {
        m: [f32; 16],
    },
    LoadIdentity,
    MultMatrix {
        m: [f32; 16],
    },
    PushMatrix,
    PopMatrix,
    Translate {
        x: f32,
        y: f32,
        z: f32,
    },
    Rotate {
        angle_deg: f32,
        x: f32,
        y: f32,
        z: f32,
    },
    Scale {
        x: f32,
        y: f32,
        z: f32,
    },
    Frustum {
        l: f32,
        r: f32,
        b: f32,
        t: f32,
        n: f32,
        f: f32,
    },
    Ortho {
        l: f32,
        r: f32,
        b: f32,
        t: f32,
        n: f32,
        f: f32,
    },

    // Lighting, clipping and texgen (0x04xx) -- CAP_TRANSFORM.
    Light {
        light: u32,
        pname: u32,
        v: [f32; 4],
    },
    LightModel {
        pname: u32,
        v: [f32; 4],
    },
    Material {
        face: u32,
        pname: u32,
        v: [f32; 4],
    },
    ColorMaterial {
        face: u32,
        mode: u32,
    },
    ClipPlane {
        plane: u32,
        eq: [f32; 4],
    },
    TexGen {
        unit: u32,
        coord: u32,
        mode: u32,
    },
    TexGenPlane {
        unit: u32,
        coord: u32,
        plane: u32,
        eq: [f32; 4],
    },

    // Textures (0x05xx).
    TexCreate {
        id: u32,
    },
    TexDestroy {
        id: u32,
    },
    TexBind {
        unit: u32,
        id: u32,
    },
    TexImage {
        id: u32,
        level: u32,
        format: u32,
        width: u32,
        height: u32,
        row_bytes: u32,
        data: Ref,
    },
    TexSubImage {
        id: u32,
        level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: u32,
        row_bytes: u32,
        data: Ref,
    },
    TexParam {
        id: u32,
        pname: u32,
        value: u32,
    },
    TexEnv {
        unit: u32,
        pname: u32,
        value: u32,
    },
    TexEnvColor {
        unit: u32,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    },
    ActiveUnit {
        unit: u32,
    },
    TexPalette {
        id: u32,
        entries: u32,
        data: Ref,
    },
    TexCopyImage {
        id: u32,
        level: u32,
        format: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    TexCopySubImage {
        id: u32,
        level: u32,
        xoff: u32,
        yoff: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    /// `TEX_GENERATE_MIPS`, `TEXFMT_SUPPORTED` bit 10.
    TexGenerateMips {
        id: u32,
    },
    /// `TEX_CREATE_CUBE`, `CAP_PROGRAMMABLE`.
    TexCreateCube {
        id: u32,
    },
    /// `TEX_IMAGE_FACE`, `CAP_PROGRAMMABLE`. `face` is `0..5`
    /// (`+X, -X, +Y, -Y, +Z, -Z`).
    TexImageFace {
        id: u32,
        face: u32,
        level: u32,
        format: u32,
        width: u32,
        height: u32,
        row_bytes: u32,
        data: Ref,
    },
    /// `TEX_SUBIMAGE_FACE`, `CAP_PROGRAMMABLE`.
    TexSubImageFace {
        id: u32,
        face: u32,
        level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        format: u32,
        row_bytes: u32,
        data: Ref,
    },
    /// `TEX_COPY_IMAGE_FACE`, `CAP_PROGRAMMABLE`.
    TexCopyImageFace {
        id: u32,
        face: u32,
        level: u32,
        format: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    /// `TEX_COPY_SUBIMAGE_FACE`, `CAP_PROGRAMMABLE`.
    TexCopySubImageFace {
        id: u32,
        face: u32,
        level: u32,
        xoff: u32,
        yoff: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    /// `TEX_PARAMF` -- baseline, no capability bit. As `TexParam`, but
    /// `value` is `f32`: `GL_TEXTURE_LOD_BIAS`/`GL_TEXTURE_MAX_ANISOTROPY_EXT`
    /// have no sensible `u32` encoding. See `c3d-cmd-textures`.
    TexParamF {
        id: u32,
        pname: u32,
        value: f32,
    },

    // Current vertex state (0x06xx).
    CurrentColor {
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    },
    CurrentNormal {
        x: f32,
        y: f32,
        z: f32,
    },
    CurrentTexCoord {
        unit: u32,
        s: f32,
        t: f32,
    },
    CurrentFogCoord {
        f: f32,
    },

    // Draw (0x07xx). `vertices`/`descriptors` are the command's raw
    // payload bytes after the fixed header, big-endian words, sized
    // exactly by `format`/`count` (for arrays/elements, index/array
    // descriptors only -- `arrays` in each case).
    DrawInline {
        prim: u32,
        format: VertexFormat,
        count: u32,
        vertices: &'a [u8],
    },
    DrawInlineWin {
        prim: u32,
        format: VertexFormat,
        count: u32,
        vertices: &'a [u8],
    },
    DrawArrays {
        prim: u32,
        format: VertexFormat,
        count: u32,
        descriptors: &'a [u8],
    },
    DrawArraysWin {
        prim: u32,
        format: VertexFormat,
        count: u32,
        descriptors: &'a [u8],
    },
    DrawElements {
        prim: u32,
        format: VertexFormat,
        count: u32,
        index_type: u32,
        min_index: u32,
        max_index: u32,
        index_ref: Ref,
        descriptors: &'a [u8],
    },
    DrawElementsWin {
        prim: u32,
        format: VertexFormat,
        count: u32,
        index_type: u32,
        min_index: u32,
        max_index: u32,
        index_ref: Ref,
        descriptors: &'a [u8],
    },

    // Queries (0x08xx).
    Query {
        what: u32,
        dest: Ref,
    },
    ReadPixels {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        format: u32,
        row_bytes: u32,
        flags: u32,
        dest: Ref,
    },

    // Shaders and programs (0x09xx), `CAP_PROGRAMMABLE`. `kind` is the raw
    // `VERTEX_SHADER`/`FRAGMENT_SHADER` enumerant -- decoding it into
    // `state::ShaderKind` is `state`'s job (a bad value is a GL error, not
    // a wire-layer concern; see this module's doc comment).
    ShaderCreate {
        id: u32,
        kind: u32,
    },
    ShaderDestroy {
        id: u32,
    },
    ShaderSource {
        id: u32,
        source: Ref,
    },
    ShaderCompile {
        id: u32,
    },
    ProgramCreate {
        id: u32,
    },
    ProgramDestroy {
        id: u32,
    },
    ProgramAttach {
        program: u32,
        shader: u32,
    },
    ProgramDetach {
        program: u32,
        shader: u32,
    },
    ProgramBindAttribLocation {
        program: u32,
        index: u32,
        name: Ref,
    },
    ProgramLink {
        program: u32,
    },
    ProgramValidate {
        program: u32,
    },
    UseProgram {
        program: u32,
    },
    /// `PROGRAM_BINARY`. `format` is the guest's claimed format id,
    /// unvalidated here -- comparing it against the device's own
    /// `PROGRAM_BINARY_FORMAT` is render.rs's job (a format mismatch is a
    /// link failure, not a protocol error; see this module's doc comment
    /// on the `from_gl`/protocol-error split).
    ProgramBinary {
        program: u32,
        format: u32,
        data: Ref,
    },
    /// `UNIFORM`. `values` is the raw wire bytes (big-endian words) for
    /// `count` repetitions of `type_`'s component layout -- interpreted
    /// per-component as `f32` or `i32` downstream, where `type_` (an
    /// unvalidated raw enumerant here, like any other) says which.
    Uniform {
        program: u32,
        location: u32,
        type_: u32,
        count: u32,
        values: &'a [u8],
    },
    UniformSampler {
        program: u32,
        location: u32,
        unit: u32,
    },

    // Buffers and vertex attributes (0x0Axx), `CAP_PROGRAMMABLE`. `type_`,
    // like other raw GL enumerants, is validated by `state`, not here.
    BufferCreate {
        id: u32,
    },
    BufferDestroy {
        id: u32,
    },
    BufferData {
        id: u32,
        size: u32,
        usage: u32,
        data: Ref,
    },
    BufferSubData {
        id: u32,
        offset: u32,
        size: u32,
        data: Ref,
    },
    VertexAttribEnable {
        index: u32,
        flag: u32,
    },
    VertexAttribPointer {
        index: u32,
        size: u32,
        type_: u32,
        normalized: u32,
        stride_bytes: u32,
        offset: u32,
        buffer: u32,
    },
    VertexAttribConstant {
        index: u32,
        x: f32,
        y: f32,
        z: f32,
        w: f32,
    },

    // Framebuffers and renderbuffers (0x0Bxx), `CAP_PROGRAMMABLE`. `target`/
    // `attachment` are raw GL enumerants, validated downstream like any
    // other (see this module's doc comment).
    FramebufferCreate {
        id: u32,
    },
    FramebufferDestroy {
        id: u32,
    },
    BindFramebuffer {
        target: u32,
        id: u32,
    },
    RenderbufferCreate {
        id: u32,
    },
    RenderbufferDestroy {
        id: u32,
    },
    RenderbufferStorageColor {
        id: u32,
        width: u32,
        height: u32,
        format: u32,
    },
    RenderbufferStorageDepthStencil {
        id: u32,
        width: u32,
        height: u32,
    },
    FramebufferAttachRenderbuffer {
        target: u32,
        attachment: u32,
        renderbuffer: u32,
    },
    FramebufferAttachTexture {
        target: u32,
        attachment: u32,
        texture: u32,
        level: u32,
    },
    FramebufferStatus {
        target: u32,
        dest: Ref,
    },
    /// `FRAMEBUFFER_ATTACH_TEXTURE_FACE`, `CAP_PROGRAMMABLE`: render-to-
    /// cube-face.
    FramebufferAttachTextureFace {
        target: u32,
        attachment: u32,
        texture: u32,
        face: u32,
        level: u32,
    },
    /// `DRAW_BUFFERS`. `bufs` is the raw wire bytes (big-endian words) for
    /// `count` colour-attachment selections, one per fragment-shader
    /// output slot -- each `GL_NONE` or `GL_COLOR_ATTACHMENT0 + k`,
    /// interpreted downstream (`state::State::draw_buffers`), like
    /// `UNIFORM`'s `values`.
    DrawBuffers {
        count: u32,
        bufs: &'a [u8],
    },
    /// `READ_BUFFER`.
    ReadBuffer {
        buf: u32,
    },
    /// `RENDERBUFFER_STORAGE_COLOR_MULTISAMPLE`.
    RenderbufferStorageColorMultisample {
        id: u32,
        width: u32,
        height: u32,
        format: u32,
        samples: u32,
    },
    /// `RENDERBUFFER_STORAGE_DEPTH_STENCIL_MULTISAMPLE`.
    RenderbufferStorageDepthStencilMultisample {
        id: u32,
        width: u32,
        height: u32,
        samples: u32,
    },
    /// `BLIT_FRAMEBUFFER`. Copies between the bound read and draw
    /// framebuffers; no framebuffer `id`s in the payload.
    BlitFramebuffer {
        src_x0: u32,
        src_y0: u32,
        src_x1: u32,
        src_y1: u32,
        dst_x0: u32,
        dst_y0: u32,
        dst_x1: u32,
        dst_y1: u32,
        mask: u32,
        filter: u32,
    },

    // Programmable draw (0x0Cxx), `CAP_PROGRAMMABLE`. `prim`/`index_type`
    // are raw GL enumerants, validated downstream like any other (see
    // this module's doc comment).
    DrawArraysProg {
        prim: u32,
        first: u32,
        count: u32,
    },
    DrawElementsProg {
        prim: u32,
        count: u32,
        index_type: u32,
        /// `DRAW_ELEMENTS_BASE_VERTEX_PROG` (`0x0C02`)'s offset, added to
        /// every index before the attribute slots are read. Always `0`
        /// for plain `DRAW_ELEMENTS_PROG` (`0x0C01`), whose payload has
        /// no such word -- one `Command` variant serves both opcodes so
        /// there is a single dispatch arm and a single render path, and
        /// so `0x0C01` provably stays byte-identical on the wire.
        /// Signed: GL's own `basevertex` is a `GLint` and may be
        /// negative.
        base_vertex: i32,
        index_ref: Ref,
    },

    // Programmable queries (0x0Dxx), `CAP_PROGRAMMABLE`.
    ShaderStatus {
        shader: u32,
        dest: Ref,
    },
    ProgramStatus {
        program: u32,
        dest: Ref,
    },
    ProgramInterface {
        program: u32,
        dest: Ref,
    },
    /// `PROGRAM_GET_BINARY`.
    ProgramGetBinary {
        program: u32,
        dest: Ref,
    },
    /// `FENCE_SYNC_CREATE`. `CAP_SHARED_CONTEXTS`.
    FenceSyncCreate {
        id: u32,
    },
    /// `FENCE_SYNC_DESTROY`. `CAP_SHARED_CONTEXTS`.
    FenceSyncDestroy {
        id: u32,
    },
    /// `WAIT_SYNC`. `CAP_SHARED_CONTEXTS`. A device-side wait -- see
    /// `c3d-cross-context-sharing`; `id`'s validity (exists, in the
    /// calling context's current share group) is resolved at dispatch
    /// time, not here.
    WaitSync {
        id: u32,
    },
    /// `SYNC_STATUS`. `CAP_SHARED_CONTEXTS`.
    SyncStatus {
        id: u32,
        dest: Ref,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_magic_spells_c3d_with_a_trailing_space() {
        assert_eq!(&ID_MAGIC.to_be_bytes(), b"C3D ");
    }

    #[test]
    fn error_codes_halt_only_for_the_two_framing_errors() {
        assert!(ErrorCode::BadLength.halts());
        assert!(ErrorCode::RingOverrun.halts());
        assert!(!ErrorCode::BadOpcode.halts());
        assert!(!ErrorCode::BadArg.halts());
        assert!(!ErrorCode::BadRef.halts());
        assert!(!ErrorCode::BadId.halts());
        assert!(!ErrorCode::NoSurface.halts());
        assert!(!ErrorCode::BadRect.halts());
        assert!(!ErrorCode::UnsupportedFormat.halts());
        assert!(!ErrorCode::Limit.halts());
    }

    #[test]
    fn ref_decode_separates_space_and_length_from_word_b() {
        let r = Ref::decode(0x0010_0000, 0x8000_0100);
        assert_eq!(r.address, 0x0010_0000);
        assert_eq!(r.space, RefSpace::Guest);
        assert_eq!(r.length, 0x0000_0100);

        let r = Ref::decode(0x0010_0000, 0x0000_0100);
        assert_eq!(r.space, RefSpace::Aperture);
        assert_eq!(r.length, 0x0000_0100);
    }

    #[test]
    fn vertex_format_pos_count_selects_the_documented_word_counts() {
        assert_eq!(VertexFormat(0b00 << 8).pos_words(), Some(4));
        assert_eq!(VertexFormat(0b01 << 8).pos_words(), Some(3));
        assert_eq!(VertexFormat(0b10 << 8).pos_words(), Some(2));
        assert_eq!(VertexFormat(0b11 << 8).pos_words(), None);
    }

    #[test]
    fn vertex_format_vertex_words_sums_every_optional_component() {
        // POS_COUNT=1 (3 words) + COLOR(4) + TEXCOORD0(2) + FOGCOORD(1).
        let fmt = VertexFormat(
            (1 << VertexFormat::POS_COUNT_SHIFT)
                | VertexFormat::COLOR
                | VertexFormat::TEXCOORD0
                | VertexFormat::FOGCOORD,
        );
        assert_eq!(fmt.vertex_words(), Some(3 + 4 + 2 + 1));
    }

    #[test]
    fn vertex_format_rejects_color_and_color_packed_together() {
        let fmt = VertexFormat(VertexFormat::COLOR | VertexFormat::COLOR_PACKED);
        assert_eq!(fmt.vertex_words(), None);
        assert_eq!(fmt.descriptor_count(), None);
    }

    #[test]
    fn vertex_format_rejects_a_non_zero_reserved_bit() {
        let fmt = VertexFormat(VertexFormat::TEXCOORD_STQ);
        assert_eq!(fmt.vertex_words(), None);
        let fmt = VertexFormat(1 << 31);
        assert_eq!(fmt.vertex_words(), None);
    }

    #[test]
    fn vertex_format_descriptor_count_is_position_plus_one_per_set_bit() {
        let fmt = VertexFormat(VertexFormat::COLOR | VertexFormat::TEXCOORD0);
        assert_eq!(fmt.descriptor_count(), Some(1 + 2));
        assert_eq!(VertexFormat(0).descriptor_count(), Some(1));
    }

    #[test]
    fn surface_format_try_from_accepts_documented_values_and_rejects_gaps() {
        assert_eq!(SurfaceFormat::try_from(1), Ok(SurfaceFormat::R5G6B5));
        assert_eq!(SurfaceFormat::try_from(254), Ok(SurfaceFormat::Stencil));
        assert_eq!(SurfaceFormat::try_from(255), Ok(SurfaceFormat::Depth));
        assert!(SurfaceFormat::try_from(0).is_err());
        assert!(SurfaceFormat::try_from(10).is_err());
    }

    #[test]
    fn surface_format_bytes_per_pixel_matches_each_layout() {
        assert_eq!(SurfaceFormat::R5G6B5.bytes_per_pixel(), 2);
        assert_eq!(SurfaceFormat::R5G6B5Le.bytes_per_pixel(), 2);
        assert_eq!(SurfaceFormat::R5G5B5.bytes_per_pixel(), 2);
        assert_eq!(SurfaceFormat::R5G5B5Le.bytes_per_pixel(), 2);
        assert_eq!(SurfaceFormat::A8R8G8B8.bytes_per_pixel(), 4);
        assert_eq!(SurfaceFormat::B8G8R8A8.bytes_per_pixel(), 4);
        assert_eq!(SurfaceFormat::R8G8B8A8.bytes_per_pixel(), 4);
        assert_eq!(SurfaceFormat::R8G8B8.bytes_per_pixel(), 3);
        assert_eq!(SurfaceFormat::B8G8R8.bytes_per_pixel(), 3);
        assert_eq!(SurfaceFormat::Clut8.bytes_per_pixel(), 1);
        assert_eq!(SurfaceFormat::Stencil.bytes_per_pixel(), 1);
        assert_eq!(SurfaceFormat::Depth.bytes_per_pixel(), 4);
    }

    #[test]
    fn array_descriptor_decode_reads_type_stride_and_ref_in_order() {
        let mut bytes = [0u8; 16];
        bytes[0..4].copy_from_slice(&0x0000_1406u32.to_be_bytes()); // type: GL_FLOAT
        bytes[4..8].copy_from_slice(&12u32.to_be_bytes()); // stride_bytes
        bytes[8..12].copy_from_slice(&0x0010_0000u32.to_be_bytes()); // ref addr
        bytes[12..16].copy_from_slice(&64u32.to_be_bytes()); // ref length
        let d = ArrayDescriptor::decode(&bytes);
        assert_eq!(d.array_type, 0x0000_1406);
        assert_eq!(d.stride_bytes, 12);
        assert_eq!(d.data.space, RefSpace::Aperture);
        assert_eq!(d.data.address, 0x0010_0000);
        assert_eq!(d.data.length, 64);
    }

    #[test]
    fn texture_format_try_from_accepts_documented_values_and_rejects_gaps() {
        assert_eq!(TextureFormat::try_from(0), Ok(TextureFormat::Rgba8));
        assert_eq!(TextureFormat::try_from(9), Ok(TextureFormat::I8Indexed));
        assert!(TextureFormat::try_from(10).is_err());
    }
}
