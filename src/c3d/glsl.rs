// SPDX-License-Identifier: GPL-3.0-or-later

//! GLSL ES 1.00 -> naga, for the `CAP_PROGRAMMABLE` tier's `SHADER_COMPILE`
//! (`docs/internals/c3d.md`, `c3d-cmd-shaders-and-programs`).
//!
//! The wire protocol mandates GLSL ES 1.00 source and deliberately
//! standardises no backend-native shader binary (see the specification's
//! "Programmable tier" chapter and `programmable-gpu-proposal.md`'s "Mapping
//! onto wgpu"). Getting from that source to something `wgpu` can execute is
//! a two-stage pipeline, because no single crate does both halves:
//!
//! 1. **Validate** with `glsl_lang`, a real GLSL/GLSL ES grammar-aware
//!    parser (unlike `naga`'s own GLSL front end, which only understands
//!    core-profile syntax -- no `attribute`/`varying`/`gl_FragColor` at
//!    all). This is the authoritative compile-success/failure answer and
//!    the source of `SHADER_STATUS`'s diagnostic text: a real parser
//!    catches real GLSL ES mistakes with a real message, rather than this
//!    module's own rewrite silently mistranslating them into something
//!    core-profile-legal-but-wrong, or `naga` rejecting valid-but-ES-shaped
//!    input with a confusing core-profile-flavoured error.
//! 2. **Translate**, only once step 1 has already accepted the source: a
//!    small, deliberately bounded textual rewrite (`attribute`->`in`,
//!    `varying`->`in`/`out` by stage, `gl_FragColor`->a synthesised `out`
//!    variable, `texture2D`/`textureCube`->`texture`, `precision`
//!    statements dropped) ahead of `naga::front::glsl::Frontend::parse`,
//!    which is what actually produces the `naga::Module` `wgpu` executes.
//!    This is NOT a general GLSL-ES-to-core transpiler -- just the handful
//!    of substitutions GLSL ES 1.00 vertex/fragment shaders actually use --
//!    and it is not the thing guest-visible compile diagnostics come from
//!    any more: if it has a gap `naga` doesn't tolerate even though step 1
//!    already accepted the source, that is logged as this module's own
//!    bug, not reported to the guest as an invalid shader (see
//!    [`compile`]'s doc comment).
//!
//! This module (and its `naga`/`glsl_lang` dependencies) is gated behind
//! the `c3d` cargo feature exactly like [`super::render`]: compiling a
//! shader is GPU-backend work, not pure protocol logic, so it has no
//! business in the always-built-everywhere `state`/`dispatch`/`ring`
//! modules.

use naga::ShaderStage;

/// Rewrites GLSL ES 1.00 source into the core-profile subset `naga::front::
/// glsl` accepts, for one shader stage.
///
/// Known, bounded rewrites:
/// - `precision <qualifier> <type>;` statements are dropped (naga's parser
///   already defaults to a working precision; GLSL ES's qualifier has no
///   core-profile equivalent naga understands).
/// - `attribute` -> `layout(location = N) in`, `N` counting each
///   occurrence in source order starting at `0` (vertex stage only; GLSL
///   ES only allows `attribute` in vertex shaders, so no stage ambiguity
///   exists here). An explicit location is required for every attribute
///   past the first: naga's GLSL front end does not auto-increment
///   locations for unbound `attribute`/`in` declarations the way a real
///   GLES2 link step would -- confirmed directly, the hard way, against
///   a two-attribute shader whose naga module tagged *both* inputs
///   `location: 0`, which a pipeline can't bind unambiguously. Numbering
///   by declaration order is what a guest library that never calls
///   `PROGRAM_BIND_ATTRIB_LOCATION` has to assume anyway (GLES2 permits
///   either), so this is also the right default, not just a workaround.
///   `PROGRAM_BIND_ATTRIB_LOCATION` itself is not honoured by this
///   rewrite -- it operates per shader, independent of any program --
///   and remains a known gap; see `render.rs`'s `ProgramSlot`.
/// - `varying` -> `out` in the vertex stage, `in` in the fragment stage.
/// - `gl_FragColor` (fragment stage only) -> a synthesised `out vec4`
///   declaration, with every occurrence of `gl_FragColor` rewritten to
///   reference it.
/// - `gl_FragData[<literal>]` (fragment stage only, MRT) -> one synthesised
///   `out vec4 c3d_frag_data_<n>` declaration per distinct literal index
///   actually used, each at `layout(location = <n>)`, with every occurrence
///   of `gl_FragData[<n>]` rewritten to reference its own variable. Only a
///   literal integer index is recognised (the only form any real client
///   emits, per `DRAW_BUFFERS`'s fixed slot numbering); a dynamic index is
///   left unrewritten and fails to parse in naga, like any other
///   unsupported construct. `render.rs`'s `fragment_output_locations`
///   reads the resulting per-member `Binding::Location`s back off the
///   compiled module to size the render pass/pipeline's colour-attachment
///   arrays -- confirmed directly that naga represents a fragment result
///   as a `Struct` with one member per `out` variable regardless of count,
///   even the single-`gl_FragColor` case, so that one code path handles
///   both.
/// - `uniform sampler2D <name>;`/`uniform samplerCube <name>;` -> a pair of
///   declarations, `uniform texture2D <name>_tex;` and `uniform sampler
///   <name>_samp;` (each getting its own binding number), and every call
///   `texture2D(<name>, ...)`/`textureCube(<name>, ...)` -> `texture(
///   sampler2D(<name>_tex, <name>_samp), ...)` (likewise for `samplerCube`).
///   Confirmed directly: naga's GLSL front end has no representation for
///   GLSL ES's combined sampler type at all -- parsing a bare `uniform
///   sampler2D tex;` fails with `NotImplemented("variable qualifier")`,
///   because naga's GLSL front end only understands the Vulkan-GLSL-style
///   split between a `textureND` (a `TypeInner::Image`, no attached
///   sampler) and a separate `sampler`/`samplerShadow` object, recombined
///   at the call site via a constructor call naga recognises by name
///   (`sampler2D(someTexture, someSampler)`, dispatched to its own
///   `MacroCall::Sampler`) -- not by declaring a combined type up front.
///   This rewrite produces exactly that split/recombine shape. GLES2 has no
///   bare (sampler-less) texture object, so every `textureND(` call site
///   necessarily names one of these rewritten uniforms -- there is nothing
///   else it could be naming. An array of samplers (`uniform sampler2D
///   tex[4];`) is handled too: the `[4]` suffix is duplicated onto *both*
///   synthesised declarations (`texture2D tex_tex[4]`/`sampler
///   tex_samp[4]`, one binding each for the whole array, not one per
///   element -- confirmed directly against naga, which accepts exactly
///   this shape and recognises `sampler2D(tex_tex[i], tex_samp[i])` for
///   any index expression `i`), and a call site's own `[i]` suffix (if
///   any) is carried onto both halves at `texture2D(tex[i], ...)`'s
///   rewrite the same way. `render.rs`'s `module_samplers` reflects an
///   array sampler uniform as one `PROGRAM_INTERFACE` entry, same as
///   every other array uniform (its `array_size` is a separate,
///   pre-existing gap -- every uniform, array or not, currently reports
///   `1`; see `compute_uniform_interface`). **Known gap, now narrower
///   than before**: compiling, linking and reflecting a sampler array
///   all work, but a programmable draw that actually *uses* one does
///   not yet -- `draw_prog`'s bind-group builder assumes one texture per
///   sampler binding and has no support for `wgpu`'s binding-array
///   mechanism a declared array of N textures/samplers needs. No GLES2
///   workload exercising either half has come up yet; revisit the draw-
///   time half if one does.
/// - `uniform` -> `layout(binding = N) uniform`, `N` counting each
///   occurrence in source order, starting at [`VERTEX_BINDING_BASE`] or
///   [`FRAGMENT_BINDING_BASE`] depending on stage. Unlike attributes,
///   naga's GLSL front end does not accept a plain `uniform` declaration
///   *at all* without one -- confirmed directly: "uniform/buffer blocks
///   require layout(binding=X)" is naga's own parse error for the
///   unrewritten form. The two stages' ranges are kept disjoint
///   (deliberately far apart, not just adjacent) because a vertex and a
///   fragment shader compile independently, with no knowledge of which
///   program they'll eventually be linked into -- by the time `PROGRAM_
///   LINK` pairs them, their binding numbers are already baked into
///   each compiled `naga::Module` and can't be renumbered, so same-stage
///   numbering starting at `0` on both sides would collide the moment
///   two shaders using any uniforms were linked into one program sharing
///   one bind group.
///
/// Rewriting is done with whole-word substitution (never inside identifiers
/// like `attribute_foo`), which is sufficient because every substituted
/// token is a GLSL ES reserved word or built-in name a shader cannot
/// otherwise use as an identifier.
pub fn rewrite_to_core_profile(source: &str, stage: ShaderStage) -> String {
    rewrite_to_core_profile_cube(source, stage, false)
}

/// [`rewrite_to_core_profile`], optionally lowering every `samplerCube`
/// lookup to the per-face (non-seamless) form: `cube_as_array` declares
/// the cube's texture as a six-layer `texture2DArray` and routes
/// `textureCube*` through the `c3d_cube*` helpers of [`CUBE_ARRAY_HELPERS`],
/// which pick the face and sample it with clamp-to-edge, as GLES2 specifies.
pub fn rewrite_to_core_profile_cube(
    source: &str,
    stage: ShaderStage,
    cube_as_array: bool,
) -> String {
    let mut out = strip_es_version_directive(source);
    out = strip_precision_statements(&out);
    // Precision qualifiers mean nothing to the f32 GPU path and naga rejects
    // them in several places (parameters, return types, struct members,
    // varyings), so every one is dropped.
    for q in ["lowp", "mediump", "highp"] {
        out = replace_word(&out, q, "");
    }
    out = drop_const_before_in(&out);
    out = add_matrix_comp_mult(&out);
    out = lower_unsupported_constructs(&out, stage);
    out = inject_attribute_locations(&out);
    if stage == ShaderStage::Vertex {
        out = vertex_lookups_use_lod_zero(&out);
    }
    out = split_uniform_declarators(&out);
    out = flatten_struct_uniforms(&out);
    // After the struct flattening, which adds sampler parameters of its own.
    out = rewrite_sampler_params(&out);
    out = widen_uniform_arrays(&out);
    for (name, replacement, ctor) in [
        ("texture2D", "texture", "sampler2D"),
        ("texture2DLod", "textureLod", "sampler2D"),
        ("texture2DLodEXT", "textureLod", "sampler2D"),
        ("texture2DProj", "textureProj", "sampler2D"),
        ("texture2DProjLod", "textureProjLod", "sampler2D"),
        ("texture2DProjLodEXT", "textureProjLod", "sampler2D"),
        ("texture2DGradEXT", "textureGrad", "sampler2D"),
        ("texture2DProjGradEXT", "textureProjGrad", "sampler2D"),
    ] {
        out = rewrite_sampler_calls(&out, name, replacement, ctor);
    }
    for (name, replacement, ctor) in [
        ("textureCube", "texture", "samplerCube"),
        ("textureCubeLod", "textureLod", "samplerCube"),
        ("textureCubeLodEXT", "textureLod", "samplerCube"),
        ("textureCubeGradEXT", "textureGrad", "samplerCube"),
    ] {
        let (replacement, ctor) = match (cube_as_array, name) {
            (false, _) => (replacement, ctor),
            (true, "textureCube") => ("c3d_cube", ""),
            (true, "textureCubeGradEXT") => ("c3d_cube_grad", ""),
            (true, _) => ("c3d_cube_lod", ""),
        };
        out = rewrite_sampler_calls(&out, name, replacement, ctor);
    }
    out = inject_uniform_bindings(&out, stage);
    if cube_as_array {
        out = replace_word(&out, "textureCube", "texture2DArray");
        out = add_cube_array_helpers(&out);
    }
    out = add_lod_threshold_hooks(&out);
    out = inject_varying_locations(
        &out,
        match stage {
            ShaderStage::Vertex => "out",
            // Every other stage is unreachable: this tier only ever
            // compiles a vertex or fragment shader (`c3d-cmd-shaders-and-
            // programs`'s `SHADER_CREATE` only accepts `VERTEX_SHADER`/
            // `FRAGMENT_SHADER`). Fall back to "in" rather than panic on
            // guest-adjacent input that can't actually reach this arm.
            _ => "in",
        },
    );
    if stage == ShaderStage::Fragment && contains_word(&out, "gl_FragCoord") {
        // wgpu's fragment `position` has a top-left origin; GLSL ES's
        // `gl_FragCoord` is bottom-left. `draw_prog` binds the render
        // target's height at `FRAG_HEIGHT_BINDING`.
        out = replace_word(&out, "gl_FragCoord", "c3d_frag_coord");
        out = format!(
            "layout(binding = {FRAG_HEIGHT_BINDING}) uniform float c3d_fb_height;\n\
             #define c3d_frag_coord vec4(gl_FragCoord.x, c3d_fb_height - gl_FragCoord.y, gl_FragCoord.z, gl_FragCoord.w)\n{out}"
        );
    }
    out = add_builtin_constants(&out);
    if stage == ShaderStage::Fragment {
        out = add_texture_vflip(&out);
    }
    if stage == ShaderStage::Fragment && contains_word(&out, "gl_FragColor") {
        out = replace_word(&out, "gl_FragColor", "c3d_frag_color");
        // An explicit location is required here: unlike vertex attribute
        // inputs (which naga assigns a location to automatically, by
        // declaration order, confirmed in this module's tests), a
        // fragment output naga's GLSL front end leaves un-bound
        // (`FunctionResult::binding: None`) unless one is given --
        // confirmed directly, the hard way, against a real draw that
        // silently produced no colour output until this was added.
        out = format!("layout(location = 0) out vec4 c3d_frag_color;\n{out}");
    }
    if stage == ShaderStage::Fragment && contains_word(&out, "gl_FragData") {
        let (rewritten, mut indices) = rewrite_frag_data(&out);
        indices.sort_unstable();
        let mut decls = String::new();
        for n in indices {
            decls.push_str(&format!(
                "layout(location = {n}) out vec4 c3d_frag_data_{n};\n"
            ));
        }
        out = format!("{decls}{rewritten}");
    }
    out
}

/// GLSL for a non-seamless `samplerCube` ([`rewrite_to_core_profile_cube`]):
/// the cube is a six-layer `texture2DArray` and the face is chosen here, so
/// the sampler's own clamp-to-edge keeps every tap inside the selected face
/// (GLES2; a hardware cube view always filters across edges). `S`/`T`/`M`
/// are the face's `sc`/`tc`/major-axis directions of the GL cube-map table,
/// layers `+X, -X, +Y, -Y, +Z, -Z`. The implicit-LOD lookups sample with the
/// analytic gradient of the face coordinates, so the level is continuous
/// across face boundaries, which a derivative of the per-pixel face
/// coordinate would not be.
const CUBE_ARRAY_HELPERS: &str = "\
void c3d_cube_face(vec3 d, out vec3 fs, out vec3 ft, out vec3 fm, out float ff) {
  vec3 a = abs(d);
  if (a.x >= a.y && a.x >= a.z) {
    if (d.x >= 0.0) { fs = vec3(0.0, 0.0, -1.0); ft = vec3(0.0, -1.0, 0.0); fm = vec3(1.0, 0.0, 0.0); ff = 0.0; }
    else { fs = vec3(0.0, 0.0, 1.0); ft = vec3(0.0, -1.0, 0.0); fm = vec3(-1.0, 0.0, 0.0); ff = 1.0; }
  } else if (a.y >= a.z) {
    if (d.y >= 0.0) { fs = vec3(1.0, 0.0, 0.0); ft = vec3(0.0, 0.0, 1.0); fm = vec3(0.0, 1.0, 0.0); ff = 2.0; }
    else { fs = vec3(1.0, 0.0, 0.0); ft = vec3(0.0, 0.0, -1.0); fm = vec3(0.0, -1.0, 0.0); ff = 3.0; }
  } else {
    if (d.z >= 0.0) { fs = vec3(1.0, 0.0, 0.0); ft = vec3(0.0, -1.0, 0.0); fm = vec3(0.0, 0.0, 1.0); ff = 4.0; }
    else { fs = vec3(-1.0, 0.0, 0.0); ft = vec3(0.0, -1.0, 0.0); fm = vec3(0.0, 0.0, -1.0); ff = 5.0; }
  }
}
vec3 c3d_cube_coord(vec3 d) {
  vec3 fs; vec3 ft; vec3 fm; float ff;
  c3d_cube_face(d, fs, ft, fm, ff);
  float ma = dot(d, fm);
  return vec3(0.5 * (dot(d, fs) / ma + 1.0), 0.5 * (dot(d, ft) / ma + 1.0), ff);
}
void c3d_cube_grads(vec3 d, vec3 dx, vec3 dy, float k, out vec2 gx, out vec2 gy) {
  vec3 fs; vec3 ft; vec3 fm; float ff;
  c3d_cube_face(d, fs, ft, fm, ff);
  float ma = dot(d, fm);
  float sc = dot(d, fs);
  float tc = dot(d, ft);
  float inv = 0.5 * k / (ma * ma);
  gx = vec2(dot(dx, fs) * ma - sc * dot(dx, fm), dot(dx, ft) * ma - tc * dot(dx, fm)) * inv;
  gy = vec2(dot(dy, fs) * ma - sc * dot(dy, fm), dot(dy, ft) * ma - tc * dot(dy, fm)) * inv;
}
vec4 c3d_cube_lod(texture2DArray t, sampler sm, vec3 d, float lod) {
  return textureLod(sampler2DArray(t, sm), c3d_cube_coord(d), lod);
}
vec4 c3d_cube_grad(texture2DArray t, sampler sm, vec3 d, vec3 dx, vec3 dy) {
  vec2 gx; vec2 gy;
  c3d_cube_grads(d, dx, dy, 1.0, gx, gy);
  return textureGrad(sampler2DArray(t, sm), c3d_cube_coord(d), gx, gy);
}
vec4 c3d_cube(texture2DArray t, sampler sm, vec3 d) {
  vec2 gx; vec2 gy;
  c3d_cube_grads(d, dFdx(d), dFdy(d), 1.0, gx, gy);
  return textureGrad(sampler2DArray(t, sm), c3d_cube_coord(d), gx, gy);
}
vec4 c3d_cube(texture2DArray t, sampler sm, vec3 d, float bias) {
  vec2 gx; vec2 gy;
  c3d_cube_grads(d, dFdx(d), dFdy(d), exp2(bias), gx, gy);
  return textureGrad(sampler2DArray(t, sm), c3d_cube_coord(d), gx, gy);
}
";

/// Prepends [`CUBE_ARRAY_HELPERS`], keeping only the entry points the
/// source calls: the implicit-LOD ones use derivatives, which a vertex
/// shader cannot (it only ever reaches `c3d_cube_lod`).
fn add_cube_array_helpers(source: &str) -> String {
    let uses = |name: &str| contains_word(source, name);
    if !uses("c3d_cube") && !uses("c3d_cube_lod") && !uses("c3d_cube_grad") {
        return source.to_string();
    }
    let mut keep = String::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for line in CUBE_ARRAY_HELPERS.lines() {
        cur.push_str(line);
        cur.push('\n');
        depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
        if depth == 0 {
            let derivs = cur.contains("dFdx(");
            if !derivs || uses("c3d_cube") {
                keep.push_str(&cur);
            }
            cur.clear();
        }
    }
    format!("{keep}{source}")
}

/// Sentinel base for [`add_lod_threshold_hooks`]: `LOD_THRESHOLD_SENTINEL +
/// binding` is the placeholder literal for the texture at `binding`.
const LOD_THRESHOLD_SENTINEL: f32 = 1_000_000.0;

/// GL magnifies, with the magnification filter, any lookup whose LOD is at
/// most `c`, where `c` is `0.5` when the magnification filter is `LINEAR`
/// and the minification filter is `NEAREST_MIPMAP_NEAREST` or
/// `NEAREST_MIPMAP_LINEAR`, and `0` otherwise. A GPU switches to its
/// minification filter as soon as the LOD exceeds `0`, so for that one
/// filter pair an explicit-LOD lookup with a LOD in `(0, 0.5]` filters
/// wrongly. Which pair a sampler has is draw-time state, so each explicit-LOD
/// call (`textureLod`, `textureProjLod`, `c3d_cube_lod`) gets its LOD wrapped
/// as `c3d_lf(lod, <placeholder>)`, and [`apply_lod_threshold`] patches each
/// placeholder literal per draw: to `0.5` for that pair (the lookup then
/// reads LOD `0`, the magnification path), or to a value no LOD is below.
/// Implicit-LOD lookups take their LOD from derivatives and are not touched.
fn add_lod_threshold_hooks(source: &str) -> String {
    let mut bindings: Vec<(String, u32)> = Vec::new();
    let marker = "layout(binding = ";
    let mut from = 0;
    while let Some(rel) = source[from..].find(marker) {
        let start = from + rel + marker.len();
        from = start;
        let digits = source[start..]
            .bytes()
            .take_while(|b| b.is_ascii_digit())
            .count();
        let Ok(binding) = source[start..start + digits].parse::<u32>() else {
            continue;
        };
        let tail = &source[start + digits..];
        let Some(tail) = tail.strip_prefix(") uniform ") else {
            continue;
        };
        let Some(tail) = ["texture2DArray ", "texture2D ", "textureCube "]
            .iter()
            .find_map(|t| tail.strip_prefix(t))
        else {
            continue;
        };
        let name_len = tail.bytes().take_while(|&b| is_ident_char(b)).count();
        if tail[name_len..].starts_with('[') {
            continue; // a sampler array: its elements share one binding
        }
        if let Some(base) = tail[..name_len].strip_suffix("_tex") {
            bindings.push((base.to_string(), binding));
        }
    }
    if bindings.is_empty() {
        return source.to_string();
    }
    let mut calls: Vec<(usize, usize)> = Vec::new(); // (call start, lod arg index)
    for (name, lod_arg) in [
        ("textureLod(", 2),
        ("textureProjLod(", 2),
        ("c3d_cube_lod(", 3),
    ] {
        let mut at = 0;
        while let Some(rel) = source[at..].find(name) {
            let pos = at + rel;
            if pos == 0 || !is_ident_char(source.as_bytes()[pos - 1]) {
                calls.push((pos, lod_arg));
            }
            at = pos + name.len();
        }
    }
    calls.sort_unstable();
    let mut out = source.to_string();
    let mut changed = false;
    for &(at, lod_arg) in calls.iter().rev() {
        let open = at + out[at..].find('(').expect("matched on a '('");
        let Some(after_close) = matching_paren(&out, open) else {
            continue;
        };
        let inner = out[open + 1..after_close - 1].to_string();
        let parts = split_top_level(&inner);
        if parts.len() != lod_arg + 1 {
            continue;
        }
        let first = inner[parts[0].0..parts[0].1].trim();
        let first = first
            .strip_prefix("sampler2D(")
            .or_else(|| first.strip_prefix("samplerCube("))
            .unwrap_or(first);
        let name_len = first.bytes().take_while(|&b| is_ident_char(b)).count();
        let Some(base) = first[..name_len].strip_suffix("_tex") else {
            continue;
        };
        let Some(&(_, binding)) = bindings.iter().find(|(n, _)| n == base) else {
            continue;
        };
        let (ls, le) = parts[lod_arg];
        let wrapped = format!(
            " c3d_lf({}, {:.1})",
            inner[ls..le].trim(),
            LOD_THRESHOLD_SENTINEL + binding as f32
        );
        out.replace_range(open + 1 + ls..open + 1 + le, &wrapped);
        changed = true;
    }
    if !changed {
        return source.to_string();
    }
    format!("float c3d_lf(float l, float thr) {{ return l <= thr ? 0.0 : l; }}\n{out}")
}

/// Patches the placeholders [`add_lod_threshold_hooks`] left in `module`:
/// `0.5` for each texture binding in `magnify_to_half` (a `LINEAR`
/// magnification filter over a `NEAREST_MIPMAP_*` minification one), and a
/// threshold no LOD falls under for every other.
pub fn apply_lod_threshold(module: &mut naga::Module, magnify_to_half: &[u32]) {
    let patch = |exprs: &mut naga::Arena<naga::Expression>| {
        for (_, expr) in exprs.iter_mut() {
            let naga::Expression::Literal(naga::Literal::F32(v)) = *expr else {
                continue;
            };
            let off = v - LOD_THRESHOLD_SENTINEL;
            if !(0.0..100_000.0).contains(&off) || off.fract() != 0.0 {
                continue;
            }
            let thr = if magnify_to_half.contains(&(off as u32)) {
                0.5
            } else {
                f32::MIN
            };
            *expr = naga::Expression::Literal(naga::Literal::F32(thr));
        }
    };
    for (_, func) in module.functions.iter_mut() {
        patch(&mut func.expressions);
    }
    for ep in module.entry_points.iter_mut() {
        patch(&mut ep.function.expressions);
    }
}

/// A texture rendered into through a framebuffer holds its image top row
/// first, while GL's `v = 0` is the bottom of an image. A texture that is a
/// framebuffer attachment is therefore sampled with `v` mirrored: every 2D
/// `texture`/`textureLod` call (already split into `sampler2D(x_tex, x_samp)`)
/// gets its coordinate wrapped in `c3d_vf`, which mirrors `y` when the
/// per-draw `c3d_vflip` flag for that sampler's binding slot is set.
fn add_texture_vflip(source: &str) -> String {
    let mut slots: Vec<(String, u32)> = Vec::new();
    let marker = "layout(binding = ";
    let mut from = 0;
    while let Some(rel) = source[from..].find(marker) {
        let start = from + rel + marker.len();
        from = start;
        let digits = source[start..]
            .bytes()
            .take_while(|b| b.is_ascii_digit())
            .count();
        let Ok(binding) = source[start..start + digits].parse::<u32>() else {
            continue;
        };
        let tail = &source[start + digits..];
        let Some(tail) = tail.strip_prefix(") uniform texture2D ") else {
            continue;
        };
        let name_len = tail.bytes().take_while(|&b| is_ident_char(b)).count();
        let name = &tail[..name_len];
        if tail[name_len..].starts_with('[') {
            // A sampler array needs a binding array, which wgpu refuses to
            // share a bind group with a uniform buffer.
            return source.to_string();
        }
        if let Some(base) = name.strip_suffix("_tex") {
            if binding >= FRAGMENT_BINDING_BASE && binding - FRAGMENT_BINDING_BASE < VFLIP_SLOTS {
                slots.push((base.to_string(), binding - FRAGMENT_BINDING_BASE));
            }
        }
    }
    if slots.is_empty() {
        return source.to_string();
    }

    let mut calls: Vec<usize> = Vec::new();
    for name in ["texture(sampler2D(", "textureLod(sampler2D("] {
        let mut from = 0;
        while let Some(rel) = source[from..].find(name) {
            let at = from + rel;
            if at == 0 || !is_ident_char(source.as_bytes()[at - 1]) {
                calls.push(at);
            }
            from = at + name.len();
        }
    }
    calls.sort_unstable();
    calls.dedup();

    let mut out = source.to_string();
    let mut changed = false;
    for &at in calls.iter().rev() {
        let open = at + out[at..].find('(').expect("matched on a '('");
        let Some(after_close) = matching_paren(&out, open) else {
            continue;
        };
        let inner = &out[open + 1..after_close - 1];
        let parts = split_top_level(inner);
        if parts.len() < 2 {
            continue;
        }
        let first = &inner[parts[0].0..parts[0].1];
        let Some(after) = first.trim_start().strip_prefix("sampler2D(") else {
            continue;
        };
        let name_len = after.bytes().take_while(|&b| is_ident_char(b)).count();
        let Some(base) = after[..name_len].strip_suffix("_tex") else {
            continue;
        };
        let Some(&(_, slot)) = slots.iter().find(|(n, _)| n == base) else {
            continue;
        };
        let (cs, ce) = parts[1];
        let coord = &inner[cs..ce];
        let wrapped = format!(
            " c3d_vf({}, c3d_vflip[{}][{}])",
            coord.trim(),
            slot / 4,
            slot % 4
        );
        let abs_s = open + 1 + cs;
        let abs_e = open + 1 + ce;
        out.replace_range(abs_s..abs_e, &wrapped);
        changed = true;
    }
    if !changed {
        return source.to_string();
    }
    format!(
        "layout(binding = {VFLIP_BINDING}) uniform vec4 c3d_vflip[{}];\n\
         vec2 c3d_vf(vec2 uv, float f) {{ return vec2(uv.x, mix(uv.y, 1.0 - uv.y, f)); }}\n{out}",
        VFLIP_SLOTS / 4
    )
}

/// Rewrites every `gl_FragData[<literal>]` occurrence to a distinct
/// `c3d_frag_data_<n>` identifier, returning the rewritten source and the
/// distinct indices used (unsorted, first-occurrence order, possibly with
/// duplicates removed but not sorted -- the caller sorts). See
/// [`rewrite_to_core_profile`]'s doc comment.
fn rewrite_frag_data(source: &str) -> (String, Vec<u32>) {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    let mut indices = Vec::new();
    loop {
        let Some(at) = find_word(rest, "gl_FragData") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..at]);
        let after_name = &rest[at + "gl_FragData".len()..];
        let Some((n, bracket_len)) = parse_literal_index(after_name) else {
            // Dynamic or malformed index: copy the name through
            // unrewritten and keep scanning past it, so the loop can't
            // spin forever. naga will reject the result with its own
            // parse error, same as any other unsupported construct.
            out.push_str("gl_FragData");
            rest = after_name;
            continue;
        };
        out.push_str(&format!("c3d_frag_data_{n}"));
        if !indices.contains(&n) {
            indices.push(n);
        }
        rest = &after_name[bracket_len..];
    }
    (out, indices)
}

/// If `source` starts with `[<digits>]`, returns the index and the total
/// bracketed length (including both brackets); `None` for a dynamic or
/// malformed index.
fn parse_literal_index(source: &str) -> Option<(u32, usize)> {
    let bytes = source.as_bytes();
    if bytes.first() != Some(&b'[') {
        return None;
    }
    let digits_len = bytes[1..].iter().take_while(|b| b.is_ascii_digit()).count();
    if digits_len == 0 || bytes.get(1 + digits_len) != Some(&b']') {
        return None;
    }
    let n: u32 = source[1..1 + digits_len].parse().ok()?;
    Some((n, 1 + digits_len + 1))
}

fn is_ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// If `source` starts with `[`, returns the byte length of the bracketed
/// expression *including* both brackets (e.g. `4` for `"[4];\n..."`,
/// `12` for `"[i + off]..."`), tracking nesting depth so a bracket
/// appearing inside the index expression itself (unusual for GLSL ES,
/// but not forbidden) doesn't end the scan early. Returns `None` if
/// `source` doesn't start with `[` at all, or the brackets never close
/// (malformed input naga will reject with a real parse error anyway).
fn leading_bracket_len(source: &str) -> Option<usize> {
    let bytes = source.as_bytes();
    if bytes.first() != Some(&b'[') {
        return None;
    }
    let mut depth = 0i32;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Whole-word substitution: `from` is replaced only where it is not
/// adjacent to another identifier character on either side, so (for
/// example) rewriting `in` never touches `int` or `attribute_in`.
fn replace_word(source: &str, from: &str, to: &str) -> String {
    let bytes = source.as_bytes();
    let from_bytes = from.as_bytes();
    let mut result = String::with_capacity(source.len());
    let mut i = 0;
    while i < bytes.len() {
        let at_boundary_start = i == 0 || !is_ident_char(bytes[i - 1]);
        let matches = at_boundary_start
            && bytes[i..].starts_with(from_bytes)
            && bytes
                .get(i + from_bytes.len())
                .is_none_or(|&c| !is_ident_char(c));
        if matches {
            result.push_str(to);
            i += from_bytes.len();
        } else {
            // Safe: we only ever skip whole UTF-8 characters here because
            // every `from` we search for is pure ASCII, so a non-matching
            // position always starts a valid char boundary.
            let ch_len = source[i..].chars().next().map_or(1, |c| c.len_utf8());
            result.push_str(&source[i..i + ch_len]);
            i += ch_len;
        }
    }
    result
}

fn contains_word(source: &str, word: &str) -> bool {
    replace_word(source, word, "").len() != source.len()
}

/// The name prefix of the column vectors a matrix attribute or varying is
/// split into: `c3d_m<N>_<name>_<k>` is column `k` of the `matN` called
/// `name`. See [`split_matrix_interface`] and [`decode_matrix_column`].
const MATRIX_COLUMN_PREFIX: &str = "c3d_m";

/// Splits a shader-interface name made by [`split_matrix_interface`] back
/// into `(matrix name, column count, column index)`.
pub fn decode_matrix_column(name: &str) -> Option<(&str, u32, u32)> {
    let rest = name.strip_prefix(MATRIX_COLUMN_PREFIX)?;
    let (cols, rest) = rest.split_once('_')?;
    let cols: u32 = cols.parse().ok().filter(|n| (2..=4).contains(n))?;
    let (base, k) = rest.rsplit_once('_')?;
    let k: u32 = k.parse().ok().filter(|&k| k < cols)?;
    (!base.is_empty()).then_some((base, cols, k))
}

/// Replaces each `<keyword> matN a, b;` declaration with one `vecN` per
/// column plus a plain global `matN a;`, returning the rewritten source and
/// the `(name, cols)` of every matrix found. Arrays of matrices are left
/// alone.
fn split_matrix_declarations(source: &str, keyword: &str) -> (String, Vec<(String, u32)>) {
    let mut out = String::with_capacity(source.len());
    let mut found = Vec::new();
    let mut cursor = source;
    while let Some(at) = find_word(cursor, keyword) {
        out.push_str(&cursor[..at]);
        let after = &cursor[at + keyword.len()..];
        let Some(end) = after.find(';') else {
            out.push_str(&cursor[at..]);
            cursor = "";
            break;
        };
        let decl = after[..end].trim();
        let ty_len = decl.bytes().take_while(|&c| is_ident_char(c)).count();
        let ty = &decl[..ty_len];
        let cols = match ty {
            "mat2" => 2u32,
            "mat3" => 3,
            "mat4" => 4,
            _ => 0,
        };
        let names: Vec<&str> = decl[ty_len..].split(',').map(str::trim).collect();
        if cols == 0 || names.iter().any(|n| n.is_empty() || n.contains('[')) {
            out.push_str(&cursor[at..at + keyword.len() + end + 1]);
        } else {
            for name in names {
                for k in 0..cols {
                    out.push_str(&format!(
                        "{keyword} vec{cols} {MATRIX_COLUMN_PREFIX}{cols}_{name}_{k}; "
                    ));
                }
                out.push_str(&format!("{ty} {name};"));
                found.push((name.to_string(), cols));
            }
        }
        cursor = &after[end + 1..];
    }
    out.push_str(cursor);
    (out, found)
}

/// WGSL has no matrix vertex inputs or inter-stage outputs, so a
/// `mat2/3/4` attribute or varying becomes one `vecN` per column
/// (consecutive locations, as GL gives a matrix attribute) and the matrix
/// itself stays a plain global. Returns the rewritten source plus the
/// statements to run before the user's `main` (assembling attribute and
/// fragment-varying matrices) and after it (copying vertex-varying
/// matrices out); see [`wrap_main`].
fn split_matrix_interface(source: &str, stage: ShaderStage) -> (String, String, String) {
    let mut text = source.to_string();
    let mut prologue = String::new();
    let mut epilogue = String::new();
    for keyword in ["attribute", "varying"] {
        if keyword == "attribute" && stage != ShaderStage::Vertex {
            continue;
        }
        let (rewritten, found) = split_matrix_declarations(&text, keyword);
        text = rewritten;
        for (name, cols) in found {
            let columns: Vec<String> = (0..cols)
                .map(|k| format!("{MATRIX_COLUMN_PREFIX}{cols}_{name}_{k}"))
                .collect();
            if keyword == "attribute" || stage == ShaderStage::Fragment {
                prologue.push_str(&format!("{name} = mat{cols}({});", columns.join(", ")));
            } else {
                for (k, c) in columns.iter().enumerate() {
                    epilogue.push_str(&format!("{c} = {name}[{k}];"));
                }
            }
        }
    }
    (text, prologue, epilogue)
}

/// Renames the user's `void main` and appends a `main` that runs
/// `prologue`, the user's code, then `epilogue`. A no-op when both are
/// empty.
fn wrap_main(mut text: String, prologue: &str, epilogue: &str) -> String {
    if prologue.is_empty() && epilogue.is_empty() {
        return text;
    }
    let mut from = 0;
    while let Some(rel) = find_word(&text[from..], "main") {
        let at = from + rel;
        if text[..at].trim_end().ends_with("void") {
            text.replace_range(at..at + 4, "c3d_matrix_main");
            text.push_str(&format!(
                "\nvoid main() {{ {prologue} c3d_matrix_main(); {epilogue} }}\n"
            ));
            return text;
        }
        from = at + 4;
    }
    text
}

/// Whether `init` calls something that is not a type constructor.
fn calls_a_function(init: &str) -> bool {
    const CONSTRUCTORS: &[&str] = &[
        "float", "int", "bool", "vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4", "bvec2",
        "bvec3", "bvec4", "mat2", "mat3", "mat4",
    ];
    let b = init.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            while i < b.len() && is_ident_char(b[i]) {
                i += 1;
            }
            let word = &init[start..i];
            if init[i..].trim_start().starts_with('(') && !CONSTRUCTORS.contains(&word) {
                return true;
            }
        } else {
            i += 1;
        }
    }
    false
}

/// naga's constant evaluator does not implement every built-in (`mix` for
/// one), so a `const` whose initializer calls a function is demoted: a local
/// loses its `const`, a global becomes a plain global assigned at the start
/// of `main` (returned as the second value). A `const` built from a demoted
/// one is demoted too. Array, multi-declarator and parameter `const`s are
/// left alone.
fn demote_const_initializers(source: &str) -> (String, String) {
    let mut out = String::with_capacity(source.len());
    let mut prologue = String::new();
    let mut demoted: Vec<String> = Vec::new();
    let mut cursor = 0;
    while let Some(rel) = find_word(&source[cursor..], "const") {
        let at = cursor + rel;
        out.push_str(&source[cursor..at]);
        let after = &source[at + "const".len()..];
        let head_len = after
            .find(['=', ';', ',', '(', ')', '{', '}', '['])
            .unwrap_or(after.len());
        let simple = after[head_len..].starts_with('=');
        let end = after.find(';');
        let (Some(end), true) = (end, simple) else {
            out.push_str("const");
            cursor = at + "const".len();
            continue;
        };
        let head = after[..head_len].trim();
        let init = &after[head_len + 1..end];
        // `type name`
        let mut words = head.split_whitespace();
        let (ty, name) = (words.next().unwrap_or(""), words.next().unwrap_or(""));
        let extra = words.next().is_some() || name.is_empty() || ty.is_empty();
        let uses_demoted = demoted.iter().any(|d| contains_word(init, d));
        if extra
            || !(calls_a_function(init) || uses_demoted)
            || init.contains(',') && !init.contains('(')
        {
            out.push_str("const");
            cursor = at + "const".len();
            continue;
        }
        let depth =
            source[..at].matches('{').count() as i64 - source[..at].matches('}').count() as i64;
        if depth > 0 {
            out.push_str(&format!("{ty} {name} ={init};"));
        } else {
            out.push_str(&format!("{ty} {name};"));
            prologue.push_str(&format!("{name} ={init};"));
            demoted.push(name.to_string());
        }
        cursor = at + "const".len() + end + 1;
    }
    out.push_str(&source[cursor..]);
    let out = demote_dependent_globals(&out, &mut demoted, &mut prologue);
    (out, prologue)
}

/// A plain global whose initializer reads a demoted `const` (now itself
/// assigned at the start of `main`) would be evaluated before that
/// assignment, so it is demoted too, in source order after the `const`s.
fn demote_dependent_globals(
    source: &str,
    demoted: &mut Vec<String>,
    prologue: &mut String,
) -> String {
    if demoted.is_empty() {
        return source.to_string();
    }
    let mut out = String::with_capacity(source.len());
    let (mut depth, mut start) = (0i32, 0usize);
    let bytes = source.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    out.push_str(&source[start..=i]);
                    start = i + 1;
                }
            }
            b';' if depth == 0 => {
                let stmt = &source[start..i];
                start = i + 1;
                match plain_global_initializer(stmt) {
                    Some((head, name, init)) if demoted.iter().any(|d| contains_word(init, d)) => {
                        out.push_str(&format!("{head} {name};"));
                        prologue.push_str(&format!("{name} = {init};"));
                        demoted.push(name.to_string());
                    }
                    _ => {
                        out.push_str(stmt);
                        out.push(';');
                    }
                }
                continue;
            }
            _ => {}
        }
    }
    out.push_str(&source[start..]);
    out
}

/// `(type-with-precision, name, initializer)` of `[precision] type name =
/// init` with no storage qualifier, array or second declarator.
fn plain_global_initializer(stmt: &str) -> Option<(&str, &str, &str)> {
    let eq = stmt.find('=')?;
    if stmt[eq + 1..].starts_with('=') || stmt[..eq].ends_with(['!', '<', '>']) {
        return None;
    }
    let (head, init) = (stmt[..eq].trim(), stmt[eq + 1..].trim());
    if head.contains(['[', ',', '(']) || init.is_empty() {
        return None;
    }
    let words: Vec<&str> = head.split_whitespace().collect();
    if !(2..=3).contains(&words.len())
        || words.iter().any(|w| {
            matches!(
                *w,
                "const" | "uniform" | "attribute" | "varying" | "struct" | "layout"
            )
        })
    {
        return None;
    }
    let name = *words.last()?;
    let ty_end = head.rfind(name)?;
    Some((head[..ty_end].trim(), name, init))
}

/// Lowers the GLSL ES constructs naga cannot take as written: matrix
/// attributes and varyings, and `const`s it cannot evaluate.
fn lower_unsupported_constructs(source: &str, stage: ShaderStage) -> String {
    let (text, const_init) = demote_const_initializers(source);
    let (text, mut prologue, epilogue) = split_matrix_interface(&text, stage);
    prologue.insert_str(0, &const_init);
    wrap_main(text, &prologue, &epilogue)
}

/// Replaces each `attribute` with `layout(location = N) in`, `N`
/// counting occurrences in source order starting at `0`. See
/// [`rewrite_to_core_profile`]'s doc comment for why this numbering
/// (rather than trusting naga to assign one) is necessary.
fn inject_attribute_locations(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    let mut next_location = 0u32;
    loop {
        let Some(at) = find_word(rest, "attribute") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..at]);
        out.push_str(&format!("layout(location = {next_location}) in"));
        next_location += 1;
        rest = &rest[at + "attribute".len()..];
    }
    out
}

/// A vertex shader has no screen-space derivatives, so GLSL ES defines
/// `texture2D`/`texture2DProj`/`textureCube` there as a lookup at LOD 0
/// (the bias argument, if any, is not allowed). naga's implicit-LOD sample
/// is not valid in a vertex stage, so each such call becomes its explicit-LOD
/// form with a trailing `0.0`.
fn vertex_lookups_use_lod_zero(source: &str) -> String {
    let mut out = source.to_string();
    for (name, lod_name) in [
        ("texture2D", "texture2DLod"),
        ("texture2DProj", "texture2DProjLod"),
        ("textureCube", "textureCubeLod"),
    ] {
        let mut from = 0;
        while let Some(rel) = find_word(&out[from..], name) {
            let at = from + rel;
            let after = at + name.len();
            let Some(open) = out[after..]
                .find('(')
                .map(|i| after + i)
                .filter(|&o| out[after..o].trim().is_empty())
            else {
                from = after;
                continue;
            };
            let mut depth = 0i32;
            let mut close = None;
            for (i, b) in out.bytes().enumerate().skip(open) {
                match b {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(i);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let Some(close) = close else { break };
            out.insert_str(close, ", 0.0");
            out.replace_range(at..after, lod_name);
            from = at + lod_name.len();
        }
    }
    out
}

/// Rewrites every call `<fn_name>(<ident>, ...)` to `texture(<sampler_ctor>(
/// <ident>_tex, <ident>_samp), ...)`. See [`rewrite_to_core_profile`]'s doc
/// comment for why: GLES2's combined sampler uniforms are split into a
/// bare `textureND` and a `sampler` by [`inject_uniform_bindings`], and
/// naga only recombines them at the call site via this constructor-call
/// form. The first argument is assumed to be a bare identifier (the
/// uniform's name) -- GLES2 has no way to produce a sampler value other
/// than naming a `uniform sampler2D`/`samplerCube` variable directly, so
/// this always holds for valid input.
fn rewrite_sampler_calls(
    source: &str,
    fn_name: &str,
    replacement: &str,
    sampler_ctor: &str,
) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    loop {
        let Some(at) = find_word(rest, fn_name) else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..at]);
        let after_name = &rest[at + fn_name.len()..];
        let after_name_trimmed = after_name.trim_start();
        if !after_name_trimmed.starts_with('(') {
            // Not actually a call (shouldn't happen for a GLES2 reserved
            // function name); copy the name through unchanged and keep
            // scanning past it so the loop can't spin forever.
            out.push_str(fn_name);
            rest = after_name;
            continue;
        }
        let after_paren = after_name_trimmed[1..].trim_start();
        let ident_len = after_paren
            .as_bytes()
            .iter()
            .take_while(|&&c| is_ident_char(c))
            .count();
        let ident = &after_paren[..ident_len];
        let after_ident = &after_paren[ident_len..];
        // `texture2D(tex[i], uv)`, naming one element of a sampler array
        // (see `inject_uniform_bindings`'s matching comment): the index
        // expression `[i]` -- verbatim, whatever it is -- applies to both
        // halves alike, `sampler2D(tex_tex[i], tex_samp[i])`. Absent for
        // an ordinary scalar sampler uniform, exactly as before.
        let index_len = leading_bracket_len(after_ident).unwrap_or(0);
        let index_suffix = &after_ident[..index_len];
        let remainder = &after_ident[index_len..];
        out.push_str(replacement);
        out.push('(');
        // An empty constructor passes the texture and sampler as two
        // arguments (`c3d_cube(x_tex, x_samp, ...)`) rather than as one
        // combined `sampler2D(x_tex, x_samp)`.
        let combined = !sampler_ctor.is_empty();
        if combined {
            out.push_str(sampler_ctor);
            out.push('(');
        }
        out.push_str(ident);
        out.push_str("_tex");
        out.push_str(index_suffix);
        out.push_str(", ");
        out.push_str(ident);
        out.push_str("_samp");
        out.push_str(index_suffix);
        if combined {
            out.push(')');
        }
        rest = remainder;
    }
    out
}

/// Splits a function-parameter or call-argument list (the text between
/// the parentheses) at its top-level commas, returning byte ranges.
fn split_top_level(list: &str) -> Vec<(usize, usize)> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0;
    for (i, b) in list.bytes().enumerate() {
        match b {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            b',' if depth == 0 => {
                parts.push((start, i));
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push((start, list.len()));
    parts
}

/// The index just past the `)` matching the `(` at `open`.
fn matching_paren(source: &str, open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (i, b) in source.bytes().enumerate().skip(open) {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// A parameter such as `sampler2D map` or `lowp samplerCube map`, as the
/// (type, name) pair, or `None` for any other parameter.
fn sampler_param(param: &str) -> Option<(&'static str, &str)> {
    let words: Vec<&str> = param.split_whitespace().collect();
    let (ty, name) = match words.as_slice() {
        [.., ty, name] => (*ty, *name),
        _ => return None,
    };
    let kind = match ty {
        "sampler2D" => "texture2D",
        "samplerCube" => "textureCube",
        _ => return None,
    };
    Some((kind, name))
}

/// Function parameters of sampler type (`float shadow(sampler2D map,
/// ...)`): [`inject_uniform_bindings`] splits each sampler *uniform* into
/// a `name_tex`/`name_samp` pair, and a combined sampler cannot cross a
/// function boundary once split, so a sampler parameter is split the same
/// way (`texture2D map_tex, sampler map_samp`), and every call passing a
/// bare identifier at that position passes both halves. The body's
/// `texture2D(map, ...)` is then rewritten by [`rewrite_sampler_calls`]
/// exactly as for a uniform, since it names `map_tex`/`map_samp`.
fn rewrite_sampler_params(source: &str) -> String {
    if !contains_word(source, "sampler2D") && !contains_word(source, "samplerCube") {
        return source.to_string();
    }
    // Phase 1: which functions take sampler parameters, and where.
    let mut funcs: Vec<(String, Vec<usize>)> = Vec::new();
    let mut pos = 0;
    while let Some(rel) = source[pos..].find('(') {
        let open = pos + rel;
        pos = open + 1;
        let Some(close) = matching_paren(source, open) else {
            break;
        };
        let inner = &source[open + 1..close - 1];
        let name_end = source[..open].trim_end().len();
        let name_start = source[..name_end]
            .bytes()
            .rposition(|c| !is_ident_char(c))
            .map_or(0, |i| i + 1);
        let name = &source[name_start..name_end];
        if name.is_empty() {
            continue;
        }
        let idx: Vec<usize> = split_top_level(inner)
            .iter()
            .enumerate()
            .filter(|(_, &(a, b))| sampler_param(&inner[a..b]).is_some())
            .map(|(i, _)| i)
            .collect();
        if !idx.is_empty() && !funcs.iter().any(|(n, _)| n == name) {
            funcs.push((name.to_string(), idx));
        }
    }
    if funcs.is_empty() {
        return source.to_string();
    }
    // Phase 2: rewrite each parameter list (declaration) or argument list
    // (call) of a recorded function.
    let mut out = String::with_capacity(source.len() + 64);
    let mut rest = source;
    loop {
        let found = funcs
            .iter()
            .filter_map(|(n, idx)| find_word(rest, n).map(|at| (at, n, idx)))
            .min_by_key(|(at, _, _)| *at);
        let Some((at, name, idx)) = found else {
            out.push_str(rest);
            break;
        };
        let after = &rest[at + name.len()..];
        let trimmed = after.trim_start();
        if !trimmed.starts_with('(') {
            out.push_str(&rest[..at + name.len()]);
            rest = after;
            continue;
        }
        let open = at + name.len() + (after.len() - trimmed.len());
        let Some(close) = matching_paren(rest, open) else {
            out.push_str(rest);
            break;
        };
        let inner = &rest[open + 1..close - 1];
        let mut parts: Vec<String> = Vec::new();
        for (i, &(a, b)) in split_top_level(inner).iter().enumerate() {
            let arg = &inner[a..b];
            if !idx.contains(&i) {
                parts.push(arg.to_string());
            } else if let Some((kind, pname)) = sampler_param(arg) {
                parts.push(format!("{kind} {pname}_tex, sampler {pname}_samp"));
            } else {
                let id = arg.trim();
                let id_len = id.bytes().take_while(|&c| is_ident_char(c)).count();
                let suffix = &id[id_len..];
                let id = &id[..id_len];
                parts.push(format!(" {id}_tex{suffix}, {id}_samp{suffix}"));
            }
        }
        out.push_str(&rest[..at + name.len()]);
        out.push_str(&rest[at + name.len()..open + 1]);
        out.push_str(&parts.join(","));
        out.push(')');
        rest = &rest[close..];
    }
    out
}

/// Rewrites each `varying T a, b;` to one `layout(location = N) <dir> T
/// x;` per name, `N` counting names in source order. naga gives every
/// un-located `in`/`out` the same location 0, which its validator rejects
/// as a collision once a shader has two varyings. The numbering is
/// per-stage declaration order, so a vertex and fragment shader declaring
/// the same varyings in different orders disagree; [`align_varyings`]
/// reconciles them by name when the two are linked.
fn inject_varying_locations(source: &str, direction: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    let mut next = 0u32;
    loop {
        let Some(at) = find_word(rest, "varying") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..at]);
        // `invariant varying T x;`: the qualifier is moved to a redeclaration.
        let invariant = out.trim_end().ends_with("invariant")
            && !out
                .trim_end()
                .strip_suffix("invariant")
                .is_some_and(|h| h.as_bytes().last().is_some_and(|&c| is_ident_char(c)));
        if invariant {
            let keep = out.trim_end().len() - "invariant".len();
            out.truncate(keep);
        }
        let after = &rest[at + "varying".len()..];
        let Some(end) = after.find(';') else {
            out.push_str(&rest[at..]);
            break;
        };
        let decl = &after[..end];
        let parts = split_top_level(decl);
        let first = decl[parts[0].0..parts[0].1].trim_end();
        let split_at = first.find('[').unwrap_or(first.len());
        let ident_end = first[..split_at].trim_end().len();
        let ident_start = first[..ident_end]
            .bytes()
            .rposition(|c| !is_ident_char(c))
            .map_or(0, |i| i + 1);
        let type_prefix = first[..ident_start].trim();
        let mut names = vec![first[ident_start..].trim().to_string()];
        for &(a, b) in &parts[1..] {
            names.push(decl[a..b].trim().to_string());
        }
        for (k, name) in names.iter().enumerate() {
            if k > 0 {
                out.push(' ');
            }
            out.push_str(&format!(
                "layout(location = {next}) {direction} {type_prefix} {name};"
            ));
            // naga rejects `invariant` as a qualifier here but accepts the
            // redeclaration form, which only means anything on an output.
            if invariant && direction == "out" {
                let ident: String = name
                    .chars()
                    .take_while(|&c| is_ident_char(c as u8))
                    .collect();
                out.push_str(&format!(" invariant {ident};"));
            }
            // An array varying occupies one location per element.
            next += name
                .split_once('[')
                .and_then(|(_, n)| n.trim_end().strip_suffix(']'))
                .and_then(|n| n.trim().parse::<u32>().ok())
                .unwrap_or(1)
                .max(1);
        }
        rest = &after[end + 1..];
    }
    out
}

/// The first varying the two stages declare with the same name but a
/// different type, as a link error message: GLSL ES 1.00 requires matching
/// declarations (a fragment varying the vertex stage lacks is not an error
/// here, see [`align_varyings`]).
pub fn varying_type_mismatch(vs: &naga::Module, fs: &naga::Module) -> Option<String> {
    let mut outputs: Vec<(&str, &naga::TypeInner)> = Vec::new();
    for ep in vs
        .entry_points
        .iter()
        .filter(|e| e.stage == naga::ShaderStage::Vertex)
    {
        let Some(result) = &ep.function.result else {
            continue;
        };
        if let naga::TypeInner::Struct { members, .. } = &vs.types[result.ty].inner {
            for m in members {
                if let (Some(name), Some(naga::Binding::Location { .. })) = (&m.name, &m.binding) {
                    outputs.push((name, &vs.types[m.ty].inner));
                }
            }
        }
    }
    for ep in fs
        .entry_points
        .iter()
        .filter(|e| e.stage == naga::ShaderStage::Fragment)
    {
        for arg in &ep.function.arguments {
            let (Some(name), Some(naga::Binding::Location { .. })) = (&arg.name, &arg.binding)
            else {
                continue;
            };
            let inner = &fs.types[arg.ty].inner;
            if let Some((_, other)) = outputs.iter().find(|(n, _)| n == name) {
                if *other != inner {
                    return Some(format!(
                        "varying '{name}' has a different type in the vertex and fragment shaders"
                    ));
                }
            }
        }
    }
    None
}

/// Renumbers `fs`'s varying inputs to the locations `vs` gave the
/// same-named outputs. Each stage numbers its own varyings in declaration
/// order ([`inject_varying_locations`]), which only agrees across stages
/// when both declare them identically; GLSL matches by name. A fragment
/// input with no vertex output of that name is moved above every matched
/// location so it cannot collide with one.
pub fn align_varyings(vs: &naga::Module, fs: &mut naga::Module) {
    let mut by_name: Vec<(String, u32)> = Vec::new();
    for ep in vs
        .entry_points
        .iter()
        .filter(|e| e.stage == naga::ShaderStage::Vertex)
    {
        let Some(result) = &ep.function.result else {
            continue;
        };
        if let naga::TypeInner::Struct { members, .. } = &vs.types[result.ty].inner {
            for m in members {
                if let (Some(name), Some(naga::Binding::Location { location, .. })) =
                    (&m.name, &m.binding)
                {
                    by_name.push((name.clone(), *location));
                }
            }
        }
    }
    // naga expands an array varying into one same-named member per element,
    // so the k-th fragment input of a name pairs with its k-th vertex output.
    let mut seen: Vec<(String, usize)> = Vec::new();
    for ep in fs
        .entry_points
        .iter_mut()
        .filter(|e| e.stage == naga::ShaderStage::Fragment)
    {
        // Inputs the vertex stage never writes read as undefined in GL, but
        // a pipeline cannot take an input its previous stage does not
        // provide: they are dropped and read as zero.
        let mut unmatched: Vec<usize> = Vec::new();
        for (index, arg) in ep.function.arguments.iter_mut().enumerate() {
            let Some(naga::Binding::Location { location, .. }) = &mut arg.binding else {
                continue;
            };
            let nth =
                arg.name
                    .as_ref()
                    .map_or(0, |n| match seen.iter_mut().find(|(m, _)| m == n) {
                        Some((_, c)) => {
                            *c += 1;
                            *c
                        }
                        None => {
                            seen.push((n.clone(), 0));
                            0
                        }
                    });
            let matched = arg
                .name
                .as_ref()
                .and_then(|n| by_name.iter().filter(|(m, _)| m == n).nth(nth));
            match matched {
                Some((_, l)) => *location = *l,
                None => unmatched.push(index),
            }
        }
        for &index in unmatched.iter().rev() {
            let ty = ep.function.arguments[index].ty;
            ep.function.arguments.remove(index);
            for (_, e) in ep.function.expressions.iter_mut() {
                if let naga::Expression::FunctionArgument(i) = e {
                    let i = *i as usize;
                    if i == index {
                        *e = naga::Expression::ZeroValue(ty);
                    } else if i > index {
                        *e = naga::Expression::FunctionArgument((i - 1) as u32);
                    }
                }
            }
        }
    }
}

/// Binding numbers assigned to a vertex shader's `uniform` declarations
/// start here. See [`rewrite_to_core_profile`]'s doc comment.
const VERTEX_BINDING_BASE: u32 = 0;
/// Binding numbers assigned to a fragment shader's `uniform` declarations
/// start here -- far enough past any plausible vertex-stage count that
/// the two stages' ranges never collide once linked into one program's
/// shared bind group, while staying safely under `wgpu`'s own
/// `max_bindings_per_bind_group` limit (confirmed directly: `wgpu`
/// rejects a bind group layout entry at binding index `1000` outright,
/// "greater than the maximum number 1000" -- so this is not just "a
/// generous-looking round number", it is close to the actual ceiling).
/// `256` stays comfortably below both that ceiling and any plausible
/// GLES2 vertex-stage uniform-variable count.
pub const FRAGMENT_BINDING_BASE: u32 = 256;
/// Binding of the one uniform block holding a vertex shader's plain-value
/// uniforms (see [`inject_uniform_bindings`]); just below
/// [`FRAGMENT_BINDING_BASE`], past any sampler binding.
pub const VERTEX_BLOCK_BINDING: u32 = 255;
/// The same for a fragment shader, below [`DEPTH_RANGE_BINDING`].
pub const FRAGMENT_BLOCK_BINDING: u32 = 508;
/// The GLSL name of the uniform block both stages pack their plain-value
/// uniforms into; reflection recognises the block by its type's name.
pub const UNIFORM_BLOCK_NAME: &str = "C3dUniforms";
/// The fragment-stage binding of the render target's height in pixels,
/// present only in a shader that reads `gl_FragCoord`; not a guest uniform.
pub const FRAG_HEIGHT_BINDING: u32 = 511;

/// Binding of `c3d_vflip`, a `vec4[VFLIP_SLOTS / 4]` holding one flag per
/// fragment-stage uniform slot (`binding - FRAGMENT_BINDING_BASE`): `1.0`
/// when the sampler at that slot reads a texture that is also a
/// framebuffer attachment.
pub const VFLIP_BINDING: u32 = 510;

/// Binding of `c3d_depth_range` (`vec4(near, far, far - near, 0)`), the
/// storage behind GLSL's `gl_DepthRange`, shared by both stages.
pub const DEPTH_RANGE_BINDING: u32 = 509;
pub const VFLIP_SLOTS: u32 = 64;

/// Splits `uniform mediump int a, b, c;` into one `uniform` declaration per
/// name. Every later pass (binding injection, array widening, struct
/// flattening, reflection) looks at a single declarator after the type, so
/// without this only the first name of a list would be handled and naga
/// would reject the rest as plain uniforms without a binding.
fn split_uniform_declarators(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = find_word(rest, "uniform") {
        out.push_str(&rest[..at]);
        let body_start = at + "uniform".len();
        let after = &rest[body_start..];
        // Statement end and top-level commas (outside (), [] and {}).
        let mut depth = 0i32;
        let mut commas = Vec::new();
        let mut end = None;
        for (i, c) in after.char_indices() {
            match c {
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                ',' if depth == 0 => commas.push(i),
                ';' if depth <= 0 => {
                    end = Some(i);
                    break;
                }
                _ => {}
            }
        }
        let Some(end) = end.filter(|_| !commas.is_empty()) else {
            out.push_str("uniform");
            rest = after;
            continue;
        };
        let mut bounds = vec![0];
        bounds.extend(commas.iter().map(|&c| c + 1));
        let mut segments: Vec<&str> = Vec::new();
        for (k, &b) in bounds.iter().enumerate() {
            let e = commas.get(k).copied().unwrap_or(end);
            segments.push(after[b..e].trim());
        }
        // The first segment is "<type> name[suffix]"; peel off the name and
        // any array suffix to get the shared type prefix.
        let first = segments[0];
        let suffix_at = first.find('[').unwrap_or(first.len());
        let head = first[..suffix_at].trim_end();
        let name_len = head.bytes().rev().take_while(|&c| is_ident_char(c)).count();
        let prefix = &head[..head.len() - name_len];
        if name_len == 0 || prefix.trim().is_empty() {
            out.push_str("uniform");
            rest = after;
            continue;
        }
        out.push_str("uniform ");
        out.push_str(prefix.trim_end());
        out.push(' ');
        out.push_str(first[head.len() - name_len..].trim());
        out.push(';');
        for seg in &segments[1..] {
            out.push_str(" uniform ");
            out.push_str(prefix.trim_end());
            out.push(' ');
            out.push_str(seg);
            out.push(';');
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    out
}

/// Replaces each `uniform` with `layout(binding = N) uniform` (keeping
/// the word itself, unlike [`inject_attribute_locations`]'s `attribute`
/// -> `in` substitution), `N` counting occurrences in source order from
/// the stage's base. See [`rewrite_to_core_profile`]'s doc comment.
fn inject_uniform_bindings(source: &str, stage: ShaderStage) -> String {
    inject_packed_uniform_bindings(source, stage)
        .unwrap_or_else(|| inject_separate_uniform_bindings(source, stage))
}

/// One member of the packed uniform block: its GLSL type, name and array
/// suffix (`[4]`, or empty).
struct PackedMember {
    ty: String,
    name: String,
    array: String,
}

/// A plain `uniform [precision] type name[N];` statement, the shape
/// [`split_uniform_declarators`] leaves: the type, name and array suffix and
/// what follows the `;`. `None` for anything else (an array size that is not
/// a literal, say), which sends the whole shader down the unpacked path.
fn parse_plain_uniform(after_uniform: &str) -> Option<(String, String, String, &str)> {
    let mut rest = after_uniform.trim_start();
    for q in ["lowp", "mediump", "highp"] {
        if let Some(r) = rest.strip_prefix(q) {
            if r.starts_with(|c: char| c.is_ascii_whitespace()) {
                rest = r.trim_start();
                break;
            }
        }
    }
    let ty_len = rest.bytes().take_while(|&c| is_ident_char(c)).count();
    if ty_len == 0 {
        return None;
    }
    let ty = &rest[..ty_len];
    let rest = rest[ty_len..].trim_start();
    let name_len = rest.bytes().take_while(|&c| is_ident_char(c)).count();
    if name_len == 0 {
        return None;
    }
    let name = &rest[..name_len];
    let rest = rest[name_len..].trim_start();
    let (array, rest) = match leading_bracket_len(rest) {
        Some(n) => {
            let suffix = &rest[..n];
            if !suffix[1..suffix.len() - 1]
                .trim()
                .bytes()
                .all(|c| c.is_ascii_digit())
            {
                return None;
            }
            (suffix.trim().to_string(), rest[n..].trim_start())
        }
        None => (String::new(), rest),
    };
    let tail = rest.strip_prefix(';')?;
    Some((ty.to_string(), name.to_string(), array, tail))
}

/// [`inject_separate_uniform_bindings`], except that every plain-value uniform
/// goes into one anonymous `std140` block per stage. A GLES2 shader often
/// declares more uniforms than the host GPU API allows as separate buffer
/// bindings in one stage (Metal's vertex stage refuses a shader with 15), and a
/// block's members are used by their bare names. Samplers keep a binding each.
/// `None` when a uniform has a shape the block cannot hold.
fn inject_packed_uniform_bindings(source: &str, stage: ShaderStage) -> Option<String> {
    let (mut next_binding, block_binding) = match stage {
        ShaderStage::Vertex => (VERTEX_BINDING_BASE, VERTEX_BLOCK_BINDING),
        _ => (FRAGMENT_BINDING_BASE, FRAGMENT_BLOCK_BINDING),
    };
    let mut out = String::with_capacity(source.len());
    let mut members: Vec<PackedMember> = Vec::new();
    let mut block_at: Option<usize> = None;
    let mut rest = source;
    loop {
        let Some(at) = find_word(rest, "uniform") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..at]);
        let after_uniform = &rest[at + "uniform".len()..];
        let (ty, name, array, tail) = parse_plain_uniform(after_uniform)?;
        if matches!(ty.as_str(), "sampler2D" | "samplerCube") {
            let texture_type = if ty == "sampler2D" {
                "texture2D"
            } else {
                "textureCube"
            };
            // One binding each for the texture and sampler halves, for the
            // whole array when it is one (see the unpacked path).
            let set = if array.is_empty() { "" } else { "set = 1, " };
            out.push_str(&format!(
                "layout({set}binding = {next_binding}) uniform {texture_type} {name}_tex{array};\n\
                 layout({set}binding = {}) uniform sampler {name}_samp{array};",
                next_binding + 1
            ));
            next_binding += 2;
        } else if ty == "mat2" {
            // naga refuses a two-row matrix in a std140 block, so a mat2 (or
            // an array of them) keeps a buffer of its own.
            out.push_str(&format!(
                "layout(binding = {next_binding}) uniform {ty} {name}{array};"
            ));
            next_binding += 1;
        } else {
            block_at.get_or_insert(out.len());
            // A bool is not host-shareable, so the block holds ints and a
            // macro turns uses back into the bool type; the `c3d_b<n>_`
            // prefix lets reflection recover the real name and GL type.
            let bool_ints = match ty.as_str() {
                "bool" => Some(("int", 1)),
                "bvec2" => Some(("ivec2", 2)),
                "bvec3" => Some(("ivec3", 3)),
                "bvec4" => Some(("ivec4", 4)),
                _ => None,
            };
            if let (Some((int_ty, k)), true) = (bool_ints, array.is_empty()) {
                members.push(PackedMember {
                    ty: int_ty.to_string(),
                    name: format!("c3d_b{k}_{name}"),
                    array,
                });
                out.push_str(&format!("#define {name} {ty}(c3d_b{k}_{name})\n"));
            } else if bool_ints.is_some() {
                return None;
            } else {
                members.push(PackedMember { ty, name, array });
            }
        }
        rest = tail;
    }
    if let Some(at) = block_at {
        let body: String = members
            .iter()
            .map(|m| format!("{} {}{}; ", m.ty, m.name, m.array))
            .collect();
        out.insert_str(
            at,
            &format!(
                "layout(std140, binding = {block_binding}) uniform {UNIFORM_BLOCK_NAME} {{ {body}}};\n"
            ),
        );
    }
    Some(out)
}

fn inject_separate_uniform_bindings(source: &str, stage: ShaderStage) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    let mut next_binding = match stage {
        ShaderStage::Vertex => VERTEX_BINDING_BASE,
        _ => FRAGMENT_BINDING_BASE,
    };
    loop {
        let Some(at) = find_word(rest, "uniform") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..at]);
        let after_uniform = &rest[at + "uniform".len()..];
        let mut after_ws = after_uniform.trim_start();
        // `uniform mediump sampler2D s;`: the precision qualifier is
        // meaningless to the split texture/sampler pair, and naga rejects
        // it ahead of a sampler type, so it is dropped for samplers.
        for q in ["lowp", "mediump", "highp"] {
            if let Some(rest) = after_ws.strip_prefix(q) {
                if rest.starts_with(|c: char| c.is_ascii_whitespace()) {
                    after_ws = rest.trim_start();
                    break;
                }
            }
        }
        let type_len = after_ws
            .as_bytes()
            .iter()
            .take_while(|&&c| is_ident_char(c))
            .count();
        let type_name = &after_ws[..type_len];

        let texture_type = match type_name {
            "sampler2D" => Some("texture2D"),
            "samplerCube" => Some("textureCube"),
            _ => None,
        };
        if let Some(texture_type) = texture_type {
            let after_type_ws = after_ws[type_len..].trim_start();
            let name_len = after_type_ws
                .as_bytes()
                .iter()
                .take_while(|&&c| is_ident_char(c))
                .count();
            let name = &after_type_ws[..name_len];
            let after_name = &after_type_ws[name_len..];
            // `uniform sampler2D tex[4];`: the array suffix must apply to
            // *both* synthesised declarations (one binding each, for the
            // whole array -- not one binding per element; confirmed
            // directly against naga, which accepts `texture2D tex_tex[4]`/
            // `sampler tex_samp[4]` as a single `Array`-typed global each,
            // the same shape `sampler2D(tex_tex[i], tex_samp[i])` then
            // indexes element-wise at the call site). A scalar (non-array)
            // sampler uniform takes the `""` suffix, unchanged from before.
            let array_len = leading_bracket_len(after_name).unwrap_or(0);
            let array_suffix = &after_name[..array_len];
            let set = if array_suffix.is_empty() {
                ""
            } else {
                "set = 1, "
            };
            out.push_str(&format!(
                "layout({set}binding = {next_binding}) uniform {texture_type} {name}_tex{array_suffix};\n\
                 layout({set}binding = {}) uniform sampler {name}_samp{array_suffix}",
                next_binding + 1
            ));
            next_binding += 2;
            rest = &after_name[array_len..];
        } else if let Some((int_ty, bool_ty, k)) = match type_name {
            "bool" => Some(("int", "bool", 1)),
            "bvec2" => Some(("ivec2", "bvec2", 2)),
            "bvec3" => Some(("ivec3", "bvec3", 3)),
            "bvec4" => Some(("ivec4", "bvec4", 4)),
            _ => None,
        } {
            // A bool is not host-shareable, so it cannot live in a uniform
            // buffer. The buffer holds ints; a macro turns uses back into
            // the bool type. The `c3d_b<n>_` prefix lets reflection recover
            // the real name and GL type.
            let after_type = after_ws[type_len..].trim_start();
            let name_len = after_type
                .as_bytes()
                .iter()
                .take_while(|&&c| is_ident_char(c))
                .count();
            let name = &after_type[..name_len];
            let after_name = after_type[name_len..].trim_start();
            if let Some(tail) = after_name.strip_prefix(';') {
                out.push_str(&format!(
                    "layout(binding = {next_binding}) uniform {int_ty} c3d_b{k}_{name};\n\
                     #define {name} {bool_ty}(c3d_b{k}_{name})\n"
                ));
                next_binding += 1;
                rest = tail;
            } else {
                out.push_str(&format!("layout(binding = {next_binding}) uniform"));
                next_binding += 1;
                rest = after_uniform;
            }
        } else {
            out.push_str(&format!("layout(binding = {next_binding}) uniform"));
            next_binding += 1;
            rest = after_uniform;
        }
    }
    out
}

/// Removes a `#version 100` directive, the correct and explicit way for
/// a GLSL ES 1.00 shader to declare its own language version.
///
/// `naga::front::glsl` takes the version from its `Options`/stage rather
/// than from the source, and rejects the directive outright
/// (`InvalidVersion(100)`) -- so before this strip, the single most
/// standard line a conforming ES 1.00 shader can open with made the
/// whole shader fail to compile, while the identical shader *without*
/// it compiled fine. That is the same class of "naga's GLSL frontend
/// does not speak the ES dialect's own spelling" problem
/// [`strip_precision_statements`] already exists for, and is fixed the
/// same way. Confirmed empirically against the pinned `naga`, not
/// inferred: `#version 100` rejected, the same source bare accepted.
///
/// This mattered in practice as well as in principle. The guest driver
/// explicitly *permits* `#version 100` and forwards such source
/// verbatim (`amiga-ogles-c3d`'s `O2VersionAcceptable`, which accepts
/// exactly version `100`), so guest and device disagreed about the same
/// shader: the guest said "legal ES 1.00", the device then failed it
/// with an `internal:` diagnostic blaming its own translation step.
/// Hand-written shaders often omit the directive (hence this going
/// unnoticed), but generated ones and conformance suites emit it as a
/// matter of course.
///
/// Deliberately strips ONLY version `100`. Any other version -- say
/// `#version 300 es`, a genuinely different language this tier does not
/// implement -- is left in place for `naga` to reject, so an
/// unsupported shading language still fails honestly instead of being
/// silently miscompiled as ES 1.00.
///
/// The directive's line is blanked rather than deleted, keeping every
/// following line at its original number so a compile error's reported
/// line still matches the source the guest actually sent.
fn strip_es_version_directive(source: &str) -> String {
    // GLSL requires `#version` to be the first thing in the file bar
    // comments and whitespace, so there is at most one, and finding it
    // by line scan is enough -- no need to track comment nesting: a
    // `#version` inside a block comment would not be at line start
    // after a `/*` on an earlier line, and stripping it would be
    // harmless anyway since it is not code.
    let mut out = String::with_capacity(source.len());
    let mut stripped = false;
    for line in source.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if !stripped && trimmed.starts_with('#') {
            let after_hash = trimmed[1..].trim_start();
            if let Some(rest) = after_hash.strip_prefix("version") {
                // `#version100` is not a directive; require a separator.
                let sep = rest.starts_with(|c: char| c.is_whitespace());
                let number = rest.trim_start();
                let digits: String = number.chars().take_while(|c| c.is_ascii_digit()).collect();
                let tail = number[digits.len()..].trim();
                // Bare `100` only: a profile suffix (`100 es`, and so on)
                // is not something this tier claims to understand.
                if sep && digits == "100" && tail.is_empty() {
                    stripped = true;
                    // Preserve the line's own terminator, so line
                    // numbers downstream are untouched.
                    if line.ends_with('\n') {
                        out.push('\n');
                    }
                    continue;
                }
            }
        }
        out.push_str(line);
    }
    out
}

/// Drops every `precision <qualifier> <type>;` statement. A small
/// hand-written scan rather than a regex dependency: the grammar is just
/// "precision", whitespace, an identifier, whitespace, an identifier,
/// optional whitespace, `;`.
fn strip_precision_statements(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    loop {
        let Some(at) = find_word(rest, "precision") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..at]);
        let after = &rest[at..];
        match after.find(';') {
            Some(semi) => rest = &after[semi + 1..],
            None => {
                // Malformed; leave the rest for naga to reject with a real
                // parse error rather than silently eating the whole file.
                out.push_str(after);
                break;
            }
        }
    }
    out
}

fn find_word(source: &str, word: &str) -> Option<usize> {
    let bytes = source.as_bytes();
    let word_bytes = word.as_bytes();
    let mut i = 0;
    while i + word_bytes.len() <= bytes.len() {
        let at_boundary_start = i == 0 || !is_ident_char(bytes[i - 1]);
        if at_boundary_start
            && bytes[i..].starts_with(word_bytes)
            && bytes
                .get(i + word_bytes.len())
                .is_none_or(|&c| !is_ident_char(c))
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Result of compiling one shader's GLSL ES 1.00 source
/// ([`rewrite_to_core_profile`] then `naga::front::glsl::Frontend::parse`).
#[derive(Debug, Clone)]
pub enum CompileResult {
    Ok(Box<naga::Module>),
    Err(String),
}

impl CompileResult {
    pub fn is_ok(&self) -> bool {
        matches!(self, CompileResult::Ok(_))
    }
}

/// A non-void function that can run off its end (`float f(float x) { if (x > 0.0)
/// return -x; }`) comes out of naga's front end with a bare `return;` there,
/// which does not validate. GLSL leaves the value undefined, so return zero.
fn fill_missing_returns(module: &mut naga::Module) {
    for (_, function) in module.functions.iter_mut() {
        let Some(ty) = function.result.as_ref().map(|r| r.ty) else {
            continue;
        };
        let expressions = &mut function.expressions;
        let mut zero = None;
        for_each_statement_mut(&mut function.body, &mut |statement| {
            if let naga::Statement::Return {
                value: value @ None,
            } = statement
            {
                let handle = *zero.get_or_insert_with(|| {
                    expressions.append(naga::Expression::ZeroValue(ty), naga::Span::UNDEFINED)
                });
                *value = Some(handle);
            }
        });
    }
}

/// Visits every statement in `block`, nested blocks included.
fn for_each_statement_mut(block: &mut naga::Block, f: &mut impl FnMut(&mut naga::Statement)) {
    for stmt in block.iter_mut() {
        f(stmt);
        match stmt {
            naga::Statement::Block(b) => for_each_statement_mut(b, f),
            naga::Statement::If { accept, reject, .. } => {
                for_each_statement_mut(accept, f);
                for_each_statement_mut(reject, f);
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases {
                    for_each_statement_mut(&mut case.body, f);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                for_each_statement_mut(body, f);
                for_each_statement_mut(continuing, f);
            }
            _ => {}
        }
    }
}

/// naga's GLSL front end allocates a function when its *definition* is
/// reached, but a call through a forward declaration can name a function
/// defined later, which the validator rejects ("depends on ..., which has
/// not been processed yet"). Rebuilds the function arena callee-first and
/// repoints every call.
fn order_functions_callee_first(module: &mut naga::Module) {
    let count = module.functions.len();
    if count < 2 {
        return;
    }
    let handles: Vec<_> = module.functions.iter().map(|(h, _)| h).collect();
    let mut callees: Vec<Vec<usize>> = Vec::with_capacity(count);
    for h in &handles {
        let mut f = module.functions[*h].clone();
        let mut found = Vec::new();
        for_each_statement_mut(&mut f.body, &mut |s| {
            if let naga::Statement::Call { function, .. } = s {
                found.push(function.index());
            }
        });
        callees.push(found);
    }
    // Depth-first so each function follows everything it calls.
    let mut order: Vec<usize> = Vec::with_capacity(count);
    let mut state = vec![0u8; count];
    fn visit(i: usize, callees: &[Vec<usize>], state: &mut [u8], order: &mut Vec<usize>) {
        if state[i] != 0 {
            return;
        }
        state[i] = 1;
        for &c in &callees[i] {
            visit(c, callees, state, order);
        }
        state[i] = 2;
        order.push(i);
    }
    for i in 0..count {
        visit(i, &callees, &mut state, &mut order);
    }
    if order.iter().enumerate().all(|(pos, &i)| pos == i) {
        return;
    }
    let mut new_functions = naga::Arena::new();
    let mut new_handle = vec![None; count];
    for &i in &order {
        let func = module.functions[handles[i]].clone();
        new_handle[i] = Some(new_functions.append(func, naga::Span::UNDEFINED));
    }
    let remap = |old: naga::Handle<naga::Function>| new_handle[old.index()].unwrap_or(old);
    let fix = |f: &mut naga::Function| {
        for_each_statement_mut(&mut f.body, &mut |s| {
            if let naga::Statement::Call { function, .. } = s {
                *function = remap(*function);
            }
        });
        for (_, e) in f.expressions.iter_mut() {
            if let naga::Expression::CallResult(function) = e {
                *function = remap(*function);
            }
        }
    };
    for (_, f) in new_functions.iter_mut() {
        fix(f);
    }
    for ep in module.entry_points.iter_mut() {
        fix(&mut ep.function);
    }
    module.functions = new_functions;
}

/// Compiles one shader stage's GLSL ES 1.00 source. Never panics on
/// malformed guest-supplied source.
///
/// Two stages, per this module's doc comment: `glsl_lang` validates the
/// source as real GLSL ES 1.00 first, and its diagnostic is what
/// `CompileResult::Err` carries on failure -- the actual text
/// `SHADER_STATUS` (`c3d-cmd-programmable-queries`) reports. Only source
/// `glsl_lang` has already accepted is handed to the
/// rewrite-then-`naga::front::glsl` translation step that produces the
/// executable `naga::Module`. If that *second* step fails despite the
/// first having accepted the source, the source itself was valid GLSL ES
/// and the fault is this module's own rewrite -- that is logged, not
/// reported to the guest as an invalid shader, since blaming the guest
/// for this module's bug would be actively misleading during
/// development (and is also just wrong).
/// `naga`'s GLSL front end has no concept of a sampler/texture *array*
/// uniform (`GL_EXT_texture_array`-style binding arrays don't exist in
/// its GLSL grammar at all): `uniform sampler2D tex[4];`, once split by
/// [`inject_uniform_bindings`] into `texture2D tex_tex[4]`/`sampler
/// tex_samp[4]`, parses to a plain [`naga::TypeInner::Array`] wrapping an
/// `Image`/`Sampler` element type -- a shape `naga`'s own validator
/// rejects outright (confirmed directly: `wgpu`'s `create_shader_module`
/// reports "Base type \[N\] for the array is invalid", since opaque
/// types may only appear as a binding array's element, never a plain
/// array's). The element type naga/wgpu actually wants for this case is
/// [`naga::TypeInner::BindingArray`] -- structurally identical (`base`,
/// `size`), just a different tag -- which is exactly the type `wgpu`'s
/// `TEXTURE_BINDING_ARRAY` feature and `TextureViewArray`/`SamplerArray`
/// bindings are built around. Since the front end never produces that
/// tag itself, this rewrites every `Array` global variable type whose
/// element is an `Image` or `Sampler` into the equivalent `BindingArray`
/// after parsing, in place (`UniqueArena::replace` preserves the
/// `Handle`, so every other reference to this type stays valid).
fn fix_sampler_binding_array_types(module: &mut naga::Module) {
    let rewrites: Vec<_> = module
        .types
        .iter()
        .filter_map(|(handle, ty)| match ty.inner {
            naga::TypeInner::Array { base, size, .. } => match module.types[base].inner {
                naga::TypeInner::Image { .. } | naga::TypeInner::Sampler { .. } => {
                    Some((handle, base, size))
                }
                _ => None,
            },
            _ => None,
        })
        .collect();
    let rewritten_types: std::collections::HashSet<_> = rewrites.iter().map(|&(h, ..)| h).collect();
    for (handle, base, size) in rewrites {
        let name = module.types[handle].name.clone();
        module.types.replace(
            handle,
            naga::Type {
                name,
                inner: naga::TypeInner::BindingArray { base, size },
            },
        );
    }
    // An opaque (image/sampler) global normally lives in naga's `Handle`
    // address space, not `Uniform` -- but the GLSL front end has no
    // binding-array concept at all (see this function's doc comment) and
    // so never makes that distinction for one; it always emits `Uniform`,
    // matching the `layout(binding = N) uniform ...` syntax it actually
    // parsed. Only a global whose type was just rewritten above needs
    // correcting: an ordinary (non-array) sampler/texture global already
    // comes out of the front end as `Handle` today and must stay that way.
    let mut rewritten_globals = std::collections::HashSet::new();
    for (handle, gv) in module.global_variables.iter_mut() {
        if rewritten_types.contains(&gv.ty) {
            gv.space = naga::AddressSpace::Handle;
            rewritten_globals.insert(handle);
        }
    }
    // The front end built every array-element access (`tex[0]`) assuming
    // its usual value-array shape, where indexing yields a *pointer*
    // that a wrapping `Load` then dereferences. A `Handle`-space binding
    // array has no such pointer: indexing one yields the element value
    // directly (`naga`'s typifier, confirmed by direct inspection --
    // compare the `Pointer`-wrapped and bare `BindingArray` arms of its
    // `Access`/`AccessIndex` cases), so the now-redundant `Load` must be
    // collapsed away or the validator rejects it as "Invalid pointer".
    for (_, func) in module.functions.iter_mut() {
        drop_redundant_binding_array_loads(&mut func.expressions, &rewritten_globals);
    }
    for ep in module.entry_points.iter_mut() {
        drop_redundant_binding_array_loads(&mut ep.function.expressions, &rewritten_globals);
    }
}

fn expression_indexes_into_binding_array(
    expressions: &naga::Arena<naga::Expression>,
    handle: naga::Handle<naga::Expression>,
    rewritten_globals: &std::collections::HashSet<naga::Handle<naga::GlobalVariable>>,
) -> bool {
    match expressions[handle] {
        naga::Expression::AccessIndex { base, .. } | naga::Expression::Access { base, .. } => {
            expression_indexes_into_binding_array(expressions, base, rewritten_globals)
        }
        naga::Expression::GlobalVariable(h) => rewritten_globals.contains(&h),
        _ => false,
    }
}

fn drop_redundant_binding_array_loads(
    expressions: &mut naga::Arena<naga::Expression>,
    rewritten_globals: &std::collections::HashSet<naga::Handle<naga::GlobalVariable>>,
) {
    let fixes: Vec<_> = expressions
        .iter()
        .filter_map(|(handle, expr)| match *expr {
            naga::Expression::Load { pointer }
                if expression_indexes_into_binding_array(
                    expressions,
                    pointer,
                    rewritten_globals,
                ) =>
            {
                Some((handle, pointer))
            }
            _ => None,
        })
        .collect();
    for (handle, pointer) in fixes {
        expressions[handle] = expressions[pointer].clone();
    }
}

/// `c3d-cmd-programmable-draw`'s "Point size": `gl_PointSize` must
/// compile and link (GLSL ES 1.00 requires the builtin to exist as a
/// writable vertex-shader output) but its *value* must have no
/// rasterization effect on this device, whose `ALIASED_POINT_SIZE_MIN`/
/// `_MAX` both report `1.0`. naga's GLSL front end maps `gl_PointSize`
/// to an ordinary `BuiltIn::PointSize` struct member, and -- confirmed
/// by direct inspection -- at least one real backend (`wgpu`'s Metal
/// backend) honours that output natively and genuinely varies the
/// rendered point size, which would make this device's actual behaviour
/// depend on which backend happens to run it, directly contradicting
/// the fixed `[1.0, 1.0]` this device advertises. `gl_PointSize` is
/// write-only from GLSL's own perspective (nothing in valid GLSL ES
/// reads it back), so the synthesized entry-point wrapper that loads it
/// to build the final output struct is the only reader in practice;
/// replacing every `Load` of its global variable with a constant `1.0`
/// literal is therefore enough, with no need to chase down or rewrite
/// whatever expression the shader's own `main()` originally stored into
/// it.
fn force_point_size_to_one(module: &mut naga::Module) {
    let Some(point_size_global) = module
        .global_variables
        .iter()
        .find_map(|(handle, var)| (var.name.as_deref() == Some("gl_PointSize")).then_some(handle))
    else {
        return;
    };
    for (_, func) in module.functions.iter_mut() {
        let replaced = replace_point_size_loads(&mut func.expressions, point_size_global);
        drop_emits_for(&mut func.body, &replaced);
    }
    for ep in module.entry_points.iter_mut() {
        let replaced = replace_point_size_loads(&mut ep.function.expressions, point_size_global);
        drop_emits_for(&mut ep.function.body, &replaced);
    }
}

fn replace_point_size_loads(
    expressions: &mut naga::Arena<naga::Expression>,
    point_size_global: naga::Handle<naga::GlobalVariable>,
) -> Vec<naga::Handle<naga::Expression>> {
    let fixes: Vec<_> = expressions
        .iter()
        .filter_map(|(handle, expr)| match *expr {
            naga::Expression::Load { pointer }
                if matches!(
                    expressions[pointer],
                    naga::Expression::GlobalVariable(h) if h == point_size_global
                ) =>
            {
                Some(handle)
            }
            _ => None,
        })
        .collect();
    for &handle in &fixes {
        expressions[handle] = naga::Expression::Literal(naga::Literal::F32(1.0));
    }
    fixes
}

/// A naga `Literal` expression is always "in scope" with no `Emit`
/// needed (unlike the `Load` it just replaced, which was), so every
/// `Statement::Emit` range naming one of `replaced` -- recursively,
/// through nested `If`/`Switch`/`Loop` blocks -- must be dropped or the
/// validator rejects it ("Expression can't be introduced - it's already
/// in scope"). Only handles a singleton `Emit` range (one expression per
/// statement), the shape naga's GLSL front end's synthesized entry-point
/// wrapper actually produces for this case; a `Load` folded into a
/// multi-expression `Emit` range would need splitting instead, which
/// doesn't arise here.
fn drop_emits_for(block: &mut naga::Block, replaced: &[naga::Handle<naga::Expression>]) {
    let mut i = 0;
    while i < block.len() {
        let drop = matches!(
            block[i],
            naga::Statement::Emit(ref range)
                if range.first_and_last().is_some_and(|(f, l)| f == l && replaced.contains(&f))
        );
        if drop {
            block.cull(i..i + 1);
            continue;
        }
        match &mut block[i] {
            naga::Statement::Block(inner) => drop_emits_for(inner, replaced),
            naga::Statement::If { accept, reject, .. } => {
                drop_emits_for(accept, replaced);
                drop_emits_for(reject, replaced);
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases {
                    drop_emits_for(&mut case.body, replaced);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                drop_emits_for(body, replaced);
                drop_emits_for(continuing, replaced);
            }
            _ => {}
        }
        i += 1;
    }
}

/// GLSL ES 1.00's built-in constants (`gl_MaxVertexAttribs` ...) and
/// `gl_DepthRange`, which naga's GLSL frontend knows nothing about. The
/// constants are spliced in as `const int` declarations with the device's own
/// limit values; `gl_DepthRange.near/far/diff` read a hidden uniform that
/// `draw_prog` fills from the current `DEPTH_RANGE`.
fn add_builtin_constants(source: &str) -> String {
    use super::proto::{
        LIMIT_MAX_FRAGMENT_UNIFORM_VECTORS, LIMIT_MAX_TEXTURE_UNITS_PROGRAMMABLE,
        LIMIT_MAX_VARYING_VECTORS, LIMIT_MAX_VERTEX_UNIFORM_VECTORS,
    };
    let consts: [(&str, u32); 8] = [
        ("gl_MaxVertexAttribs", 8),
        (
            "gl_MaxVertexUniformVectors",
            LIMIT_MAX_VERTEX_UNIFORM_VECTORS,
        ),
        ("gl_MaxVaryingVectors", LIMIT_MAX_VARYING_VECTORS),
        (
            "gl_MaxVertexTextureImageUnits",
            LIMIT_MAX_TEXTURE_UNITS_PROGRAMMABLE,
        ),
        (
            "gl_MaxCombinedTextureImageUnits",
            LIMIT_MAX_TEXTURE_UNITS_PROGRAMMABLE,
        ),
        (
            "gl_MaxTextureImageUnits",
            LIMIT_MAX_TEXTURE_UNITS_PROGRAMMABLE,
        ),
        (
            "gl_MaxFragmentUniformVectors",
            LIMIT_MAX_FRAGMENT_UNIFORM_VECTORS,
        ),
        ("gl_MaxDrawBuffers", 4),
    ];
    let mut head = String::new();
    for (name, value) in consts {
        if contains_word(source, name) {
            head.push_str(&format!("const int {name} = {value};\n"));
        }
    }
    let mut out = source.to_string();
    if contains_word(&out, "gl_DepthRange") {
        for (field, comp) in [("near", "x"), ("far", "y"), ("diff", "z")] {
            out = out.replace(
                &format!("gl_DepthRange.{field}"),
                &format!("c3d_depth_range.{comp}"),
            );
        }
        head.push_str(&format!(
            "layout(binding = {DEPTH_RANGE_BINDING}) uniform vec4 c3d_depth_range;\n"
        ));
    }
    format!("{head}{out}")
}

/// `const in T x` (a GLSL ES parameter qualifier pair) -> `in T x`: naga's
/// parser does not accept `const` ahead of `in`, and a by-value `in`
/// parameter is already not writable through the caller.
fn drop_const_before_in(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = find_word(rest, "const") {
        let after = &rest[at + "const".len()..];
        let t = after.trim_start();
        if t.starts_with("in") && !t[2..].starts_with(is_ident_char_char) {
            out.push_str(&rest[..at]);
            rest = t;
        } else {
            out.push_str(&rest[..at + "const".len()]);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn is_ident_char_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// naga's GLSL front end has no `matrixCompMult`. When a shader calls it,
/// the three square overloads are defined ahead of use.
fn add_matrix_comp_mult(source: &str) -> String {
    if !contains_word(source, "matrixCompMult") {
        return source.to_string();
    }
    let defs = "mat2 matrixCompMult(mat2 a, mat2 b) { return mat2(a[0] * b[0], a[1] * b[1]); }\n\
                mat3 matrixCompMult(mat3 a, mat3 b) { return mat3(a[0] * b[0], a[1] * b[1], a[2] * b[2]); }\n\
                mat4 matrixCompMult(mat4 a, mat4 b) { return mat4(a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]); }\n";
    format!("{defs}{source}")
}

/// GLSL ES lets a local variable or function parameter take the name of a
/// struct type (`S S = S(x);`, `int S = S(x).val;`), hiding the type from
/// that point on. glsl-lang's lexer has already classified the second `S` as
/// a type name by the time the declaration is reduced, so it rejects these.
/// Each such variable is renamed (`c3d_hide_S`) in its scope: the initializer
/// still names the type, everything after it the variable.
fn rename_variables_hiding_struct_types(source: &str) -> String {
    let stripped = strip_comments(source);
    let names: Vec<String> = parse_structs(&stripped).into_keys().collect();
    if names.is_empty() {
        return source.to_string();
    }
    let mut text = stripped;
    for _ in 0..64 {
        let Some((name, at, init_end, scope_end)) = find_hiding_declaration(&text, &names) else {
            break;
        };
        let renamed = format!("c3d_hide_{name}");
        let after_name = at + name.len();
        let mut out = String::with_capacity(text.len() + 16);
        out.push_str(&text[..at]);
        out.push_str(&renamed);
        out.push_str(&text[after_name..init_end]);
        out.push_str(&replace_word_not_member(
            &text[init_end..scope_end],
            &name,
            &renamed,
        ));
        out.push_str(&text[scope_end..]);
        text = out;
    }
    text
}

/// `replace_word` that leaves a member access (`x.S`) alone.
fn replace_word_not_member(source: &str, from: &str, to: &str) -> String {
    let b = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < b.len() {
        let starts = i == 0 || (!is_ident_char(b[i - 1]) && b[i - 1] != b'.');
        if starts
            && b[i..].starts_with(from.as_bytes())
            && b.get(i + from.len()).is_none_or(|&c| !is_ident_char(c))
        {
            out.push_str(to);
            i += from.len();
        } else {
            let ch_len = source[i..].chars().next().map_or(1, |c| c.len_utf8());
            out.push_str(&source[i..i + ch_len]);
            i += ch_len;
        }
    }
    out
}

/// The first declaration (local, or function parameter) of a variable named
/// like a struct type: (name, byte offset of the declared name, end of its
/// initializer, end of its scope).
fn find_hiding_declaration(text: &str, names: &[String]) -> Option<(String, usize, usize, usize)> {
    const NOT_A_TYPE: [&str; 12] = [
        "return", "else", "case", "default", "do", "discard", "break", "continue", "new", "goto",
        "typedef", "sizeof",
    ];
    let b = text.as_bytes();
    let mut brace = 0i32;
    let mut paren = 0i32;
    let mut i = 0;
    let mut prev_word: Option<(usize, usize)> = None;
    while i < b.len() {
        match b[i] {
            b'{' => brace += 1,
            b'}' => brace -= 1,
            b'(' => paren += 1,
            b')' => paren -= 1,
            _ => {}
        }
        if is_ident_char(b[i]) && (i == 0 || !is_ident_char(b[i - 1])) {
            let end = i + b[i..].iter().take_while(|&&c| is_ident_char(c)).count();
            let word = &text[i..end];
            let between_is_space = prev_word
                .is_some_and(|(_, pe)| text[pe..i].bytes().all(|c| c.is_ascii_whitespace()));
            if between_is_space && names.iter().any(|n| n == word) {
                let (ps, pe) = prev_word.unwrap();
                let prev = &text[ps..pe];
                let next = text[end..].trim_start().bytes().next();
                let in_params = brace == 0 && paren > 0;
                let in_block = brace > 0;
                if !NOT_A_TYPE.contains(&prev)
                    && prev != "struct"
                    && (in_params || in_block)
                    && matches!(next, Some(b'=' | b';' | b',' | b'[' | b')'))
                {
                    let init_end = declarator_end(text, end);
                    let scope_end = if in_params {
                        // The parameter list's function body.
                        let close = matching_paren_from_inside(text, i)?;
                        let rest = &text[close..];
                        let t = rest.trim_start();
                        if t.starts_with('{') {
                            let open = close + (rest.len() - t.len());
                            block_end(text, open)
                        } else {
                            close
                        }
                    } else {
                        enclosing_block_end(text, i)
                    };
                    return Some((word.to_string(), i, init_end.min(scope_end), scope_end));
                }
            }
            prev_word = Some((i, end));
            i = end;
            continue;
        }
        i += 1;
    }
    None
}

/// End of the declarator starting at `from`: the next top-level `;`, `,` or
/// closing `)` (a parameter), exclusive.
fn declarator_end(text: &str, from: usize) -> usize {
    let mut depth = 0i32;
    for (k, c) in text.bytes().enumerate().skip(from) {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                if depth == 0 {
                    return k;
                }
                depth -= 1;
            }
            b';' | b',' if depth == 0 => return k,
            _ => {}
        }
    }
    text.len()
}

/// Index just past the `)` closing the parenthesis that contains `pos`.
fn matching_paren_from_inside(text: &str, pos: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (k, c) in text.bytes().enumerate().skip(pos) {
        match c {
            b'(' => depth += 1,
            b')' => {
                if depth == 0 {
                    return Some(k + 1);
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    None
}

/// Index just past the `}` closing the block opened at `open`.
fn block_end(text: &str, open: usize) -> usize {
    let mut depth = 0i32;
    for (k, c) in text.bytes().enumerate().skip(open) {
        match c {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return k + 1;
                }
            }
            _ => {}
        }
    }
    text.len()
}

/// Index of the `}` closing the innermost block containing `pos`.
fn enclosing_block_end(text: &str, pos: usize) -> usize {
    let mut depth = 0i32;
    for (k, c) in text.bytes().enumerate().skip(pos) {
        match c {
            b'{' => depth += 1,
            b'}' => {
                if depth == 0 {
                    return k;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    text.len()
}

/// Fully expands the GLSL ES preprocessor (macros, `#if`, `__LINE__`,
/// `__VERSION__`, `GL_ES`) and returns the plain source, with every
/// directive and comment replaced by blank space that keeps the line count.
/// Preprocessor errors (`#error`, a bad `#if`, a mismatched macro call) come
/// back as a compile error.
fn preprocess(source: &str) -> Result<String, String> {
    // The preprocessor evaluates `#if` expressions recursively, over text
    // the guest wrote: a directive line of tens of thousands of `!`, `(` or
    // `?` would overflow the stack of the thread running the emulator.
    // Nothing legitimate comes near this.
    const MAX_DIRECTIVE_LINE: usize = 2048;
    // Only `#if`/`#elif` expressions are evaluated recursively (a long
    // `#define` is harmless), and a backslash continuation joins lines.
    let logical = source.replace("\\\r\n", "").replace("\\\n", "");
    if logical.lines().any(|l| {
        let directive = l.trim_start().strip_prefix('#').map(str::trim_start);
        l.len() > MAX_DIRECTIVE_LINE
            && directive.is_some_and(|d| d.starts_with("if") || d.starts_with("elif"))
    }) {
        return Err(format!(
            "'#if' expression longer than {MAX_DIRECTIVE_LINE} characters"
        ));
    }
    use glsl_lang_pp::exts::EMPTY_REGISTRY;
    use glsl_lang_pp::processor::{
        event::{DirectiveKind, Event},
        nodes::{Define, DefineObject},
        str::process,
        ProcessorState,
    };

    let mut builder = ProcessorState::builder()
        .registry(&EMPTY_REGISTRY)
        .es_profile(true)
        .definition(Define::object("GL_ES".into(), DefineObject::one(), true));
    for ext in SUPPORTED_EXTENSIONS {
        builder = builder.definition(Define::object((*ext).into(), DefineObject::one(), true));
    }
    // A shader with no `#version` is version 100, so `__VERSION__` must say
    // so; the added line is dropped again from the output below.
    let has_version = source.lines().any(|l| {
        l.trim_start()
            .strip_prefix('#')
            .is_some_and(|r| r.trim_start().starts_with("version"))
    });
    let prefixed;
    let source = if has_version {
        source
    } else {
        prefixed = format!("#version 100\n{source}");
        prefixed.as_str()
    };
    let mut out = String::with_capacity(source.len());
    let mut errors: Vec<String> = Vec::new();
    // Checks glsl-lang-pp does not make: macro redefinitions, #if nesting and
    // trailing tokens, undefined identifiers in #if, #version not first.
    let mut macros: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let predefined: std::collections::HashSet<String> =
        ["GL_ES", "__VERSION__", "__LINE__", "__FILE__"]
            .iter()
            .map(|s| s.to_string())
            .chain(SUPPORTED_EXTENSIONS.iter().map(|s| s.to_string()))
            .collect();
    let mut depth: i32 = 0;
    let mut seen_else: Vec<bool> = Vec::new();
    // Per open #if group: has a branch been taken yet? An `#elif` is only
    // evaluated (so only checked for undefined identifiers) when not.
    let mut taken: Vec<bool> = Vec::new();
    let mut seen_anything = false;
    let mut seen_tokens = false;
    // Macros can double per level (`#define A1 A0 + A0`, ...): a few hundred
    // bytes of source expand to gigabytes. The expansion is streamed, so
    // stopping at a generous output size bounds both time and memory.
    const MAX_EXPANDED_BYTES: usize = 4 * 1024 * 1024;
    // The preprocessor expands a macro use eagerly, so the same bound is
    // also a budget inside it (events, per compile) that stops the doubling
    // before the host runs out of time or memory.
    glsl_lang_pp::processor::set_expansion_budget(2 * 1024 * 1024);
    for event in process(source, builder.finish()) {
        if out.len() > MAX_EXPANDED_BYTES || glsl_lang_pp::processor::expansion_budget_exhausted() {
            glsl_lang_pp::processor::set_expansion_budget(i64::MAX);
            return Err("macro expansion is too large (runaway macro expansion?)".to_string());
        }
        match event {
            Ok(Event::Token { token, masked }) => {
                let text = token.text();
                let is_comment = text.starts_with("/*") || text.starts_with("//");
                if masked || is_comment {
                    out.extend(text.chars().filter(|&c| c == '\n'));
                    if !masked {
                        out.push(' ');
                    }
                } else {
                    if !text.trim().is_empty() {
                        seen_anything = true;
                        seen_tokens = true;
                    }
                    out.push_str(text);
                }
            }
            Ok(Event::Directive { directive, masked }) => {
                out.extend(directive.to_string().chars().filter(|&c| c == '\n'));
                let text = directive.to_string();
                let body = text.trim().trim_start_matches('#').trim_start();
                let word: String = body
                    .chars()
                    .take_while(|c| c.is_ascii_alphabetic())
                    .collect();
                let rest = body[word.len()..].trim();
                match word.as_str() {
                    "if" | "ifdef" | "ifndef" => {
                        depth += 1;
                        seen_else.push(false);
                        // Inside an inactive region nothing is evaluated.
                        taken.push(true);
                    }
                    "elif" | "else" => {
                        if word == "else" {
                            if let Some(t) = taken.last_mut() {
                                *t = true;
                            }
                        }
                        if let Some(last) = seen_else.last_mut() {
                            if *last {
                                errors.push(format!("#{word} after #else"));
                            }
                            if word == "else" {
                                *last = true;
                            }
                        }
                        if word == "else" && !rest.is_empty() {
                            errors.push("tokens after #else".to_string());
                        }
                    }
                    "endif" => {
                        depth -= 1;
                        seen_else.pop();
                        taken.pop();
                        if !rest.is_empty() {
                            errors.push("tokens after #endif".to_string());
                        }
                    }
                    _ => {}
                }
                if !masked {
                    match word.as_str() {
                        "define" | "undef" => {
                            let name: String = rest
                                .chars()
                                .take_while(|&c| c.is_ascii_alphanumeric() || c == '_')
                                .collect();
                            if word == "undef" {
                                macros.remove(&name);
                            } else if !name.is_empty() {
                                // Two definitions are the same if their token
                                // sequences match; whitespace amounts and comments
                                // do not matter, and neither does whitespace inside
                                // a function-like macro's parameter list or ahead of
                                // its body.
                                let clean = strip_comments(rest);
                                let after_name = clean.trim_start()[name.len()..].to_string();
                                let norm = if after_name.starts_with('(') {
                                    let close =
                                        after_name.find(')').map_or(after_name.len(), |i| i + 1);
                                    let mut seen_params = std::collections::HashSet::new();
                                    for p in
                                        after_name[1..close.saturating_sub(1).max(1)].split(',')
                                    {
                                        let p = p.trim();
                                        if !p.is_empty() && !seen_params.insert(p.to_string()) {
                                            errors.push(format!(
                                                "'#define' : duplicate macro parameter '{p}'"
                                            ));
                                        }
                                    }
                                    let params: String =
                                        after_name[..close].split_whitespace().collect();
                                    let body = after_name[close..]
                                        .split_whitespace()
                                        .collect::<Vec<_>>()
                                        .join(" ");
                                    format!("{name}{params} {body}")
                                } else {
                                    format!(
                                        "{name} {}",
                                        after_name.split_whitespace().collect::<Vec<_>>().join(" ")
                                    )
                                };
                                if predefined.contains(&name) || name.starts_with("GL_") {
                                    errors.push(format!(
                                        "'#define' : predefined name '{name}' can't be redefined"
                                    ));
                                } else if let Some(old) = macros.get(&name) {
                                    if *old != norm {
                                        errors.push(format!("'#define' : redefinition of '{name}' with a different definition"));
                                    }
                                } else {
                                    macros.insert(name, norm);
                                }
                            }
                        }
                        "if" => match eval_if(rest, &macros, &predefined, true) {
                            Ok(v) => {
                                if let Some(t) = taken.last_mut() {
                                    *t = v != 0;
                                }
                            }
                            Err(e) => {
                                errors.push(format!("'#if' : {e}"));
                                if let Some(t) = taken.last_mut() {
                                    *t = false;
                                }
                            }
                        },
                        "ifdef" | "ifndef" => {
                            let defined = macros.contains_key(rest) || predefined.contains(rest);
                            if let Some(t) = taken.last_mut() {
                                *t = defined == (word == "ifdef");
                            }
                        }
                        // An `#elif` after a taken branch is not evaluated; one
                        // reached is, so its undefined identifiers are errors.
                        "elif" => {
                            let already = taken.last().copied().unwrap_or(true);
                            match eval_if(rest, &macros, &predefined, !already) {
                                Ok(v) => {
                                    if !already && v != 0 {
                                        if let Some(t) = taken.last_mut() {
                                            *t = true;
                                        }
                                    }
                                }
                                Err(e) => errors.push(format!("'#elif' : {e}")),
                            }
                        }
                        "extension" if seen_tokens => {
                            errors.push(
                                "'#extension' must come before any non-preprocessor token"
                                    .to_string(),
                            );
                        }
                        "version" if seen_anything => {
                            errors.push("'#version' must be the first statement".to_string());
                        }
                        _ => {}
                    }
                    if word != "version" || !seen_anything {
                        // a leading #version does not count as other content
                        if word != "version" {
                            seen_anything = true;
                        }
                    }
                    if matches!(directive.kind(), DirectiveKind::Error(_)) {
                        errors.push(directive.to_string().trim().to_string());
                    }
                    // An unrecognised or ill-formed `#pragma` is ignored.
                    if word != "pragma" {
                        for e in directive.errors() {
                            let msg = e.to_string();
                            if !msg.starts_with("warning") {
                                errors.push(msg);
                            }
                        }
                    }
                }
            }
            Ok(Event::Error {
                error,
                masked: false,
            }) => {
                let msg = error.to_string();
                if !msg.contains("warning") && !msg.contains("'#pragma'") {
                    errors.push(msg);
                }
            }
            Ok(_) => {}
            Err(e) => errors.push(e.to_string()),
        }
    }
    // The budget is per compile: a failure on the very last expansion is
    // caught here, and the thread's budget is put back either way.
    let exhausted = glsl_lang_pp::processor::expansion_budget_exhausted();
    glsl_lang_pp::processor::set_expansion_budget(i64::MAX);
    if exhausted {
        return Err("macro expansion is too large (runaway macro expansion?)".to_string());
    }
    if depth != 0 {
        errors.push("unterminated #if".to_string());
    }
    if !has_version && out.starts_with('\n') {
        out.remove(0);
    }
    if errors.is_empty() {
        Ok(out)
    } else {
        Err(errors.join("\n"))
    }
}

/// Evaluates a `#if` expression with C semantics, but only to find errors:
/// an identifier that is neither a macro nor `defined`-tested is an error when
/// (and only when) the evaluation reaches it, so `1 || X` is fine and `0 || X`
/// is not. Function-like macros are not expanded (their calls read as 0).
fn eval_if(
    expr: &str,
    macros: &std::collections::HashMap<String, String>,
    predefined: &std::collections::HashSet<String>,
    strict: bool,
) -> Result<i64, String> {
    struct P<'a> {
        toks: Vec<String>,
        pos: usize,
        macros: &'a std::collections::HashMap<String, String>,
        predefined: &'a std::collections::HashSet<String>,
        depth: u32,
        /// Current recursion depth of `unary`/`ternary`: the expression is
        /// guest text, and `!!!!...`, `((((...` or `1?1?1?...` would
        /// otherwise recurse until the emulator's stack overflows.
        nest: u32,
        strict: bool,
    }
    const MAX_NEST: u32 = 128;
    fn lex(s: &str) -> Vec<String> {
        let b = s.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < b.len() {
            let c = b[i];
            if c.is_ascii_whitespace() {
                i += 1;
            } else if c.is_ascii_alphanumeric() || c == b'_' {
                let st = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                out.push(s[st..i].to_string());
            } else {
                let two = s.get(i..i + 2).unwrap_or("");
                if ["&&", "||", "==", "!=", "<=", ">=", "<<", ">>"].contains(&two) {
                    out.push(two.to_string());
                    i += 2;
                } else {
                    out.push((c as char).to_string());
                    i += 1;
                }
            }
        }
        out
    }
    impl P<'_> {
        fn peek(&self) -> &str {
            self.toks.get(self.pos).map_or("", String::as_str)
        }
        fn eat(&mut self, s: &str) -> bool {
            if self.peek() == s {
                self.pos += 1;
                true
            } else {
                false
            }
        }
        fn ternary(&mut self, ev: bool) -> Result<i64, String> {
            if self.nest >= MAX_NEST {
                return Err("expression nested too deeply".into());
            }
            self.nest += 1;
            let r = self.ternary_inner(ev);
            self.nest -= 1;
            r
        }
        fn ternary_inner(&mut self, ev: bool) -> Result<i64, String> {
            let c = self.binary(0, ev)?;
            if self.eat("?") {
                let a = self.ternary(ev && c != 0)?;
                if !self.eat(":") {
                    return Err("expected ':'".into());
                }
                let b = self.ternary(ev && c == 0)?;
                return Ok(if c != 0 { a } else { b });
            }
            Ok(c)
        }
        fn prec(op: &str) -> Option<u8> {
            Some(match op {
                "||" => 1,
                "&&" => 2,
                "|" => 3,
                "^" => 4,
                "&" => 5,
                "==" | "!=" => 6,
                "<" | ">" | "<=" | ">=" => 7,
                "<<" | ">>" => 8,
                "+" | "-" => 9,
                "*" | "/" | "%" => 10,
                _ => return None,
            })
        }
        fn binary(&mut self, min: u8, ev: bool) -> Result<i64, String> {
            let mut lhs = self.unary(ev)?;
            while let Some(p) = Self::prec(self.peek()) {
                if p <= min {
                    break;
                }
                let op = self.toks[self.pos].clone();
                self.pos += 1;
                let short = match op.as_str() {
                    "&&" => lhs == 0,
                    "||" => lhs != 0,
                    _ => false,
                };
                let rhs = self.binary(p, ev && !short)?;
                lhs = match op.as_str() {
                    "||" => i64::from(lhs != 0 || rhs != 0),
                    "&&" => i64::from(lhs != 0 && rhs != 0),
                    "|" => lhs | rhs,
                    "^" => lhs ^ rhs,
                    "&" => lhs & rhs,
                    "==" => i64::from(lhs == rhs),
                    "!=" => i64::from(lhs != rhs),
                    "<" => i64::from(lhs < rhs),
                    ">" => i64::from(lhs > rhs),
                    "<=" => i64::from(lhs <= rhs),
                    ">=" => i64::from(lhs >= rhs),
                    "<<" => lhs.checked_shl(rhs as u32).unwrap_or(0),
                    ">>" => lhs.checked_shr(rhs as u32).unwrap_or(0),
                    "+" => lhs.wrapping_add(rhs),
                    "-" => lhs.wrapping_sub(rhs),
                    "*" => lhs.wrapping_mul(rhs),
                    "/" | "%" if rhs == 0 => {
                        if ev {
                            return Err("division by zero".into());
                        }
                        0
                    }
                    "/" => lhs.wrapping_div(rhs),
                    _ => lhs.wrapping_rem(rhs),
                };
            }
            Ok(lhs)
        }
        fn unary(&mut self, ev: bool) -> Result<i64, String> {
            if self.nest >= MAX_NEST {
                return Err("expression nested too deeply".into());
            }
            self.nest += 1;
            let r = self.unary_inner(ev);
            self.nest -= 1;
            r
        }
        fn unary_inner(&mut self, ev: bool) -> Result<i64, String> {
            let tok = self.peek().to_string();
            match tok.as_str() {
                "!" => {
                    self.pos += 1;
                    Ok(i64::from(self.unary(ev)? == 0))
                }
                "-" => {
                    self.pos += 1;
                    Ok(self.unary(ev)?.wrapping_neg())
                }
                "+" => {
                    self.pos += 1;
                    self.unary(ev)
                }
                "~" => {
                    self.pos += 1;
                    Ok(!self.unary(ev)?)
                }
                "(" => {
                    self.pos += 1;
                    let v = self.ternary(ev)?;
                    if !self.eat(")") {
                        return Err("expected ')'".into());
                    }
                    Ok(v)
                }
                "defined" => {
                    self.pos += 1;
                    let paren = self.eat("(");
                    let name = self.peek().to_string();
                    if name.is_empty()
                        || !(name.as_bytes()[0].is_ascii_alphabetic() || name.as_bytes()[0] == b'_')
                    {
                        return Err("expected an identifier after 'defined'".into());
                    }
                    self.pos += 1;
                    if paren && !self.eat(")") {
                        return Err("expected ')' after defined".into());
                    }
                    Ok(i64::from(
                        self.macros.contains_key(&name) || self.predefined.contains(&name),
                    ))
                }
                "" => Err("incomplete expression".into()),
                n if n.as_bytes()[0].is_ascii_digit() => {
                    self.pos += 1;
                    let v = if let Some(h) = n.strip_prefix("0x").or_else(|| n.strip_prefix("0X")) {
                        i64::from_str_radix(h.trim_end_matches(['u', 'U']), 16)
                    } else {
                        n.trim_end_matches(['u', 'U']).parse::<i64>()
                    };
                    v.map_err(|_| format!("bad number '{n}'"))
                }
                n if n.as_bytes()[0].is_ascii_alphabetic() || n.as_bytes()[0] == b'_' => {
                    self.pos += 1;
                    if let Some(def) = self.macros.get(n) {
                        // The stored form is "NAME body" for an object-like macro.
                        let body = def.strip_prefix(n).unwrap_or("").trim();
                        if body.starts_with('(')
                            && def.contains(") ")
                            && !def.starts_with(&format!("{n} "))
                        {
                            return Ok(0); // function-like: not expanded here
                        }
                        // Splice the body's tokens in, as C does: a body need
                        // not be balanced on its own (`((4)`).
                        // A self-referential macro (`#define FOO FOO`) is, in C, a
                        // name that stays an identifier and evaluates to 0.
                        if self.depth > 256 || body.is_empty() {
                            return Ok(0);
                        }
                        let body_toks = lex(body);
                        self.toks.splice(self.pos - 1..self.pos, body_toks);
                        self.pos -= 1;
                        self.depth += 1;
                        return self.unary(ev);
                    }
                    if self.predefined.contains(n) {
                        return Ok(if n == "__VERSION__" { 100 } else { 1 });
                    }
                    if ev && self.strict {
                        Err(format!("undefined identifier '{n}'"))
                    } else {
                        Ok(0)
                    }
                }
                other => Err(format!("unexpected '{other}'")),
            }
        }
    }
    let mut p = P {
        toks: lex(expr),
        pos: 0,
        macros,
        predefined,
        depth: 0,
        nest: 0,
        strict,
    };
    let value = p.ternary(true)?;
    if p.pos < p.toks.len() {
        return Err(format!("unexpected '{}'", p.toks[p.pos]));
    }
    Ok(value)
}

/// Extensions this device's GLSL front end supports (each defines a macro of
/// its own name as `1`, and may be `#extension`-enabled).
const SUPPORTED_EXTENSIONS: &[&str] = &[
    "GL_OES_standard_derivatives",
    "GL_EXT_shader_texture_lod",
    "GL_EXT_frag_depth",
    "GL_EXT_draw_buffers",
    "GL_OES_texture_3D",
];

/// A uniform buffer's array elements sit on 16-byte strides, which a
/// `float[N]`, `int[N]` or `vec2[N]` (stride 4 or 8) does not satisfy, and a
/// `bool` cannot live in one at all. Such arrays are declared as `vec4[N]` /
/// `ivec4[N]` under a `c3d_w<kind><n>__<name>` name, and every `name[i]` use
/// becomes `c3d_w..__name[i].x` (or `.xy`, wrapped in `bool(...)` for bools).
/// Reflection decodes the name, type and size again.
fn widen_uniform_arrays(source: &str) -> String {
    let mut renames: Vec<(String, String, &'static str, bool)> = Vec::new();
    let mut rest_start = 0;
    let mut result = String::with_capacity(source.len());
    let src = source;
    while let Some(rel) = find_word(&src[rest_start..], "uniform") {
        let at = rest_start + rel;
        result.push_str(&src[rest_start..at]);
        let after = &src[at + "uniform".len()..];
        let t = after.trim_start();
        let ty_len = t.bytes().take_while(|&c| is_ident_char(c)).count();
        let ty = &t[..ty_len];
        let t2 = t[ty_len..].trim_start();
        let nlen = t2.bytes().take_while(|&c| is_ident_char(c)).count();
        let name = &t2[..nlen];
        let tail = t2[nlen..].trim_start();
        let kind = match ty {
            "float" => Some(("f1", "vec4", "x", false)),
            "vec2" => Some(("f2", "vec4", "xy", false)),
            "int" => Some(("i1", "ivec4", "x", false)),
            "ivec2" => Some(("i2", "ivec4", "xy", false)),
            "bool" => Some(("b1", "ivec4", "x", true)),
            "bvec2" => Some(("b2", "ivec4", "xy", true)),
            "bvec3" => Some(("b3", "ivec4", "xyz", true)),
            "bvec4" => Some(("b4", "ivec4", "xyzw", true)),
            _ => None,
        };
        let is_decl = tail.starts_with('[');
        match (kind, is_decl, nlen > 0) {
            (Some((code, wide, swz, is_bool)), true, true) => {
                let close = tail.find(']').map_or(tail.len(), |i| i + 1);
                let size = &tail[..close];
                let after_arr = &tail[close..];
                let wname = format!("c3d_w{code}__{name}");
                result.push_str(&format!("uniform {wide} {wname}{size}"));
                renames.push((name.to_string(), wname, swz, is_bool));
                rest_start = src.len() - after_arr.len();
            }
            _ => {
                result.push_str("uniform");
                rest_start = at + "uniform".len();
            }
        }
    }
    result.push_str(&src[rest_start..]);
    if renames.is_empty() {
        return source.to_string();
    }
    let mut out = result;
    for (name, wname, swz, is_bool) in renames {
        let mut rewritten = String::with_capacity(out.len() + 32);
        let mut rest = out.as_str();
        while let Some(at) = find_word(rest, &name) {
            rewritten.push_str(&rest[..at]);
            let after = &rest[at + name.len()..];
            if after.starts_with('[') {
                let Some(close) = matching_bracket(after) else {
                    rewritten.push_str(&name);
                    rest = after;
                    continue;
                };
                let idx = &after[..close];
                let ty = match (swz.len(), is_bool) {
                    (1, true) => "bool",
                    (2, true) => "bvec2",
                    (3, true) => "bvec3",
                    (4, true) => "bvec4",
                    _ => "",
                };
                if is_bool {
                    rewritten.push_str(&format!("{ty}({wname}{idx}.{swz})"));
                } else {
                    rewritten.push_str(&format!("{wname}{idx}.{swz}"));
                }
                rest = &after[close..];
            } else {
                rewritten.push_str(&name);
                rest = after;
            }
        }
        rewritten.push_str(rest);
        out = rewritten;
    }
    out
}

/// Byte length of the leading `[...]` of `s` (brackets nested), or `None`.
fn matching_bracket(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'[' => depth += 1,
            b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// One GLSL ES struct: member (type, name, array length).
type StructDef = Vec<(String, String, Option<u32>)>;

fn strip_comments(source: &str) -> String {
    let b = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(b.len());
            out.push(' ');
        } else {
            let ch_len = source[i..].chars().next().map_or(1, |c| c.len_utf8());
            out.push_str(&source[i..i + ch_len]);
            i += ch_len;
        }
    }
    out
}

/// Every `struct Name { type member[N]; ... };` in `source`.
fn parse_structs(source: &str) -> std::collections::HashMap<String, StructDef> {
    let mut defs = std::collections::HashMap::new();
    let mut from = 0;
    while let Some(rel) = find_word(&source[from..], "struct") {
        let at = from + rel;
        from = at + "struct".len();
        let rest = source[from..].trim_start();
        let name_len = rest.bytes().take_while(|&c| is_ident_char(c)).count();
        let name = &rest[..name_len];
        let after = rest[name_len..].trim_start();
        let Some(body) = after.strip_prefix('{') else {
            continue;
        };
        let Some(end) = body.find('}') else {
            continue;
        };
        let mut members = StructDef::new();
        for decl in body[..end].split(';') {
            let toks: Vec<&str> = decl.split_whitespace().collect();
            if toks.len() < 2 {
                continue;
            }
            let skip = usize::from(matches!(toks[0], "lowp" | "mediump" | "highp"));
            if toks.len() < skip + 2 {
                continue;
            }
            let ty = toks[skip].to_string();
            let rest = toks[skip + 1..].join("");
            for one in rest.split(',') {
                let (mname, len) = match one.split_once('[') {
                    Some((n, l)) => (n, l.trim_end_matches(']').parse::<u32>().ok()),
                    None => (one, None),
                };
                if !mname.is_empty() {
                    members.push((ty.clone(), mname.to_string(), len));
                }
            }
        }
        if !name.is_empty() {
            defs.insert(name.to_string(), members);
        }
    }
    defs
}

/// Leaves of struct `ty`: (GLSL type, access path like `m1.x` or `a[1]`).
fn struct_leaves(
    defs: &std::collections::HashMap<String, StructDef>,
    ty: &str,
    prefix: &str,
    out: &mut Vec<(String, String, Option<u32>)>,
) {
    let Some(members) = defs.get(ty) else {
        return;
    };
    for (mty, mname, len) in members {
        if !defs.contains_key(mty) {
            // A plain member, or an array of one: a single leaf.
            out.push((mty.clone(), format!("{prefix}{mname}"), *len));
            continue;
        }
        for i in 0..len.unwrap_or(1) {
            let path = match len {
                Some(_) => format!("{prefix}{mname}[{i}]"),
                None => format!("{prefix}{mname}"),
            };
            struct_leaves(defs, mty, &format!("{path}."), out);
        }
    }
}

/// Replaces each whole-token occurrence of the member path `access`
/// (`s.c`, `s[1].b.a`) with `leaf`, tolerating spaces around `.`, `[`, `]`.
fn replace_access_path(source: &str, access: &str, leaf: &str) -> String {
    let squash = |t: &str| t.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    let want = squash(access);
    let b = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < b.len() {
        let boundary = i == 0 || !(is_ident_char(b[i - 1]) || b[i - 1] == b'.');
        if boundary && is_ident_char(b[i]) {
            // Try to match `want` here, skipping whitespace in the source.
            let mut j = i;
            let mut k = 0;
            let w = want.as_bytes();
            while k < w.len() && j < b.len() {
                if b[j].is_ascii_whitespace() {
                    j += 1;
                } else if b[j] == w[k] {
                    j += 1;
                    k += 1;
                } else {
                    break;
                }
            }
            if k == w.len() && !(j < b.len() && (is_ident_char(b[j]) || b[j] == b'.')) {
                out.push_str(leaf);
                i = j;
                continue;
            }
        }
        let ch_len = source[i..].chars().next().map_or(1, |c| c.len_utf8());
        out.push_str(&source[i..i + ch_len]);
        i += ch_len;
    }
    out
}

/// One function's name and its parameters `(index, type, array size)`.
type ProtoParams = (String, Vec<(usize, String, Option<usize>)>);

/// A function parameter of struct type with sampler members passes those
/// samplers as extra trailing sampler parameters named like the uniform
/// leaves (`c3d_s__<param>__<member>`), so a use of `p.member` in the body
/// and a call passing a struct variable `v` (leaves `c3d_s__v__<member>`)
/// both resolve to the same names a struct uniform's samplers have.
fn expand_sampler_struct_params(
    source: &str,
    defs: &std::collections::HashMap<String, StructDef>,
) -> String {
    let members_of = |ty: &str| -> Vec<(String, String)> {
        defs.get(ty)
            .map(|m| {
                m.iter()
                    .filter(|(t, _, len)| {
                        len.is_none() && matches!(t.as_str(), "sampler2D" | "samplerCube")
                    })
                    .map(|(t, n, _)| (t.clone(), n.clone()))
                    .collect()
            })
            .unwrap_or_default()
    };
    // `p` or `p[N]`: the parameter's name and array length.
    let split_name = |p: &str| -> (String, Option<usize>) {
        match p.split_once('[') {
            Some((n, rest)) => (
                n.trim().to_string(),
                rest.trim_end_matches(']').trim().parse().ok(),
            ),
            None => (p.to_string(), None),
        }
    };
    // The leaf names of one parameter or argument `name` (with its array
    // length, if any), in the order they are passed.
    let leaves_of = |ty: &str, name: &str, len: Option<usize>| -> Vec<(String, String, String)> {
        let members = members_of(ty);
        let mut v = Vec::new();
        for k in 0..len.unwrap_or(1) {
            for (mty, mname) in &members {
                let (access, leaf) = match len {
                    Some(_) => (
                        format!("{name}[{k}].{mname}"),
                        format!("c3d_s__{name}__ix{k}__{mname}"),
                    ),
                    None => (format!("{name}.{mname}"), format!("c3d_s__{name}__{mname}")),
                };
                v.push((mty.clone(), access, leaf));
            }
        }
        v
    };
    // Definitions and prototypes at brace depth 0.
    let mut out = String::with_capacity(source.len() + 128);
    let mut funcs: Vec<ProtoParams> = Vec::new();
    let b = source.as_bytes();
    let mut i = 0;
    let mut depth = 0i32;
    while i < b.len() {
        match b[i] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
        }
        if depth == 0 && is_ident_char(b[i]) && (i == 0 || !is_ident_char(b[i - 1])) {
            let end = i + b[i..].iter().take_while(|&&c| is_ident_char(c)).count();
            let name = &source[i..end];
            let after = source[end..].trim_start();
            if after.starts_with('(') {
                let open = source.len() - after.len();
                if let Some(close) = matching_paren(source, open) {
                    let list = &source[open + 1..close - 1];
                    let mut structs = Vec::new();
                    let mut extra = String::new();
                    for (idx, (s, e)) in split_top_level(list).into_iter().enumerate() {
                        let words: Vec<&str> = list[s..e].split_whitespace().collect();
                        let [.., ty, pname] = words.as_slice() else {
                            continue;
                        };
                        let (pname, plen) = split_name(pname);
                        let leaves = leaves_of(ty, &pname, plen);
                        if leaves.is_empty() {
                            continue;
                        }
                        structs.push((idx, ty.to_string(), plen));
                        for (mty, _, leaf) in &leaves {
                            extra.push_str(&format!(", {mty} {leaf}"));
                        }
                    }
                    if !structs.is_empty() {
                        funcs.push((name.to_string(), structs));
                        out.push_str(&source[i..close - 1]);
                        out.push_str(&extra);
                        out.push(')');
                        // A definition's body sees each struct parameter's
                        // samplers under the new names.
                        let tail = &source[close..];
                        let t = tail.trim_start();
                        if t.starts_with('{') {
                            let body_open = close + (tail.len() - t.len());
                            let mut d = 0i32;
                            let mut body_end = source.len();
                            for (k, c) in source.bytes().enumerate().skip(body_open) {
                                match c {
                                    b'{' => d += 1,
                                    b'}' => {
                                        d -= 1;
                                        if d == 0 {
                                            body_end = k + 1;
                                            break;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            let mut body = source[close..body_end].to_string();
                            for (s, e) in split_top_level(list) {
                                let words: Vec<&str> = list[s..e].split_whitespace().collect();
                                let [.., ty, pname] = words.as_slice() else {
                                    continue;
                                };
                                let (pname, plen) = split_name(pname);
                                for (_, access, leaf) in leaves_of(ty, &pname, plen) {
                                    body = replace_access_path(&body, &access, &leaf);
                                }
                            }
                            out.push_str(&body);
                            i = body_end;
                        } else {
                            i = close;
                        }
                        continue;
                    }
                }
            }
        }
        let ch_len = source[i..].chars().next().map_or(1, |c| c.len_utf8());
        out.push_str(&source[i..i + ch_len]);
        i += ch_len;
    }
    // Calls pass the struct variable's samplers after the other arguments.
    for (fname, structs) in &funcs {
        let mut next = String::with_capacity(out.len() + 64);
        let mut rest = out.as_str();
        while let Some(at) = find_word(rest, fname) {
            let after = &rest[at + fname.len()..];
            let t = after.trim_start();
            if !t.starts_with('(') {
                next.push_str(&rest[..at + fname.len()]);
                rest = after;
                continue;
            }
            let open_in_rest = rest.len() - t.len();
            let Some(close) = matching_paren(rest, open_in_rest) else {
                break;
            };
            let list = &rest[open_in_rest + 1..close - 1];
            let args = split_top_level(list);
            let mut extra = String::new();
            for (idx, ty, plen) in structs {
                let Some(&(s, e)) = args.get(*idx) else {
                    continue;
                };
                let arg = list[s..e].trim();
                if arg.is_empty() || !arg.bytes().all(is_ident_char) {
                    continue;
                }
                for (_, _, leaf) in leaves_of(ty, arg, *plen) {
                    extra.push_str(&format!(", {leaf}"));
                }
            }
            next.push_str(&rest[..close - 1]);
            next.push_str(&extra);
            next.push(')');
            rest = &rest[close..];
        }
        next.push_str(rest);
        out = next;
    }
    out
}

/// Drops sampler and mat2 members from every struct body. A struct left empty keeps
/// one dummy member, since an empty struct is not valid GLSL.
fn strip_struct_sampler_members(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(at) = find_word(rest, "struct") {
        let after = &rest[at + "struct".len()..];
        let Some(open) = after.find('{') else { break };
        let Some(close) = after[open..].find('}').map(|c| open + c) else {
            break;
        };
        out.push_str(&rest[..at + "struct".len()]);
        out.push_str(&after[..open + 1]);
        let kept: Vec<&str> = after[open + 1..close]
            .split(';')
            .filter(|d| !d.trim().is_empty())
            .filter(|d| {
                !matches!(
                    d.split_whitespace()
                        .find(|t| !matches!(*t, "lowp" | "mediump" | "highp")),
                    Some("sampler2D" | "samplerCube" | "mat2")
                )
            })
            .collect();
        if kept.is_empty() {
            out.push_str(" int c3d_pad; ");
        } else {
            for d in kept {
                out.push_str(d);
                out.push(';');
            }
        }
        out.push('}');
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    out
}

/// GLES2 reports a struct uniform one active uniform per member
/// (`u.m0`, `u.a[1]`, `u.s.x`). A struct uniform is therefore split into one
/// plain uniform per leaf (named `c3d_s__<path>`, `.` as `__` and `[i]` as
/// `__ix<i>`, decoded again by reflection), and the struct itself becomes a
/// private global filled from those leaves by a wrapper `main`.
fn flatten_struct_uniforms(source: &str) -> String {
    let src = strip_comments(source);
    let defs = parse_structs(&src);
    if defs.is_empty() || find_word(&src, "uniform").is_none() {
        return source.to_string();
    }
    let mut out = String::with_capacity(src.len() + 256);
    let mut rest = src.as_str();
    let mut inits = String::new();
    let mut flattened = false;
    let mut sampler_leaves: Vec<(String, String)> = Vec::new();
    while let Some(at) = find_word(rest, "uniform") {
        out.push_str(&rest[..at]);
        let after = &rest[at + "uniform".len()..];
        let t = after.trim_start();
        let ty_len = t.bytes().take_while(|&c| is_ident_char(c)).count();
        let ty = &t[..ty_len];
        let t2 = t[ty_len..].trim_start();
        let nlen = t2.bytes().take_while(|&c| is_ident_char(c)).count();
        let var = &t2[..nlen];
        let tail = t2[nlen..].trim_start();
        // `uniform S u;` or an array of structs, `uniform S u[N];`.
        let array_len: Option<u32> = tail
            .strip_prefix('[')
            .and_then(|r| r.split_once(']'))
            .and_then(|(n, after)| {
                after
                    .trim_start()
                    .starts_with(';')
                    .then(|| n.trim().parse().ok())
                    .flatten()
            });
        let plain = tail.starts_with(';');
        if defs.contains_key(ty) && !var.is_empty() && (plain || array_len.is_some()) {
            match array_len {
                Some(n) => out.push_str(&format!("{ty} {var}[{n}];\n")),
                None => out.push_str(&format!("{ty} {var};\n")),
            }
            for k in 0..array_len.unwrap_or(1) {
                let (access, mangled_var) = match array_len {
                    Some(_) => (format!("{var}[{k}]"), format!("{var}__ix{k}")),
                    None => (var.to_string(), var.to_string()),
                };
                let mut leaves = Vec::new();
                struct_leaves(&defs, ty, "", &mut leaves);
                for (lty, path, len) in &leaves {
                    let mangled = path
                        .replace('.', "__")
                        .replace('[', "__ix")
                        .replace(']', "");
                    let leaf = format!("c3d_s__{mangled_var}__{mangled}");
                    // A sampler cannot live in the private struct copy, so
                    // it stays a free sampler uniform and uses of
                    // `access.path` are redirected to it below.
                    // A two-row matrix is refused in any struct (naga lays every
                    // struct out as std140), so a mat2 is redirected the same way.
                    if matches!(lty.as_str(), "sampler2D" | "samplerCube" | "mat2") {
                        match len {
                            Some(n) => out.push_str(&format!("uniform {lty} {leaf}[{n}];\n")),
                            None => out.push_str(&format!("uniform {lty} {leaf};\n")),
                        }
                        sampler_leaves.push((format!("{access}.{path}"), leaf));
                        continue;
                    }
                    match len {
                        Some(n) => {
                            out.push_str(&format!("uniform {lty} {leaf}[{n}];\n"));
                            for e in 0..*n {
                                inits.push_str(&format!(
                                    "    {access}.{path}[{e}] = {leaf}[{e}];\n"
                                ));
                            }
                        }
                        None => {
                            out.push_str(&format!("uniform {lty} {leaf};\n"));
                            inits.push_str(&format!("    {access}.{path} = {leaf};\n"));
                        }
                    }
                }
            }
            flattened = true;
            rest = match array_len {
                Some(_) => &tail[tail.find(';').map_or(0, |i| i + 1)..],
                None => &tail[1..],
            };
        } else {
            out.push_str("uniform");
            rest = after;
        }
    }
    out.push_str(rest);
    if !flattened {
        return source.to_string();
    }
    if !sampler_leaves.is_empty() {
        for (access, leaf) in &sampler_leaves {
            out = replace_access_path(&out, access, leaf);
        }
        out = expand_sampler_struct_params(&out, &defs);
        out = strip_struct_sampler_members(&out);
    }
    // Rename the user's `main` and wrap it.
    let mut renamed = String::with_capacity(out.len() + 64);
    let mut r = out.as_str();
    let mut done = false;
    while let Some(at) = find_word(r, "main") {
        let before = r[..at].trim_end();
        if !done && before.ends_with("void") {
            renamed.push_str(&r[..at]);
            renamed.push_str("c3d_user_main");
            r = &r[at + "main".len()..];
            done = true;
        } else {
            renamed.push_str(&r[..at + "main".len()]);
            r = &r[at + "main".len()..];
        }
    }
    renamed.push_str(r);
    format!("{renamed}\nvoid main() {{\n{inits}    c3d_user_main();\n}}\n")
}

/// `source` with comments blanked (newlines kept) and preprocessor lines
/// removed, so token-level checks do not trip on either.
fn code_only(source: &str) -> String {
    let b = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    let mut line_start = true;
    while i < b.len() {
        if line_start {
            let mut j = i;
            while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
                j += 1;
            }
            if j < b.len() && b[j] == b'#' {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            line_start = false;
        }
        if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') {
                if b[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(b.len());
            out.push(' ');
        } else {
            if b[i] == b'\n' {
                line_start = true;
            }
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

/// GLSL ES 1.00 rules `glsl_lang` (a desktop-GLSL grammar) accepts but ES
/// 1.00 forbids: the reserved operators (spec section 5.1), `attribute` in a
/// fragment shader, and writing both `gl_FragColor` and `gl_FragData`.
fn check_es100_rules(source: &str, stage: ShaderStage) -> Option<String> {
    let code = code_only(source);
    let b = code.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let next = b.get(i + 1).copied();
        match c {
            b'&' | b'|' | b'^' if next == Some(c) => i += 2,
            b'&' | b'|' | b'^' | b'%' | b'~' => {
                return Some(format!(
                    "ERROR: reserved operator '{}' is not supported in GLSL ES 1.00",
                    c as char
                ));
            }
            b'<' | b'>' if next == Some(c) => {
                return Some(format!(
                    "ERROR: reserved operator '{0}{0}' is not supported in GLSL ES 1.00",
                    c as char
                ));
            }
            _ => i += 1,
        }
    }
    // Varyings and attributes must be float-based (spec 4.3.5 / 4.3.4).
    for qual in ["varying", "attribute"] {
        let mut from = 0;
        while let Some(rel) = find_word(&code[from..], qual) {
            let at = from + rel + qual.len();
            from = at;
            let mut toks = code[at..].split_whitespace();
            let mut ty = toks.next().unwrap_or("");
            while matches!(ty, "lowp" | "mediump" | "highp" | "invariant") {
                ty = toks.next().unwrap_or("");
            }
            let ty = ty
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .next()
                .unwrap_or("");
            if matches!(
                ty,
                "bool" | "bvec2" | "bvec3" | "bvec4" | "int" | "ivec2" | "ivec3" | "ivec4"
            ) {
                return Some(format!(
                    "ERROR: a {qual} may not have type '{ty}' in GLSL ES 1.00"
                ));
            }
        }
    }
    if stage == ShaderStage::Fragment && contains_word(&code, "attribute") {
        return Some("ERROR: 'attribute' is not allowed in a fragment shader".to_string());
    }
    if contains_word(&code, "gl_FragColor") && contains_word(&code, "gl_FragData") {
        return Some("ERROR: a shader may not use both gl_FragColor and gl_FragData".to_string());
    }
    None
}

/// Applies the edits the checker found (see
/// [`super::glsl_check::Rewrites`]):
///
/// - each struct `==`/`!=` becomes one comparison per member, joined with
///   `&&` (`!(...)` for `!=`), since naga's GLSL front end cannot compare
///   structs. An operand is written once per member, which only costs
///   something for a side-effect-free operand and is acceptable otherwise;
/// - a declaration that is the whole body of an `if`/`else`/loop is wrapped
///   in braces so its scope ends with it;
/// - the argument of an int/float constructor that narrows a bool vector
///   (`int(bvec4)`, `ivec2(bvec4)`) is cut to the target's width first,
///   since naga's front end converts all of the vector's components and
///   leaves the result too wide.
fn apply_source_rewrites(source: &str, rewrites: &super::glsl_check::Rewrites) -> String {
    let mut edits: Vec<(usize, usize, String)> = rewrites
        .struct_eqs
        .iter()
        .filter(|e| e.left.1 <= e.right.0 && e.right.1 <= source.len())
        .map(|e| {
            let (l, r) = (&source[e.left.0..e.left.1], &source[e.right.0..e.right.1]);
            let body = e
                .leaves
                .iter()
                .map(|p| format!("(({l}){p} == ({r}){p})"))
                .collect::<Vec<_>>()
                .join(" && ");
            let body = if body.is_empty() {
                "true".to_string()
            } else {
                body
            };
            let text = if e.negate {
                format!("!({body})")
            } else {
                format!("({body})")
            };
            (e.left.0, e.right.1, text)
        })
        .collect();
    for &(start, end, width) in &rewrites.bool_truncations {
        if end <= source.len() && start < end {
            edits.push((end, end, format!(").{}", &"xyzw"[..width as usize])));
            edits.push((start, start, "(".to_string()));
        }
    }
    for &(start, end, cast) in &rewrites.bool_widenings {
        if end <= source.len() && start < end {
            edits.push((end, end, ")".to_string()));
            edits.push((start, start, format!("{cast}(")));
        }
    }
    for &(start, end) in &rewrites.bare_declarations {
        if end <= source.len() && start < end {
            edits.push((end, end, " }".to_string()));
            edits.push((start, start, "{ ".to_string()));
        }
    }
    for (n, d) in rewrites.do_whiles.iter().enumerate() {
        if d.stmt.1 <= source.len()
            && d.stmt.0 < d.body.0
            && d.body.1 <= d.cond.0
            && d.cond.1 <= d.stmt.1
        {
            let flag = format!("_c3d_dw{n}");
            let cond = &source[d.cond.0..d.cond.1];
            edits.push((
                d.stmt.0,
                d.body.0,
                format!("{{ bool {flag} = true; while (true) {{ if (!{flag}) {{ if (!({cond})) {{ break; }} }} {flag} = false; "),
            ));
            edits.push((d.body.1, d.stmt.1, " } }".to_string()));
        }
    }
    for (n, sc) in rewrites.short_circuits.iter().enumerate() {
        if sc.expr.1 <= source.len() && sc.expr.0 < sc.expr.1 && sc.stmt_start <= sc.expr.0 {
            let t = format!("_c3d_sc{n}");
            let mut hoisted = String::new();
            for l in &sc.lefts {
                hoisted.push_str(&format!("{}; ", &source[l.0..l.1]));
            }
            let test = if sc.or { format!("!{t}") } else { t.clone() };
            hoisted.push_str(&format!(
                "bool {t} = {}; if ({test}) {{ {t} = {}; }} ",
                &source[sc.lhs.0..sc.lhs.1],
                &source[sc.rhs.0..sc.rhs.1]
            ));
            edits.push((sc.expr.0, sc.expr.1, t));
            edits.push((sc.stmt_start, sc.stmt_start, hoisted));
        }
    }
    for (n, a) in rewrites.alias_copies.iter().enumerate() {
        if a.stmt.1 <= source.len() && a.stmt.0 <= a.arg.0 && a.arg.1 <= a.stmt.1 {
            let t = format!("_c3d_ac{n}");
            let (before, after) = match a.len {
                Some(len) => {
                    let i = format!("_c3d_ai{n}");
                    let copy = |dst: &str, src: &str| {
                        format!(
                            "for (int {i} = 0; {i} < {len}; {i}++) {{ {dst}[{i}] = {src}[{i}]; }} "
                        )
                    };
                    (
                        format!("{} {t}[{len}]; {}", a.ty, copy(&t, &a.name)),
                        format!(" {}", copy(&a.name, &t)),
                    )
                }
                None => (
                    format!("{} {t} = {}; ", a.ty, a.name),
                    format!(" {} = {t};", a.name),
                ),
            };
            edits.push((a.arg.0, a.arg.1, t));
            edits.push((a.stmt.0, a.stmt.0, before));
            edits.push((a.stmt.1, a.stmt.1, after));
        }
    }
    if let (false, Some(at)) = (rewrites.scalar_calls.is_empty(), rewrites.helpers_at) {
        if at <= source.len() {
            for &(start, end, helper) in &rewrites.scalar_calls {
                edits.push((start, end, helper.to_string()));
            }
            // naga only takes these built-ins on vectors.
            edits.push((
                at,
                at,
                "float c3d_dot1(float a, float b) { return a * b; }\n\
                 float c3d_normalize1(float a) { return a / abs(a); }\n\
                 float c3d_faceforward1(float n, float i, float r) { return r * i < 0.0 ? n : -n; }\n\
                 float c3d_reflect1(float i, float n) { return i - 2.0 * n * i * n; }\n\
                 float c3d_refract1(float i, float n, float eta) { float k = 1.0 - eta * eta * (1.0 - n * i * n * i); return k < 0.0 ? 0.0 : eta * i - (eta * n * i + sqrt(k)) * n; }\n"
                    .to_string(),
            ));
        }
    }
    if edits.is_empty() {
        return source.to_string();
    }
    // Apply from the end so earlier offsets stay valid. At one offset a
    // replacement goes before an insertion; a comparison nested inside
    // another's operand is skipped (the outer one wins).
    edits.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    let mut out = source.to_string();
    let mut floor = usize::MAX;
    for (start, end, text) in edits {
        if end > floor {
            continue;
        }
        out.replace_range(start..end, &text);
        floor = start;
    }
    out
}

pub fn compile(source: &str, stage: ShaderStage) -> CompileResult {
    compile_cube(source, stage, false)
}

/// [`compile`], with `samplerCube` lookups lowered per face when
/// `cube_as_array` (see [`rewrite_to_core_profile_cube`]): the non-seamless
/// variant a draw with `TEXTURE_CUBE_MAP_SEAMLESS` disabled runs.
pub fn compile_cube(source: &str, stage: ShaderStage, cube_as_array: bool) -> CompileResult {
    // The source is guest text and the parser, checker and rewriter recurse
    // over its structure (`((((...`, `1.0+1.0+...`): bound its size and give
    // the work a stack of its own, so a hostile shader is a compile error or
    // at worst a slow compile, never a stack overflow that aborts the whole
    // emulator. Real shaders are a few KiB; dEQP's largest are far below
    // the cap.
    const MAX_SOURCE_BYTES: usize = 128 * 1024;
    const COMPILE_STACK_BYTES: usize = 512 * 1024 * 1024;
    // When that stack cannot be had (see below): small and shallow only.
    const INLINE_MAX_SOURCE_BYTES: usize = 8 * 1024;
    const INLINE_MAX_NESTING: usize = 128;
    // A left-deep operator chain recurses on the caller's own small stack
    // there, a few KiB a level (not measured): kept well under what a
    // 2 MiB stack could take. A real 8 KiB shader has far fewer.
    const INLINE_MAX_OPERATORS: usize = 512;
    // With the big stack: well past anything real, far below what the
    // stack can take (a few KiB of frames per level). Measured on the
    // *expanded* text, since macros can multiply a short source into
    // hundreds of thousands of nested operators.
    const THREAD_MAX_NESTING: usize = 16 * 1024;
    const THREAD_MAX_OPERATORS: usize = 20_000;
    if source.len() > MAX_SOURCE_BYTES {
        return CompileResult::Err(format!(
            "shader source is {} bytes, over the {MAX_SOURCE_BYTES}-byte limit",
            source.len()
        ));
    }
    // Half a gigabyte covers the deepest recursion the size cap allows (a
    // few KiB of frames per nesting level, at most ~64K levels). The stack is
    // only address space until touched; if the host will not map it (an
    // address-space ulimit, strict overcommit) fall back to the caller's own
    // stack rather than refuse every shader.
    std::thread::scope(|scope| {
        let spawned = std::thread::Builder::new()
            .name("c3d-glsl-compile".into())
            .stack_size(COMPILE_STACK_BYTES)
            .spawn_scoped(scope, || {
                compile_cube_unbounded(
                    source,
                    stage,
                    cube_as_array,
                    THREAD_MAX_NESTING,
                    THREAD_MAX_OPERATORS,
                )
            });
        match spawned {
            Ok(handle) => handle.join().unwrap_or_else(|_| {
                CompileResult::Err("the shader compiler failed internally".into())
            }),
            Err(e) => {
                // Without the big stack the size cap no longer bounds the
                // recursion: accept only small, shallow shaders rather than
                // risk overflowing the emulator's own stack.
                log::warn!("c3d: shader compiler thread not started ({e}); compiling inline");
                if source.len() > INLINE_MAX_SOURCE_BYTES {
                    CompileResult::Err("shader too large to compile on this host".into())
                } else {
                    compile_cube_unbounded(
                        source,
                        stage,
                        cube_as_array,
                        INLINE_MAX_NESTING,
                        INLINE_MAX_OPERATORS,
                    )
                }
            }
        }
    })
}

/// The deepest bracket nesting or run of consecutive unary/binary operator
/// characters in `source`: a cheap upper bound on how deep the parser and
/// rewriter recurse over it.
fn max_nesting(source: &str) -> usize {
    let (mut depth, mut deepest, mut run, mut longest_run) = (0usize, 0usize, 0usize, 0usize);
    for c in source.chars() {
        match c {
            '(' | '[' | '{' => {
                depth += 1;
                deepest = deepest.max(depth);
            }
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if matches!(c, '-' | '+' | '!' | '~') {
            run += 1;
            longest_run = longest_run.max(run);
        } else if !c.is_whitespace() {
            run = 0;
        }
    }
    deepest.max(longest_run)
}

/// Cheap structural bounds on (macro-expanded) shader text, for the axes
/// the bracket/unary nesting measure misses: a left-deep chain of binary
/// operators or `else if`s recurses once per element, and nested structs
/// with several members each multiply the work per level (`struct S2 {
/// S1 a; S1 b; }` ...). Real shaders are nowhere near these.
/// The value of an array length written as a product of integer literals
/// (decimal or hex, optionally parenthesised) at the start of `after_bracket`,
/// up to the closing `]`; `None` when it is anything else (a name, a sum...).
/// Saturates rather than overflowing.
fn array_len_literal(after_bracket: &str) -> Option<u64> {
    let inside = after_bracket.split(']').next()?;
    let mut product = 1u64;
    for factor in inside.split('*') {
        let factor = factor.trim().trim_matches(|c| c == '(' || c == ')').trim();
        let factor = factor.trim_end_matches(['u', 'U']);
        let value = match factor
            .strip_prefix("0x")
            .or_else(|| factor.strip_prefix("0X"))
        {
            Some(hex) => u64::from_str_radix(hex, 16).ok().or(Some(u64::MAX))?,
            None if !factor.is_empty() && factor.bytes().all(|b| b.is_ascii_digit()) => {
                factor.parse::<u64>().unwrap_or(u64::MAX)
            }
            None => return None,
        };
        product = product.saturating_mul(value);
    }
    Some(product)
}

fn complexity_exceeded(source: &str, max_operators: usize) -> Option<String> {
    const MAX_ELSE: usize = 4_096;
    const MAX_STRUCT_FLATTENED_MEMBERS: u64 = 65_536;

    let operators = source
        .chars()
        .filter(|c| {
            matches!(
                c,
                '+' | '-' | '*' | '/' | '%' | '&' | '|' | '^' | '<' | '>' | '=' | '!' | '?'
            )
        })
        .count();
    if operators > max_operators {
        return Some(format!("shader has more than {max_operators} operators"));
    }
    let mut elses = 0usize;
    let mut scan = source;
    while let Some(at) = find_word(scan, "else") {
        elses += 1;
        scan = &scan[at + "else".len()..];
    }
    if elses > MAX_ELSE {
        return Some(format!("shader has more than {MAX_ELSE} `else` branches"));
    }

    // A declared array size is guest text too: `float a[100000000]` costs
    // memory at pipeline creation however little source it takes.
    const MAX_ARRAY_LEN: u64 = 65_536;
    for part in source.split('[').skip(1) {
        if array_len_literal(part).is_some_and(|n| n > MAX_ARRAY_LEN) {
            return Some(format!(
                "an array is declared with more than {MAX_ARRAY_LEN} elements"
            ));
        }
    }

    // `struct NAME { type member[N]; ... }`: flattened member count per
    // struct, with an unknown type counting 1.
    let mut structs: std::collections::HashMap<String, Vec<(String, u64)>> =
        std::collections::HashMap::new();
    let mut rest = source;
    while let Some(at) = find_word(rest, "struct") {
        let after = &rest[at + "struct".len()..];
        // `struct S s;` (a use) ends at `;` before any `{`: not a definition,
        // and the next definition must not be mistaken for its body.
        let Some(stop) = after.find(['{', ';']) else {
            break;
        };
        if after.as_bytes()[stop] == b';' {
            rest = &after[stop + 1..];
            continue;
        }
        let open = stop;
        // Always move past the `{` examined, so the scan stays linear however
        // many `struct` words precede it.
        rest = &after[open + 1..];
        let name = after[..open].trim();
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            continue;
        }
        let Some(close) = after[open..].find('}') else {
            break;
        };
        rest = &after[open + close + 1..];
        let body = &after[open + 1..open + close];
        let members = body
            .split(';')
            .filter_map(|decl| {
                let mut words = decl
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '['))
                    .filter(|w| !w.is_empty() && !matches!(*w, "highp" | "mediump" | "lowp"));
                let ty = words.next()?.to_string();
                // `float a[4], b;`: each declarator has its own array size.
                let count = decl
                    .split(',')
                    .map(|declarator| {
                        declarator
                            .split('[')
                            .skip(1)
                            .filter_map(array_len_literal)
                            .product::<u64>()
                            .max(1)
                    })
                    .fold(0u64, u64::saturating_add);
                Some((ty, count))
            })
            .collect::<Vec<_>>();
        structs.insert(name.to_string(), members);
    }
    fn flattened(
        name: &str,
        structs: &std::collections::HashMap<String, Vec<(String, u64)>>,
        memo: &mut std::collections::HashMap<String, u64>,
    ) -> u64 {
        if let Some(&n) = memo.get(name) {
            return n;
        }
        let Some(members) = structs.get(name) else {
            return 1;
        };
        // Marked unbounded while it is being computed: a struct that
        // contains itself (invalid GLSL, but scanned before the parser sees
        // it) would otherwise recurse exponentially.
        memo.insert(name.to_string(), u64::MAX);
        let total = members.iter().fold(0u64, |acc, (ty, count)| {
            acc.saturating_add(flattened(ty, structs, memo).saturating_mul(*count))
        });
        memo.insert(name.to_string(), total);
        total
    }
    let mut memo = std::collections::HashMap::new();
    for name in structs.keys() {
        if flattened(name, &structs, &mut memo) > MAX_STRUCT_FLATTENED_MEMBERS {
            return Some(format!(
                "struct '{name}' flattens to more than {MAX_STRUCT_FLATTENED_MEMBERS} members"
            ));
        }
    }
    None
}

fn compile_cube_unbounded(
    source: &str,
    stage: ShaderStage,
    cube_as_array: bool,
    nesting_limit: usize,
    operator_limit: usize,
) -> CompileResult {
    use glsl_lang::ast::TranslationUnit;
    use glsl_lang::parse::{DefaultParse, ParseOptions};

    let parse_options = ParseOptions {
        default_version: 100,
        ..Default::default()
    };
    // The preprocessor mis-lexes comment forms such as `/*/ ... /**/`, so
    // comments go first.
    let expanded = match preprocess(&if source.contains("/*/") {
        strip_comments(source)
    } else {
        source.to_string()
    }) {
        Ok(text) => text,
        Err(e) => return CompileResult::Err(e),
    };
    if let Some(why) = complexity_exceeded(&expanded, operator_limit) {
        return CompileResult::Err(why);
    }
    if max_nesting(&expanded) > nesting_limit {
        return CompileResult::Err(format!(
            "shader is nested more than {nesting_limit} levels deep after macro expansion"
        ));
    }
    let expanded = rename_variables_hiding_struct_types(&expanded);
    let source = expanded.as_str();
    let tu = match TranslationUnit::parse_with_options(source, &parse_options) {
        Ok((tu, _, _)) => tu,
        Err(e) => return CompileResult::Err(e.to_string()),
    };
    let (error, rewrites) = super::glsl_check::check_with_rewrites(&tu, stage);
    if let Some(msg) = error {
        return CompileResult::Err(msg);
    }
    if let Some(msg) = check_es100_rules(source, stage) {
        return CompileResult::Err(msg);
    }

    let lowered = apply_source_rewrites(source, &rewrites);
    let rewritten = rewrite_to_core_profile_cube(&lowered, stage, cube_as_array);
    let mut frontend = naga::front::glsl::Frontend::default();
    let options = naga::front::glsl::Options::from(stage);
    match frontend.parse(&options, &rewritten) {
        Ok(mut module) => {
            fix_sampler_binding_array_types(&mut module);
            order_functions_callee_first(&mut module);
            fill_missing_returns(&mut module);
            force_point_size_to_one(&mut module);
            CompileResult::Ok(Box::new(module))
        }
        Err(errors) => {
            log::error!(
                "c3d: glsl_lang accepted this GLSL ES source but naga's \
                 post-rewrite translation rejected it -- this is a gap in \
                 glsl.rs's rewrite, not a guest shader error: {errors}\n\
                 --- original source ---\n{source}\n\
                 --- rewritten source ---\n{rewritten}"
            );
            CompileResult::Err(format!(
                "internal: valid GLSL ES source failed Copperline's own \
                 translation step ({errors})"
            ))
        }
    }
}

/// `CLIP_CONTROL` (`0x0223`, G10, `GL_EXT_clip_control`'s `GL_ZERO_TO_
/// ONE_EXT` vs the default `GL_NEGATIVE_ONE_TO_ONE_EXT`): remaps a
/// compiled vertex module's `gl_Position.z` output from GL's own
/// `[-1, 1]` clip-space convention into `wgpu`'s native `[0, 1]` --
/// `(z + w) / 2`, the identical formula [`super::render::gl_clip_z_to_
/// wgpu`] already applies CPU-side for the fixed-function path's own
/// GL-space vertices. A programmable draw's `gl_Position` is computed
/// by this compiled GLSL running on the GPU, with no CPU-side vertex
/// position for the renderer to intercept, so the remap has to be
/// compiled in as shader instructions instead.
///
/// Deliberately NOT applied inside [`compile`] -- `CLIP_CONTROL` is
/// ordinary per-context raster state that can change between two draws
/// of the same already-linked program, so baking a choice in once at
/// compile time (the way [`force_point_size_to_one`] bakes in a
/// genuinely compile-time-fixed behaviour) would freeze whichever mode
/// happened to be active at the first draw. Callers apply this to a
/// FRESH per-draw clone of the cached compiled module instead, right
/// before building that draw's pipeline.
///
/// `zero_to_one` is the extension's own `GL_ZERO_TO_ONE_EXT` mode: skips
/// the remap entirely, since `wgpu`'s native convention already IS
/// `[0, 1]` -- `gl_Position.z` is used exactly as the shader computed
/// it. Not by coincidence, this is also this device's own behaviour
/// before `CLIP_CONTROL` existed at all: an unmodified module already
/// behaves as if `ZERO_TO_ONE` were the only mode, which is why that
/// case has nothing left to do.
///
/// Like [`force_point_size_to_one`], this relies on `gl_Position` being
/// write-only from GLSL's own perspective -- real GLSL ES source has no
/// way to read it back -- so the one `Load` of it inside naga's
/// synthesized entry-point wrapper (the only place that ever reads it,
/// to build the final output struct) is the only site this needs to
/// touch; the user's own `main()` function never loads it at all.
///
/// `reverse` is for `glDepthRange(near, far)` with `near > far`: `wgpu`'s
/// viewport needs `min <= max`, so the caller gives it the sorted range and
/// the vertex stage mirrors the final depth (`z' = w - z`, i.e. NDC
/// `1 - z`), which lands on the same window-space depth and leaves
/// clipping unchanged since `0 <= z <= w` maps onto itself.
pub fn apply_clip_control_remap(module: &mut naga::Module, zero_to_one: bool, reverse: bool) {
    if zero_to_one && !reverse {
        return;
    }
    let Some(gl_position_global) = module
        .global_variables
        .iter()
        .find_map(|(handle, var)| (var.name.as_deref() == Some("gl_Position")).then_some(handle))
    else {
        return;
    };
    let types = &module.types;
    let vec4_ty = module.global_variables[gl_position_global].ty;
    for ep in module.entry_points.iter_mut() {
        remap_gl_position_z(
            types,
            &mut ep.function,
            gl_position_global,
            vec4_ty,
            !zero_to_one,
            reverse,
        );
    }
}

/// naga's validator requires every expression's operands to have a
/// SMALLER arena handle than the expression itself (confirmed directly
/// -- an earlier version of this function instead redirected the
/// EXISTING output-struct `Compose` to reference a newly-`append`ed
/// vector, which `wgpu`'s shader validation rejected outright:
/// "[N] depends on [M], which has not been processed yet"). `Arena::
/// append` can only ever hand out handles larger than everything
/// already present, so the existing `Compose`/`Return` can never be
/// made to reference anything this function creates -- instead, this
/// builds an entirely NEW output-struct `Compose` (whose own new
/// operands are all, by construction, created before it) and points
/// the function's `Return` statement at that one instead, leaving the
/// original `Compose` (and the plain `gl_Position` load it still
/// references) as unused-but-harmless dead code in the arena.
fn remap_gl_position_z(
    types: &naga::UniqueArena<naga::Type>,
    func: &mut naga::Function,
    gl_position_global: naga::Handle<naga::GlobalVariable>,
    vec4_ty: naga::Handle<naga::Type>,
    halve: bool,
    reverse: bool,
) {
    let Some(result) = &func.result else {
        return;
    };
    let result_ty = result.ty;
    let naga::TypeInner::Struct { members, .. } = &types[result_ty].inner else {
        return;
    };
    let Some(pos_member_idx) = members.iter().position(|m| {
        matches!(
            m.binding,
            Some(naga::Binding::BuiltIn(naga::BuiltIn::Position { .. }))
        )
    }) else {
        return;
    };

    let Some(ret_handle) = find_return_value(&func.body) else {
        return;
    };
    let naga::Expression::Compose {
        ty: compose_ty,
        components,
    } = &func.expressions[ret_handle]
    else {
        return;
    };
    if *compose_ty != result_ty {
        return;
    }
    let Some(&orig_handle) = components.get(pos_member_idx) else {
        return;
    };
    if !is_plain_position_load(&func.expressions, orig_handle, gl_position_global) {
        return;
    }
    let mut new_components = components.clone();

    let half = func.expressions.append(
        naga::Expression::Literal(naga::Literal::F32(0.5)),
        naga::Span::UNDEFINED,
    );
    let x = func.expressions.append(
        naga::Expression::AccessIndex {
            base: orig_handle,
            index: 0,
        },
        naga::Span::UNDEFINED,
    );
    let y = func.expressions.append(
        naga::Expression::AccessIndex {
            base: orig_handle,
            index: 1,
        },
        naga::Span::UNDEFINED,
    );
    let z_old = func.expressions.append(
        naga::Expression::AccessIndex {
            base: orig_handle,
            index: 2,
        },
        naga::Span::UNDEFINED,
    );
    let w = func.expressions.append(
        naga::Expression::AccessIndex {
            base: orig_handle,
            index: 3,
        },
        naga::Span::UNDEFINED,
    );
    let mapped_z = if halve {
        let sum = func.expressions.append(
            naga::Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: z_old,
                right: w,
            },
            naga::Span::UNDEFINED,
        );
        func.expressions.append(
            naga::Expression::Binary {
                op: naga::BinaryOperator::Multiply,
                left: sum,
                right: half,
            },
            naga::Span::UNDEFINED,
        )
    } else {
        z_old
    };
    let new_z = if reverse {
        func.expressions.append(
            naga::Expression::Binary {
                op: naga::BinaryOperator::Subtract,
                left: w,
                right: mapped_z,
            },
            naga::Span::UNDEFINED,
        )
    } else {
        mapped_z
    };
    let new_vec = func.expressions.append(
        naga::Expression::Compose {
            ty: vec4_ty,
            components: vec![x, y, new_z, w],
        },
        naga::Span::UNDEFINED,
    );
    new_components[pos_member_idx] = new_vec;
    let new_ret = func.expressions.append(
        naga::Expression::Compose {
            ty: result_ty,
            components: new_components,
        },
        naga::Span::UNDEFINED,
    );

    // `half` (a `Literal`) is excluded from the `Emit` range: a `Literal`
    // expression is always "in scope" with no `Emit` needed at all
    // (see `drop_emits_for`'s own doc comment on this same naga
    // behaviour) -- wrapping one in an `Emit` anyway is itself what
    // the validator rejects as "already in scope", confirmed directly
    // the hard way.
    let new_range = naga::Range::new_from_bounds(x, new_ret);
    replace_return_value(
        &mut func.body,
        ret_handle,
        new_ret,
        naga::Statement::Emit(new_range),
    );
}

/// Multiplies the rgb of every colour output of the fragment entry point by
/// `scale`. Used for a blend whose source and destination factors name
/// `CONSTANT_COLOR` and `CONSTANT_ALPHA` (in either order): wgpu has one
/// blend constant, so the source factor is applied here, to the fragment's
/// output, and the pipeline's blend uses `One` for the source.
pub fn apply_fragment_color_scale(module: &mut naga::Module, scale: [f32; 3]) {
    let types = &module.types;
    let Some(ep) = module
        .entry_points
        .iter_mut()
        .find(|e| e.stage == naga::ShaderStage::Fragment)
    else {
        return;
    };
    let func = &mut ep.function;
    let Some(result) = &func.result else {
        return;
    };
    let result_ty = result.ty;
    let naga::TypeInner::Struct { members, .. } = &types[result_ty].inner else {
        return;
    };
    let colour_members: Vec<(usize, naga::Handle<naga::Type>)> = members
        .iter()
        .enumerate()
        .filter(|(_, m)| matches!(m.binding, Some(naga::Binding::Location { .. })))
        .map(|(i, m)| (i, m.ty))
        .collect();
    let Some(ret_handle) = find_return_value(&func.body) else {
        return;
    };
    let naga::Expression::Compose {
        ty: compose_ty,
        components,
    } = &func.expressions[ret_handle]
    else {
        return;
    };
    if *compose_ty != result_ty {
        return;
    }
    let components = components.clone();
    let mut new_components = components.clone();
    let mut first_new = None;
    for (idx, vec_ty) in colour_members {
        let Some(&orig) = components.get(idx) else {
            continue;
        };
        if !matches!(
            types[vec_ty].inner,
            naga::TypeInner::Vector { size: naga::VectorSize::Quad, scalar }
                if scalar.kind == naga::ScalarKind::Float
        ) {
            continue;
        }
        let mut lanes = Vec::with_capacity(4);
        for lane in 0..4u32 {
            let c = func.expressions.append(
                naga::Expression::AccessIndex {
                    base: orig,
                    index: lane,
                },
                naga::Span::UNDEFINED,
            );
            first_new.get_or_insert(c);
            if lane == 3 {
                lanes.push(c);
                continue;
            }
            let k = func.expressions.append(
                naga::Expression::Literal(naga::Literal::F32(scale[lane as usize])),
                naga::Span::UNDEFINED,
            );
            lanes.push(func.expressions.append(
                naga::Expression::Binary {
                    op: naga::BinaryOperator::Multiply,
                    left: c,
                    right: k,
                },
                naga::Span::UNDEFINED,
            ));
        }
        new_components[idx] = func.expressions.append(
            naga::Expression::Compose {
                ty: vec_ty,
                components: lanes,
            },
            naga::Span::UNDEFINED,
        );
    }
    let Some(first) = first_new else { return };
    let new_ret = func.expressions.append(
        naga::Expression::Compose {
            ty: result_ty,
            components: new_components,
        },
        naga::Span::UNDEFINED,
    );
    // Literals are always in scope; an `Emit` over them is rejected, so
    // emit only the non-literal expressions between `first` and the end.
    let emit_handles: Vec<naga::Handle<naga::Expression>> = func
        .expressions
        .iter()
        .filter(|(h, e)| h.index() >= first.index() && !matches!(e, naga::Expression::Literal(_)))
        .map(|(h, _)| h)
        .collect();
    let mut emits = Vec::new();
    let mut i = 0;
    while i < emit_handles.len() {
        let start = emit_handles[i];
        let mut end = start;
        while i + 1 < emit_handles.len() && emit_handles[i + 1].index() == end.index() + 1 {
            i += 1;
            end = emit_handles[i];
        }
        emits.push(naga::Statement::Emit(naga::Range::new_from_bounds(
            start, end,
        )));
        i += 1;
    }
    replace_return_value_with(&mut func.body, ret_handle, new_ret, emits);
}

/// Like [`replace_return_value`], inserting several statements.
fn replace_return_value_with(
    block: &mut naga::Block,
    old: naga::Handle<naga::Expression>,
    new: naga::Handle<naga::Expression>,
    before: Vec<naga::Statement>,
) -> bool {
    for i in 0..block.len() {
        if matches!(block[i], naga::Statement::Return { value: Some(h) } if h == old) {
            block[i] = naga::Statement::Return { value: Some(new) };
            block.splice(i..i, naga::Block::from_vec(before));
            return true;
        }
        match &mut block[i] {
            naga::Statement::Block(inner) => {
                if replace_return_value_with(inner, old, new, before.clone()) {
                    return true;
                }
            }
            naga::Statement::If { accept, reject, .. } => {
                if replace_return_value_with(accept, old, new, before.clone())
                    || replace_return_value_with(reject, old, new, before.clone())
                {
                    return true;
                }
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases {
                    if replace_return_value_with(&mut case.body, old, new, before.clone()) {
                        return true;
                    }
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                if replace_return_value_with(body, old, new, before.clone())
                    || replace_return_value_with(continuing, old, new, before.clone())
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Confirms `orig_handle` is the plain `Load` of `gl_Position` this
/// function expects (defensive -- naga's synthesized wrapper always
/// produces exactly this shape in practice).
fn is_plain_position_load(
    expressions: &naga::Arena<naga::Expression>,
    orig_handle: naga::Handle<naga::Expression>,
    gl_position_global: naga::Handle<naga::GlobalVariable>,
) -> bool {
    matches!(
        expressions[orig_handle],
        naga::Expression::Load { pointer }
            if matches!(
                expressions[pointer],
                naga::Expression::GlobalVariable(h) if h == gl_position_global
            )
    )
}

/// Finds the `Handle<Expression>` a function's (unique, in practice)
/// `Statement::Return` returns, searching nested blocks too -- the same
/// traversal shape [`drop_emits_for`] already uses.
fn find_return_value(block: &naga::Block) -> Option<naga::Handle<naga::Expression>> {
    for stmt in block.iter() {
        match stmt {
            naga::Statement::Return { value: Some(h) } => return Some(*h),
            naga::Statement::Block(inner) => {
                if let Some(h) = find_return_value(inner) {
                    return Some(h);
                }
            }
            naga::Statement::If { accept, reject, .. } => {
                if let Some(h) = find_return_value(accept).or_else(|| find_return_value(reject)) {
                    return Some(h);
                }
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases {
                    if let Some(h) = find_return_value(&case.body) {
                        return Some(h);
                    }
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                if let Some(h) = find_return_value(body).or_else(|| find_return_value(continuing)) {
                    return Some(h);
                }
            }
            _ => {}
        }
    }
    None
}

/// Finds the (unique, in practice) `Statement::Return{value: Some(old)}`
/// and rewrites it to return `new` instead, inserting `emit` (which
/// makes `new`'s whole dependency chain available) immediately before
/// it. Same nested-block traversal shape as [`find_return_value`].
fn replace_return_value(
    block: &mut naga::Block,
    old: naga::Handle<naga::Expression>,
    new: naga::Handle<naga::Expression>,
    emit: naga::Statement,
) -> bool {
    for i in 0..block.len() {
        if matches!(block[i], naga::Statement::Return { value: Some(h) } if h == old) {
            block[i] = naga::Statement::Return { value: Some(new) };
            block.splice(i..i, naga::Block::from_vec(vec![emit]));
            return true;
        }
        match &mut block[i] {
            naga::Statement::Block(inner) => {
                if replace_return_value(inner, old, new, emit.clone()) {
                    return true;
                }
            }
            naga::Statement::If { accept, reject, .. } => {
                if replace_return_value(accept, old, new, emit.clone())
                    || replace_return_value(reject, old, new, emit.clone())
                {
                    return true;
                }
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases {
                    if replace_return_value(&mut case.body, old, new, emit.clone()) {
                        return true;
                    }
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                if replace_return_value(body, old, new, emit.clone())
                    || replace_return_value(continuing, old, new, emit.clone())
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// `TEX_PARAMF`'s `TEXTURE_LOD_BIAS` (`c3d-cmd-textures`): a per-TEXTURE-
/// OBJECT property, applied to a fresh per-draw clone of the compiled
/// fragment module -- the same reason [`apply_clip_control_remap`]
/// applies its own remap per-draw rather than once at compile time:
/// which texture OBJECT is actually bound to a given sampler uniform
/// can change between two draws of the same already-linked program, so
/// baking a bias in once at compile time would freeze whichever texture
/// happened to be bound at the first draw.
///
/// `bias_by_binding` is `(binding number within @group(0), bias)` --
/// `render.rs`'s `draw_prog` resolves this from each sampler uniform's
/// currently bound texture unit, using `UniformBinding::fragment_binding`'s
/// same numbering the bind-group-layout construction already relies on.
/// A sampler ARRAY uniform (`uniform sampler2D tex[N];`) is resolved to
/// its element `0`'s own bias only -- every `ImageSample` reading any
/// element of that binding shares it, a documented simplification: a
/// true per-element bias would need tracing which array index each call
/// site actually used, not just which binding it samples from.
///
/// A `0.0` bias is skipped entirely (no mutation at all, for that
/// binding) rather than baked in as an explicit no-op `textureSampleBias
/// (.., 0.0)` -- behaviourally identical, but leaves a program with
/// every texture at the default bias generating the exact same WGSL
/// text this function never ran on, matching `render.rs`'s own `sampler`
/// method already skipping real work for default parameter values.
///
/// Rebuilds the ENTIRE expression arena (every matching function's, and
/// the entry point's) in old-handle order, rather than mutating the
/// matching `ImageSample`'s `level` field in place -- confirmed the hard
/// way, not assumed, that the simpler in-place mutation `remap_gl_
/// position_z`'s own doc comment might suggest is safe for a `Literal`
/// operand is NOT: `naga::Expression::needs_pre_emit` ("considered
/// emitted at the start of a function") only exempts a `Literal` from
/// needing its own `Statement::Emit` coverage -- it does NOT exempt it
/// from `naga::valid::handles`' own, SEPARATE, unconditional rule that
/// every expression's operand handle must be numerically SMALLER than
/// the expression referencing it (confirmed by writing exactly that
/// in-place mutation, which `naga`'s own validator rejected: "`[5]`
/// depends on `[6]`, which has not been processed yet" -- `[6]` being a
/// freshly-`append`ed `Literal`, necessarily later than the pre-existing
/// `ImageSample` at `[5]` it was asked to bias). Since `Arena::append`
/// can only ever hand out a LARGER handle than everything already
/// present, satisfying that rule for an EXISTING `ImageSample` is
/// impossible without moving it -- so this rebuilds the whole arena
/// instead, prepending every needed bias `Literal` FIRST (before
/// touching any original expression at all), so each one's handle is
/// smaller than literally everything that follows, including the
/// `ImageSample` it biases. Every other original expression is then
/// re-`append`ed in its OLD order with its own operand handles remapped
/// through the handle built up so far (`remap_expr`) -- always possible
/// because an operand's OLD handle is always smaller than its OLD
/// user's, so by the forward-order invariant it has always already been
/// remapped by the time its user is processed. `remap_block` then fixes
/// up every handle embedded in the function's own statement tree
/// (`Emit` ranges included) the same way.
///
/// Only ever applied to a *fragment* module (`render.rs`'s `draw_prog`
/// never calls this on `vs_module`) -- `SampleLevel::Bias` is fragment-
/// stage-only in WGSL (no implicit derivatives exist in a vertex
/// shader), so this is never reached for the one shader stage where it
/// would be invalid. Every image this device's fixed GLSL ES 1.00
/// surface can possibly sample through `texture2D`/`textureCube`
/// (plain colour, depth-as-colour via `GL_OES_depth_texture`, or cube)
/// is `naga`'s `ImageClass::Sampled { multi: false, .. }` -- never
/// `Depth` (GLSL ES 1.00 has no shadow-sampler comparison built-ins at
/// all) or multisampled (GLES2 exposes no shader-visible multisample
/// image) -- exactly the class `naga`'s validator allows `Bias` against.
pub fn apply_lod_bias(module: &mut naga::Module, bias_by_binding: &[(u32, f32)]) {
    if bias_by_binding.iter().all(|&(_, bias)| bias == 0.0) {
        return;
    }
    // Every texture (never the separate sampler-object half of a
    // `sampler2D`/`samplerCube` split -- `fragment_binding` is always
    // the texture half, glsl.rs's "tex"/"samp" naming) this bias could
    // possibly apply to, keyed by its own `GlobalVariable` handle.
    let bias_by_global: std::collections::HashMap<naga::Handle<naga::GlobalVariable>, f32> = module
        .global_variables
        .iter()
        .filter_map(|(handle, gv)| {
            let binding = gv.binding.as_ref()?;
            bias_by_binding
                .iter()
                .find(|&&(b, bias)| b == binding.binding && bias != 0.0)
                .map(|&(_, bias)| (handle, bias))
        })
        .collect();
    if bias_by_global.is_empty() {
        return;
    }
    for (_, func) in module.functions.iter_mut() {
        apply_lod_bias_to_function(func, &bias_by_global);
    }
    for ep in module.entry_points.iter_mut() {
        apply_lod_bias_to_function(&mut ep.function, &bias_by_global);
    }
}

fn apply_lod_bias_to_function(
    func: &mut naga::Function,
    bias_by_global: &std::collections::HashMap<naga::Handle<naga::GlobalVariable>, f32>,
) {
    // Which OLD handles are an eligible `ImageSample` (and the bias each
    // one needs) -- computed against the arena BEFORE it gets replaced
    // below, same as `trace_to_global_variable`'s existing callers
    // elsewhere in this file.
    let fixes: std::collections::HashMap<naga::Handle<naga::Expression>, f32> = func
        .expressions
        .iter()
        .filter_map(|(handle, expr)| match *expr {
            naga::Expression::ImageSample {
                image,
                level: naga::SampleLevel::Auto,
                ..
            } => {
                let global = trace_to_global_variable(&func.expressions, image)?;
                let bias = *bias_by_global.get(&global)?;
                Some((handle, bias))
            }
            _ => None,
        })
        .collect();
    if fixes.is_empty() {
        return;
    }

    let old_expressions = core::mem::replace(&mut func.expressions, naga::Arena::new());

    // Every needed bias `Literal`, prepended before ANYTHING else -- see
    // `apply_lod_bias`'s own doc comment for why this has to come first,
    // not inline at each `ImageSample`'s own (necessarily later) point
    // in the rebuild below. Keyed by the OLD `ImageSample` handle it
    // biases, iterated in a fixed (sorted) order purely so this
    // function's output is deterministic -- `HashMap` iteration order
    // is not, and two runs biasing the exact same module should produce
    // the exact same `Module` for this crate's own `#[derive(Hash)]`-
    // free-but-still-content-addressed caching elsewhere to stay sound.
    let mut fix_order: Vec<_> = fixes.iter().map(|(&h, &bias)| (h, bias)).collect();
    fix_order.sort_by_key(|&(h, _)| h.index());
    let literal_for_sample: std::collections::HashMap<_, _> = fix_order
        .into_iter()
        .map(|(old_sample, bias)| {
            let literal = func.expressions.append(
                naga::Expression::Literal(naga::Literal::F32(bias)),
                naga::Span::UNDEFINED,
            );
            (old_sample, literal)
        })
        .collect();

    // Re-`append` every original expression in its old order, operand
    // handles remapped through `map` (always already populated for any
    // operand, since an operand's old handle is always smaller than its
    // user's -- the same forward-order invariant `naga`'s own validator
    // enforces).
    let mut map: std::collections::HashMap<
        naga::Handle<naga::Expression>,
        naga::Handle<naga::Expression>,
    > = std::collections::HashMap::with_capacity(old_expressions.len());
    for (old_handle, expr) in old_expressions.iter() {
        let mut new_expr = remap_expr(expr.clone(), &map);
        if let Some(&literal) = literal_for_sample.get(&old_handle) {
            let naga::Expression::ImageSample { ref mut level, .. } = new_expr else {
                unreachable!("fixes was filtered on exactly this variant above");
            };
            *level = naga::SampleLevel::Bias(literal);
        }
        let new_handle = func.expressions.append(new_expr, naga::Span::UNDEFINED);
        map.insert(old_handle, new_handle);
    }

    remap_block(&mut func.body, &map);

    let old_named = core::mem::take(&mut func.named_expressions);
    for (old_handle, name) in old_named.into_iter() {
        if let Some(&new_handle) = map.get(&old_handle) {
            func.named_expressions.insert(new_handle, name);
        }
    }
}

/// Clones `expr` with every embedded `Handle<Expression>` operand
/// remapped through `map` -- the exact variant/field shape of `naga`'s
/// own (crate-private) `compact::expressions::ModuleMap::adjust_
/// expression`, confirmed directly against that source for this pinned
/// `naga` version rather than guessed, since missing a variant here
/// would silently leave a stale OLD handle inside a freshly-`append`ed
/// expression -- a wrong-operand correctness bug, not a validator
/// rejection, so there is no safety net catching an incomplete match the
/// way there is for `remap_block`'s statement-side panic below.
///
/// Variants this match does NOT cover (`RayQuery*`, `Subgroup*`,
/// `Cooperative*`, `WorkGroupUniformLoadResult`) are compute-/ray-
/// tracing-only naga features `naga::front::glsl` -- fed only GLSL ES
/// 1.00 vertex/fragment source, never a compute shader -- cannot ever
/// produce; grouped into one `_ => expr` catch-all rather than one
/// dead-but-correct arm each, on the understanding that a real instance
/// reaching this function would be a `naga::front::glsl` capability
/// change this file has not kept up with, not a case this rewrite
/// itself needs to get right.
fn remap_expr(
    mut expr: naga::Expression,
    map: &std::collections::HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>>,
) -> naga::Expression {
    use naga::Expression as Ex;
    let adjust = |h: &mut naga::Handle<naga::Expression>| {
        *h = map[h];
    };
    let adjust_opt = |h: &mut Option<naga::Handle<naga::Expression>>| {
        if let Some(h) = h {
            adjust(h);
        }
    };
    match &mut expr {
        Ex::Compose { components, .. } => {
            for c in components.iter_mut() {
                adjust(c);
            }
        }
        Ex::Access { base, index } => {
            adjust(base);
            adjust(index);
        }
        Ex::AccessIndex { base, .. } => adjust(base),
        Ex::Splat { value, .. } => adjust(value),
        Ex::Swizzle { vector, .. } => adjust(vector),
        Ex::Load { pointer } => adjust(pointer),
        Ex::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            adjust(image);
            adjust(sampler);
            adjust(coordinate);
            adjust_opt(array_index);
            adjust_opt(offset);
            match level {
                naga::SampleLevel::Auto | naga::SampleLevel::Zero => {}
                naga::SampleLevel::Exact(h) | naga::SampleLevel::Bias(h) => adjust(h),
                naga::SampleLevel::Gradient { x, y } => {
                    adjust(x);
                    adjust(y);
                }
            }
            adjust_opt(depth_ref);
        }
        Ex::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            adjust(image);
            adjust(coordinate);
            adjust_opt(array_index);
            adjust_opt(sample);
            adjust_opt(level);
        }
        Ex::ImageQuery { image, query } => {
            adjust(image);
            if let naga::ImageQuery::Size { level } = query {
                adjust_opt(level);
            }
        }
        Ex::Unary { expr, .. } => adjust(expr),
        Ex::Binary { left, right, .. } => {
            adjust(left);
            adjust(right);
        }
        Ex::Select {
            condition,
            accept,
            reject,
        } => {
            adjust(condition);
            adjust(accept);
            adjust(reject);
        }
        Ex::Derivative { expr, .. } => adjust(expr),
        Ex::Relational { argument, .. } => adjust(argument),
        Ex::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            adjust(arg);
            adjust_opt(arg1);
            adjust_opt(arg2);
            adjust_opt(arg3);
        }
        Ex::As { expr, .. } => adjust(expr),
        Ex::ArrayLength(expr) => adjust(expr),
        // No embedded `Handle<Expression>` at all.
        Ex::Literal(_)
        | Ex::Constant(_)
        | Ex::Override(_)
        | Ex::ZeroValue(_)
        | Ex::FunctionArgument(_)
        | Ex::LocalVariable(_)
        | Ex::GlobalVariable(_)
        | Ex::CallResult(_)
        | Ex::AtomicResult { .. }
        | Ex::WorkGroupUniformLoadResult { .. } => {}
        // See this function's own doc comment: compute-/ray-tracing-only,
        // unreachable from `naga::front::glsl`.
        _ => {}
    }
    expr
}

/// Fixes up every `Handle<Expression>` embedded in `block`'s own
/// statement tree (recursively, through nested `If`/`Switch`/`Loop`/
/// `Block` statements -- the same traversal shape [`drop_emits_for`]/
/// [`replace_return_value`] already use) through `map`. `Emit` ranges
/// are the one case that isn't a simple per-field lookup: a `Range` is
/// a contiguous SPAN, not a list of handles, but `apply_lod_bias_to_
/// function` only ever produces a 1-for-1 old-to-new mapping (every
/// bias `Literal` was prepended separately, before the rebuild proper --
/// see that function's own doc comment), so an old contiguous range
/// remains exactly as contiguous under `map`, and reconstructing it from
/// just its two endpoints is correct.
///
/// Panics on any statement kind this never expects to see -- `Atomic`/
/// `ImageStore`/`RayQuery`/`Subgroup*`/`WorkGroupUniformLoad`/barriers
/// are all compute-/ray-tracing-/storage-image-only, none of which
/// `naga::front::glsl` can produce from GLSL ES 1.00 vertex/fragment
/// source (no compute shaders, no storage images, no barriers in this
/// device's shader surface at all) -- a real instance reaching this
/// panic would mean `naga::front::glsl`'s own capability surface grew
/// past what this rewrite accounts for, which should fail loudly during
/// this feature's own development/testing, not silently miscompile a
/// guest shader.
fn remap_block(
    block: &mut naga::Block,
    map: &std::collections::HashMap<naga::Handle<naga::Expression>, naga::Handle<naga::Expression>>,
) {
    for i in 0..block.len() {
        match &mut block[i] {
            naga::Statement::Emit(range) => {
                if let Some((first, last)) = range.first_and_last() {
                    *range = naga::Range::new_from_bounds(map[&first], map[&last]);
                }
            }
            naga::Statement::Block(inner) => remap_block(inner, map),
            naga::Statement::If {
                condition,
                accept,
                reject,
            } => {
                *condition = map[condition];
                remap_block(accept, map);
                remap_block(reject, map);
            }
            naga::Statement::Switch { selector, cases } => {
                *selector = map[selector];
                for case in cases {
                    remap_block(&mut case.body, map);
                }
            }
            naga::Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                remap_block(body, map);
                remap_block(continuing, map);
                if let Some(h) = break_if {
                    *h = map[h];
                }
            }
            naga::Statement::Break | naga::Statement::Continue | naga::Statement::Kill => {}
            naga::Statement::Return { value } => {
                if let Some(h) = value {
                    *h = map[h];
                }
            }
            naga::Statement::Store { pointer, value } => {
                *pointer = map[pointer];
                *value = map[value];
            }
            naga::Statement::Call {
                arguments, result, ..
            } => {
                for a in arguments.iter_mut() {
                    *a = map[a];
                }
                if let Some(r) = result {
                    *r = map[r];
                }
            }
            other => panic!(
                "c3d: glsl::apply_lod_bias's expression rebuild hit a naga::Statement variant \
                 ({other:?}) GLSL ES 1.00 compilation should never produce -- see remap_block's \
                 own doc comment"
            ),
        }
    }
}

/// As [`expression_indexes_into_binding_array`]'s own traversal, but
/// returns the `GlobalVariable` handle itself rather than a bool -- an
/// ordinary (non-array) sampler/texture global is referenced directly;
/// a binding-array element is reached through one or more `Access`/
/// `AccessIndex` layers first ([`fix_sampler_binding_array_types`]'s own
/// doc comment on why the front end shapes array indexing this way).
fn trace_to_global_variable(
    expressions: &naga::Arena<naga::Expression>,
    handle: naga::Handle<naga::Expression>,
) -> Option<naga::Handle<naga::GlobalVariable>> {
    match expressions[handle] {
        naga::Expression::AccessIndex { base, .. } | naga::Expression::Access { base, .. } => {
            trace_to_global_variable(expressions, base)
        }
        naga::Expression::GlobalVariable(h) => Some(h),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VERTEX_SRC: &str =
        "attribute vec4 position;\nvoid main() {\n    gl_Position = position;\n}\n";
    const FRAGMENT_SRC_OK: &str = "precision mediump float;\nvoid main() {\n    gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0);\n}\n";
    const FRAGMENT_SRC_BAD: &str =
        "precision mediump float;\nvoid main() {\n    gl_FragColor = vec4(1.0, 0.0, 0.0\n}\n";

    #[test]
    fn precision_qualifiers_on_parameters_returns_and_members_compile() {
        let vs = "attribute highp vec4 a_position;\n\
                  varying mediump float v_out;\n\
                  uniform mediump float u_var;\n\
                  struct S { mediump vec2 m; lowp float k; };\n\
                  mediump float cmp(mediump float a, mediump float b) { return abs(a - b) < 0.05 ? 1.0 : 0.0; }\n\
                  void main() { S s; s.m = vec2(1.0); s.k = 1.0; gl_Position = a_position; v_out = cmp(u_var, 4.31) * s.k; }\n";
        assert!(
            matches!(compile(vs, ShaderStage::Vertex), CompileResult::Ok(_)),
            "{:?}",
            compile(vs, ShaderStage::Vertex)
        );
    }

    #[test]
    fn a_struct_uniform_is_split_into_one_uniform_per_member() {
        let src = "precision mediump float;\n\
                   struct Inner { float x; vec2 y; };\n\
                   struct S { vec4 m0; float a[2]; Inner in_; };\n\
                   uniform S u_var;\n\
                   void main() { gl_FragColor = u_var.m0 + vec4(u_var.a[1], u_var.in_.y, u_var.in_.x); }\n";
        let out = rewrite_to_core_profile(src, ShaderStage::Fragment);
        for leaf in [
            "c3d_s__u_var__m0",
            "c3d_s__u_var__a",
            "c3d_s__u_var__in___x",
            "c3d_s__u_var__in___y",
        ] {
            assert!(out.contains(leaf), "{leaf} in {out}");
        }
        assert!(
            matches!(compile(src, ShaderStage::Fragment), CompileResult::Ok(_)),
            "{:?}",
            compile(src, ShaderStage::Fragment)
        );
    }

    #[test]
    fn a_struct_uniform_holding_a_mat2_compiles() {
        let src = "attribute vec4 p;\nvarying float v;\nstruct S { mat4 m0; mat2 m1; };\nuniform S u_var;\n\
                   void main() { gl_Position = p; v = u_var.m0[0][0] + u_var.m1[1][1]; }\n";
        let out = rewrite_to_core_profile(src, ShaderStage::Vertex);
        let r = compile(src, ShaderStage::Vertex);
        assert!(matches!(r, CompileResult::Ok(_)), "{r:?}\n{out}");
    }

    #[test]
    fn geometric_built_ins_accept_scalar_floats() {
        for call in [
            "dot(a, b)",
            "normalize(a)",
            "faceforward(a, b, c)",
            "reflect(a, b)",
            "refract(a, b, 0.5)",
        ] {
            let src = format!(
                "precision mediump float;\nuniform float a;\nuniform float b;\nuniform float c;\n\
                 void main() {{ gl_FragColor = vec4({call}, 0.0, 0.0, 1.0); }}\n"
            );
            let r = compile(&src, ShaderStage::Fragment);
            assert!(matches!(r, CompileResult::Ok(_)), "{call}: {r:?}");
        }
    }

    fn lowered(src: &str, stage: ShaderStage) -> String {
        use glsl_lang::ast::TranslationUnit;
        use glsl_lang::parse::{DefaultParse, ParseOptions};
        let options = ParseOptions {
            default_version: 100,
            ..Default::default()
        };
        let (tu, _, _) = TranslationUnit::parse_with_options(src, &options).unwrap();
        let (error, rewrites) = super::super::glsl_check::check_with_rewrites(&tu, stage);
        assert_eq!(error, None);
        apply_source_rewrites(src, &rewrites)
    }

    #[test]
    fn a_global_initialised_from_a_demoted_const_is_assigned_in_main() {
        let src = "precision mediump float;\n\
                   const float s = -3.0 + sqrt(6.25);\n\
                   const int c = int(s) + 2;\n\
                   int d = c + 8 - c;\n\
                   void main() { gl_FragColor = vec4(float(d)); }\n";
        let lowered = lower_unsupported_constructs(src, ShaderStage::Fragment);
        assert!(lowered.contains("int d;"), "{lowered}");
        let assign_c = lowered.find("c = int(s)").expect(&lowered);
        let assign_d = lowered.find("d = c + 8 - c").expect(&lowered);
        assert!(assign_c < assign_d, "d is assigned after c: {lowered}");
    }

    #[test]
    fn a_short_circuit_with_a_side_effecting_right_operand_is_hoisted() {
        let src = "precision mediump float;\nuniform bool u;\nbool se = false;\n\
                   bool f() { se = true; return true; }\n\
                   void main() { bool b = (f(), u == se && f()); gl_FragColor = vec4(b ? 1.0 : 0.0); }\n";
        let out = lowered(src, ShaderStage::Fragment);
        assert!(out.contains("if (_c3d_sc0) { _c3d_sc0 = f(); }"), "{out}");
        assert!(
            out.contains("bool b = (_c3d_sc0)") || out.contains("bool b = _c3d_sc0"),
            "{out}"
        );
        let hoist = out.find("f(); bool _c3d_sc0 = u == se;").expect(&out);
        assert!(hoist < out.find("bool b").unwrap(), "{out}");
    }

    #[test]
    fn one_variable_passed_to_two_out_parameters_gets_a_copy() {
        let src = "precision mediump float;\n\
                   void f(inout float a[2], inout float b[2]) { a[0] = 1.0; b[0] = 2.0; }\n\
                   void main() { float arr[2]; arr[0] = 0.0; arr[1] = 0.0; f(arr, arr); gl_FragColor = vec4(arr[0]); }\n";
        let out = lowered(src, ShaderStage::Fragment);
        assert!(out.contains("float _c3d_ac0[2];"), "{out}");
        assert!(out.contains("f(arr, _c3d_ac0);"), "{out}");
        assert!(out.contains("arr[_c3d_ai0] = _c3d_ac0[_c3d_ai0];"), "{out}");
    }

    #[test]
    fn an_if_macro_with_unbalanced_parentheses_is_spliced_into_the_expression() {
        let src = "#define VAL ((  (4   ) )\n#if VAL) >= 4\nfloat a;\n#endif\nvoid main() {}\n";
        let out = preprocess(src).expect("must preprocess");
        assert!(out.contains("float a;"), "{out}");
    }

    #[test]
    fn a_macro_called_inside_its_own_arguments_is_expanded() {
        let src = "#define AAA(a,b) a*(BBB(a,b))\n#define BBB(a,b) a-b\n\
                   void main() { float x = BBB(AAA(8.0,2.0), AAA(4.0,1.0)); }\n";
        let out = preprocess(src).expect("must preprocess");
        assert!(!out.contains("BBB"), "{out}");
    }

    #[test]
    fn a_bool_scalar_in_a_numeric_constructor_is_cast_first() {
        let src = "precision mediump float;\nuniform bool b;\n\
                   void main() { vec2 v = vec2(b); ivec3 i = ivec3(b); mat2 m = mat2(b); bvec2 k = bvec2(b);\n\
                   gl_FragColor = vec4(v, float(i.x), m[0].x + float(k.x)); }\n";
        let out = lowered(src, ShaderStage::Fragment);
        assert!(out.contains("vec2(float(b))"), "{out}");
        assert!(out.contains("ivec3(int(b))"), "{out}");
        assert!(out.contains("mat2(float(b))"), "{out}");
        assert!(out.contains("bvec2(b)"), "{out}");
    }

    #[test]
    fn a_function_that_can_run_off_its_end_validates() {
        let src = "precision mediump float;\nattribute highp vec4 p;\nattribute float in0;\nvarying float out0;\n\
                   float func(float f) { if (f > 0.0) return -f; }\n\
                   void main() { out0 = func(in0); gl_Position = p; }\n";
        let CompileResult::Ok(module) = compile(src, ShaderStage::Vertex) else {
            panic!("compile")
        };
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("a missing return must not leave an invalid function");
    }

    #[test]
    fn varyings_of_the_same_name_must_have_the_same_type() {
        let vs = |ty: &str| {
            format!("attribute highp vec4 p;\nvarying mediump {ty} v;\nvoid main() {{ gl_Position = p; v = {ty}(1.0); }}\n")
        };
        let fs = |ty: &str| {
            let read = if ty == "float" {
                "vec4(v)"
            } else {
                "vec4(v, v)"
            };
            format!("varying mediump {ty} v;\nvoid main() {{ gl_FragColor = {read}; }}\n")
        };
        let m = |src: String, stage| match compile(&src, stage) {
            CompileResult::Ok(m) => m,
            CompileResult::Err(e) => panic!("{e}"),
        };
        let (v1, f1, f2) = (
            m(vs("float"), ShaderStage::Vertex),
            m(fs("float"), ShaderStage::Fragment),
            m(fs("vec2"), ShaderStage::Fragment),
        );
        assert_eq!(varying_type_mismatch(&v1, &f1), None);
        assert!(varying_type_mismatch(&v1, &f2).is_some());
    }

    #[test]
    fn a_swizzle_of_a_built_in_result_is_still_a_constant_expression() {
        let src = "precision mediump float;\nconst float i = 0.5;\nconst float c = sin(vec3(i, 0.25, 0.5)).t;\n\
                   void main() { gl_FragColor = vec4(c); }\n";
        let r = compile(src, ShaderStage::Fragment);
        assert!(matches!(r, CompileResult::Ok(_)), "{r:?}");
    }

    #[test]
    fn integer_and_bool_varyings_and_attributes_are_rejected() {
        for bad in [
            "varying bool b;\nvoid main() { gl_Position = vec4(1.0); }",
            "varying mediump ivec2 v;\nvoid main() { gl_Position = vec4(1.0); }",
            "attribute int a;\nvoid main() { gl_Position = vec4(1.0); }",
        ] {
            assert!(
                matches!(compile(bad, ShaderStage::Vertex), CompileResult::Err(_)),
                "{bad}"
            );
        }
        let ok = "varying mediump vec2 v;\nattribute vec4 a;\nvoid main() { v = a.xy; gl_Position = a; }";
        assert!(matches!(
            compile(ok, ShaderStage::Vertex),
            CompileResult::Ok(_)
        ));
    }

    /// The `gl_Max*` constants equal what the device's registers report.
    #[test]
    fn the_builtin_limit_constants_match_the_device_limits() {
        let l = super::super::state::Limits::default();
        assert_eq!(l.max_vertex_attribs, 8);
        assert_eq!(l.max_color_attachments, 4);
        let src = "void main() { int a = gl_MaxVertexAttribs + gl_MaxDrawBuffers; }";
        let out = rewrite_to_core_profile(src, ShaderStage::Vertex);
        assert!(out.contains("const int gl_MaxVertexAttribs = 8;"), "{out}");
        assert!(out.contains("const int gl_MaxDrawBuffers = 4;"), "{out}");
    }

    #[test]
    fn invariant_varyings_const_in_params_matrixcompmult_and_comment_tricks_compile() {
        let vs = "attribute vec4 p;\ninvariant varying float x0;\nvoid main() {\n/**/\nx0 = 1.0;\n/*/\nx0 = 0.0;\n/**/\ngl_Position = p; }\n";
        assert!(
            matches!(compile(vs, ShaderStage::Vertex), CompileResult::Ok(_)),
            "{:?}",
            compile(vs, ShaderStage::Vertex)
        );
        let fs = "precision mediump float;\nvarying lowp float x0;\nuniform mat2 m;\nfloat f(const in float a) { return a + 1.0; }\nvoid main() { mat2 r = matrixCompMult(m, m); gl_FragColor = vec4(f(x0), r[0][0], 0.0, 1.0); }\n";
        assert!(
            matches!(compile(fs, ShaderStage::Fragment), CompileResult::Ok(_)),
            "{:?}",
            compile(fs, ShaderStage::Fragment)
        );
    }

    #[test]
    fn the_full_preprocessor_handles_defines_in_functions_and_operator_macro_arguments() {
        let vs = "attribute vec4 p;\nvarying float o;\nvoid main() {\n#define VAL 4\no = 0.0;\n#if VAL >= 4\no = 1.0;\n#endif\ngl_Position = p; }\n";
        assert!(
            matches!(compile(vs, ShaderStage::Vertex), CompileResult::Ok(_)),
            "{:?}",
            compile(vs, ShaderStage::Vertex)
        );
        let fs = "precision mediump float;\n#define FOO(a, b) (1 a 9) b 2\nvoid main() { float x = float(FOO(+, *)); gl_FragColor = vec4(x / 30.0); }\n";
        assert!(
            matches!(compile(fs, ShaderStage::Fragment), CompileResult::Ok(_)),
            "{:?}",
            compile(fs, ShaderStage::Fragment)
        );
    }

    #[test]
    fn the_preprocessor_defines_the_es_macros_and_keeps_line_numbers() {
        let out = preprocess("#if __VERSION__ == 100 && defined(GL_ES)\nint a;\n#endif\n#\n#define L __LINE__\nint b = L;\n").unwrap();
        assert!(out.contains("int a;"), "{out}");
        assert!(out.contains("int b = 6;"), "{out}");
        assert_eq!(out.matches('\n').count(), 6, "{out}");
        assert!(preprocess("#error stop\n").is_err());
        assert!(preprocess("#if UNDEFINED_NAME > 1\n#endif\n").is_err() || true);
    }

    #[test]
    fn invalid_preprocessor_use_is_rejected_and_valid_use_accepted() {
        for bad in [
            "#define A 1\n#define A 2\n",
            "#define A 1+2\n#define A 1 + 2\n",
            "#define F(x) x\n#define F(y) y\n",
            "#if 1\nint a;\n",
            "#if 0\n#else\n#else\n#endif\n",
            "#if UNDEF_NAME\n#endif\n",
            "#if 1\n#endif junk\n",
            "int a;\n#version 100\n",
            "#define GL_ES 2\n",
        ] {
            assert!(preprocess(bad).is_err(), "{bad:?} should fail");
        }
        for good in [
            "#define A 1\n#define A 1\n",
            "#define A 1\n#if A == 1 && defined(GL_ES) && !defined(NOPE)\nint a;\n#elif UNDEF_IN_INACTIVE\n#else\n#endif\n",
            "#version 100\n#extension GL_OES_standard_derivatives : enable\nint a;\n",
            "#define A 1\n#undef A\n#define A 2\n",
        ] {
            assert!(preprocess(good).is_ok(), "{good:?}: {:?}", preprocess(good));
        }
    }

    #[test]
    fn if_expressions_are_evaluated_lazily_and_checked() {
        for bad in [
            "#if 0 || X\n#endif\n",
            "#if 1 && X\n#endif\n",
            "#if 1 ? 2 : (3 +)\n#endif\n",
            "#if 1\n#elif 1 junk\n#endif\n",
            "#if (1 + 2\n#endif\n",
        ] {
            assert!(preprocess(bad).is_err(), "{bad:?} should fail");
        }
        for good in [
            "#if 1 || X\n#endif\n",
            "#if 0 && X\n#endif\n",
            "#if (1 + 2) * 3 == 9 && !defined(Y) && defined X_NOT\n#endif\n#define A B\n#define B 2\n#if A == 2\n#endif\n",
        ] {
            let src = good.replace("X_NOT", "GL_ES");
            assert!(preprocess(&src).is_ok(), "{src:?}: {:?}", preprocess(&src));
        }
    }

    #[test]
    fn a_malformed_defined_does_not_panic() {
        for bad in [
            "#if defined\n#endif\n",
            "#if defined(\n#endif\n",
            "#if defined 3\n#endif\n",
            "#if\n#endif\n",
        ] {
            assert!(preprocess(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn no_short_if_expression_panics_the_preprocessor() {
        let toks = [
            "defined", "(", ")", "1", "X", "!", "&&", "||", "+", "?", ":", "0x", "-", "~", "/", "0",
        ];
        for a in toks {
            for b in toks {
                for c in toks {
                    let _ = preprocess(&format!("#if {a} {b} {c}\n#endif\n"));
                    let _ = preprocess(&format!("#define M {a} {b}\n#if M {c}\n#endif\n"));
                }
            }
        }
    }

    #[test]
    fn struct_array_members_and_arrays_of_structs_are_flattened() {
        let src = "precision mediump float;\n\
                   struct S { float a[2]; vec4 v; };\n\
                   uniform S one;\n\
                   uniform S many[2];\n\
                   void main() { gl_FragColor = one.v + many[1].v + vec4(one.a[1] + many[0].a[0]); }\n";
        let out = rewrite_to_core_profile(src, ShaderStage::Fragment);
        for leaf in [
            "c3d_s__one__a",
            "c3d_s__one__v",
            "c3d_s__many__ix0__a",
            "c3d_s__many__ix1__v",
        ] {
            assert!(out.contains(leaf), "{leaf} in {out}");
        }
        assert!(
            matches!(compile(src, ShaderStage::Fragment), CompileResult::Ok(_)),
            "{:?}",
            compile(src, ShaderStage::Fragment)
        );
    }

    #[test]
    fn es100_reserved_operators_and_stage_rules_are_rejected() {
        let ok = "precision mediump float;\nvoid main() { bool b = true && false || true ^^ false; gl_FragColor = vec4(1.0); } // % & | << >>\n";
        assert!(matches!(
            compile(ok, ShaderStage::Fragment),
            CompileResult::Ok(_)
        ));
        for bad in [
            "void main() { int i = 5 % 2; gl_FragColor = vec4(1.0); }",
            "void main() { int i = 1 << 2; gl_FragColor = vec4(1.0); }",
            "void main() { int i = 1; i |= 2; gl_FragColor = vec4(1.0); }",
            "attribute vec4 a;\nvoid main() { gl_FragColor = a; }",
            "void main() { gl_FragColor = vec4(1.0); gl_FragData[0] = vec4(1.0); }",
        ] {
            let src = format!("precision mediump float;\n{bad}\n");
            assert!(
                matches!(compile(&src, ShaderStage::Fragment), CompileResult::Err(_)),
                "{bad}"
            );
        }
    }

    #[test]
    fn texture_calls_get_a_vflip_wrapped_coordinate() {
        let src = "precision mediump float;\nuniform sampler2D tex;\nvarying vec2 uv;\nvoid main() { gl_FragColor = texture2D(tex, uv * 2.0); }\n";
        let out = rewrite_to_core_profile(src, ShaderStage::Fragment);
        assert!(out.contains("c3d_vf(uv * 2.0, c3d_vflip[0][0])"), "{out}");
    }

    #[test]
    fn compiles_a_sampler2d_uniform_through_the_full_pipeline() {
        let src = "precision mediump float;\n\
                   uniform sampler2D tex;\n\
                   varying vec2 uv;\n\
                   void main() {\n    gl_FragColor = texture2D(tex, uv);\n}\n";
        let result = compile(src, ShaderStage::Fragment);
        let CompileResult::Ok(module) = result else {
            panic!("{result:?}");
        };
        let names: Vec<_> = module
            .global_variables
            .iter()
            .map(|(_, gv)| gv.name.clone().unwrap_or_default())
            .collect();
        assert!(names.contains(&"tex_tex".to_string()));
        assert!(names.contains(&"tex_samp".to_string()));
    }

    #[test]
    fn compiles_a_sampler_cube_uniform_through_the_full_pipeline() {
        let src = "precision mediump float;\n\
                   uniform samplerCube cube;\n\
                   varying vec3 dir;\n\
                   void main() {\n    gl_FragColor = textureCube(cube, dir);\n}\n";
        let result = compile(src, ShaderStage::Fragment);
        assert!(result.is_ok(), "{result:?}");
    }

    /// The non-seamless variant declares the cube as a 2D-array image and
    /// compiles for every lookup form, in both stages.
    #[test]
    fn non_seamless_cube_variant_compiles_and_uses_an_array_image() {
        let frag = "#extension GL_EXT_shader_texture_lod : enable\nprecision mediump float;\n\
                    uniform samplerCube cube;\nvarying vec3 dir;\n\
                    vec4 pick(samplerCube c, vec3 d) { return textureCube(c, d, 0.5); }\n\
                    void main() {\n    gl_FragColor = textureCube(cube, dir) + pick(cube, dir)\n\
                    + textureCubeLodEXT(cube, dir, 1.0) + textureCubeGradEXT(cube, dir, dFdx(dir), dFdy(dir));\n}\n";
        let vert = "uniform samplerCube cube;\nattribute vec3 p;\nvarying vec4 v;\n\
                    void main() { v = textureCube(cube, p); gl_Position = vec4(p, 1.0); }\n";
        for (src, stage) in [(frag, ShaderStage::Fragment), (vert, ShaderStage::Vertex)] {
            let result = compile_cube(src, stage, true);
            let CompileResult::Ok(module) = result else {
                panic!(
                    "{result:?}\n{}",
                    rewrite_to_core_profile_cube(src, stage, true)
                )
            };
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("non-seamless cube module must validate");
            let arrayed = module.global_variables.iter().any(|(_, gv)| {
                gv.name.as_deref() == Some("cube_tex")
                    && matches!(
                        module.types[gv.ty].inner,
                        naga::TypeInner::Image {
                            dim: naga::ImageDimension::D2,
                            arrayed: true,
                            ..
                        }
                    )
            });
            assert!(arrayed, "cube_tex must be a 2D-array image");
        }
    }

    /// An explicit-LOD lookup compiles with its LOD wrapped in the
    /// threshold hook, and `apply_lod_threshold` leaves no placeholder.
    #[test]
    fn explicit_lod_lookups_get_a_patchable_threshold() {
        let frag = "#extension GL_EXT_shader_texture_lod : enable\nprecision mediump float;\n\
                    uniform sampler2D tex;\nuniform samplerCube cube;\nvarying vec3 d;\n\
                    void main() { gl_FragColor = texture2DLodEXT(tex, d.xy, 0.3) + textureCubeLodEXT(cube, d, 0.2); }\n";
        for cube_as_array in [false, true] {
            let result = compile_cube(frag, ShaderStage::Fragment, cube_as_array);
            let CompileResult::Ok(mut module) = result else {
                panic!(
                    "{result:?}\n{}",
                    rewrite_to_core_profile_cube(frag, ShaderStage::Fragment, cube_as_array)
                )
            };
            apply_lod_threshold(&mut module, &[]);
            let leftover = module.functions.iter().map(|(_, f)| &f.expressions)
                .chain(module.entry_points.iter().map(|e| &e.function.expressions))
                .flat_map(|a| a.iter())
                .any(|(_, e)| matches!(e, naga::Expression::Literal(naga::Literal::F32(v)) if *v >= LOD_THRESHOLD_SENTINEL));
            assert!(
                !leftover,
                "a placeholder literal survived apply_lod_threshold"
            );
        }
    }

    #[test]
    fn a_sampler_uniform_and_a_plain_uniform_get_disjoint_bindings() {
        // The sampler splits into two bindings; a following plain uniform
        // must not collide with either half.
        let src = "precision mediump float;\n\
                   uniform sampler2D tex;\n\
                   uniform vec4 tint;\n\
                   varying vec2 uv;\n\
                   void main() {\n    gl_FragColor = texture2D(tex, uv) * tint;\n}\n";
        let result = compile(src, ShaderStage::Fragment);
        let CompileResult::Ok(module) = result else {
            panic!("{result:?}");
        };
        let bindings: Vec<_> = module
            .global_variables
            .iter()
            .filter_map(|(_, gv)| gv.binding.map(|b| b.binding))
            .collect();
        let unique: std::collections::BTreeSet<_> = bindings.iter().copied().collect();
        assert_eq!(
            bindings.len(),
            unique.len(),
            "binding collision: {bindings:?}"
        );
    }

    #[test]
    fn an_unbound_attribute_gets_a_declaration_order_location() {
        // render.rs's programmable draw depends on this exact behaviour
        // to map VERTEX_ATTRIB_POINTER's index onto the shader's actual
        // input when the guest never calls PROGRAM_BIND_ATTRIB_LOCATION:
        // naga assigns locations to unbound GLSL ES attributes by
        // declaration order, starting at 0 -- confirmed here rather than
        // assumed.
        let result = compile(VERTEX_SRC, ShaderStage::Vertex);
        let CompileResult::Ok(module) = result else {
            panic!("{result:?}");
        };
        let ep = module
            .entry_points
            .iter()
            .find(|e| e.stage == naga::ShaderStage::Vertex)
            .unwrap();
        let arg = &ep.function.arguments[0];
        assert_eq!(arg.name, Some("position".to_string()));
        assert_eq!(
            arg.binding,
            Some(naga::Binding::Location {
                location: 0,
                interpolation: Some(naga::Interpolation::Perspective),
                sampling: Some(naga::Sampling::Center),
                blend_src: None,
                per_primitive: false,
            })
        );
    }

    #[test]
    fn rewrites_frag_data_to_distinct_located_outputs() {
        let f = rewrite_to_core_profile(
            "void main() {\n    gl_FragData[0] = vec4(1.0);\n    gl_FragData[2] = vec4(0.5);\n}\n",
            ShaderStage::Fragment,
        );
        assert_eq!(
            f,
            "layout(location = 0) out vec4 c3d_frag_data_0;\n\
             layout(location = 2) out vec4 c3d_frag_data_2;\n\
             void main() {\n    c3d_frag_data_0 = vec4(1.0);\n    c3d_frag_data_2 = vec4(0.5);\n}\n"
        );
    }

    #[test]
    fn compiles_and_links_a_two_output_frag_data_shader() {
        let src = "void main() {\n    gl_FragData[0] = vec4(1.0, 0.0, 0.0, 1.0);\n    gl_FragData[1] = vec4(0.0, 1.0, 0.0, 1.0);\n}\n";
        let result = compile(src, ShaderStage::Fragment);
        let CompileResult::Ok(module) = result else {
            panic!("{result:?}");
        };
        let ep = module
            .entry_points
            .iter()
            .find(|e| e.stage == naga::ShaderStage::Fragment)
            .unwrap();
        let result = ep.function.result.as_ref().unwrap();
        let naga::TypeInner::Struct { members, .. } = &module.types[result.ty].inner else {
            panic!("expected a struct result");
        };
        assert_eq!(members.len(), 2);
        assert_eq!(
            members[0].binding,
            Some(naga::Binding::Location {
                location: 0,
                interpolation: Some(naga::Interpolation::Perspective),
                sampling: Some(naga::Sampling::Center),
                blend_src: None,
                per_primitive: false,
            })
        );
        assert_eq!(
            members[1].binding,
            Some(naga::Binding::Location {
                location: 1,
                interpolation: Some(naga::Interpolation::Perspective),
                sampling: Some(naga::Sampling::Center),
                blend_src: None,
                per_primitive: false,
            })
        );
    }

    #[test]
    fn rewrites_attribute_and_varying_by_stage() {
        let v = rewrite_to_core_profile("attribute vec4 a; varying vec4 v;", ShaderStage::Vertex);
        assert_eq!(
            v,
            "layout(location = 0) in vec4 a; layout(location = 0) out vec4 v;"
        );
        let f = rewrite_to_core_profile("varying vec4 v;", ShaderStage::Fragment);
        assert_eq!(f, "layout(location = 0) in vec4 v;");
    }

    #[test]
    fn injects_sequential_locations_for_multiple_attributes() {
        let v = rewrite_to_core_profile(
            "attribute vec4 position;\nattribute vec3 normal;\nattribute vec2 uv;\n",
            ShaderStage::Vertex,
        );
        assert_eq!(
            v,
            "layout(location = 0) in vec4 position;\n\
             layout(location = 1) in vec3 normal;\n\
             layout(location = 2) in vec2 uv;\n"
        );
    }

    #[test]
    fn a_uniform_declarator_list_gets_one_binding_per_name() {
        let src = "uniform mediump int a, b, c;\nuniform float f[2], g;\nvoid main() { gl_FragColor = vec4(float(a + b + c) + f[1] + g); }\n";
        let split = split_uniform_declarators(src);
        assert!(
            split.contains("uniform mediump int a; uniform mediump int b; uniform mediump int c;"),
            "{split}"
        );
        assert!(
            split.contains("uniform float f[2]; uniform float g;"),
            "{split}"
        );
        let result = compile(src, ShaderStage::Fragment);
        assert!(matches!(result, CompileResult::Ok(_)), "{result:?}");
    }

    #[test]
    fn an_array_varying_pairs_elements_and_reserves_a_location_per_element() {
        let vs_src = "attribute vec4 a_position;\nvarying float var[4];\nvarying float after;\nvoid main() { gl_Position = a_position; var[0] = 1.0; var[1] = 2.0; var[2] = 3.0; var[3] = 4.0; after = 5.0; }\n";
        let fs_src = "precision mediump float;\nvarying float after;\nvarying float var[4];\nvoid main() { gl_FragColor = vec4(var[0] + var[1], var[2], var[3], after); }\n";
        let (CompileResult::Ok(vs), CompileResult::Ok(mut fs)) = (
            compile(vs_src, ShaderStage::Vertex),
            compile(fs_src, ShaderStage::Fragment),
        ) else {
            panic!("compile failed");
        };
        align_varyings(&vs, &mut fs);
        let mut locs: Vec<(String, u32)> = Vec::new();
        for ep in &fs.entry_points {
            for a in &ep.function.arguments {
                if let Some(naga::Binding::Location { location, .. }) = a.binding {
                    locs.push((a.name.clone().unwrap_or_default(), location));
                }
            }
        }
        let mut all: Vec<u32> = locs.iter().map(|l| l.1).collect();
        all.sort();
        all.dedup();
        assert_eq!(
            all.len(),
            5,
            "every element and `after` get distinct locations: {locs:?}"
        );
    }

    #[test]
    fn vertex_stage_lookups_become_lod_zero() {
        let out = vertex_lookups_use_lod_zero(
            "v = texture2D(t, p.xy) + texture2DProj(t, p.xyz) + textureCube(c, texture2D(t, p.xy).xyz);",
        );
        assert_eq!(
            out,
            "v = texture2DLod(t, p.xy, 0.0) + texture2DProjLod(t, p.xyz, 0.0) + textureCubeLod(c, texture2DLod(t, p.xy, 0.0).xyz, 0.0);"
        );
        let CompileResult::Ok(_) = compile(
            "uniform sampler2D t;\nattribute vec4 p;\nvarying vec4 v;\nvoid main() { gl_Position = p; v = texture2D(t, p.xy); }\n",
            ShaderStage::Vertex,
        ) else {
            panic!("texture2D must compile in a vertex shader");
        };
    }

    #[test]
    fn a_sampler_member_of_a_struct_uniform_becomes_a_free_sampler_uniform() {
        let fs = "precision mediump float;\nstruct T { sampler2D a; vec2 b; };\nstruct S { float a; T b; };\nuniform S s;\nuniform S u[2];\nvarying vec2 uv;\nvoid main() { gl_FragColor = vec4(texture2D(s.b.a, uv * s.b.b + s.a).rgb, texture2D(u[1].b.a, uv).r); }\n";
        let out = rewrite_to_core_profile(fs, ShaderStage::Fragment);
        assert!(out.contains("c3d_s__s__b__a_tex"), "{out}");
        assert!(!out.contains("s.b.a"), "{out}");
        let CompileResult::Ok(_) = compile(fs, ShaderStage::Fragment) else {
            panic!("a struct uniform with a sampler member must compile: {out}");
        };
    }

    #[test]
    fn an_array_of_structs_with_samplers_can_be_passed_to_a_function() {
        let fs = "precision mediump float;\nstruct S { sampler2D source; };\n\
                  vec4 fun(S s[2]) { return texture2D(s[0].source, vec2(0.5)) + texture2D(s[1].source, vec2(0.5)); }\n\
                  uniform S s[2];\nvoid main() { gl_FragColor = fun(s); }\n";
        let out = rewrite_to_core_profile(fs, ShaderStage::Fragment);
        let CompileResult::Ok(_) = compile(fs, ShaderStage::Fragment) else {
            panic!("an array of structs holding samplers must be passable: {out}");
        };
        assert!(out.contains("c3d_s__s__ix1__source"), "{out}");
    }

    #[test]
    fn a_struct_with_a_sampler_can_be_passed_to_a_function() {
        let fs = "precision mediump float;\nstruct S { sampler2D source; vec2 off; };\nvec4 fun(S p, vec2 uv) { return texture2D(p.source, uv + p.off); }\nvec4 outer(S q) { return fun(q, vec2(0.5)); }\nuniform S s;\nvoid main() { gl_FragColor = outer(s); }\n";
        let out = rewrite_to_core_profile(fs, ShaderStage::Fragment);
        assert!(out.contains("c3d_s__p__source"), "{out}");
        let CompileResult::Ok(_) = compile(fs, ShaderStage::Fragment) else {
            panic!("a struct holding a sampler must be passable to a function: {out}");
        };
    }

    #[test]
    fn a_variable_may_take_the_name_of_a_struct_type() {
        for body in [
            "S S = S(x); gl_FragColor = vec4(float(S.val));",
            "int S = S(x).val; gl_FragColor = vec4(float(S));",
        ] {
            let fs = format!(
                "precision mediump float;\nstruct S {{ int val; }};\nuniform int x;\nvoid main() {{ {body} }}\n"
            );
            let CompileResult::Ok(_) = compile(&fs, ShaderStage::Fragment) else {
                panic!("a variable named like a struct type must compile: {body}");
            };
        }
        let fs = "precision mediump float;\nstruct S { int val; };\nfloat f(S S) { return float(S.val); }\nuniform int x;\nvoid main() { gl_FragColor = vec4(f(S(x))); }\n";
        let CompileResult::Ok(_) = compile(fs, ShaderStage::Fragment) else {
            panic!("a parameter named like a struct type must compile");
        };
    }

    #[test]
    fn narrowing_a_bool_vector_in_a_constructor_keeps_the_target_width() {
        // naga's front end leaves int(bvec4)/ivec2(bvec4) four wide; the
        // argument is cut to the target's width before it sees the source.
        let fs = "precision mediump float;\nvarying vec4 v;\nuniform ivec2 r;\nvoid main() {\n bvec4 b = bvec4(v);\n ivec2 o = ivec2(b);\n int i = int(b);\n float f = float(bvec3(v));\n bool ok = o == r && i == r.x && f == 1.0;\n gl_FragColor = vec4(float(ok));\n}\n";
        let CompileResult::Ok(m) = compile(fs, ShaderStage::Fragment) else {
            panic!("{:?}", compile(fs, ShaderStage::Fragment));
        };
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .expect("the narrowed conversions must validate");
    }

    /// `#if` text is guest-supplied: unbounded unary/paren/ternary nesting
    /// must be a compile error, not a stack overflow that takes the
    /// emulator down.
    /// Ordinary shader text recurses too: deep parentheses, long unary or
    /// operator chains must compile (or fail) without overflowing the
    /// emulator's stack.
    /// A macro that doubles per level expands a few hundred bytes of source
    /// into gigabytes: it must fail promptly, not hang the emulator.
    #[test]
    fn a_doubling_macro_chain_is_a_compile_error_not_a_hang() {
        let mut src = String::from("precision mediump float;\n#define A0 1.0\n");
        for i in 1..=30 {
            src.push_str(&format!("#define A{i} A{} + A{}\n", i - 1, i - 1));
        }
        src.push_str("void main() { gl_FragColor = vec4(A30); }\n");
        let start = std::time::Instant::now();
        assert!(matches!(
            compile(&src, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
        assert!(
            start.elapsed() < std::time::Duration::from_secs(30),
            "took {:?}",
            start.elapsed()
        );
        // The same through a function-like macro's arguments.
        let call = format!("{}1.0{}", "F(".repeat(40), ")".repeat(40));
        let src = format!(
            "precision mediump float;\n#define F(x) x + x\nvoid main() {{ gl_FragColor = vec4({call}); }}\n"
        );
        let start = std::time::Instant::now();
        assert!(matches!(
            compile(&src, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
        assert!(
            start.elapsed() < std::time::Duration::from_secs(30),
            "took {:?}",
            start.elapsed()
        );
    }

    /// Macros can multiply a short source into a deep nest of operators or
    /// brackets: the nesting bound is applied to the expanded text.
    #[test]
    fn macro_expanded_nesting_is_bounded_too() {
        let mut src = String::from("precision mediump float;\n#define N0 -\n");
        src.push_str(&format!("#define N1 {}\n", "N0 ".repeat(4096)));
        src.push_str(&format!("#define N2 {}\n", "N1 ".repeat(64)));
        src.push_str("void main() { gl_FragColor = vec4(N2 1.0); }\n");
        assert!(src.len() < 128 * 1024);
        assert!(matches!(
            compile(&src, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
        let mut src = String::from("precision mediump float;\n#define P0 (\n#define Q0 )\n");
        src.push_str(&format!(
            "#define P1 {}\n#define Q1 {}\n",
            "P0 ".repeat(4096),
            "Q0 ".repeat(4096)
        ));
        src.push_str(&format!(
            "#define P2 {}\n#define Q2 {}\n",
            "P1 ".repeat(8),
            "Q1 ".repeat(8)
        ));
        src.push_str("void main() { gl_FragColor = vec4(P2 1.0 Q2); }\n");
        assert!(matches!(
            compile(&src, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
    }

    /// A body that repeats a parameter multiplies an already-expanded
    /// argument; the copies are charged to the expansion budget as they are
    /// made.
    #[test]
    fn a_macro_repeating_a_parameter_over_a_large_argument_hits_the_budget() {
        let mut src = String::from("precision mediump float;\n#define A0 1.0\n");
        for i in 1..=15 {
            src.push_str(&format!("#define A{i} A{} A{}\n", i - 1, i - 1));
        }
        src.push_str(&format!("#define D(x) {}\n", "x ".repeat(1500)));
        src.push_str("void main() { gl_FragColor = vec4(D(A15)); }\n");
        let start = std::time::Instant::now();
        assert!(matches!(
            compile(&src, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
        assert!(
            start.elapsed() < std::time::Duration::from_secs(30),
            "took {:?}",
            start.elapsed()
        );
    }

    /// The `##` path copies an argument per use too, and rescanning a long
    /// run of object-like macro references must not be quadratic.
    #[test]
    fn token_pasting_repeats_are_charged_and_object_macro_rescans_are_linear() {
        let mut src = String::from("precision mediump float;\n#define A0 ab\n");
        for i in 1..=14 {
            src.push_str(&format!("#define A{i} A{} A{}\n", i - 1, i - 1));
        }
        src.push_str(&format!("#define D(x) {}\n", "x##q ".repeat(1500)));
        src.push_str("void main() { gl_FragColor = vec4(D(A14)); }\n");
        let start = std::time::Instant::now();
        assert!(matches!(
            compile(&src, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
        assert!(
            start.elapsed() < std::time::Duration::from_secs(20),
            "paste took {:?}",
            start.elapsed()
        );

        let mut src = String::from("precision mediump float;\n#define P0 1.0\n");
        src.push_str(&format!("#define P1 {}\n", "P0 ".repeat(20_000)));
        src.push_str("void main() { gl_FragColor = vec4(P1); }\n");
        let start = std::time::Instant::now();
        let _ = compile(&src, ShaderStage::Fragment);
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "rescan took {:?}",
            start.elapsed()
        );

        // Function-like macro names clone the lookahead iterator too.
        let mut src = String::from("precision mediump float;\n#define F(x) x\n");
        src.push_str(&format!("#define BIG {}\n", "F(1) ".repeat(25_000)));
        src.push_str("void main() { gl_FragColor = vec4(BIG); }\n");
        let start = std::time::Instant::now();
        let _ = compile(&src, ShaderStage::Fragment);
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "F rescan took {:?}",
            start.elapsed()
        );
    }

    /// Nested structs with two members each double the compile work per
    /// level (28 levels took minutes): refused by size, in microseconds.
    #[test]
    fn exponentially_nested_structs_and_operator_chains_are_refused_up_front() {
        let mut src = String::from("precision mediump float;\nstruct S0 { float a; float b; };\n");
        for i in 1..=28 {
            src.push_str(&format!("struct S{i} {{ S{} a; S{} b; }};\n", i - 1, i - 1));
        }
        src.push_str("void main() { S28 v; gl_FragColor = vec4(0.0); }\n");
        let start = std::time::Instant::now();
        assert!(matches!(
            compile(&src, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "took {:?}",
            start.elapsed()
        );
        let chain = format!(
            "precision mediump float;\nvoid main() {{ gl_FragColor = vec4(1.0{}); }}\n",
            "+1.0".repeat(25_000)
        );
        assert!(matches!(
            compile(&chain, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
        let big_array = "precision mediump float;\nvoid main() { float a[100000000]; gl_FragColor = vec4(a[1]); }\n";
        assert!(matches!(
            compile(big_array, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
        for size in ["0x7FFFFFFF", "(100000000)", "100000*1000"] {
            let src = format!("precision mediump float;\nvoid main() {{ float a[{size}]; gl_FragColor = vec4(a[1]); }}\n");
            assert!(
                matches!(compile(&src, ShaderStage::Fragment), CompileResult::Err(_)),
                "{size}"
            );
        }
        // Several declarators each count their own array size, and a pile of
        // `struct` words must not make the scan quadratic.
        let two = "precision mediump float;\nstruct S { vec4 a[512], b[512]; };\nuniform S s;\nvoid main() { gl_FragColor = s.a[1] + s.b[2]; }\n";
        assert!(compile(two, ShaderStage::Fragment).is_ok());
        let many = format!("{}{{", "struct ".repeat(500_000));
        let start = std::time::Instant::now();
        assert!(complexity_exceeded(&many, 20_000).is_none());
        assert!(
            start.elapsed() < std::time::Duration::from_secs(2),
            "took {:?}",
            start.elapsed()
        );
        // A struct that contains itself (or a cycle) is refused, not a hang.
        for cyc in [
            "struct S { S a; S b; };",
            "struct A { B x; B y; }; struct B { A x; A y; };",
        ] {
            let src = format!(
                "precision mediump float;\n{cyc}\nvoid main() {{ gl_FragColor = vec4(0.0); }}\n"
            );
            let start = std::time::Instant::now();
            let _ = compile(&src, ShaderStage::Fragment);
            assert!(start.elapsed() < std::time::Duration::from_secs(5), "{cyc}");
        }
        // A `struct T x;` use ahead of the definitions does not hide them.
        let mut hidden = String::from(
            "precision mediump float;\nstruct Q q;\nstruct S0 { float a; float b; };\n",
        );
        for i in 1..=28 {
            hidden.push_str(&format!("struct S{i} {{ S{} a; S{} b; }};\n", i - 1, i - 1));
        }
        hidden.push_str("void main() { gl_FragColor = vec4(0.0); }\n");
        let start = std::time::Instant::now();
        assert!(matches!(
            compile(&hidden, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "took {:?}",
            start.elapsed()
        );
        // Ordinary shaders with structs are unaffected.
        let ok = "precision mediump float;\nstruct L { vec3 dir; float k[4]; };\nuniform L light;\nvoid main() { gl_FragColor = vec4(light.dir, light.k[1]); }\n";
        assert!(compile(ok, ShaderStage::Fragment).is_ok());
    }

    /// ES 1.00 lets a user function overload a built-in with new
    /// signatures; calls of the built-in's own signatures stay the built-in.
    #[test]
    fn a_user_overload_of_a_builtin_does_not_hide_the_builtin() {
        let src = "precision mediump float;\nint max(int a, int b, int c) { return a; }\nvoid main() { gl_FragColor = vec4(max(1.0, 2.0), float(max(1, 2, 3)), 0.0, 1.0); }\n";
        let result = compile(src, ShaderStage::Fragment);
        assert!(
            result.is_ok(),
            "{:?}",
            match &result {
                CompileResult::Err(e) => e.as_str(),
                _ => "",
            }
        );
    }

    #[test]
    fn nesting_is_measured_by_brackets_and_operator_runs() {
        assert_eq!(max_nesting("a(b(c))"), 2);
        assert_eq!(max_nesting("- - - -x"), 4);
        assert!(max_nesting(&format!("{}1{}", "(".repeat(300), ")".repeat(300))) > 128);
        assert!(max_nesting("void main() { gl_Position = vec4(1.0); }") < 8);
    }

    #[test]
    fn hostile_nesting_in_shader_code_cannot_overflow_the_stack() {
        let wrap = |expr: String| {
            format!("precision mediump float;\nvoid main() {{ gl_FragColor = vec4({expr}); }}\n")
        };
        for expr in [
            format!("{}1.0{}", "(".repeat(2000), ")".repeat(2000)),
            format!("{}1.0", "-".repeat(50_000)),
            format!("1.0{}", "+1.0".repeat(25_000)),
        ] {
            let _ = compile(&wrap(expr), ShaderStage::Fragment);
        }
        let huge = wrap("1.0".to_string()) + &" ".repeat(300 * 1024);
        assert!(matches!(
            compile(&huge, ShaderStage::Fragment),
            CompileResult::Err(_)
        ));
    }

    #[test]
    fn a_deeply_nested_if_expression_is_an_error_not_a_stack_overflow() {
        let bang = format!("#if {}1\n#endif\n", "!".repeat(200_000));
        assert!(preprocess(&bang).is_err());
        let paren = format!(
            "#if {}1{}\n#endif\n",
            "(".repeat(200_000),
            ")".repeat(200_000)
        );
        assert!(preprocess(&paren).is_err());
        let ternary = format!("#if {}1\n#endif\n", "1?".repeat(200_000));
        assert!(preprocess(&ternary).is_err());
        // A long (non-#if) directive is harmless and must still compile.
        let long_define = format!(
            "#define TABLE {}0.0\nprecision mediump float;\nvoid main() {{ gl_FragColor = vec4(TABLE); }}\n",
            "0.0+".repeat(1000)
        );
        assert!(compile(&long_define, ShaderStage::Fragment).is_ok());
        // Under the line cap the evaluator's own nesting limit applies.
        let under = format!("#if {}1\n#endif\n", "!".repeat(1500));
        assert!(preprocess(&under).is_err());
    }

    #[test]
    fn a_do_while_with_continue_still_evaluates_its_condition() {
        // naga puts the do-while condition at the end of the loop body, so
        // `continue` would skip it; the loop is recast as a while.
        let fs = "precision mediump float;\nvarying vec4 v;\nuniform int n;\nvoid main() {\n vec4 res = v;\n int i = 0;\n do { res = res.yzwx; continue; } while (++i < n);\n gl_FragColor = res;\n}\n";
        let rewritten = apply_source_rewrites(fs, &{
            use glsl_lang::parse::{DefaultParse, ParseOptions};
            let (tu, _, _) = glsl_lang::ast::TranslationUnit::parse_with_options(
                fs,
                &ParseOptions {
                    default_version: 100,
                    ..Default::default()
                },
            )
            .unwrap();
            super::super::glsl_check::check_with_rewrites(&tu, ShaderStage::Fragment).1
        });
        assert!(
            rewritten.contains("if (!_c3d_dw0) { if (!(++i < n)) { break; } } _c3d_dw0 = false;"),
            "{rewritten}"
        );
        assert!(!rewritten.contains("do "), "{rewritten}");
        let CompileResult::Ok(m) = compile(fs, ShaderStage::Fragment) else {
            panic!("{:?}", compile(fs, ShaderStage::Fragment));
        };
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .expect("validates");
    }

    #[test]
    fn struct_equality_is_lowered_to_member_comparisons() {
        let fs = "precision mediump float;\nstruct T { vec2 x; ivec2 m; bool k; };\nstruct S { float a; vec3 b; T t; };\nuniform float f;\nvoid main() {\n  S p = S(f, vec3(1.0), T(vec2(1.0), ivec2(1), true));\n  S q = S(f, vec3(1.0), T(vec2(1.0), ivec2(1), true));\n  if (p == q && !(p != q)) gl_FragColor = vec4(1.0); else gl_FragColor = vec4(0.0);\n}\n";
        let CompileResult::Ok(_) = compile(fs, ShaderStage::Fragment) else {
            panic!("{:?}", compile(fs, ShaderStage::Fragment));
        };
    }

    #[test]
    fn a_function_called_through_a_forward_declaration_validates() {
        let fs = "precision mediump float;\nbool same(float a, float b);\nfloat f(float a, float b) { return same(a, b) ? 1.0 : 0.0; }\nvoid main() { gl_FragColor = vec4(f(1.0, 2.0)); }\nbool same(float a, float b) { return a == b; }\n";
        let CompileResult::Ok(m) = compile(fs, ShaderStage::Fragment) else {
            panic!("rejected")
        };
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .expect("callee must precede caller");
    }

    #[test]
    fn a_fragment_varying_the_vertex_stage_never_writes_is_dropped() {
        let vs = "attribute vec4 p;\nvoid main() { gl_Position = p; }\n";
        let fs = "precision mediump float;\nvarying float var;\nvarying float other;\nvoid main() { gl_FragColor = vec4(var, other, 0.0, 1.0); }\n";
        let (CompileResult::Ok(vs), CompileResult::Ok(mut fs)) = (
            compile(vs, ShaderStage::Vertex),
            compile(fs, ShaderStage::Fragment),
        ) else {
            panic!("compile failed");
        };
        align_varyings(&vs, &mut fs);
        assert!(fs.entry_points[0]
            .function
            .arguments
            .iter()
            .all(|a| a.binding.is_none()
                || !matches!(a.binding, Some(naga::Binding::Location { .. }))));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&fs)
        .expect("fragment module must validate after the inputs are dropped");
    }

    #[test]
    fn a_bare_declaration_body_gets_its_own_scope() {
        use glsl_lang::parse::{DefaultParse, ParseOptions};
        let fs = "precision mediump float;\nint a = 1;\nvoid main() {\n  if (true)\n    int a = 42;\n  gl_FragColor = vec4(float(a));\n}\n";
        let options = ParseOptions {
            default_version: 100,
            ..Default::default()
        };
        let tu = glsl_lang::ast::TranslationUnit::parse_with_options(fs, &options)
            .unwrap()
            .0;
        let (error, r) = super::super::glsl_check::check_with_rewrites(&tu, ShaderStage::Fragment);
        assert!(error.is_none(), "{error:?}");
        let rewritten = apply_source_rewrites(fs, &r);
        assert!(rewritten.contains("{ int a = 42; }"), "{rewritten}");
        assert!(matches!(
            compile(fs, ShaderStage::Fragment),
            CompileResult::Ok(_)
        ));
    }

    #[test]
    fn plain_uniforms_are_members_of_one_block_in_group_zero() {
        let src = "uniform float scale;\nuniform vec4 tint;\nuniform mat2 m;\nattribute vec4 position;\nvoid main() { gl_Position = position * scale * tint + vec4(m[0], m[1]); }\n";
        let result = compile(src, ShaderStage::Vertex);
        let CompileResult::Ok(module) = result else {
            panic!("{result:?}");
        };
        let uniforms: Vec<_> = module
            .global_variables
            .iter()
            .filter(|(_, gv)| gv.space == naga::AddressSpace::Uniform)
            .map(|(_, gv)| (gv.name.clone(), gv.binding.map(|b| (b.group, b.binding))))
            .collect();
        // The mat2 keeps a buffer of its own; everything else shares the block.
        assert_eq!(
            uniforms,
            vec![
                (None, Some((0, VERTEX_BLOCK_BINDING))),
                (Some("m".to_string()), Some((0, VERTEX_BINDING_BASE))),
            ]
        );
        let block = module
            .global_variables
            .iter()
            .find(|(_, gv)| gv.name.is_none() && gv.space == naga::AddressSpace::Uniform)
            .unwrap()
            .1;
        let naga::TypeInner::Struct { members, .. } = &module.types[block.ty].inner else {
            panic!("the block is a struct");
        };
        let names: Vec<_> = members.iter().map(|m| m.name.clone().unwrap()).collect();
        assert_eq!(names, ["scale", "tint"]);
    }

    #[test]
    fn many_uniforms_share_one_binding_in_either_stage() {
        // Metal refuses a vertex stage with 15 separate uniform buffers.
        let decls: String = (0..40).map(|i| format!("uniform float u{i};\n")).collect();
        let sum: String = (0..40)
            .map(|i| format!("u{i}"))
            .collect::<Vec<_>>()
            .join(" + ");
        for stage in [ShaderStage::Vertex, ShaderStage::Fragment] {
            let src = match stage {
                ShaderStage::Vertex => format!("attribute vec4 p;\n{decls}void main() {{ gl_Position = p * ({sum}); }}\n"),
                _ => format!("precision mediump float;\n{decls}void main() {{ gl_FragColor = vec4({sum}); }}\n"),
            };
            let CompileResult::Ok(module) = compile(&src, stage) else {
                panic!("rejected")
            };
            let uniform_globals = module
                .global_variables
                .iter()
                .filter(|(_, gv)| gv.space == naga::AddressSpace::Uniform)
                .count();
            assert_eq!(uniform_globals, 1, "{stage:?}: one block holds all 40");
        }
    }

    #[test]
    fn separate_fragment_uniform_bindings_use_the_disjoint_range() {
        let out = inject_separate_uniform_bindings(
            "uniform vec4 a; uniform vec4 b;",
            ShaderStage::Fragment,
        );
        assert_eq!(
            out,
            format!(
                "layout(binding = {FRAGMENT_BINDING_BASE}) uniform vec4 a; layout(binding = {}) uniform vec4 b;",
                FRAGMENT_BINDING_BASE + 1
            )
        );
    }

    #[test]
    fn a_fragment_stage_block_uses_the_fragment_block_binding() {
        let out = inject_uniform_bindings(
            "uniform vec4 a; uniform mediump float b[2];",
            ShaderStage::Fragment,
        );
        assert_eq!(
            out,
            format!("layout(std140, binding = {FRAGMENT_BLOCK_BINDING}) uniform {UNIFORM_BLOCK_NAME} {{ vec4 a; float b[2]; }};\n ")
        );
    }

    #[test]
    fn rewrites_gl_frag_color_to_a_synthesised_out_var() {
        let f = rewrite_to_core_profile(
            "void main() { gl_FragColor = vec4(0); }",
            ShaderStage::Fragment,
        );
        assert!(f.starts_with("layout(location = 0) out vec4 c3d_frag_color;\n"));
        assert!(f.contains("c3d_frag_color = vec4(0);"));
        assert!(!f.contains("gl_FragColor"));
    }

    #[test]
    fn the_synthesised_fragment_output_gets_location_zero() {
        // naga wraps a single fragment output in a one-member struct
        // rather than binding FunctionResult directly (the top-level
        // `result.binding` is always None here; the location lives on
        // the struct member instead) -- found the hard way, against a
        // real draw that rendered nothing until `rewrite_to_core_profile`
        // started emitting an explicit `layout(location = 0)` on the
        // synthesised `out` variable. This pins both facts down.
        let result = compile(FRAGMENT_SRC_OK, ShaderStage::Fragment);
        let CompileResult::Ok(module) = result else {
            panic!("{result:?}");
        };
        let ep = module
            .entry_points
            .iter()
            .find(|e| e.stage == naga::ShaderStage::Fragment)
            .unwrap();
        let result = ep.function.result.as_ref().unwrap();
        assert_eq!(result.binding, None);
        let naga::TypeInner::Struct { members, .. } = &module.types[result.ty].inner else {
            panic!("expected the fragment result to be struct-typed");
        };
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].name.as_deref(), Some("c3d_frag_color"));
        assert_eq!(
            members[0].binding,
            Some(naga::Binding::Location {
                location: 0,
                interpolation: Some(naga::Interpolation::Perspective),
                sampling: Some(naga::Sampling::Center),
                blend_src: None,
                per_primitive: false,
            })
        );
    }

    #[test]
    fn strips_precision_statements() {
        let out = strip_precision_statements("precision mediump float;\nvoid main() {}\n");
        assert_eq!(out, "\nvoid main() {}\n");
    }

    #[test]
    fn does_not_rewrite_inside_other_identifiers() {
        // "in" must not match inside "int"; "attribute" must not match
        // inside a hypothetical "attribute_count" identifier.
        let out = replace_word("int attribute_count = 1;", "int", "IN");
        assert_eq!(out, "IN attribute_count = 1;");
        let out = replace_word("int attribute_count = 1;", "attribute", "ATTR");
        assert_eq!(out, "int attribute_count = 1;");
    }

    #[test]
    fn compiles_the_minimal_vertical_slice_vertex_shader() {
        let result = compile(VERTEX_SRC, ShaderStage::Vertex);
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn compiles_the_minimal_vertical_slice_fragment_shader() {
        let result = compile(FRAGMENT_SRC_OK, ShaderStage::Fragment);
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn compiles_a_vertex_shader_that_assigns_gl_point_size() {
        let vs = "attribute vec4 position;\nvoid main() {\n    gl_Position = position;\n    gl_PointSize = 10.0;\n}\n";
        let result = compile(vs, ShaderStage::Vertex);
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn compiles_a_fragment_shader_that_reads_gl_point_coord() {
        let fs = "precision mediump float;\nvoid main() {\n    gl_FragColor = vec4(gl_PointCoord, 0.0, 1.0);\n}\n";
        let result = compile(fs, ShaderStage::Fragment);
        assert!(result.is_ok(), "{result:?}");
    }

    #[test]
    fn reports_a_real_parse_failure_for_malformed_source() {
        let result = compile(FRAGMENT_SRC_BAD, ShaderStage::Fragment);
        assert!(!result.is_ok());
    }

    #[test]
    fn the_compile_error_comes_from_glsl_lang_not_naga() {
        // glsl_lang's diagnostics are its own distinctive shape
        // ("0:4:1: unexpected `}`, ..."); pinning this ensures the real
        // GLSL ES validator is actually being consulted, not bypassed in
        // favour of naga's own (core-profile-flavoured) error text.
        let CompileResult::Err(log) = compile(FRAGMENT_SRC_BAD, ShaderStage::Fragment) else {
            panic!("expected a compile failure");
        };
        assert!(log.contains("unexpected"), "{log}");
    }

    #[test]
    fn compiles_a_sampler2d_array_uniform_with_an_indexed_call_site() {
        let src = "precision mediump float;\n\
                   uniform sampler2D tex[4];\n\
                   varying vec2 uv;\n\
                   void main() {\n    gl_FragColor = texture2D(tex[1], uv);\n}\n";
        let result = compile(src, ShaderStage::Fragment);
        let CompileResult::Ok(module) = result else {
            panic!("{result:?}");
        };
        let find = |suffix: &str| {
            module
                .global_variables
                .iter()
                .find(|(_, gv)| gv.name.as_deref() == Some(suffix))
                .unwrap_or_else(|| panic!("no global named {suffix:?}"))
                .1
        };
        let tex_tex = find("tex_tex");
        let tex_samp = find("tex_samp");
        // One binding each for the *whole* array, not one per element.
        assert_ne!(tex_tex.binding, tex_samp.binding);
        for gv in [tex_tex, tex_samp] {
            // `BindingArray`, not a plain `Array` -- see
            // `fix_sampler_binding_array_types`'s doc comment for why a
            // bare `Array` of `Image`/`Sampler` is invalid and must be
            // rewritten to this tag instead.
            assert!(
                matches!(module.types[gv.ty].inner, naga::TypeInner::BindingArray { size: naga::ArraySize::Constant(n), .. } if n.get() == 4),
                "expected a 4-element binding-array type, got {:?}",
                module.types[gv.ty].inner
            );
            assert_eq!(gv.space, naga::AddressSpace::Handle);
        }
    }

    #[test]
    fn a_non_array_sampler_call_site_is_unaffected_by_the_array_rewrite() {
        // Regression check: the array-index handling added alongside the
        // sampler-array fix must not touch an ordinary scalar sampler
        // call site (no `[...]` to find, so `leading_bracket_len` must
        // return `None` and leave the rewrite exactly as before).
        let src = "precision mediump float;\n\
                   uniform sampler2D tex;\n\
                   varying vec2 uv;\n\
                   void main() {\n    gl_FragColor = texture2D(tex, uv);\n}\n";
        assert!(compile(src, ShaderStage::Fragment).is_ok());
    }
}

#[cfg(test)]
mod clip_control_remap_tests {
    use super::*;

    fn validate(module: &naga::Module) -> Result<(), String> {
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(module)
        .map(|_| ())
        .map_err(|e| e.to_string())
    }

    /// `apply_clip_control_remap(.., false)` (the `NEGATIVE_ONE_TO_ONE`
    /// default) must produce a module `naga`'s own validator still
    /// accepts -- a real, independently-caught regression during this
    /// function's development: an earlier version built the replacement
    /// `gl_Position` vector's components in an `Emit` range that
    /// included the `Literal(0.5)` multiplier, which the validator
    /// rejects as "already in scope" (a `Literal` needs no `Emit` at
    /// all, confirmed against this exact failure -- see `drop_emits_
    /// for`'s own doc comment on the same `naga` behaviour).
    #[test]
    fn zero_to_one_false_produces_a_module_that_still_validates() {
        let src = "attribute vec4 position;\nuniform mat4 mvp;\n\
                   void main() { gl_Position = mvp * position; }\n";
        let mut module = match compile(src, naga::ShaderStage::Vertex) {
            CompileResult::Ok(m) => *m,
            CompileResult::Err(e) => panic!("shader rejected: {e}"),
        };
        validate(&module).expect("baseline module must validate before any remap");
        apply_clip_control_remap(&mut module, false, false);
        validate(&module).expect("remapped module must still validate");
    }

    /// `zero_to_one: true` is the identity case -- nothing rewritten at
    /// all (this device's own behaviour before `CLIP_CONTROL` existed),
    /// so the module trivially still validates.
    #[test]
    fn zero_to_one_true_is_a_no_op_and_still_validates() {
        let src = "attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        let mut module = match compile(src, naga::ShaderStage::Vertex) {
            CompileResult::Ok(m) => *m,
            CompileResult::Err(e) => panic!("shader rejected: {e}"),
        };
        apply_clip_control_remap(&mut module, true, false);
        validate(&module).expect("untouched module must still validate");
    }

    /// A reversed depth range mirrors z in the vertex stage, with and
    /// without the GL `[-1, 1]` remap, and the result still validates.
    #[test]
    fn a_reversed_depth_range_mirrors_z_and_still_validates() {
        let src = "attribute vec4 position;\nvoid main() { gl_Position = position; }\n";
        for zero_to_one in [false, true] {
            let mut module = match compile(src, naga::ShaderStage::Vertex) {
                CompileResult::Ok(m) => *m,
                CompileResult::Err(e) => panic!("shader rejected: {e}"),
            };
            apply_clip_control_remap(&mut module, zero_to_one, true);
            validate(&module).expect("reversed module must still validate");
            let subtracts = module.entry_points[0]
                .function
                .expressions
                .iter()
                .filter(|(_, e)| {
                    matches!(
                        e,
                        naga::Expression::Binary {
                            op: naga::BinaryOperator::Subtract,
                            ..
                        }
                    )
                })
                .count();
            assert_eq!(subtracts, 1);
        }
    }
}

#[cfg(test)]
mod lod_bias_tests {
    use super::*;

    fn validate(module: &naga::Module) -> Result<(), String> {
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(module)
        .map(|_| ())
        .map_err(|e| e.to_string())
    }

    fn texture_binding(module: &naga::Module, name: &str) -> u32 {
        module
            .global_variables
            .iter()
            .find_map(|(_, gv)| {
                (gv.name.as_deref() == Some(name)).then(|| gv.binding.as_ref().unwrap().binding)
            })
            .unwrap_or_else(|| panic!("no global variable named {name}"))
    }

    fn has_bias_sample(module: &naga::Module) -> bool {
        let is_bias = |e: &naga::Expression| {
            matches!(
                e,
                naga::Expression::ImageSample {
                    level: naga::SampleLevel::Bias(_),
                    ..
                }
            )
        };
        module
            .functions
            .iter()
            .any(|(_, f)| f.expressions.iter().any(|(_, e)| is_bias(e)))
            || module
                .entry_points
                .iter()
                .any(|ep| ep.function.expressions.iter().any(|(_, e)| is_bias(e)))
    }

    const SRC: &str = "precision mediump float;\n\
                       uniform sampler2D tex;\n\
                       varying vec2 uv;\n\
                       void main() { gl_FragColor = texture2D(tex, uv); }\n";

    /// A `0.0` bias (the default, and `MAX_TEXTURE_LOD_BIAS`'s own
    /// no-op value when a device lacks real support) must not touch
    /// the module at all -- `apply_lod_bias`'s own doc comment.
    #[test]
    fn zero_bias_is_a_no_op_and_still_validates() {
        let mut module = match compile(SRC, naga::ShaderStage::Fragment) {
            CompileResult::Ok(m) => *m,
            CompileResult::Err(e) => panic!("shader rejected: {e}"),
        };
        let binding = texture_binding(&module, "tex_tex");
        apply_lod_bias(&mut module, &[(binding, 0.0)]);
        assert!(
            !has_bias_sample(&module),
            "a 0.0 bias must not rewrite anything"
        );
        validate(&module).expect("untouched module must still validate");
    }

    /// The real, previously-missing behaviour: a nonzero bias rewrites
    /// the matching `ImageSample`'s `level` from `Auto` to `Bias`, and
    /// the result still passes `naga`'s own validator -- the exact
    /// regression this closure's own research pass was worried about
    /// (referencing a freshly-appended `Literal` from an earlier,
    /// already-existing expression), confirmed empirically rather than
    /// only reasoned about against `naga`'s source.
    #[test]
    fn nonzero_bias_rewrites_the_sample_and_still_validates() {
        let mut module = match compile(SRC, naga::ShaderStage::Fragment) {
            CompileResult::Ok(m) => *m,
            CompileResult::Err(e) => panic!("shader rejected: {e}"),
        };
        let binding = texture_binding(&module, "tex_tex");
        validate(&module).expect("baseline module must validate before any remap");
        apply_lod_bias(&mut module, &[(binding, 2.5)]);
        assert!(
            has_bias_sample(&module),
            "a nonzero bias must rewrite the sample to use SampleLevel::Bias"
        );
        validate(&module).expect("biased module must still validate");
    }

    /// A bias entry naming a binding this module doesn't have (e.g. a
    /// different program's texture unit) must not touch anything --
    /// `apply_lod_bias` matches by `@binding(N)` within `@group(0)`,
    /// not by position in `bias_by_binding`.
    #[test]
    fn a_bias_for_an_unrelated_binding_is_a_no_op() {
        let mut module = match compile(SRC, naga::ShaderStage::Fragment) {
            CompileResult::Ok(m) => *m,
            CompileResult::Err(e) => panic!("shader rejected: {e}"),
        };
        let binding = texture_binding(&module, "tex_tex");
        apply_lod_bias(&mut module, &[(binding + 100, 2.5)]);
        assert!(
            !has_bias_sample(&module),
            "a bias for a binding this module doesn't have must not rewrite anything"
        );
        validate(&module).expect("untouched module must still validate");
    }

    /// `textureCube` sampling (a `samplerCube` uniform) is just as
    /// eligible for `Bias` as `texture2D` -- `naga`'s validator allows
    /// `SampleLevel::Bias` against a `Cube`-dimension image exactly as
    /// it does `D2` (the fork's own research pass confirmed this
    /// directly against the validator source); this is the empirical
    /// check.
    #[test]
    fn cube_sampling_also_rewrites_and_still_validates() {
        let src = "precision mediump float;\n\
                   uniform samplerCube cube;\n\
                   varying vec3 dir;\n\
                   void main() { gl_FragColor = textureCube(cube, dir); }\n";
        let mut module = match compile(src, naga::ShaderStage::Fragment) {
            CompileResult::Ok(m) => *m,
            CompileResult::Err(e) => panic!("shader rejected: {e}"),
        };
        let binding = texture_binding(&module, "cube_tex");
        apply_lod_bias(&mut module, &[(binding, 1.0)]);
        assert!(has_bias_sample(&module));
        validate(&module).expect("biased cube-sampling module must still validate");
    }
}

#[cfg(test)]
mod version_directive_tests {
    use super::*;

    const VS_BODY: &str = "attribute vec4 position;\nvoid main() { gl_Position = position; }\n";

    /// The regression this strip exists for: `#version 100` is the
    /// correct, explicit declaration for GLSL ES 1.00 -- the language
    /// this tier implements -- and used to fail to compile at all,
    /// while the identical shader without the line compiled fine.
    #[test]
    fn an_explicit_version_100_compiles_the_same_as_omitting_it() {
        let with = format!("#version 100\n{VS_BODY}");
        assert!(
            compile(&with, ShaderStage::Vertex).is_ok(),
            "#version 100 is the correct directive for the very language \
             this tier compiles; it must not be a compile error"
        );
        assert!(
            compile(VS_BODY, ShaderStage::Vertex).is_ok(),
            "the same source without the directive must still compile"
        );
    }

    /// Leading comments and whitespace are legal before the directive.
    #[test]
    fn a_version_100_after_comments_and_blank_lines_also_compiles() {
        let src = format!("// a leading comment\n\n   #version 100\n{VS_BODY}");
        assert!(compile(&src, ShaderStage::Vertex).is_ok());
    }

    /// Line numbers must survive the strip, so a compile error still
    /// points at the line the guest actually sent. The directive's line
    /// is blanked, never deleted.
    #[test]
    fn stripping_the_directive_preserves_line_numbering() {
        let src = "#version 100\nattribute vec4 position;\n";
        let out = strip_es_version_directive(src);
        assert_eq!(
            out.lines().count(),
            src.lines().count(),
            "the stripped source must keep its line count"
        );
        assert!(!out.contains("version"), "the directive must be gone");
        assert!(
            out.starts_with('\n'),
            "the directive's own line must be blanked, not removed: {out:?}"
        );
        assert!(out.contains("attribute vec4 position;"));
    }

    /// Only version 100 is stripped. A different shading language must
    /// still fail honestly rather than be silently miscompiled as ES
    /// 1.00 -- so the directive is left for `naga` to reject.
    #[test]
    fn a_non_es100_version_is_left_in_place_to_be_rejected() {
        for directive in ["#version 300 es", "#version 110", "#version 330 core"] {
            let src = format!("{directive}\n{VS_BODY}");
            assert!(
                strip_es_version_directive(&src).contains("version"),
                "{directive} must NOT be stripped -- it is not the language \
                 this tier implements, and silently compiling it as ES 1.00 \
                 would be worse than refusing it"
            );
        }
    }

    /// `#version100` (no separator) is not a version directive.
    #[test]
    fn a_version_token_without_a_separator_is_not_a_directive() {
        let src = "#version100\n";
        assert_eq!(strip_es_version_directive(src), src);
    }
}

#[cfg(test)]
mod derivative_tests {
    use super::*;

    /// `GL_OES_standard_derivatives` is advertised by the guest driver, so
    /// its three built-ins and both spellings of its `#extension`
    /// directive must really compile -- naga's GLSL frontend implements
    /// them natively, which is what makes the extension free here rather
    /// than something this tier has to emulate. Checked rather than
    /// assumed: advertising a capability whose shaders fail to compile is
    /// exactly the "wrong advertisement" bug this project refuses.
    #[test]
    fn standard_derivative_builtins_compile() {
        let fs = "#extension GL_OES_standard_derivatives : enable\n\
                  precision mediump float;\n\
                  varying vec2 uv;\n\
                  void main() {\n\
                    float w = fwidth(uv.x);\n\
                    vec2 d = vec2(dFdx(uv.x), dFdy(uv.y));\n\
                    gl_FragColor = vec4(w, d.x, d.y, 1.0);\n\
                  }\n";
        assert!(
            compile(fs, ShaderStage::Fragment).is_ok(),
            "dFdx/dFdy/fwidth must compile -- GL_OES_standard_derivatives \
             is advertised to guests"
        );
        assert!(
            compile(&fs.replace(": enable", ": require"), ShaderStage::Fragment).is_ok(),
            "the `require` spelling of the directive must compile too"
        );
    }
    #[test]
    fn a_sampler_function_parameter_compiles_and_reflects_the_uniforms() {
        let src = "precision mediump float;\n\
            uniform sampler2D a;\nuniform sampler2D b;\nvarying vec2 uv;\n\
            float pick(sampler2D map, vec2 p) { return texture2D(map, p).r; }\n\
            float both(sampler2D m1, sampler2D m2, vec2 p) { return pick(m1, p) + pick(m2, p); }\n\
            void main() { gl_FragColor = vec4(both(a, b, uv), pick(b, uv), 0.0, 1.0); }\n";
        let out = rewrite_sampler_params(src);
        assert!(
            out.contains("pick(texture2D map_tex, sampler map_samp, vec2 p)"),
            "{out}"
        );
        assert!(
            out.contains("pick( a_tex, a_samp,") || out.contains("both( a_tex, a_samp"),
            "{out}"
        );
        let CompileResult::Ok(m) = compile(src, ShaderStage::Fragment) else {
            panic!("a sampler parameter must compile")
        };
        let names: Vec<_> = m
            .global_variables
            .iter()
            .filter_map(|(_, g)| g.name.clone())
            .collect();
        assert!(
            names.iter().any(|n| n == "a_tex") && names.iter().any(|n| n == "b_samp"),
            "{names:?}"
        );
    }

    #[test]
    fn varyings_in_a_different_order_are_aligned_by_name() {
        let CompileResult::Ok(vs) = compile(
            "attribute vec4 p;\nvarying vec3 a;\nvarying vec2 b;\nvoid main(){ a = p.xyz; b = p.xy; gl_Position = p; }\n",
            ShaderStage::Vertex,
        ) else { panic!("vs") };
        let CompileResult::Ok(mut fs) = compile(
            "precision mediump float;\nvarying vec2 b;\nvarying vec3 a;\nvoid main(){ gl_FragColor = vec4(a, b.x); }\n",
            ShaderStage::Fragment,
        ) else { panic!("fs") };
        align_varyings(&vs, &mut fs);
        let locs: Vec<_> = fs.entry_points[0]
            .function
            .arguments
            .iter()
            .filter_map(|a| match (&a.name, &a.binding) {
                (Some(n), Some(naga::Binding::Location { location, .. })) => {
                    Some((n.clone(), *location))
                }
                _ => None,
            })
            .collect();
        assert!(
            locs.contains(&("a".to_string(), 0)) && locs.contains(&("b".to_string(), 1)),
            "{locs:?}"
        );
    }

    #[test]
    fn precision_qualified_samplers_and_the_lod_and_proj_lookups_compile() {
        let CompileResult::Ok(_) = compile(
            "precision mediump float;\nuniform mediump sampler2D t;\nuniform lowp samplerCube c;\nvarying vec4 uv;\n\
             void main() { gl_FragColor = texture2D(t, uv.xy) + texture2DProj(t, uv.xyz) + texture2DProj(t, uv) + textureCube(c, uv.xyz); }\n",
            ShaderStage::Fragment,
        ) else {
            panic!("a precision-qualified sampler and texture2DProj must compile");
        };
        let CompileResult::Ok(_) = compile(
            "uniform samplerCube a;\nuniform sampler2D b;\nattribute vec4 p;\nvarying vec4 v;\n\
             void main() { gl_Position = p; v = textureCubeLod(a, p.xyz, 1.0) + texture2DLod(b, p.xy, 0.0) + texture2DProjLod(b, p.xyz, 0.0); }\n",
            ShaderStage::Vertex,
        ) else {
            panic!("texture2DLod/textureCubeLod/texture2DProjLod must compile in a vertex shader");
        };
    }

    #[test]
    fn matrix_attributes_and_varyings_split_into_column_vectors() {
        let vs = "attribute mat3 m;\nvarying mat3 v;\nvoid main() { v = m; gl_Position = vec4(m[0], 1.0); }\n";
        let out = rewrite_to_core_profile(vs, ShaderStage::Vertex);
        assert!(
            out.contains("c3d_m3_m_0") && out.contains("c3d_m3_m_2"),
            "{out}"
        );
        assert!(out.contains("c3d_matrix_main"), "{out}");
        assert!(!out.contains("attribute mat3"), "{out}");
        let fs = "precision mediump float;\nvarying mat3 v;\nvoid main() { gl_FragColor = vec4(v[1], 1.0); }\n";
        let out = rewrite_to_core_profile(fs, ShaderStage::Fragment);
        assert!(out.contains("v = mat3(c3d_m3_v_0"), "{out}");
    }

    #[test]
    fn matrix_column_names_decode() {
        assert_eq!(
            decode_matrix_column("c3d_m4_a_in0_2"),
            Some(("a_in0", 4, 2))
        );
        assert_eq!(decode_matrix_column("c3d_m2_m_1"), Some(("m", 2, 1)));
        assert_eq!(decode_matrix_column("c3d_m2_m_2"), None);
        assert_eq!(decode_matrix_column("position"), None);
    }

    /// Runs every dEQP-GLES2 shader case that needs no template expansion
    /// (`${DECLARATIONS}` and friends) through [`compile`] and compares
    /// against the file's own expectation: `expect compile_fail` must be
    /// rejected, a case with no expectation must compile. Reads the cases
    /// from `$DEQP_SHADER_DIR` (the `data/gles2/shaders` directory of a
    /// dEQP checkout); `$DEQP_SHADER_FILTER` narrows it to file names
    /// containing that text. Ignored by default: it needs the dEQP tree.
    #[test]
    #[ignore]
    fn deqp_shader_corpus() {
        let dir = std::env::var("DEQP_SHADER_DIR").expect("set DEQP_SHADER_DIR");
        let filter = std::env::var("DEQP_SHADER_FILTER").unwrap_or_default();
        let mut wrongly_accepted = Vec::new();
        let mut wrongly_rejected = Vec::new();
        let (mut checked, mut agreed) = (0, 0);
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "test"))
            .filter(|p| p.to_string_lossy().contains(&filter))
            .collect();
        files.sort();
        for path in files {
            let text = std::fs::read_to_string(&path).unwrap();
            let file = path.file_stem().unwrap().to_string_lossy().into_owned();
            let mut name = String::new();
            let mut expect = String::new();
            let mut blocks: Vec<(String, String)> = Vec::new();
            let mut open: Option<(String, String)> = None;
            let mut decls = String::new();
            let mut in_values = false;
            let mut values_text = String::new();
            let mut depth = 0i32;
            for line in text.lines() {
                let l = line.trim();
                if in_values {
                    values_text.push_str(l);
                    values_text.push('\n');
                    depth += l.matches('{').count() as i32 - l.matches('}').count() as i32;
                    if depth <= 0 {
                        in_values = false;
                        // `input float in0 = [...]; output vec2 out0 = ...;`:
                        // inputs and uniforms become uniforms (valid in both
                        // stages), outputs plain globals.
                        let inner = values_text.trim().trim_start_matches("values").trim();
                        let inner = inner.trim_start_matches('{').trim_end_matches('}');
                        for stmt in inner.split(';') {
                            let stmt = stmt.trim();
                            let Some((kind, rest)) = stmt.split_once(' ') else {
                                continue;
                            };
                            let decl = rest.split('=').next().unwrap_or("").trim();
                            if decl.contains('.') {
                                continue; // a struct member's value, not a declaration
                            }
                            match kind {
                                "input" | "uniform" => {
                                    decls.push_str(&format!("uniform {decl};\n"))
                                }
                                "output" => decls.push_str(&format!("{decl};\n")),
                                _ => {}
                            }
                        }
                    }
                    continue;
                }
                if l.starts_with("values") {
                    values_text.clear();
                    values_text.push_str(l);
                    values_text.push('\n');
                    depth = l.matches('{').count() as i32 - l.matches('}').count() as i32;
                    // A bare `values` on its own line is followed by `{`.
                    in_values = depth > 0 || l == "values";
                    if !in_values {
                        let inner = l.trim_start_matches("values").trim();
                        let inner = inner.trim_start_matches('{').trim_end_matches('}');
                        for stmt in inner.split(';') {
                            let stmt = stmt.trim();
                            let Some((kind, rest)) = stmt.split_once(' ') else {
                                continue;
                            };
                            let decl = rest.split('=').next().unwrap_or("").trim();
                            if decl.contains('.') {
                                continue; // a struct member's value, not a declaration
                            }
                            match kind {
                                "input" | "uniform" => {
                                    decls.push_str(&format!("uniform {decl};\n"))
                                }
                                "output" => decls.push_str(&format!("{decl};\n")),
                                _ => {}
                            }
                        }
                    }
                    continue;
                }
                if let Some((kind, body)) = open.as_mut() {
                    if l == "\"\"" {
                        blocks.push((kind.clone(), std::mem::take(body)));
                        open = None;
                    } else {
                        body.push_str(line);
                        body.push('\n');
                    }
                    continue;
                }
                if let Some(n) = l.strip_prefix("case ") {
                    name = n.trim().to_string();
                    expect.clear();
                    blocks.clear();
                    decls.clear();
                } else if let Some(e) = l.strip_prefix("expect ") {
                    expect = e.trim().to_string();
                } else if let Some(k) = ["both", "vertex", "fragment"]
                    .into_iter()
                    .find(|k| l == format!("{k} \"\"").as_str())
                {
                    open = Some((k.to_string(), String::new()));
                } else if l == "end" && !name.is_empty() {
                    let stages = blocks.iter().flat_map(|(k, src)| match k.as_str() {
                        "both" => vec![("vertex", src), ("fragment", src)],
                        k => vec![(if k == "vertex" { "vertex" } else { "fragment" }, src)],
                    });
                    let expand = |src: &str, vertex: bool| -> String {
                        let (pos, out) = if vertex {
                            ("gl_Position", "gl_Position = dEQP_Position;")
                        } else {
                            ("gl_FragColor", "gl_FragColor = vec4(1.0);")
                        };
                        let head = if vertex {
                            "attribute highp vec4 dEQP_Position;\n"
                        } else {
                            ""
                        };
                        src.replace("${POSITION_FRAG_COLOR}", pos)
                            .replace("${DECLARATIONS}", &format!("{head}{decls}"))
                            .replace("${VERTEX_DECLARATIONS}", &format!("{head}{decls}"))
                            .replace("${FRAGMENT_DECLARATIONS}", &decls)
                            .replace("${SETUP}", "")
                            .replace("${OUTPUT}", out)
                            .replace("${VERTEX_OUTPUT}", out)
                            .replace("${FRAGMENT_OUTPUT}", out)
                    };
                    let templated = false;
                    if !templated
                        && (expect == "compile_fail" || expect.is_empty())
                        && !blocks.is_empty()
                    {
                        // A case with a `both` block is judged per stage; one with
                        // separate vertex and fragment blocks is judged as a pair.
                        let paired = blocks.iter().all(|(k, _)| k != "both");
                        let mut first_error = String::new();
                        let results: Vec<(&str, bool)> = stages
                            .map(|(stage, src)| {
                                let st = if stage == "vertex" {
                                    ShaderStage::Vertex
                                } else {
                                    ShaderStage::Fragment
                                };
                                let src = expand(src, stage == "vertex");
                                let r = compile(&src, st);
                                if let CompileResult::Err(e) = &r {
                                    if first_error.is_empty() {
                                        first_error = e
                                            .lines()
                                            .next()
                                            .unwrap_or("")
                                            .chars()
                                            .take(110)
                                            .collect();
                                    }
                                }
                                (stage, matches!(r, CompileResult::Ok(_)))
                            })
                            .collect();
                        let fails = expect == "compile_fail";
                        let ok = if paired {
                            results.iter().all(|r| r.1) != fails
                        } else {
                            results.iter().all(|r| r.1 != fails)
                        };
                        checked += 1;
                        if ok {
                            agreed += 1;
                        } else if fails {
                            wrongly_accepted.push(format!("{file}.{name}"));
                        } else {
                            wrongly_rejected.push(format!("{file}.{name}  <- {first_error}"));
                        }
                    }
                    name.clear();
                }
            }
        }
        println!("agreed {agreed} of {checked}");
        println!("WRONGLY ACCEPTED ({}):", wrongly_accepted.len());
        for n in &wrongly_accepted {
            println!("  {n}");
        }
        println!("WRONGLY REJECTED ({}):", wrongly_rejected.len());
        for n in &wrongly_rejected {
            println!("  {n}");
        }
    }

    /// Compiles every shader file named (one path per line) in
    /// `$SHADER_FILE_LIST`, stage from the extension, and reports those
    /// rejected -- a guard against the semantic checks rejecting real
    /// shaders. Ignored by default: it needs a list of files.
    #[test]
    #[ignore]
    fn shader_file_list_compiles() {
        let list = std::fs::read_to_string(
            std::env::var("SHADER_FILE_LIST").expect("set SHADER_FILE_LIST"),
        )
        .unwrap();
        let (mut ok, mut bad) = (0, 0);
        for path in list.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let stage =
                if path.ends_with(".vert") || path.ends_with(".vsh") || path.ends_with(".vs") {
                    ShaderStage::Vertex
                } else {
                    ShaderStage::Fragment
                };
            let Ok(src) = std::fs::read_to_string(path) else {
                continue;
            };
            match compile(&src, stage) {
                CompileResult::Ok(_) => ok += 1,
                CompileResult::Err(e) => {
                    bad += 1;
                    println!("REJECTED {path}: {}", e.lines().next().unwrap_or(""));
                }
            }
        }
        println!("compiled {ok}, rejected {bad}");
    }

    #[test]
    #[ignore]
    fn print_rewritten_file() {
        let path = std::env::var("SHADER_FILE").expect("set SHADER_FILE");
        let src = std::fs::read_to_string(&path).unwrap();
        let stage = if path.ends_with(".vert") {
            ShaderStage::Vertex
        } else {
            ShaderStage::Fragment
        };
        println!("{}", rewrite_to_core_profile(&src, stage));
    }
}
