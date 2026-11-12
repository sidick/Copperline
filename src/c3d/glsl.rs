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
    let mut out = strip_precision_statements(source);
    out = inject_attribute_locations(&out);
    out = rewrite_sampler_calls(&out, "texture2D", "sampler2D");
    out = rewrite_sampler_calls(&out, "textureCube", "samplerCube");
    out = inject_uniform_bindings(&out, stage);
    out = replace_word(
        &out,
        "varying",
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

/// Drops every `precision <qualifier> <type>;` statement. A small
/// hand-written scan rather than a regex dependency: the grammar is just
/// "precision", whitespace, an identifier, whitespace, an identifier,
/// optional whitespace, `;`.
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

/// Rewrites every call `<fn_name>(<ident>, ...)` to `texture(<sampler_ctor>(
/// <ident>_tex, <ident>_samp), ...)`. See [`rewrite_to_core_profile`]'s doc
/// comment for why: GLES2's combined sampler uniforms are split into a
/// bare `textureND` and a `sampler` by [`inject_uniform_bindings`], and
/// naga only recombines them at the call site via this constructor-call
/// form. The first argument is assumed to be a bare identifier (the
/// uniform's name) -- GLES2 has no way to produce a sampler value other
/// than naming a `uniform sampler2D`/`samplerCube` variable directly, so
/// this always holds for valid input.
fn rewrite_sampler_calls(source: &str, fn_name: &str, sampler_ctor: &str) -> String {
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
        out.push_str("texture(");
        out.push_str(sampler_ctor);
        out.push('(');
        out.push_str(ident);
        out.push_str("_tex");
        out.push_str(index_suffix);
        out.push_str(", ");
        out.push_str(ident);
        out.push_str("_samp");
        out.push_str(index_suffix);
        out.push(')');
        rest = remainder;
    }
    out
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
const FRAGMENT_BINDING_BASE: u32 = 256;

/// Replaces each `uniform` with `layout(binding = N) uniform` (keeping
/// the word itself, unlike [`inject_attribute_locations`]'s `attribute`
/// -> `in` substitution), `N` counting occurrences in source order from
/// the stage's base. See [`rewrite_to_core_profile`]'s doc comment.
fn inject_uniform_bindings(source: &str, stage: ShaderStage) -> String {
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
        let after_ws = after_uniform.trim_start();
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
            out.push_str(&format!(
                "layout(binding = {next_binding}) uniform {texture_type} {name}_tex{array_suffix};\n\
                 layout(binding = {}) uniform sampler {name}_samp{array_suffix}",
                next_binding + 1
            ));
            next_binding += 2;
            rest = &after_name[array_len..];
        } else {
            out.push_str(&format!("layout(binding = {next_binding}) uniform"));
            next_binding += 1;
            rest = after_uniform;
        }
    }
    out
}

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

pub fn compile(source: &str, stage: ShaderStage) -> CompileResult {
    use glsl_lang::ast::TranslationUnit;
    use glsl_lang::parse::{DefaultParse, ParseOptions};

    let parse_options = ParseOptions {
        default_version: 100,
        ..Default::default()
    };
    if let Err(e) = TranslationUnit::parse_with_options(source, &parse_options) {
        return CompileResult::Err(e.to_string());
    }

    let rewritten = rewrite_to_core_profile(source, stage);
    let mut frontend = naga::front::glsl::Frontend::default();
    let options = naga::front::glsl::Options::from(stage);
    match frontend.parse(&options, &rewritten) {
        Ok(mut module) => {
            fix_sampler_binding_array_types(&mut module);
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
pub fn apply_clip_control_remap(module: &mut naga::Module, zero_to_one: bool) {
    if zero_to_one {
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
        remap_gl_position_z(types, &mut ep.function, gl_position_global, vec4_ty);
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

    let half = func
        .expressions
        .append(naga::Expression::Literal(naga::Literal::F32(0.5)), naga::Span::UNDEFINED);
    let x = func.expressions.append(
        naga::Expression::AccessIndex { base: orig_handle, index: 0 },
        naga::Span::UNDEFINED,
    );
    let y = func.expressions.append(
        naga::Expression::AccessIndex { base: orig_handle, index: 1 },
        naga::Span::UNDEFINED,
    );
    let z_old = func.expressions.append(
        naga::Expression::AccessIndex { base: orig_handle, index: 2 },
        naga::Span::UNDEFINED,
    );
    let w = func.expressions.append(
        naga::Expression::AccessIndex { base: orig_handle, index: 3 },
        naga::Span::UNDEFINED,
    );
    let sum = func.expressions.append(
        naga::Expression::Binary { op: naga::BinaryOperator::Add, left: z_old, right: w },
        naga::Span::UNDEFINED,
    );
    let new_z = func.expressions.append(
        naga::Expression::Binary { op: naga::BinaryOperator::Multiply, left: sum, right: half },
        naga::Span::UNDEFINED,
    );
    let new_vec = func.expressions.append(
        naga::Expression::Compose { ty: vec4_ty, components: vec![x, y, new_z, w] },
        naga::Span::UNDEFINED,
    );
    new_components[pos_member_idx] = new_vec;
    let new_ret = func.expressions.append(
        naga::Expression::Compose { ty: result_ty, components: new_components },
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
            naga::Statement::Loop { body, continuing, .. } => {
                if let Some(h) = find_return_value(body).or_else(|| find_return_value(continuing))
                {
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
            naga::Statement::Loop { body, continuing, .. } => {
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

#[cfg(test)]
mod tests {
    use super::*;

    const VERTEX_SRC: &str =
        "attribute vec4 position;\nvoid main() {\n    gl_Position = position;\n}\n";
    const FRAGMENT_SRC_OK: &str = "precision mediump float;\nvoid main() {\n    gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0);\n}\n";
    const FRAGMENT_SRC_BAD: &str =
        "precision mediump float;\nvoid main() {\n    gl_FragColor = vec4(1.0, 0.0, 0.0\n}\n";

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
                sampling: None,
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
                sampling: None,
                blend_src: None,
                per_primitive: false,
            })
        );
        assert_eq!(
            members[1].binding,
            Some(naga::Binding::Location {
                location: 1,
                interpolation: Some(naga::Interpolation::Perspective),
                sampling: None,
                blend_src: None,
                per_primitive: false,
            })
        );
    }

    #[test]
    fn rewrites_attribute_and_varying_by_stage() {
        let v = rewrite_to_core_profile("attribute vec4 a; varying vec4 v;", ShaderStage::Vertex);
        assert_eq!(v, "layout(location = 0) in vec4 a; out vec4 v;");
        let f = rewrite_to_core_profile("varying vec4 v;", ShaderStage::Fragment);
        assert_eq!(f, "in vec4 v;");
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
    fn uniforms_get_sequential_bindings_in_group_zero() {
        let src = "uniform float scale;\nuniform vec4 tint;\nattribute vec4 position;\nvoid main() { gl_Position = position * scale * tint; }\n";
        let result = compile(src, ShaderStage::Vertex);
        let CompileResult::Ok(module) = result else {
            panic!("{result:?}");
        };
        let uniforms: Vec<_> = module
            .global_variables
            .iter()
            .filter(|(_, gv)| gv.space == naga::AddressSpace::Uniform)
            .map(|(_, gv)| (gv.name.clone(), gv.binding))
            .collect();
        assert_eq!(
            uniforms,
            vec![
                (
                    Some("scale".to_string()),
                    Some(naga::ResourceBinding {
                        group: 0,
                        binding: 0
                    })
                ),
                (
                    Some("tint".to_string()),
                    Some(naga::ResourceBinding {
                        group: 0,
                        binding: 1
                    })
                ),
            ]
        );
    }

    #[test]
    fn fragment_stage_uniforms_use_the_disjoint_binding_range() {
        let out = inject_uniform_bindings("uniform vec4 a; uniform vec4 b;", ShaderStage::Fragment);
        assert_eq!(
            out,
            format!(
                "layout(binding = {FRAGMENT_BINDING_BASE}) uniform vec4 a; layout(binding = {}) uniform vec4 b;",
                FRAGMENT_BINDING_BASE + 1
            )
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
                sampling: None,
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
        apply_clip_control_remap(&mut module, false);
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
        apply_clip_control_remap(&mut module, true);
        validate(&module).expect("untouched module must still validate");
    }
}
