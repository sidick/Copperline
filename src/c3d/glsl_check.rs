// SPDX-License-Identifier: GPL-3.0-or-later

//! Semantic checks for GLSL ES 1.00 that `glsl-lang`'s grammar accepts but
//! the language forbids: expression typing (there are no implicit
//! conversions in ES 1.00), constant expressions, scoping and
//! redeclaration, function and return rules, and qualifier order.
//!
//! The checker is deliberately conservative. Any type it cannot work out
//! becomes [`Ty::Unknown`], and an unknown type never produces an error, so
//! a shader using a construct the checker does not model is accepted rather
//! than wrongly rejected. Only the first error found is reported.

use glsl_lang::ast::*;
use naga::ShaderStage;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum B {
    Bool,
    Int,
    Float,
}

#[derive(Clone, Debug, PartialEq)]
enum Ty {
    Unknown,
    Void,
    Scalar(B),
    Vec(B, u8),
    Mat(u8),
    Sampler,
    Struct(String),
    Array(Box<Ty>, Option<u32>),
}

impl Ty {
    fn comps(&self) -> Option<u32> {
        match self {
            Ty::Scalar(_) => Some(1),
            Ty::Vec(_, n) => Some(*n as u32),
            Ty::Mat(n) => Some((*n as u32) * (*n as u32)),
            _ => None,
        }
    }
    fn base(&self) -> Option<B> {
        match self {
            Ty::Scalar(b) | Ty::Vec(b, _) => Some(*b),
            Ty::Mat(_) => Some(B::Float),
            _ => None,
        }
    }
    fn name(&self) -> String {
        match self {
            Ty::Unknown => "<unknown>".into(),
            Ty::Void => "void".into(),
            Ty::Scalar(B::Bool) => "bool".into(),
            Ty::Scalar(B::Int) => "int".into(),
            Ty::Scalar(B::Float) => "float".into(),
            Ty::Vec(B::Bool, n) => format!("bvec{n}"),
            Ty::Vec(B::Int, n) => format!("ivec{n}"),
            Ty::Vec(B::Float, n) => format!("vec{n}"),
            Ty::Mat(n) => format!("mat{n}"),
            Ty::Sampler => "sampler".into(),
            Ty::Struct(n) => n.clone(),
            Ty::Array(t, _) => format!("{}[]", t.name()),
        }
    }
}

/// What the checker knows about one expression.
#[derive(Clone, Debug)]
struct E {
    ty: Ty,
    /// A constant expression in the ES 1.00 sense.
    ce: bool,
    /// An l-value (something assignable, ignoring `readonly`).
    lv: bool,
    readonly: bool,
}

impl E {
    fn value(ty: Ty) -> E {
        E {
            ty,
            ce: false,
            lv: false,
            readonly: false,
        }
    }
    fn constant(ty: Ty) -> E {
        E {
            ty,
            ce: true,
            lv: false,
            readonly: false,
        }
    }
    fn unknown() -> E {
        E::value(Ty::Unknown)
    }
}

struct Sym {
    ty: Ty,
    ce: bool,
    readonly: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PQ {
    In,
    Out,
    InOut,
}

#[derive(Clone, Debug)]
struct Param {
    ty: Ty,
    pq: PQ,
    konst: bool,
}

struct Func {
    ret: Ty,
    params: Vec<Param>,
    defined: bool,
}

/// Qualifiers found on a declaration, with the order they appeared in.
#[derive(Default)]
struct Quals {
    konst: bool,
    uniform: bool,
    attribute: bool,
    varying: bool,
    pq: Option<PQ>,
    /// A storage qualifier followed a precision qualifier.
    storage_after_precision: bool,
    /// `in`/`out`/`inout` preceded `const`.
    const_after_direction: bool,
}

const BUILTIN_FUNCTIONS: &[&str] = &[
    "radians",
    "degrees",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "pow",
    "exp",
    "log",
    "exp2",
    "log2",
    "sqrt",
    "inversesqrt",
    "abs",
    "sign",
    "floor",
    "ceil",
    "fract",
    "mod",
    "min",
    "max",
    "clamp",
    "mix",
    "step",
    "smoothstep",
    "length",
    "distance",
    "dot",
    "cross",
    "normalize",
    "faceforward",
    "reflect",
    "refract",
    "matrixCompMult",
    "lessThan",
    "lessThanEqual",
    "greaterThan",
    "greaterThanEqual",
    "equal",
    "notEqual",
    "any",
    "all",
    "not",
    "texture2D",
    "texture2DProj",
    "texture2DLod",
    "texture2DProjLod",
    "textureCube",
    "textureCubeLod",
    "dFdx",
    "dFdy",
    "fwidth",
    "texture2DLodEXT",
    "texture2DProjLodEXT",
    "textureCubeLodEXT",
    "texture2DGradEXT",
    "texture2DProjGradEXT",
    "textureCubeGradEXT",
];

/// Words reserved for future use in GLSL ES 1.00 (spec section 3.6).
pub const RESERVED_WORDS: &[&str] = &[
    "asm",
    "class",
    "union",
    "enum",
    "typedef",
    "template",
    "this",
    "packed",
    "goto",
    "switch",
    "default",
    "inline",
    "noinline",
    "volatile",
    "public",
    "static",
    "extern",
    "external",
    "interface",
    "flat",
    "long",
    "short",
    "double",
    "half",
    "fixed",
    "unsigned",
    "superp",
    "input",
    "output",
    "hvec2",
    "hvec3",
    "hvec4",
    "dvec2",
    "dvec3",
    "dvec4",
    "fvec2",
    "fvec3",
    "fvec4",
    "sampler1D",
    "sampler3D",
    "sampler1DShadow",
    "sampler2DShadow",
    "sampler2DRect",
    "sampler3DRect",
    "sampler2DRectShadow",
    "sizeof",
    "cast",
    "namespace",
    "using",
];

struct Checker {
    stage: ShaderStage,
    scopes: Vec<HashMap<String, Sym>>,
    funcs: HashMap<String, Vec<Func>>,
    structs: HashMap<String, Vec<(String, Ty)>>,
    anon: u32,
    err: Option<String>,
    loop_depth: u32,
    ret: Option<Ty>,
    in_function: bool,
    struct_eqs: Vec<StructEq>,
    bare_declarations: Vec<(usize, usize)>,
    bool_truncations: Vec<(usize, usize, u8)>,
    bool_widenings: Vec<(usize, usize, &'static str)>,
    do_whiles: Vec<DoWhile>,
    short_circuits: Vec<ShortCircuit>,
    alias_seen: Vec<AliasSeen>,
    alias_copies: Vec<AliasCopy>,
    /// Every `&&`/`||` whose right operand has side effects, found so far;
    /// the statement that holds one decides whether it can be hoisted.
    sc_seen: Vec<ScSeen>,
    /// Calls of user functions, assignments and increments seen so far.
    effects: u32,
    continues: u32,
    scalar_calls: Vec<(usize, usize, &'static str)>,
    first_function: Option<usize>,
}

/// A call passing one variable to two out/inout parameters, found while
/// checking a call and not yet tied to its statement.
struct AliasSeen {
    arg: (usize, usize),
    name: String,
    ty: String,
    len: Option<u32>,
}

/// `f(x, x)` with both parameters out/inout. GLSL copies each in and out, so
/// the two see separate values; naga passes pointers and they alias. The
/// later argument is replaced by a temporary that is copied from the variable
/// before the statement and back to it after, so it is written out last.
#[derive(Debug, Clone)]
pub struct AliasCopy {
    pub stmt: (usize, usize),
    pub arg: (usize, usize),
    pub name: String,
    /// Type name (the element type for an array).
    pub ty: String,
    pub len: Option<u32>,
}

/// A `&&`/`||` seen by the checker whose right operand has side effects.
#[derive(Clone)]
struct ScSeen {
    whole: (usize, usize),
    lhs: (usize, usize),
    rhs: (usize, usize),
    or: bool,
}

/// `x = (e1, a && b);` or `T x = a && b;` where `b` has side effects. naga
/// evaluates both operands of `&&`/`||`, so `b` would run even when `a`
/// decides the result. The caller hoists the evaluation in front of the
/// statement: `e1; bool t = a; if (t) { t = b; }`, then uses `t` in place of
/// the expression. Byte ranges into the parsed source.
#[derive(Debug, Clone)]
pub struct ShortCircuit {
    /// Start of the statement holding the expression.
    pub stmt_start: usize,
    /// The expression to replace with the temporary.
    pub expr: (usize, usize),
    /// Comma-operator operands evaluated before the `&&`/`||`, in order.
    pub lefts: Vec<(usize, usize)>,
    pub lhs: (usize, usize),
    pub rhs: (usize, usize),
    pub or: bool,
}

/// A `do { ... continue; ... } while (cond);`. naga's front end emits the
/// condition as the last statement of the loop body, so a `continue`
/// skips it and the loop never ends. Byte ranges into the parsed source
/// let the caller recast it as a `while` whose head evaluates `cond`.
#[derive(Debug, Clone)]
pub struct DoWhile {
    /// The whole statement, from `do` through the closing `;`.
    pub stmt: (usize, usize),
    pub body: (usize, usize),
    pub cond: (usize, usize),
}

/// A `==`/`!=` between two structs, which naga cannot compile: byte ranges
/// into the parsed source for both operands and the member paths to compare
/// (`.a`, `.b.x`; nested structs expanded), so the caller can replace the
/// comparison with one per member.
#[derive(Clone, Debug)]
pub struct StructEq {
    pub left: (usize, usize),
    pub right: (usize, usize),
    pub negate: bool,
    pub leaves: Vec<String>,
}

/// Runs the checks over a parsed translation unit; `Some(message)` is the
/// first error.
pub fn check(tu: &TranslationUnit, stage: ShaderStage) -> Option<String> {
    check_with_rewrites(tu, stage).0
}

/// Source edits a valid shader needs before naga can take it.
#[derive(Default)]
pub struct Rewrites {
    /// Struct comparisons (see [`StructEq`]).
    pub struct_eqs: Vec<StructEq>,
    /// Declarations that are the whole body of an `if`/`else`/loop with no
    /// braces. The declaration is scoped to that statement alone, which naga
    /// does not model, so it must be wrapped in a block.
    pub bare_declarations: Vec<(usize, usize)>,
    /// The argument range and target width of an int/float constructor
    /// narrowing a bool vector (`int(bvec4)`, `ivec2(bvec4)`): naga's front
    /// end converts every component and leaves the result too wide, so the
    /// argument is cut to the target's width first.
    pub bool_truncations: Vec<(usize, usize, u8)>,
    /// The argument range and cast (`float`/`int`) of a numeric vector or
    /// matrix constructor given a single bool scalar (`vec2(b)`,
    /// `mat3(b)`): naga's splat of a bool misconverts, so the argument is
    /// cast to the component type first.
    pub bool_widenings: Vec<(usize, usize, &'static str)>,
    /// `do`/`while` loops containing a `continue` (see [`DoWhile`]).
    pub do_whiles: Vec<DoWhile>,
    /// `&&`/`||` whose right operand has side effects (see [`ShortCircuit`]).
    pub short_circuits: Vec<ShortCircuit>,
    /// Out/inout arguments aliasing an earlier one (see [`AliasCopy`]).
    pub alias_copies: Vec<AliasCopy>,
    /// Calls of dot/normalize/faceforward/reflect/refract on scalar floats,
    /// which naga only takes on vectors: the callee's byte range and the name
    /// of the scalar helper to call instead.
    pub scalar_calls: Vec<(usize, usize, &'static str)>,
    /// Where the helpers for `scalar_calls` can be defined: the start of the
    /// first function definition.
    pub helpers_at: Option<usize>,
}

/// [`check`], plus the edits naga needs (see [`Rewrites`]).
pub fn check_with_rewrites(tu: &TranslationUnit, stage: ShaderStage) -> (Option<String>, Rewrites) {
    let mut c = Checker {
        stage,
        scopes: vec![HashMap::new()],
        funcs: HashMap::new(),
        structs: HashMap::new(),
        anon: 0,
        err: None,
        loop_depth: 0,
        ret: None,
        in_function: false,
        struct_eqs: Vec::new(),
        bare_declarations: Vec::new(),
        do_whiles: Vec::new(),
        short_circuits: Vec::new(),
        alias_seen: Vec::new(),
        alias_copies: Vec::new(),
        sc_seen: Vec::new(),
        effects: 0,
        continues: 0,
        bool_truncations: Vec::new(),
        bool_widenings: Vec::new(),
        scalar_calls: Vec::new(),
        first_function: None,
    };
    c.declare_builtins();
    for decl in &tu.0 {
        match &**decl {
            ExternalDeclarationData::FunctionDefinition(f) => c.function_definition(f),
            ExternalDeclarationData::Declaration(d) => c.declaration(d),
            ExternalDeclarationData::Preprocessor(_) => {}
        }
        if c.err.is_some() {
            break;
        }
    }
    (
        c.err,
        Rewrites {
            struct_eqs: c.struct_eqs,
            bare_declarations: c.bare_declarations,
            bool_truncations: c.bool_truncations,
            bool_widenings: c.bool_widenings,
            do_whiles: c.do_whiles,
            short_circuits: c.short_circuits,
            alias_copies: c.alias_copies,
            scalar_calls: c.scalar_calls,
            helpers_at: c.first_function,
        },
    )
}

impl Checker {
    fn fail(&mut self, msg: impl Into<String>) {
        if self.err.is_none() {
            self.err = Some(format!("ERROR: 0:0: {}", msg.into()));
        }
    }

    fn declare_builtins(&mut self) {
        let int_const = |s: &mut Checker, n: &str| {
            s.scopes[0].insert(
                n.into(),
                Sym {
                    ty: Ty::Scalar(B::Int),
                    ce: true,
                    readonly: true,
                },
            );
        };
        for n in [
            "gl_MaxVertexAttribs",
            "gl_MaxVertexUniformVectors",
            "gl_MaxVaryingVectors",
            "gl_MaxVertexTextureImageUnits",
            "gl_MaxCombinedTextureImageUnits",
            "gl_MaxTextureImageUnits",
            "gl_MaxFragmentUniformVectors",
            "gl_MaxDrawBuffers",
        ] {
            int_const(self, n);
        }
        let v4 = Ty::Vec(B::Float, 4);
        let globals: &[(&str, Ty, bool)] = match self.stage {
            ShaderStage::Vertex => &[
                ("gl_Position", Ty::Vec(B::Float, 4), false),
                ("gl_PointSize", Ty::Scalar(B::Float), false),
            ],
            _ => &[
                ("gl_FragCoord", Ty::Vec(B::Float, 4), true),
                ("gl_FrontFacing", Ty::Scalar(B::Bool), true),
                ("gl_PointCoord", Ty::Vec(B::Float, 2), true),
                ("gl_FragColor", Ty::Vec(B::Float, 4), false),
            ],
        };
        for (n, ty, ro) in globals {
            self.scopes[0].insert(
                (*n).into(),
                Sym {
                    ty: ty.clone(),
                    ce: false,
                    readonly: *ro,
                },
            );
        }
        if self.stage != ShaderStage::Vertex {
            self.scopes[0].insert(
                "gl_FragData".into(),
                Sym {
                    ty: Ty::Array(Box::new(v4), None),
                    ce: false,
                    readonly: false,
                },
            );
        }
        self.structs.insert(
            "gl_DepthRangeParameters".into(),
            ["near", "far", "diff"]
                .iter()
                .map(|n| ((*n).into(), Ty::Scalar(B::Float)))
                .collect(),
        );
        self.scopes[0].insert(
            "gl_DepthRange".into(),
            Sym {
                ty: Ty::Struct("gl_DepthRangeParameters".into()),
                ce: false,
                readonly: true,
            },
        );
    }

    // ---- types ----------------------------------------------------------

    fn ty_of_spec(&mut self, ts: &TypeSpecifier) -> Ty {
        use TypeSpecifierNonArrayData as T;
        let base = match &*ts.ty {
            T::Void => Ty::Void,
            T::Bool => Ty::Scalar(B::Bool),
            T::Int => Ty::Scalar(B::Int),
            T::Float => Ty::Scalar(B::Float),
            T::Vec2 => Ty::Vec(B::Float, 2),
            T::Vec3 => Ty::Vec(B::Float, 3),
            T::Vec4 => Ty::Vec(B::Float, 4),
            T::BVec2 => Ty::Vec(B::Bool, 2),
            T::BVec3 => Ty::Vec(B::Bool, 3),
            T::BVec4 => Ty::Vec(B::Bool, 4),
            T::IVec2 => Ty::Vec(B::Int, 2),
            T::IVec3 => Ty::Vec(B::Int, 3),
            T::IVec4 => Ty::Vec(B::Int, 4),
            T::Mat2 => Ty::Mat(2),
            T::Mat3 => Ty::Mat(3),
            T::Mat4 => Ty::Mat(4),
            T::Sampler2D | T::SamplerCube => Ty::Sampler,
            T::Struct(spec) => self.struct_type(spec),
            T::TypeName(n) => {
                if self.structs.contains_key(n.as_str()) {
                    Ty::Struct(n.as_str().to_string())
                } else {
                    Ty::Unknown
                }
            }
            _ => Ty::Unknown,
        };
        self.with_array(base, ts.array_specifier.as_ref())
    }

    fn with_array(&mut self, base: Ty, spec: Option<&ArraySpecifier>) -> Ty {
        let Some(spec) = spec else { return base };
        let mut ty = base;
        for dim in spec.dimensions.iter().rev() {
            let size = match &**dim {
                ArraySpecifierDimensionData::Unsized => None,
                ArraySpecifierDimensionData::ExplicitlySized(e) => match &***e {
                    ExprData::IntConst(n) if *n > 0 => Some(*n as u32),
                    _ => None,
                },
            };
            ty = Ty::Array(Box::new(ty), size);
        }
        ty
    }

    fn struct_type(&mut self, spec: &StructSpecifier) -> Ty {
        let name = match &spec.name {
            Some(n) => n.as_str().to_string(),
            None => {
                self.anon += 1;
                format!("<anonymous {}>", self.anon)
            }
        };
        if spec.name.is_some()
            && (self.funcs.contains_key(&name)
                || self.scopes.last().is_some_and(|s| s.contains_key(&name)))
        {
            self.fail(format!("'{name}' redeclared as a structure"));
        }
        let mut fields = Vec::new();
        for f in &spec.fields {
            let base = self.ty_of_spec(&f.ty);
            for id in &f.identifiers {
                let ty = self.with_array(base.clone(), id.array_spec.as_ref());
                fields.push((id.ident.as_str().to_string(), ty));
            }
        }
        self.structs.insert(name.clone(), fields);
        Ty::Struct(name)
    }

    fn struct_has_array(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Array(..) => true,
            Ty::Struct(n) => self
                .structs
                .get(n)
                .is_some_and(|f| f.iter().any(|(_, t)| self.struct_has_array(t))),
            _ => false,
        }
    }

    fn quals(&mut self, q: Option<&TypeQualifier>) -> Quals {
        let mut out = Quals::default();
        let Some(q) = q else { return out };
        let mut seen_precision = false;
        for spec in &q.qualifiers {
            match &**spec {
                TypeQualifierSpecData::Precision(_) => seen_precision = true,
                TypeQualifierSpecData::Storage(s) => {
                    if seen_precision {
                        out.storage_after_precision = true;
                    }
                    match &**s {
                        StorageQualifierData::Const => {
                            if out.pq.is_some() {
                                out.const_after_direction = true;
                            }
                            out.konst = true;
                        }
                        StorageQualifierData::Uniform => out.uniform = true,
                        StorageQualifierData::Attribute => out.attribute = true,
                        StorageQualifierData::Varying => out.varying = true,
                        StorageQualifierData::In => out.pq = Some(PQ::In),
                        StorageQualifierData::Out => out.pq = Some(PQ::Out),
                        StorageQualifierData::InOut => out.pq = Some(PQ::InOut),
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        out
    }

    // ---- scopes ---------------------------------------------------------

    fn push(&mut self) {
        self.scopes.push(HashMap::new());
    }
    fn pop(&mut self) {
        self.scopes.pop();
    }

    fn lookup(&self, name: &str) -> Option<&Sym> {
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }

    fn declare_var(&mut self, name: &str, sym: Sym) {
        if name.starts_with("gl_") {
            self.fail(format!(
                "'{name}': identifiers starting with 'gl_' are reserved"
            ));
            return;
        }
        if RESERVED_WORDS.contains(&name) {
            self.fail(format!("'{name}': reserved keyword"));
            return;
        }
        if self.scopes.len() == 1 && self.funcs.contains_key(name) {
            self.fail(format!(
                "'{name}': redeclared as a variable, a function of that name exists"
            ));
            return;
        }
        let scope = self.scopes.last_mut().expect("scope stack is never empty");
        if scope.contains_key(name) {
            self.fail(format!("'{name}': redeclaration"));
            return;
        }
        scope.insert(name.to_string(), sym);
    }

    // ---- declarations ---------------------------------------------------

    fn declaration(&mut self, d: &Declaration) {
        match &**d {
            DeclarationData::FunctionPrototype(p) => {
                if self.in_function {
                    self.fail("a function prototype may only appear at global scope");
                    return;
                }
                self.function_prototype(p, false);
            }
            DeclarationData::InitDeclaratorList(list) => {
                let head = &list.head;
                let q = self.quals(head.ty.qualifier.as_ref());
                if q.storage_after_precision {
                    self.fail("a storage qualifier must precede the precision qualifier");
                    return;
                }
                if self.in_function && (q.uniform || q.attribute || q.varying) {
                    self.fail(
                        "a uniform, attribute or varying may only be declared at global scope",
                    );
                    return;
                }
                let base = self.ty_of_spec(&head.ty.ty);
                if let Some(name) = &head.name {
                    let ty = self.with_array(base.clone(), head.array_specifier.as_ref());
                    self.declarator(name.as_str(), ty, &q, head.initializer.as_ref());
                }
                for t in &list.tail {
                    let ty = self.with_array(base.clone(), t.ident.array_spec.as_ref());
                    self.declarator(t.ident.ident.as_str(), ty, &q, t.initializer.as_ref());
                }
            }
            _ => {}
        }
    }

    fn declarator(&mut self, name: &str, ty: Ty, q: &Quals, init: Option<&Initializer>) {
        if ty == Ty::Void {
            self.fail(format!("'{name}': a variable cannot be void"));
            return;
        }
        let mut ce = false;
        if let Some(init) = init {
            if q.uniform || q.attribute || q.varying {
                self.fail(format!(
                    "'{name}': a uniform, attribute or varying cannot be initialized"
                ));
                return;
            }
            if let InitializerData::Simple(e) = &**init {
                let v = self.expr(e);
                if self.err.is_some() {
                    return;
                }
                if ty != Ty::Unknown && v.ty != Ty::Unknown && !self.same_type(&ty, &v.ty) {
                    self.fail(format!(
                        "'{name}': cannot convert from '{}' to '{}'",
                        v.ty.name(),
                        ty.name()
                    ));
                    return;
                }
                if q.konst && !v.ce {
                    self.fail(format!(
                        "'{name}': a const must be initialized with a constant expression"
                    ));
                    return;
                }
                ce = q.konst && v.ce;
            }
        } else if q.konst {
            self.fail(format!("'{name}': a const must be initialized"));
            return;
        }
        let readonly = q.konst
            || q.uniform
            || q.attribute
            || (q.varying && self.stage == ShaderStage::Fragment);
        self.declare_var(name, Sym { ty, ce, readonly });
    }

    fn same_type(&self, a: &Ty, b: &Ty) -> bool {
        match (a, b) {
            (Ty::Array(x, n), Ty::Array(y, m)) => {
                self.same_type(x, y) && (n == m || n.is_none() || m.is_none())
            }
            _ => a == b,
        }
    }

    fn param(&mut self, p: &FunctionParameterDeclaration) -> (Option<String>, Param) {
        let (q, ty, name) = match &**p {
            FunctionParameterDeclarationData::Named(q, d) => {
                let base = self.ty_of_spec(&d.ty);
                let ty = self.with_array(base, d.ident.array_spec.as_ref());
                (q.as_ref(), ty, Some(d.ident.ident.as_str().to_string()))
            }
            FunctionParameterDeclarationData::Unnamed(q, ts) => {
                (q.as_ref(), self.ty_of_spec(ts), None)
            }
        };
        let quals = self.quals(q);
        if quals.storage_after_precision {
            self.fail("a parameter qualifier must precede the precision qualifier");
        }
        if quals.const_after_direction {
            self.fail("'const' must precede the parameter direction qualifier");
        }
        if quals.uniform || quals.attribute || quals.varying {
            self.fail("a function parameter cannot be a uniform, attribute or varying");
        }
        if matches!(&ty, Ty::Array(_, None)) {
            self.fail("an array parameter needs a size");
        }
        (
            name,
            Param {
                ty,
                pq: quals.pq.unwrap_or(PQ::In),
                konst: quals.konst,
            },
        )
    }

    /// Registers a function's signature; returns its parameters (with names)
    /// for the definition to declare.
    fn function_prototype(
        &mut self,
        p: &FunctionPrototype,
        defining: bool,
    ) -> Vec<(Option<String>, Param)> {
        let name = p.name.as_str().to_string();
        let rq = self.quals(p.ty.qualifier.as_ref());
        if rq.uniform || rq.attribute || rq.varying {
            self.fail(format!(
                "'{name}': a function return type cannot have a storage qualifier"
            ));
        }
        let ret = {
            let base = self.ty_of_spec(&p.ty.ty);
            self.with_array(base, None)
        };
        if matches!(&ret, Ty::Array(..)) || self.struct_has_array(&ret) {
            self.fail(format!("'{name}': a function cannot return an array"));
        }
        let mut params = Vec::new();
        for param in &p.parameters {
            let (n, pr) = self.param(param);
            // `f(void)`.
            if n.is_none() && pr.ty == Ty::Void && p.parameters.len() == 1 {
                continue;
            }
            params.push((n, pr));
        }
        if name == "main" && (ret != Ty::Void || !params.is_empty()) {
            self.fail("'main' must be 'void main()'");
        }
        // A built-in may be overloaded with other types; redeclaring one of
        // its own float signatures is the error.
        if let Some(arity) = builtin_float_arity(&name) {
            let float_based = |t: &Ty| matches!(t, Ty::Scalar(B::Float) | Ty::Vec(B::Float, _));
            if params.len() == arity && params.iter().all(|(_, p)| float_based(&p.ty)) {
                self.fail(format!("'{name}': built-in functions cannot be redefined"));
            }
        }
        if name.starts_with("gl_") {
            self.fail(format!(
                "'{name}': identifiers starting with 'gl_' are reserved"
            ));
        }
        if self.scopes[0].contains_key(&name) || self.structs.contains_key(&name) {
            self.fail(format!("'{name}': redeclared as a function"));
        }
        if self.err.is_some() {
            return params;
        }
        let sig: Vec<Param> = params.iter().map(|(_, p)| p.clone()).collect();
        let mut problem: Option<String> = None;
        {
            let overloads = self.funcs.entry(name.clone()).or_default();
            let same = overloads.iter_mut().find(|f| {
                f.params.len() == sig.len() && f.params.iter().zip(&sig).all(|(a, b)| a.ty == b.ty)
            });
            match same {
                Some(f) => {
                    if f.ret != ret {
                        problem = Some(format!("'{name}': overload differs only in return type"));
                    } else if f
                        .params
                        .iter()
                        .zip(&sig)
                        .any(|(a, b)| a.pq != b.pq || a.konst != b.konst)
                    {
                        problem = Some(format!(
                            "'{name}': parameter qualifiers differ from the earlier declaration"
                        ));
                    } else if defining {
                        if f.defined {
                            problem = Some(format!("'{name}': function redefined"));
                        }
                        f.defined = true;
                    }
                }
                None => overloads.push(Func {
                    ret,
                    params: sig,
                    defined: defining,
                }),
            }
        }
        if let Some(msg) = problem {
            self.fail(msg);
        }
        params
    }

    fn function_definition(&mut self, f: &FunctionDefinition) {
        if self.first_function.is_none() {
            if let Some(span) = f.span {
                self.first_function = Some(usize::from(span.range().start()));
            }
        }
        let params = self.function_prototype(&f.prototype, true);
        if self.err.is_some() {
            return;
        }
        let ret = { self.ty_of_spec(&f.prototype.ty.ty) };
        self.push();
        self.in_function = true;
        self.ret = Some(ret);
        for (name, p) in params {
            if let Some(name) = name {
                // A `const` parameter is read-only but not a constant
                // expression.
                self.declare_var(
                    &name,
                    Sym {
                        ty: p.ty,
                        ce: false,
                        readonly: p.konst,
                    },
                );
            }
        }
        // The body is a block nested inside the parameters' scope, so a
        // local may reuse a parameter's name.
        self.push();
        for s in &f.statement.statement_list {
            self.statement(s);
        }
        self.pop();
        self.in_function = false;
        self.ret = None;
        self.pop();
    }

    // ---- statements -----------------------------------------------------

    fn statement(&mut self, s: &Statement) {
        if self.err.is_some() {
            return;
        }
        let mark = self.alias_seen.len();
        self.statement_inner(s);
        let seen: Vec<AliasSeen> = self.alias_seen.drain(mark..).collect();
        if let (true, Some(span), false) = (
            matches!(
                &**s,
                StatementData::Declaration(_) | StatementData::Expression(_)
            ),
            s.span,
            seen.is_empty(),
        ) {
            let r = span.range();
            let stmt = (usize::from(r.start()), usize::from(r.end()));
            if !self.bare_declarations.iter().any(|b| b.0 == stmt.0) {
                for a in seen {
                    self.alias_copies.push(AliasCopy {
                        stmt,
                        arg: a.arg,
                        name: a.name,
                        ty: a.ty,
                        len: a.len,
                    });
                }
            }
        }
    }

    fn statement_inner(&mut self, s: &Statement) {
        match &**s {
            StatementData::Declaration(d) => {
                self.declaration(d);
                if let DeclarationData::InitDeclaratorList(list) = &**d {
                    if let (true, Some(init)) =
                        (list.tail.is_empty(), list.head.initializer.as_ref())
                    {
                        if let InitializerData::Simple(e) = &**init {
                            self.hoist_short_circuit(s, e);
                        }
                    }
                }
            }
            StatementData::Expression(e) => {
                if let Some(e) = &e.0 {
                    self.expr(e);
                    if let ExprData::Assignment(_, op, r) = &**e {
                        if matches!(&**op, AssignmentOpData::Equal) {
                            self.hoist_short_circuit(s, r);
                        }
                    }
                }
            }
            StatementData::Selection(sel) => {
                self.expect_bool(&sel.cond, "an if condition");
                match &*sel.rest {
                    SelectionRestStatementData::Statement(a) => self.scoped(a),
                    SelectionRestStatementData::Else(a, b) => {
                        self.scoped(a);
                        self.scoped(b);
                    }
                }
            }
            StatementData::Iteration(it) => self.iteration(it),
            StatementData::Jump(j) => match &**j {
                JumpStatementData::Break | JumpStatementData::Continue => {
                    if matches!(&**j, JumpStatementData::Continue) {
                        self.continues += 1;
                    }
                    if self.loop_depth == 0 {
                        self.fail("'break' or 'continue' outside a loop");
                    }
                }
                JumpStatementData::Discard => {
                    if self.stage != ShaderStage::Fragment {
                        self.fail("'discard' is only allowed in a fragment shader");
                    }
                }
                JumpStatementData::Return(v) => self.return_statement(v.as_deref()),
            },
            StatementData::Compound(c) => {
                self.push();
                for s in &c.statement_list {
                    self.statement(s);
                }
                self.pop();
            }
            StatementData::Switch(_) | StatementData::CaseLabel(_) => {}
        }
    }

    /// Records a `&&`/`||` with a side-effecting right operand that is the
    /// last operand of `e`, the whole value a statement assigns.
    fn hoist_short_circuit(&mut self, stmt: &Statement, e: &Expr) {
        fn flatten<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
            if let ExprData::Comma(a, b) = &**e {
                flatten(a, out);
                flatten(b, out);
            } else {
                out.push(e);
            }
        }
        let range = |e: &Expr| {
            e.span
                .map(|s| (usize::from(s.range().start()), usize::from(s.range().end())))
        };
        let (Some(st), Some(whole)) = (stmt.span, range(e)) else {
            return;
        };
        let stmt_start = usize::from(st.range().start());
        if self.bare_declarations.iter().any(|b| b.0 == stmt_start) {
            return;
        }
        let mut parts = Vec::new();
        flatten(e, &mut parts);
        let Some((last, lefts)) = parts.split_last() else {
            return;
        };
        let Some(last_range) = range(last) else {
            return;
        };
        let Some(seen) = self.sc_seen.iter().find(|s| s.whole == last_range).cloned() else {
            return;
        };
        let lefts: Option<Vec<_>> = lefts.iter().map(|l| range(l)).collect();
        let Some(lefts) = lefts else { return };
        self.short_circuits.push(ShortCircuit {
            stmt_start,
            expr: whole,
            lefts,
            lhs: seen.lhs,
            rhs: seen.rhs,
            or: seen.or,
        });
    }

    fn note_bare_declaration(&mut self, s: &Statement) {
        if let (StatementData::Declaration(_), Some(span)) = (&**s, s.span) {
            let r = span.range();
            self.bare_declarations
                .push((usize::from(r.start()), usize::from(r.end())));
        }
    }

    fn scoped(&mut self, s: &Statement) {
        self.note_bare_declaration(s);
        self.push();
        self.statement(s);
        self.pop();
    }

    /// A loop body: a compound body shares the scope of the loop's own
    /// declarations, as GLSL ES 1.00 specifies.
    fn loop_body(&mut self, body: &Statement) {
        self.note_bare_declaration(body);
        self.loop_depth += 1;
        match &**body {
            StatementData::Compound(c) => {
                for s in &c.statement_list {
                    self.statement(s);
                }
            }
            _ => self.statement(body),
        }
        self.loop_depth -= 1;
    }

    fn condition(&mut self, c: &Condition) {
        match &**c {
            ConditionData::Expr(e) => self.expect_bool(e, "a loop condition"),
            ConditionData::Assignment(ty, ident, init) => {
                let t = self.ty_of_spec(&ty.ty);
                if let InitializerData::Simple(e) = &**init {
                    let v = self.expr(e);
                    if self.err.is_none() && v.ty != Ty::Unknown && t != Ty::Unknown && v.ty != t {
                        self.fail(format!(
                            "cannot convert from '{}' to '{}'",
                            v.ty.name(),
                            t.name()
                        ));
                    }
                }
                if t != Ty::Scalar(B::Bool) && t != Ty::Unknown {
                    self.fail("a condition must be a bool");
                }
                self.declare_var(
                    ident.as_str(),
                    Sym {
                        ty: t,
                        ce: false,
                        readonly: false,
                    },
                );
            }
        }
    }

    fn iteration(&mut self, it: &IterationStatement) {
        match &**it {
            IterationStatementData::While(c, body) => {
                self.push();
                self.condition(c);
                self.loop_body(body);
                self.pop();
            }
            IterationStatementData::DoWhile(body, cond) => {
                let continues = self.continues;
                self.push();
                self.loop_body(body);
                self.pop();
                self.expect_bool(cond, "a do-while condition");
                if self.continues != continues {
                    if let (Some(s), Some(b), Some(c)) = (it.span, body.span, cond.span) {
                        let (s, b, c) = (s.range(), b.range(), c.range());
                        let range =
                            |r: std::ops::Range<_>| (usize::from(r.start), usize::from(r.end));
                        self.do_whiles.push(DoWhile {
                            stmt: range(s.start()..s.end()),
                            body: range(b.start()..b.end()),
                            cond: range(c.start()..c.end()),
                        });
                    }
                }
            }
            IterationStatementData::For(init, rest, body) => {
                self.push();
                match &**init {
                    ForInitStatementData::Expression(Some(e)) => {
                        self.expr(e);
                    }
                    ForInitStatementData::Expression(None) => {}
                    ForInitStatementData::Declaration(d) => self.declaration(d),
                }
                if let Some(c) = &rest.condition {
                    self.condition(c);
                }
                if let Some(e) = &rest.post_expr {
                    self.expr(e);
                }
                self.loop_body(body);
                self.pop();
            }
        }
    }

    fn return_statement(&mut self, v: Option<&Expr>) {
        let Some(want) = self.ret.clone() else { return };
        match v {
            None => {
                if want != Ty::Void && want != Ty::Unknown {
                    self.fail("a non-void function must return a value");
                }
            }
            Some(e) => {
                let got = self.expr(e);
                if self.err.is_some() {
                    return;
                }
                if want == Ty::Void {
                    self.fail("a void function cannot return a value");
                } else if want != Ty::Unknown
                    && got.ty != Ty::Unknown
                    && !self.same_type(&want, &got.ty)
                {
                    self.fail(format!(
                        "cannot return '{}' from a '{}' function",
                        got.ty.name(),
                        want.name()
                    ));
                }
            }
        }
    }

    fn expect_bool(&mut self, e: &Expr, what: &str) {
        let v = self.expr(e);
        if self.err.is_none() && v.ty != Ty::Unknown && v.ty != Ty::Scalar(B::Bool) {
            self.fail(format!(
                "{what} must be a scalar bool, not '{}'",
                v.ty.name()
            ));
        }
    }

    // ---- expressions ----------------------------------------------------

    /// Member paths of struct `name` whose values must match for two
    /// instances to be equal; nested structs are expanded.
    fn struct_leaves(&self, name: &str, prefix: &str, out: &mut Vec<String>) {
        let Some(members) = self.structs.get(name) else {
            return;
        };
        for (m, ty) in members {
            match ty {
                Ty::Struct(n) => self.struct_leaves(n, &format!("{prefix}.{m}"), out),
                _ => out.push(format!("{prefix}.{m}")),
            }
        }
    }

    fn expr(&mut self, e: &Expr) -> E {
        if self.err.is_some() {
            return E::unknown();
        }
        match &**e {
            ExprData::IntConst(_) => E::constant(Ty::Scalar(B::Int)),
            ExprData::FloatConst(_) => E::constant(Ty::Scalar(B::Float)),
            ExprData::BoolConst(_) => E::constant(Ty::Scalar(B::Bool)),
            ExprData::UIntConst(_) | ExprData::DoubleConst(_) => E::unknown(),
            ExprData::Variable(id) => {
                let name = id.as_str();
                match self.lookup(name) {
                    Some(s) => E {
                        ty: s.ty.clone(),
                        ce: s.ce,
                        lv: true,
                        readonly: s.readonly,
                    },
                    None => {
                        if name.starts_with("gl_") || self.funcs.contains_key(name) {
                            E::unknown()
                        } else {
                            self.fail(format!("'{name}': undeclared identifier"));
                            E::unknown()
                        }
                    }
                }
            }
            ExprData::Unary(op, a) => {
                let v = self.expr(a);
                self.unary(op, v)
            }
            ExprData::PostInc(a) | ExprData::PostDec(a) => {
                self.effects += 1;
                let v = self.expr(a);
                self.require_lvalue(&v, "increment");
                if v.ty != Ty::Unknown && !matches!(v.ty.base(), Some(B::Int | B::Float)) {
                    self.fail(format!("cannot increment a '{}'", v.ty.name()));
                }
                E::value(v.ty)
            }
            ExprData::Binary(op, l, r) => {
                let a = self.expr(l);
                let before = self.effects;
                let b = self.expr(r);
                if self.effects != before && matches!(&**op, BinaryOpData::And | BinaryOpData::Or) {
                    let range = |e: &Expr| {
                        e.span
                            .map(|s| (usize::from(s.range().start()), usize::from(s.range().end())))
                    };
                    if let (Some(whole), Some(lhs), Some(rhs)) = (e.span, range(l), range(r)) {
                        let w = whole.range();
                        self.sc_seen.push(ScSeen {
                            whole: (usize::from(w.start()), usize::from(w.end())),
                            lhs,
                            rhs,
                            or: matches!(&**op, BinaryOpData::Or),
                        });
                    }
                }
                if self.err.is_some() {
                    return E::unknown();
                }
                match binary(op, &a.ty, &b.ty) {
                    Ok(ty) => {
                        if let (BinaryOpData::Equal | BinaryOpData::NonEqual, Ty::Struct(name)) =
                            (&**op, &a.ty)
                        {
                            let mut leaves = Vec::new();
                            self.struct_leaves(name, "", &mut leaves);
                            let range = |n: &Expr| {
                                n.span.map(|s| {
                                    let r = s.range();
                                    (usize::from(r.start()), usize::from(r.end()))
                                })
                            };
                            if let (Some(left), Some(right)) = (range(l), range(r)) {
                                self.struct_eqs.push(StructEq {
                                    left,
                                    right,
                                    negate: matches!(&**op, BinaryOpData::NonEqual),
                                    leaves,
                                });
                            }
                        }
                        E {
                            ty,
                            ce: a.ce && b.ce,
                            lv: false,
                            readonly: false,
                        }
                    }
                    Err(()) => {
                        self.fail(format!(
                            "invalid operands '{}' and '{}' to a binary operator",
                            a.ty.name(),
                            b.ty.name()
                        ));
                        E::unknown()
                    }
                }
            }
            ExprData::Ternary(c, a, b) => {
                let cond = self.expr(c);
                if self.err.is_none() && cond.ty != Ty::Unknown && cond.ty != Ty::Scalar(B::Bool) {
                    self.fail(format!(
                        "a ternary condition must be a scalar bool, not '{}'",
                        cond.ty.name()
                    ));
                }
                let (x, y) = (self.expr(a), self.expr(b));
                if self.err.is_none() && x.ty != Ty::Unknown && y.ty != Ty::Unknown && x.ty != y.ty
                {
                    self.fail("the two results of ?: must have the same type");
                }
                let cond_const = cond.ce;
                E {
                    ty: x.ty,
                    ce: cond_const && x.ce && y.ce,
                    lv: false,
                    readonly: false,
                }
            }
            ExprData::Assignment(l, op, r) => {
                self.effects += 1;
                let (a, b) = (self.expr(l), self.expr(r));
                if self.err.is_some() {
                    return E::unknown();
                }
                self.require_lvalue(&a, "assign to");
                if self.err.is_some() {
                    return E::unknown();
                }
                let compound = match &**op {
                    AssignmentOpData::Equal => None,
                    AssignmentOpData::Add => Some(BinaryOpData::Add),
                    AssignmentOpData::Sub => Some(BinaryOpData::Sub),
                    AssignmentOpData::Mult => Some(BinaryOpData::Mult),
                    AssignmentOpData::Div => Some(BinaryOpData::Div),
                    _ => return E::value(a.ty),
                };
                let result = match &compound {
                    None => b.ty.clone(),
                    Some(op) => match binary(op, &a.ty, &b.ty) {
                        Ok(t) => t,
                        Err(()) => {
                            self.fail(format!(
                                "invalid operands '{}' and '{}' to a compound assignment",
                                a.ty.name(),
                                b.ty.name()
                            ));
                            return E::unknown();
                        }
                    },
                };
                if a.ty != Ty::Unknown && result != Ty::Unknown && !self.same_type(&a.ty, &result) {
                    self.fail(format!(
                        "cannot convert from '{}' to '{}'",
                        result.name(),
                        a.ty.name()
                    ));
                }
                E::value(a.ty)
            }
            ExprData::Bracket(base, idx) => {
                let (b, i) = (self.expr(base), self.expr(idx));
                if self.err.is_some() {
                    return E::unknown();
                }
                if i.ty != Ty::Unknown && i.ty != Ty::Scalar(B::Int) {
                    self.fail("an array index must be an integer");
                    return E::unknown();
                }
                let ty = match &b.ty {
                    Ty::Vec(base, _) => Ty::Scalar(*base),
                    Ty::Mat(n) => Ty::Vec(B::Float, *n),
                    Ty::Array(t, _) => (**t).clone(),
                    Ty::Unknown => Ty::Unknown,
                    other => {
                        self.fail(format!("cannot index a '{}'", other.name()));
                        Ty::Unknown
                    }
                };
                E {
                    ty,
                    ce: b.ce && i.ce,
                    lv: b.lv,
                    readonly: b.readonly,
                }
            }
            ExprData::Dot(base, field) => {
                let b = self.expr(base);
                if self.err.is_some() {
                    return E::unknown();
                }
                self.select(&b, field.as_str())
            }
            ExprData::Comma(a, b) => {
                self.expr(a);
                let v = self.expr(b);
                E::value(v.ty)
            }
            ExprData::FunCall(id, args) => self.call(id, args),
        }
    }

    fn require_lvalue(&mut self, v: &E, what: &str) {
        if self.err.is_some() {
            return;
        }
        if !v.lv {
            self.fail(format!("cannot {what} a value that is not an l-value"));
        } else if v.readonly {
            self.fail(format!(
                "cannot {what} a const, uniform, attribute or read-only variable"
            ));
        }
    }

    fn unary(&mut self, op: &UnaryOp, v: E) -> E {
        if self.err.is_some() || v.ty == Ty::Unknown {
            return E {
                ty: Ty::Unknown,
                ce: v.ce,
                lv: false,
                readonly: false,
            };
        }
        match &**op {
            UnaryOpData::Inc | UnaryOpData::Dec => {
                self.effects += 1;
                self.require_lvalue(&v, "modify");
                if !matches!(v.ty.base(), Some(B::Int | B::Float)) {
                    self.fail(format!("cannot increment a '{}'", v.ty.name()));
                }
                E::value(v.ty)
            }
            UnaryOpData::Add | UnaryOpData::Minus => {
                if !matches!(v.ty.base(), Some(B::Int | B::Float)) {
                    self.fail(format!("cannot negate a '{}'", v.ty.name()));
                }
                E {
                    ty: v.ty,
                    ce: v.ce,
                    lv: false,
                    readonly: false,
                }
            }
            UnaryOpData::Not => {
                if v.ty != Ty::Scalar(B::Bool) {
                    self.fail(format!("'!' needs a scalar bool, not '{}'", v.ty.name()));
                }
                E {
                    ty: Ty::Scalar(B::Bool),
                    ce: v.ce,
                    lv: false,
                    readonly: false,
                }
            }
            UnaryOpData::Complement => E::unknown(),
        }
    }

    fn select(&mut self, b: &E, field: &str) -> E {
        match &b.ty {
            Ty::Unknown => E {
                ty: Ty::Unknown,
                ce: b.ce,
                lv: false,
                readonly: false,
            },
            Ty::Vec(base, n) => {
                const SETS: [&str; 3] = ["xyzw", "rgba", "stpq"];
                let set = SETS
                    .iter()
                    .find(|s| field.chars().next().is_some_and(|c| s.contains(c)));
                let valid = set.is_some_and(|s| {
                    field
                        .chars()
                        .all(|c| s.find(c).is_some_and(|i| i < *n as usize))
                }) && (1..=4).contains(&field.len());
                if !valid {
                    self.fail(format!("'{field}': invalid vector swizzle"));
                    return E::unknown();
                }
                let mut seen = std::collections::HashSet::new();
                let distinct = field.chars().all(|c| seen.insert(c));
                let ty = if field.len() == 1 {
                    Ty::Scalar(*base)
                } else {
                    Ty::Vec(*base, field.len() as u8)
                };
                E {
                    ty,
                    ce: b.ce,
                    lv: b.lv && distinct,
                    readonly: b.readonly,
                }
            }
            Ty::Struct(name) => {
                let Some(fields) = self.structs.get(name) else {
                    return E::unknown();
                };
                match fields.iter().find(|(n, _)| n == field) {
                    Some((_, ty)) => E {
                        ty: ty.clone(),
                        ce: b.ce,
                        lv: b.lv,
                        readonly: b.readonly,
                    },
                    None => {
                        self.fail(format!("'{field}': no such field in '{name}'"));
                        E::unknown()
                    }
                }
            }
            other => {
                self.fail(format!(
                    "'{field}': cannot select a field of a '{}'",
                    other.name()
                ));
                E::unknown()
            }
        }
    }

    fn call(&mut self, id: &FunIdentifier, args: &[Expr]) -> E {
        let vals: Vec<E> = args.iter().map(|a| self.expr(a)).collect();
        if self.err.is_some() {
            return E::unknown();
        }
        let all_const = vals.iter().all(|v| v.ce);
        match &**id {
            FunIdentifierData::TypeSpecifier(ts) => {
                let target = self.ty_of_spec(ts);
                self.constructor(&target, &vals);
                if let ([Ty::Vec(B::Bool, m)], [arg], Some(b), Some(n)) = (
                    &vals.iter().map(|v| v.ty.clone()).collect::<Vec<_>>()[..],
                    args,
                    target.base(),
                    target.comps(),
                ) {
                    if b != B::Bool && n < *m as u32 && !matches!(target, Ty::Mat(_)) {
                        if let Some(span) = arg.span {
                            let r = span.range();
                            self.bool_truncations.push((
                                usize::from(r.start()),
                                usize::from(r.end()),
                                n as u8,
                            ));
                        }
                    }
                }
                if let ([Ty::Scalar(B::Bool)], [arg], Some(b)) = (
                    &vals.iter().map(|v| v.ty.clone()).collect::<Vec<_>>()[..],
                    args,
                    target.base(),
                ) {
                    if matches!(target, Ty::Vec(..) | Ty::Mat(_)) && b != B::Bool {
                        if let Some(span) = arg.span {
                            let r = span.range();
                            let cast = if b == B::Int { "int" } else { "float" };
                            self.bool_widenings.push((
                                usize::from(r.start()),
                                usize::from(r.end()),
                                cast,
                            ));
                        }
                    }
                }
                E {
                    ty: target,
                    ce: all_const,
                    lv: false,
                    readonly: false,
                }
            }
            FunIdentifierData::Expr(e) => {
                let ExprData::Variable(name) = &***e else {
                    return E::unknown();
                };
                let name = name.as_str();
                if self.structs.contains_key(name) {
                    let target = Ty::Struct(name.to_string());
                    self.constructor(&target, &vals);
                    return E {
                        ty: target,
                        ce: all_const,
                        lv: false,
                        readonly: false,
                    };
                }
                if let Some(overloads) = self.funcs.get(name) {
                    let overloads = overloads_snapshot(overloads);
                    // A user function may overload a built-in with new
                    // signatures (legal in ES 1.00): a call none of the user
                    // overloads match is a call of the built-in.
                    let user_matches = vals.iter().any(|v| v.ty == Ty::Unknown)
                        || overloads.iter().any(|(_, params)| {
                            params.len() == vals.len()
                                && params
                                    .iter()
                                    .zip(&vals)
                                    .all(|(p, v)| self.same_type(&p.ty, &v.ty))
                        });
                    if user_matches || !BUILTIN_FUNCTIONS.contains(&name) {
                        return self.user_call(name, overloads, &vals, args);
                    }
                }
                let scalar =
                    |n: usize| vals.len() == n && vals.iter().all(|v| v.ty == Ty::Scalar(B::Float));
                let helper = match name {
                    "dot" if scalar(2) => Some("c3d_dot1"),
                    "normalize" if scalar(1) => Some("c3d_normalize1"),
                    "faceforward" if scalar(3) => Some("c3d_faceforward1"),
                    "reflect" if scalar(2) => Some("c3d_reflect1"),
                    "refract" if scalar(3) => Some("c3d_refract1"),
                    _ => None,
                };
                if let (Some(helper), Some(span)) = (helper, e.span) {
                    let r = span.range();
                    self.scalar_calls
                        .push((usize::from(r.start()), usize::from(r.end()), helper));
                }
                self.builtin_call(name, &vals, all_const)
            }
        }
    }

    fn user_call(
        &mut self,
        name: &str,
        overloads: Vec<(Ty, Vec<Param>)>,
        vals: &[E],
        args: &[Expr],
    ) -> E {
        if vals.iter().any(|v| v.ty == Ty::Unknown) {
            return E::unknown();
        }
        self.effects += 1;
        let matched = overloads.iter().find(|(_, params)| {
            params.len() == vals.len()
                && params
                    .iter()
                    .zip(vals)
                    .all(|(p, v)| self.same_type(&p.ty, &v.ty))
        });
        let Some((ret, params)) = matched else {
            self.fail(format!("'{name}': no matching overloaded function"));
            return E::unknown();
        };
        for (p, v) in params.iter().zip(vals) {
            if p.pq != PQ::In && (!v.lv || v.readonly) {
                self.fail(format!(
                    "'{name}': an out or inout argument must be a writable l-value"
                ));
                break;
            }
        }
        let mut written: Vec<&str> = Vec::new();
        for (p, a) in params.iter().zip(args) {
            let ExprData::Variable(v) = &**a else {
                continue;
            };
            if p.pq == PQ::In {
                continue;
            }
            if written.contains(&v.as_str()) {
                if let Some(span) = a.span {
                    let r = span.range();
                    let (ty, len) = match &p.ty {
                        Ty::Array(t, n) => (t.name(), *n),
                        t => (t.name(), None),
                    };
                    self.alias_seen.push(AliasSeen {
                        arg: (usize::from(r.start()), usize::from(r.end())),
                        name: v.as_str().to_string(),
                        ty,
                        len,
                    });
                }
            } else {
                written.push(v.as_str());
            }
        }
        E::value(ret.clone())
    }

    fn builtin_call(&mut self, name: &str, vals: &[E], all_const: bool) -> E {
        if !BUILTIN_FUNCTIONS.contains(&name) {
            return E::unknown();
        }
        let is_texture = name.starts_with("texture");
        let lod = name.contains("Lod") || name.contains("Grad");
        match self.stage {
            ShaderStage::Fragment if lod && !name.ends_with("EXT") => {
                self.fail(format!("'{name}' is only available in a vertex shader"));
            }
            ShaderStage::Vertex if is_texture && !lod && vals.len() == 3 => {
                self.fail(format!(
                    "'{name}': a bias is not allowed in a vertex shader"
                ));
            }
            _ => {}
        }
        let ty = match name {
            "dot" | "length" | "distance" => Ty::Scalar(B::Float),
            "any" | "all" => Ty::Scalar(B::Bool),
            n if is_texture => {
                let _ = n;
                Ty::Vec(B::Float, 4)
            }
            _ => Ty::Unknown,
        };
        E {
            ty,
            ce: all_const && !is_texture,
            lv: false,
            readonly: false,
        }
    }

    fn constructor(&mut self, target: &Ty, vals: &[E]) {
        if self.err.is_some() || *target == Ty::Unknown {
            return;
        }
        if let Ty::Struct(name) = target {
            let Some(fields) = self.structs.get(name).cloned() else {
                return;
            };
            if fields.len() != vals.len() {
                self.fail(format!("'{name}': wrong number of constructor arguments"));
            } else if fields
                .iter()
                .zip(vals)
                .any(|((_, ft), v)| v.ty != Ty::Unknown && !self.same_type(ft, &v.ty))
            {
                self.fail(format!("'{name}': constructor argument of the wrong type"));
            }
            return;
        }
        let Some(need) = target.comps() else {
            if matches!(target, Ty::Void | Ty::Sampler) {
                self.fail(format!("cannot construct a '{}'", target.name()));
            }
            return;
        };
        if vals.is_empty() {
            self.fail("a constructor needs at least one argument");
            return;
        }
        let mut total = 0u32;
        for v in vals {
            match v.ty.comps() {
                Some(c) => total += c,
                None if v.ty == Ty::Unknown => return,
                None => {
                    self.fail(format!(
                        "cannot construct a '{}' from a '{}'",
                        target.name(),
                        v.ty.name()
                    ));
                    return;
                }
            }
        }
        if vals.len() == 1 {
            let c = vals[0].ty.comps().unwrap_or(0);
            let ok = match target {
                Ty::Scalar(_) => true,
                Ty::Vec(..) => c == 1 || c >= need,
                // A matrix from a scalar (diagonal) or from exactly its
                // components; a matrix from a matrix is not ES 1.00.
                _ => c == 1 || matches!(vals[0].ty, Ty::Mat(_)) || c == need,
            };
            if !ok {
                self.fail(format!(
                    "not enough data to construct a '{}'",
                    target.name()
                ));
            }
        } else {
            let last = vals.last().and_then(|v| v.ty.comps()).unwrap_or(0);
            if total < need {
                self.fail(format!(
                    "not enough data to construct a '{}'",
                    target.name()
                ));
            } else if total - last >= need {
                self.fail(format!(
                    "too many arguments to construct a '{}'",
                    target.name()
                ));
            }
        }
    }
}

/// Number of parameters of a built-in taking float scalars or vectors.
fn builtin_float_arity(name: &str) -> Option<usize> {
    match name {
        "radians" | "degrees" | "sin" | "cos" | "tan" | "asin" | "acos" | "exp" | "log"
        | "exp2" | "log2" | "sqrt" | "inversesqrt" | "abs" | "sign" | "floor" | "ceil"
        | "fract" | "length" | "normalize" => Some(1),
        "atan" | "pow" | "mod" | "min" | "max" | "step" | "distance" | "dot" | "cross"
        | "reflect" => Some(2),
        "clamp" | "mix" | "smoothstep" | "faceforward" | "refract" => Some(3),
        _ => None,
    }
}

fn overloads_snapshot(overloads: &[Func]) -> Vec<(Ty, Vec<Param>)> {
    overloads
        .iter()
        .map(|f| (f.ret.clone(), f.params.clone()))
        .collect()
}

/// The result type of a binary operator, `Ok(Unknown)` when an operand is
/// unknown, `Err` when the operands are not valid for the operator.
fn binary(op: &BinaryOpData, l: &Ty, r: &Ty) -> Result<Ty, ()> {
    if *l == Ty::Unknown || *r == Ty::Unknown {
        return Ok(Ty::Unknown);
    }
    match op {
        BinaryOpData::And | BinaryOpData::Or | BinaryOpData::Xor => {
            if *l == Ty::Scalar(B::Bool) && *r == Ty::Scalar(B::Bool) {
                Ok(Ty::Scalar(B::Bool))
            } else {
                Err(())
            }
        }
        BinaryOpData::Equal | BinaryOpData::NonEqual => {
            if l == r && !matches!(l, Ty::Void | Ty::Sampler) {
                Ok(Ty::Scalar(B::Bool))
            } else {
                Err(())
            }
        }
        BinaryOpData::Lt | BinaryOpData::Gt | BinaryOpData::Lte | BinaryOpData::Gte => match (l, r)
        {
            (Ty::Scalar(a), Ty::Scalar(b)) if a == b && *a != B::Bool => Ok(Ty::Scalar(B::Bool)),
            _ => Err(()),
        },
        BinaryOpData::Add | BinaryOpData::Sub | BinaryOpData::Mult | BinaryOpData::Div => {
            let mult = matches!(op, BinaryOpData::Mult);
            match (l.base(), r.base()) {
                (Some(a), Some(b)) if a == b && a != B::Bool => {}
                _ => return Err(()),
            }
            match (l, r) {
                (Ty::Scalar(_), _) => Ok(r.clone()),
                (_, Ty::Scalar(_)) => Ok(l.clone()),
                (Ty::Vec(_, a), Ty::Vec(_, b)) if a == b => Ok(l.clone()),
                (Ty::Mat(a), Ty::Mat(b)) if a == b => Ok(l.clone()),
                (Ty::Mat(a), Ty::Vec(_, b)) if mult && a == b => Ok(r.clone()),
                (Ty::Vec(_, a), Ty::Mat(b)) if mult && a == b => Ok(l.clone()),
                _ => Err(()),
            }
        }
        _ => Ok(Ty::Unknown),
    }
}

#[cfg(test)]
mod tests {
    use crate::c3d::glsl::{compile, CompileResult};
    use naga::ShaderStage;

    fn accepts(src: &str, stage: ShaderStage) -> bool {
        matches!(compile(src, stage), CompileResult::Ok(_))
    }

    /// Wraps `body` in a `main` of a fragment shader.
    fn frag(globals: &str, body: &str) -> String {
        format!("precision mediump float;\n{globals}\nvoid main() {{ {body} gl_FragColor = vec4(1.0); }}\n")
    }

    #[test]
    fn invalid_shaders_are_rejected() {
        let cases: &[(&str, &str, &str)] = &[
            ("", "if (1) {}", "an int condition"),
            ("uniform float u;", "if (u) {}", "a float condition"),
            ("", "float f = 1;", "int to float"),
            (
                "",
                "vec3 v = vec3(vec2(1.0));",
                "a vec3 from too few components",
            ),
            (
                "",
                "vec2 v = vec2(1.0, 2.0, 3.0);",
                "too many constructor arguments",
            ),
            ("", "vec4 v = ivec4(1);", "ivec4 to vec4"),
            (
                "",
                "float a = 1.0; const float b = a;",
                "const from a variable",
            ),
            ("", "const float b;", "const without an initializer"),
            ("", "const float k = 1.0; k = 2.0;", "assign to a const"),
            ("uniform float u;", "u = 1.0;", "assign to a uniform"),
            ("", "int a; float a;", "redeclaration"),
            ("", "float x = y;", "undeclared identifier"),
            (
                "",
                "if (true) float a = 1.0; float b = a;",
                "a declaration scoped to an if",
            ),
            (
                "",
                "for (int i = 0; i < 2; i++) { int i = 1; }",
                "redeclaring a for variable",
            ),
            ("", "float f = 1.0 + 1;", "float + int"),
            ("", "vec3 a = vec3(1.0) * vec4(1.0);", "vec3 * vec4"),
            ("", "bool b = 1.0 && true;", "float && bool"),
            ("", "float f = vec2(1.0).z;", "swizzle out of range"),
            ("", "float f = 1.0; f.x;", "swizzle on a scalar"),
            ("", "break;", "break outside a loop"),
            ("", "int sin = 1; float packed = 1.0;", "a reserved word"),
            ("", "float gl_Foo = 1.0;", "a gl_ identifier"),
            ("float f() { return 1; }", "", "return type mismatch"),
            ("void f() { return 1.0; }", "", "value from a void function"),
            (
                "float f() { return; }",
                "",
                "no value from a non-void function",
            ),
            (
                "float f(float a); float f(int a); void g() { f(true); }",
                "",
                "no matching overload",
            ),
            (
                "uniform float f();",
                "",
                "storage qualifier on a return type",
            ),
            ("", "uniform float u;", "a uniform inside a function"),
            (
                "float sin(float x) { return x; }",
                "",
                "redefining a built-in",
            ),
            ("lowp varying float x;", "", "precision before storage"),
            (
                "float f(lowp in float x) { return x; }",
                "",
                "precision before a parameter qualifier",
            ),
            (
                "float f(in const float x) { return x; }",
                "",
                "const after a parameter direction",
            ),
            ("float f(vec3 a[]);", "", "an unsized array parameter"),
            (
                "struct S { float a[2]; }; S f() { S s; return s; }",
                "",
                "returning a struct with an array",
            ),
            (
                "",
                "float a = texture2DLod(s, vec2(0.0), 0.0).x;",
                "Lod in a fragment shader",
            ),
        ];
        for (globals, body, what) in cases {
            let src = frag(&format!("uniform sampler2D s;\n{globals}"), body);
            assert!(
                !accepts(&src, ShaderStage::Fragment),
                "should reject {what}:\n{src}"
            );
        }
        let vertex_bias =
            "uniform sampler2D s;\nvoid main() { gl_Position = texture2D(s, vec2(0.0), 1.0); }\n";
        assert!(
            !accepts(vertex_bias, ShaderStage::Vertex),
            "a bias in a vertex shader"
        );
        assert!(
            !accepts("void main() { discard; }", ShaderStage::Vertex),
            "discard in a vertex shader"
        );
    }

    #[test]
    fn valid_shaders_are_accepted() {
        let cases: &[(&str, &str)] = &[
            ("", "bool b = true; if (b && 1.0 < 2.0) {}"),
            (
                "",
                "float f = 1.0; vec3 v = vec3(f); vec4 w = vec4(v, f); mat2 m = mat2(1.0);",
            ),
            (
                "",
                "vec3 v = vec3(vec4(1.0)); vec2 u = vec2(vec3(1.0)); float f = float(vec2(1.0));",
            ),
            ("", "vec2 a = vec2(1.0, vec3(1.0));"),
            (
                "",
                "const float k = 1.0; const vec2 c = vec2(k, k * 2.0); float f = c.y;",
            ),
            ("", "const bool b = false ? true : (true ? true : false);"),
            ("", "const float m = sqrt(4.0); float f = m;"),
            ("", "vec2 v = vec2(1.0); v.x = 1.0; v.xy = vec2(1.0);"),
            ("", "float f = 1.0; { float f = 2.0; }"),
            (
                "",
                "mat3 m = mat3(1.0); vec3 v = m * vec3(1.0) + vec3(1.0) * m; float x = m[1][2];",
            ),
            ("int sin(int a) { return -a; }", "int i = sin(1);"),
            (
                "float f(const float a) { float b = a; return b; }",
                "float x = f(1.0);",
            ),
            (
                "float f(float a); float f(float a) { return a; }",
                "float x = f(1.0);",
            ),
            (
                "float f(float x) { float x2 = x; { float x = 1.0; } return x2; }",
                "",
            ),
            (
                "struct S { vec2 p; float w; }; uniform S s;",
                "S t = S(vec2(0.0), 1.0); float x = t.p.y + s.w;",
            ),
            (
                "",
                "for (int i = 0; i < 4; i++) { if (i == 2) break; continue; }",
            ),
            (
                "uniform sampler2D s;",
                "vec4 c = texture2D(s, vec2(0.0)); vec4 d = texture2DProj(s, vec3(0.5));",
            ),
            ("varying lowp vec4 v;", "vec4 c = v;"),
            (
                "float f(const in lowp float x) { return x; }",
                "float y = f(1.0);",
            ),
            ("precision highp int;", "int i = 1; i++; i += 2;"),
        ];
        for (globals, body) in cases {
            let src = frag(globals, body);
            let r = compile(&src, ShaderStage::Fragment);
            assert!(
                matches!(r, CompileResult::Ok(_)),
                "should accept:\n{src}\n{}",
                match r {
                    CompileResult::Err(e) => e,
                    _ => String::new(),
                }
            );
        }
    }

    #[test]
    fn matrix_attribute_and_const_demotion_shaders_compile() {
        let vs = "attribute vec4 position; attribute mat2 warp; varying mat3 v;\n\
                  void main() { gl_Position = vec4(warp * position.xy, 0.0, 1.0); v = mat3(1.0); }\n";
        assert!(accepts(vs, ShaderStage::Vertex));
        let fs = "precision mediump float; varying mat3 v;\n\
                  const vec3 k = mix(vec3(0.1), vec3(0.9), 0.25);\n\
                  void main() { const float a = exp2(2.0); gl_FragColor = vec4(k * v[1] * a, 1.0); }\n";
        assert!(accepts(fs, ShaderStage::Fragment));
    }
}
