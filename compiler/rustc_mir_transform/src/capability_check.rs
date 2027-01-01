//! In-tree MIR static capability/effect checker (EXP-02).
//!
//! Strictly opt-in via `-Z check-capabilities` (which automatically sets
//! `cfg(check_capabilities)`). Users annotate items or modules with
//! stock-Rust-compatible tool attributes:
//! - `#[cfg_attr(check_capabilities, cap::needs(Fs, Net, Clock, Env, Process, Random, Unsafe))]`
//! - `#[cfg_attr(check_capabilities, cap::forbid_ambient_effects)]`
//!
//! Because this pass runs directly inside `rustc` over already-lowered MIR,
//! there is zero duplicate frontend/parse/typecheck invocation and zero JSON
//! sidecar overhead. Pure `core` helpers (`wrapping_mul`, `Option`, `Result`,
//! slices, `panicking`) are allowlisted to avoid false positives, while
//! unresolvable boundaries (`dyn Trait`, fn pointers, uninstantiated generic
//! `Fn*`, opaque external callees, impure/unknown `Drop`, `LazyLock`) fail
//! closed with `UnknownCapabilityBoundary` and shortest-call-chain diagnostics.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rustc_ast::token::TokenKind;
use rustc_ast::tokenstream::TokenTree;
use rustc_attr_ir::AttrArgs;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, DefIndex, LocalDefId};
use rustc_span::Symbol;
use rustc_middle::mir::{
    Body, Operand, ProjectionElem, Rvalue, StatementKind, TerminatorKind,
};
use rustc_middle::ty::{self, TyCtxt, TypingEnv};
use rustc_span::Span;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct Caps(u16);

impl Caps {
    const FS: Self = Self(1 << 0);
    const NET: Self = Self(1 << 1);
    const CLOCK: Self = Self(1 << 2);
    const ENV: Self = Self(1 << 3);
    const PROCESS: Self = Self(1 << 4);
    const RANDOM: Self = Self(1 << 5);
    const UNSAFE: Self = Self(1 << 6);
    const UNKNOWN: Self = Self(1 << 7);

    const fn empty() -> Self {
        Self(0)
    }

    const fn is_empty(self) -> bool {
        self.0 == 0
    }

    const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    const fn bits(self) -> u16 {
        self.0
    }
}

impl std::ops::BitOrAssign for Caps {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

const ALL_CAP_LIST: &[(Caps, &str)] = &[
    (Caps::FS, "Fs"),
    (Caps::NET, "Net"),
    (Caps::CLOCK, "Clock"),
    (Caps::ENV, "Env"),
    (Caps::PROCESS, "Process"),
    (Caps::RANDOM, "Random"),
    (Caps::UNSAFE, "Unsafe"),
    (Caps::UNKNOWN, "UnknownCapabilityBoundary"),
];

#[derive(Clone, Debug)]
struct Annotation {
    allowed: Caps,
    span: Span,
    forbid_ambient: bool,
}

#[derive(Clone, Debug)]
struct DirectSummary {
    caps: Caps,
    /// Direct intra-crate call edges (functions, closures, local Drop impls).
    callees: BTreeSet<DefIndex>,
    /// Label of the direct leaf cause for each capability bit set directly.
    direct_causes: BTreeMap<u16, String>,
}

/// Entrypoint called at the end of `rustc_interface::passes::full_analysis`
/// strictly when `-Z check-capabilities` is enabled.
pub fn check_crate_capabilities(tcx: TyCtxt<'_>) {
    let mut annotations: BTreeMap<DefIndex, Annotation> = BTreeMap::new();
    let mut summaries: BTreeMap<DefIndex, DirectSummary> = BTreeMap::new();

    // Collect MIR bodies for all local body owners (deterministic order via sorted Vec).
    let mut local_ids: Vec<LocalDefId> = tcx.mir_keys(()).iter().copied().collect();
    local_ids.sort_by_key(|id| id.local_def_index);

    // Build canonical path strings without triggering `trimmed_def_paths` when no error is emitted.
    rustc_middle::ty::print::with_no_trimmed_paths!({
        for local_id in &local_ids {
            let def_kind = tcx.def_kind(*local_id);
            if !matches!(
                def_kind,
                DefKind::Fn
                    | DefKind::AssocFn
                    | DefKind::Closure
                    | DefKind::Const
                    | DefKind::AssocConst
            ) {
                continue;
            }
            if tcx.is_trivial_const(*local_id) || tcx.is_intrinsic_that_must_be_overridden(*local_id)
            {
                continue;
            }
            if let Some(ann) = find_effective_annotation(tcx, *local_id) {
                annotations.insert(local_id.local_def_index, ann);
            }
            let body = tcx.instance_mir(ty::InstanceKind::Item(local_id.to_def_id()));
            let summary = analyze_mir_body(tcx, *local_id, body);
            summaries.insert(local_id.local_def_index, summary);
        }
    });

    // Fast exit if nothing in this crate is annotated.
    if annotations.is_empty() {
        return;
    }

    // Fixed-point transitive capability propagation across the local call graph.
    let mut transitive: BTreeMap<DefIndex, Caps> =
        summaries.iter().map(|(&id, s)| (id, s.caps)).collect();
    loop {
        let mut changed = false;
        for (&id, summary) in &summaries {
            let mut next = *transitive.get(&id).unwrap_or(&Caps::empty());
            for &callee in &summary.callees {
                if let Some(&cc) = transitive.get(&callee) {
                    next |= cc;
                }
            }
            let entry = transitive.entry(id).or_default();
            if *entry != next {
                *entry = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Report violations for every annotated item using BFS shortest call chains.
    for (&root_idx, ann) in &annotations {
        let root = LocalDefId { local_def_index: root_idx };
        let actual = *transitive.get(&root_idx).unwrap_or(&Caps::empty());
        let forbidden = actual.difference(ann.allowed);
        if forbidden.is_empty() {
            continue;
        }
        let root_name = tcx.def_path_str(root);
        for &(bit, label) in ALL_CAP_LIST {
            if !forbidden.contains(bit) {
                continue;
            }
            let chain = find_shortest_chain(tcx, root_idx, bit, &summaries);
            let kind_desc = if ann.forbid_ambient && ann.allowed.is_empty() {
                "#[cap::forbid_ambient_effects]"
            } else {
                "#[cap::needs(...)]"
            };
            tcx.dcx().span_err(
                ann.span,
                format!(
                    "capability check: `{root_name}` violates {kind_desc} via undeclared `{label}`: {chain}"
                ),
            );
        }
    }
}

fn find_effective_annotation(tcx: TyCtxt<'_>, local_id: LocalDefId) -> Option<Annotation> {
    if let Some(own) = parse_item_annotation(tcx, local_id.to_def_id()) {
        return Some(own);
    }
    // Inherit `#[cap::forbid_ambient_effects]` from enclosing modules.
    let mut cur = tcx.opt_parent(local_id.to_def_id());
    while let Some(parent) = cur {
        if let Some(ann) = parse_item_annotation(tcx, parent) {
            if ann.forbid_ambient {
                return Some(Annotation {
                    allowed: ann.allowed,
                    span: tcx.def_span(local_id),
                    forbid_ambient: true,
                });
            }
        }
        cur = tcx.opt_parent(parent);
    }
    None
}

fn parse_item_annotation(tcx: TyCtxt<'_>, def_id: DefId) -> Option<Annotation> {
    let mut has_needs = false;
    let mut forbid_ambient = false;
    let mut allowed = Caps::empty();
    let mut first_span = None;

    #[allow(rustc::symbol_intern_string_literal)]
    let cap_sym = Symbol::intern("cap");
    #[allow(rustc::symbol_intern_string_literal)]
    let needs_sym = Symbol::intern("needs");
    #[allow(rustc::symbol_intern_string_literal)]
    let forbid_sym = Symbol::intern("forbid_ambient_effects");

    for item in tcx.tool_attrs(def_id, &[cap_sym, forbid_sym]) {
        forbid_ambient = true;
        first_span.get_or_insert(item.span);
    }

    for item in tcx.tool_attrs(def_id, &[cap_sym, needs_sym]) {
        has_needs = true;
        first_span.get_or_insert(item.span);
        if let AttrArgs::Delimited(delim) = &item.args {
            for tt in delim.tokens.iter() {
                if let TokenTree::Token(tok, _) = tt {
                    if let TokenKind::Ident(sym, _) = tok.kind {
                        match sym.as_str() {
                            "Fs" => allowed |= Caps::FS,
                            "Net" => allowed |= Caps::NET,
                            "Clock" => allowed |= Caps::CLOCK,
                            "Env" => allowed |= Caps::ENV,
                            "Process" => allowed |= Caps::PROCESS,
                            "Random" => allowed |= Caps::RANDOM,
                            "Unsafe" => allowed |= Caps::UNSAFE,
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    if has_needs || forbid_ambient {
        Some(Annotation {
            allowed,
            span: first_span.unwrap_or_else(|| tcx.def_span(def_id)),
            forbid_ambient,
        })
    } else {
        None
    }
}

fn analyze_mir_body<'tcx>(
    tcx: TyCtxt<'tcx>,
    owner: LocalDefId,
    body: &Body<'tcx>,
) -> DirectSummary {
    let mut caps = Caps::empty();
    let mut callees = BTreeSet::new();
    let mut direct_causes = BTreeMap::new();
    let typing_env = TypingEnv::non_body_analysis(tcx, owner.to_def_id());

    let mut record = |cap: Caps, cause: String| {
        if !caps.contains(cap) {
            caps |= cap;
            direct_causes.entry(cap.bits()).or_insert(cause);
        }
    };

    for bb_data in body.basic_blocks.iter() {
        for stmt in &bb_data.statements {
            if let StatementKind::Assign(assign) = &stmt.kind {
                let (place, rvalue) = assign.as_ref();
                if place.projection.iter().any(|p| matches!(p, ProjectionElem::Deref))
                    && matches!(body.local_decls[place.local].ty.kind(), ty::RawPtr(..))
                {
                    record(Caps::UNSAFE, "raw pointer dereference".to_string());
                }
                match rvalue {
                    Rvalue::RawPtr(..) => {
                        record(Caps::UNSAFE, "raw pointer creation".to_string());
                    }
                    Rvalue::Aggregate(kind, _) => {
                        if let rustc_middle::mir::AggregateKind::Closure(did, _) = **kind {
                            if let Some(lid) = did.as_local() {
                                callees.insert(lid.local_def_index);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let term = &bb_data.terminator;
        match &term.kind {
            TerminatorKind::InlineAsm { .. } => {
                record(Caps::UNSAFE, "inline asm!".to_string());
            }
            TerminatorKind::Drop { place, .. } => {
                let drop_ty = place.ty(body, tcx).ty;
                if drop_ty.needs_drop(tcx, typing_env) {
                    if let ty::Adt(adt_def, _) = drop_ty.kind() {
                        if let Some(drop_impl) = find_local_drop_fn(tcx, adt_def.did()) {
                            callees.insert(drop_impl.local_def_index);
                        } else if !is_pure_drop_type(tcx, adt_def.did()) {
                            record(
                                Caps::UNKNOWN,
                                format!("drop of `{drop_ty}`"),
                            );
                        }
                    }
                }
            }
            TerminatorKind::Call { func, .. } => {
                classify_call(tcx, typing_env, func, body, &mut callees, &mut record);
            }
            _ => {}
        }
    }

    DirectSummary {
        caps,
        callees,
        direct_causes,
    }
}

fn classify_call<'tcx>(
    tcx: TyCtxt<'tcx>,
    typing_env: TypingEnv<'tcx>,
    func: &Operand<'tcx>,
    body: &Body<'tcx>,
    callees: &mut BTreeSet<DefIndex>,
    record: &mut impl FnMut(Caps, String),
) {
    let func_ty = func.ty(body, tcx);
    match func_ty.kind() {
        ty::FnDef(did, args) => {
            let args = args.skip_binder();
            // Check explicit `unsafe fn` calls first.
            let sig = tcx.fn_sig(did).instantiate_identity();
            if sig.skip_norm_wip().safety().is_unsafe() {
                record(Caps::UNSAFE, format!("unsafe call `{}`", tcx.def_path_str(did)));
            }
            // Check foreign FFI calls.
            if tcx.is_foreign_item(did) {
                record(Caps::UNSAFE, format!("extern FFI `{}`", tcx.def_path_str(did)));
                return;
            }
            // Check local trait methods / virtual dispatch BEFORE recording a local edge,
            // because a trait method declaration has a LocalDefId with no impl body.
            let mut target_did = did;
            let mut is_resolved_ext = false;
            if let Ok(Some(inst)) = ty::Instance::try_resolve(tcx, typing_env, did, args) {
                if let ty::InstanceKind::Virtual(..) = inst.def {
                    record(
                        Caps::UNKNOWN,
                        format!("virtual dispatch `{}`", tcx.def_path_str(did)),
                    );
                    return;
                }
                if let Some(lid) = inst.def_id().as_local() {
                    if tcx.trait_of_assoc(inst.def_id()).is_some() {
                        record(
                            Caps::UNKNOWN,
                            format!("unresolved trait call `{}`", tcx.def_path_str(did)),
                        );
                        return;
                    }
                    callees.insert(lid.local_def_index);
                    return;
                }
                target_did = inst.def_id();
                is_resolved_ext = true;
            }
            if !is_resolved_ext && target_did.as_local().is_some() {
                // Trait method or unmonomorphized generic method call.
                if tcx.trait_of_assoc(target_did).is_some()
                    || args
                        .types()
                        .any(|t| matches!(t.kind(), ty::Dynamic(..) | ty::Param(..)))
                {
                    record(
                        Caps::UNKNOWN,
                        format!("virtual/generic trait call `{}`", tcx.def_path_str(target_did)),
                    );
                } else if let Some(local_id) = target_did.as_local() {
                    callees.insert(local_id.local_def_index);
                }
                return;
            }
            // Also check `unsafe fn` on the resolved external impl if it differs from `did`.
            if is_resolved_ext && target_did != did {
                let inst_sig = tcx.fn_sig(target_did).instantiate_identity();
                if inst_sig.skip_norm_wip().safety().is_unsafe() {
                    record(
                        Caps::UNSAFE,
                        format!("unsafe call `{}`", tcx.def_path_str(target_did)),
                    );
                }
            }
            let is_unresolved_trait_method =
                !is_resolved_ext && tcx.trait_of_assoc(target_did).is_some();
            // Classify external callee using full canonical def-path (including module path).
            let crate_name = tcx.crate_name(target_did.krate);
            let canonical_path = format!(
                "{}{}",
                crate_name,
                tcx.def_path(target_did).to_string_no_crate_verbose()
            );
            let display_path = tcx.def_path_str(target_did);
            if let Some(cap) = classify_std_path(crate_name.as_str(), &canonical_path) {
                record(cap, display_path);
            } else if is_pure_stdlib_path(
                crate_name.as_str(),
                &canonical_path,
                is_unresolved_trait_method,
            ) {
                // Allowlisted pure core/alloc helper: zero capabilities.
            } else if args
                .types()
                .any(|t| matches!(t.kind(), ty::Dynamic(..) | ty::Param(..)))
            {
                record(
                    Caps::UNKNOWN,
                    format!("generic/dynamic call `{display_path}`"),
                );
            } else if crate_name.as_str() == "std" && canonical_path.contains("LazyLock") {
                record(Caps::UNKNOWN, format!("lazy init `{display_path}`"));
            } else {
                record(Caps::UNKNOWN, format!("external call `{display_path}`"));
            }
        }
        ty::FnPtr(..) => {
            record(Caps::UNKNOWN, "indirect fn pointer call".to_string());
        }
        ty::Dynamic(..) => {
            record(Caps::UNKNOWN, format!("dyn trait call `{func_ty}`"));
        }
        _ => {
            record(Caps::UNKNOWN, format!("indirect call `{func_ty}`"));
        }
    }
}

fn classify_std_path(krate: &str, path: &str) -> Option<Caps> {
    if krate != "std" && krate != "core" {
        return None;
    }
    if path.starts_with("std::fs::") || (path.starts_with("std::io::") && path.contains("File")) {
        Some(Caps::FS)
    } else if path.starts_with("std::net::") {
        Some(Caps::NET)
    } else if path.contains("SystemTime") || path.contains("Instant") {
        Some(Caps::CLOCK)
    } else if path.starts_with("std::env::") {
        Some(Caps::ENV)
    } else if path.starts_with("std::process::") {
        Some(Caps::PROCESS)
    } else if path.contains("random") && krate == "std" {
        Some(Caps::RANDOM)
    } else {
        None
    }
}

fn is_pure_stdlib_path(krate: &str, path: &str, is_unresolved_trait_method: bool) -> bool {
    if is_unresolved_trait_method {
        return false;
    }
    const PURE_CORE_PREFIXES: &[&str] = &[
        "core::num::",
        "core::cmp::",
        "core::option::",
        "core::result::",
        "core::ops::",
        "core::convert::",
        "core::slice::",
        "core::str::",
        "core::char::",
        "core::iter::",
        "core::fmt::",
        "core::ascii::",
        "core::borrow::",
        "core::cell::",
        "core::sync::atomic::",
        "core::hint::",
        "core::mem::size_of",
        "core::mem::align_of",
        "core::mem::replace",
        "core::mem::swap",
        "core::mem::take",
        "core::mem::drop",
        "core::panicking::",
        "core::marker::",
        "core::clone::",
        "core::default::",
        "core::array::",
    ];
    // NOTE: `std::collections::HashMap`/`HashSet` are intentionally excluded because
    // `RandomState` draws OS randomness.
    const PURE_ALLOC_PREFIXES: &[&str] = &[
        "alloc::vec::",
        "alloc::string::",
        "alloc::slice::",
        "alloc::str::",
        "alloc::boxed::",
        "alloc::borrow::",
        "alloc::fmt::",
        "alloc::collections::btree_map::",
        "alloc::collections::btree_set::",
        "alloc::collections::vec_deque::",
        "alloc::collections::binary_heap::",
        "alloc::alloc::handle_alloc_error",
    ];
    match krate {
        "core" => PURE_CORE_PREFIXES.iter().any(|p| path.starts_with(p)),
        "alloc" => PURE_ALLOC_PREFIXES.iter().any(|p| path.starts_with(p)),
        _ => false,
    }
}

fn is_pure_drop_type(tcx: TyCtxt<'_>, adt_did: DefId) -> bool {
    let krate = tcx.crate_name(adt_did.krate);
    let path = format!("{}{}", krate, tcx.def_path(adt_did).to_string_no_crate_verbose());
    match krate.as_str() {
        "alloc" => {
            path.starts_with("alloc::vec::Vec")
                || path.starts_with("alloc::string::String")
                || path.starts_with("alloc::boxed::Box")
                || path.starts_with("alloc::borrow::Cow")
                || path.starts_with("alloc::collections::btree_map::BTreeMap")
                || path.starts_with("alloc::collections::btree_set::BTreeSet")
                || path.starts_with("alloc::collections::vec_deque::VecDeque")
                || path.starts_with("alloc::collections::binary_heap::BinaryHeap")
        }
        "core" => {
            path.starts_with("core::option::Option")
                || path.starts_with("core::result::Result")
                || path.starts_with("core::cell::Cell")
                || path.starts_with("core::cell::RefCell")
        }
        _ => false,
    }
}

fn find_local_drop_fn(tcx: TyCtxt<'_>, adt_did: DefId) -> Option<LocalDefId> {
    let local_adt = adt_did.as_local()?;
    let adt_def = tcx.adt_def(local_adt);
    let destr = adt_def.destructor(tcx)?;
    destr.did.as_local()
}

fn find_shortest_chain(
    tcx: TyCtxt<'_>,
    root: DefIndex,
    target_cap: Caps,
    summaries: &BTreeMap<DefIndex, DirectSummary>,
) -> String {
    let mut visited: BTreeSet<DefIndex> = BTreeSet::new();
    let mut parent: BTreeMap<DefIndex, DefIndex> = BTreeMap::new();
    let mut queue: VecDeque<DefIndex> = VecDeque::new();
    visited.insert(root);
    queue.push_back(root);

    while let Some(cur) = queue.pop_front() {
        if let Some(summary) = summaries.get(&cur) {
            if let Some(cause) = summary.direct_causes.get(&target_cap.bits()) {
                let mut path = Vec::new();
                let mut node = Some(cur);
                while let Some(n) = node {
                    path.push(tcx.def_path_str(LocalDefId { local_def_index: n }));
                    node = parent.get(&n).copied();
                }
                path.reverse();
                path.push(cause.clone());
                return path.join(" -> ");
            }
            for &callee in &summary.callees {
                if visited.insert(callee) {
                    parent.insert(callee, cur);
                    queue.push_back(callee);
                }
            }
        }
    }
    tcx.def_path_str(LocalDefId { local_def_index: root })
}
