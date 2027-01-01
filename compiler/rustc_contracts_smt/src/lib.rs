//! In-tree pure-Rust SMT verifier (`oxiz`) for `#![feature(contracts)]`.
//!
//! Strictly opt-in via `-Z verify-contracts` (and optional
//! `-Z elide-proven-checks`). Functions without `contract_check_requires` or
//! `contract_check_ensures` return immediately with zero allocations.
//!
//! Soundness discipline:
//! - Supported obligations use exact fixed-width `QF_BV` bitvector semantics.
//! - Unsupported constructs (floats, `u128`/`i128`, loops, opaque calls,
//!   mutable aliasing, or `oxiz` `Unknown`/timeout) fail closed: the runtime
//!   `Assert` terminator is preserved and a diagnostic note is emitted.
//! - Only `Unsat` proofs allow `-Z elide-proven-checks` to rewrite an `Assert`
//!   terminator into an unconditional `Goto`.
//! - `Sat` results emit a native `rustc` error with concrete counterexample
//!   values extracted from the solver model.

use std::collections::{BTreeMap, BTreeSet};

use oxiz_core::ast::{TermId, TermKind, TermManager};
use oxiz_solver::{Solver, SolverConfig, SolverResult};
use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def_id::DefId;
use rustc_middle::mir::{
    AggregateKind, AssertKind, BasicBlock, BinOp, Body, BorrowKind, CastKind, Const, ConstValue,
    Local, Operand, Place, ProjectionElem, RuntimeChecks, Rvalue, StatementKind, TerminatorKind,
    UnOp,
};
use rustc_middle::ty::{self, IntTy, Ty, TyCtxt, TypingEnv, UintTy};

const SOLVER_TIMEOUT_MS: u64 = 2_000;
const MAX_PATHS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IntSort {
    Signed(u32),
    Unsigned(u32),
}

impl IntSort {
    fn bits(self) -> u32 {
        match self {
            IntSort::Signed(b) | IntSort::Unsigned(b) => b,
        }
    }

    fn is_signed(self) -> bool {
        matches!(self, IntSort::Signed(_))
    }
}

#[derive(Clone, Copy, Debug)]
enum SymVal {
    Bool(TermId),
    Int(TermId, IntSort),
    /// Read-only slice `&[T]` represented by its symbolic length (`usize`).
    SliceLen(TermId, u32),
    /// Checked-arithmetic tuple `(value, overflowed)`.
    OverflowPair(TermId, IntSort, TermId),
}

struct ContractInfo {
    requires_closures: Vec<(DefId, Vec<Option<Local>>)>,
    ensures_closures: Vec<(DefId, Vec<Option<Local>>)>,
}

/// Entrypoint called from `rustc_mir_transform::run_optimization_passes`.
pub fn verify_and_elide<'tcx>(tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
    if !tcx.sess.opts.unstable_opts.verify_contracts {
        return;
    }
    let fn_def_id = body.source.def_id();
    let contracts = find_contracts(tcx, body);
    if contracts.requires_closures.is_empty() && contracts.ensures_closures.is_empty() {
        return;
    }

    let typing_env = TypingEnv::non_body_analysis(tcx, fn_def_id);
    let ptr_bits = tcx.data_layout.pointer_size().bits() as u32;
    let fn_name = tcx.def_path_str(fn_def_id);
    let elide = tcx.sess.opts.unstable_opts.elide_proven_checks;

    // Collect symbolic parameter definitions.
    let mut param_meta: BTreeMap<Local, (String, IntSort, bool, bool)> = BTreeMap::new();
    for arg_i in 1..=body.arg_count {
        let local = Local::from_usize(arg_i);
        let ty = body.local_decls[local].ty;
        let name = format!("arg{arg_i}");
        if let Some((sort, is_nonzero)) = ty_int_sort_with_nonzero(tcx, ty, ptr_bits) {
            param_meta.insert(local, (name, sort, false, is_nonzero));
        } else if is_slice_ref(ty) {
            param_meta.insert(
                local,
                (format!("{name}_len"), IntSort::Unsigned(ptr_bits), true, false),
            );
        }
    }

    // Enumerate acyclic non-contract paths through `body` to check every Assert and Return.
    let contract_blocks = find_contract_guard_blocks(body);
    let mut paths: Vec<(Vec<BasicBlock>, Vec<(BasicBlock, Option<u128>, BasicBlock)>)> = Vec::new();
    let mut current_blocks = Vec::new();
    let mut current_edges = Vec::new();
    let mut visited = BTreeSet::new();
    let mut hit_loop = false;
    collect_paths(
        body,
        &contract_blocks,
        rustc_middle::mir::START_BLOCK,
        &mut visited,
        &mut current_blocks,
        &mut current_edges,
        &mut paths,
        &mut hit_loop,
    );

    if hit_loop {
        tcx.dcx().span_note(
            body.span,
            format!(
                "verify-contracts: `{fn_name}` contains a loop; failing closed (no checks elided)"
            ),
        );
        return;
    }

    // Track per-Assert-block verdict across all reaching paths.
    // Every path reaching an Assert must prove Unsat to elide it.
    let mut assert_proven: BTreeMap<BasicBlock, bool> = BTreeMap::new();
    let mut assert_failed: BTreeSet<BasicBlock> = BTreeSet::new();
    let mut assert_unknown: BTreeSet<BasicBlock> = BTreeSet::new();

    for (blocks, edges) in &paths {
        let mut tm = TermManager::new();
        let mut env: FxHashMap<Local, SymVal> = FxHashMap::default();
        let mut param_vars: Vec<(String, TermId, IntSort)> = Vec::new();

        let mut assumptions: Vec<TermId> = Vec::new();
        for (&local, (name, sort, is_slice, is_nonzero)) in &param_meta {
            let bv = tm.sorts.bitvec(sort.bits());
            let var = tm.mk_var(name, bv);
            if *is_slice {
                env.insert(local, SymVal::SliceLen(var, sort.bits()));
            } else {
                env.insert(local, SymVal::Int(var, *sort));
                if *is_nonzero {
                    let zero = tm.mk_bitvec(0u64, sort.bits());
                    let eq = tm.mk_eq(var, zero);
                    assumptions.push(tm.mk_not(eq));
                }
            }
            param_vars.push((name.clone(), var, *sort));
        }

        // Encode all `#[requires(...)]` closures as assumed preconditions.
        let mut req_ok = true;
        for (closure_did, captures) in &contracts.requires_closures {
                match encode_contract_closure(
                    tcx,
                    typing_env,
                    ptr_bits,
                    *closure_did,
                    captures,
                    None,
                    &env,
                    &mut tm,
                ) {
                Ok(term) => assumptions.push(term),
                Err(reason) => {
                    tcx.dcx().span_note(
                        body.span,
                        format!("verify-contracts: `{fn_name}` unsupported precondition ({reason}); failing closed"),
                    );
                    req_ok = false;
                    break;
                }
            }
        }
        if !req_ok {
            return;
        }

        let mut path_supported = true;
        for (step_idx, &bb) in blocks.iter().enumerate() {
            let bb_data = &body.basic_blocks[bb];
            for stmt in &bb_data.statements {
                if let StatementKind::Assign(assign) = &stmt.kind {
                    let (place, rvalue) = assign.as_ref();
                    if place.projection.is_empty() {
                        match eval_rvalue(tcx, typing_env, body, ptr_bits, rvalue, &env, &mut tm) {
                            Ok(val) => {
                                env.insert(place.local, val);
                            }
                            Err(_) => {
                                // Clear any stale binding so dependents fail closed.
                                env.remove(&place.local);
                            }
                        }
                    } else {
                        env.remove(&place.local);
                    }
                }
            }

            let term = &bb_data.terminator;
            match &term.kind {
                TerminatorKind::Assert {
                    cond,
                    expected,
                    msg,
                    ..
                } => {
                    if assert_failed.contains(&bb) {
                        continue;
                    }
                    if !path_supported {
                        assert_unknown.insert(bb);
                        assert_proven.insert(bb, false);
                        continue;
                    }
                    let is_check_kind = matches!(
                        msg.as_ref(),
                        AssertKind::Overflow(..)
                            | AssertKind::OverflowNeg(_)
                            | AssertKind::BoundsCheck { .. }
                            | AssertKind::DivisionByZero(_)
                            | AssertKind::RemainderByZero(_)
                    );
                    if !is_check_kind {
                        continue;
                    }
                    let obligation =
                        match eval_operand(tcx, typing_env, body, ptr_bits, cond, &env, &mut tm) {
                        Ok(SymVal::Bool(b)) => {
                            if *expected {
                                b
                            } else {
                                tm.mk_not(b)
                            }
                        }
                        _ => {
                            assert_unknown.insert(bb);
                            assert_proven.insert(bb, false);
                            continue;
                        }
                    };
                    match solve_obligation(&mut tm, &assumptions, obligation, &param_vars) {
                        CheckOutcome::Unsat => {
                            assert_proven.entry(bb).or_insert(true);
                        }
                        CheckOutcome::Sat(model) => {
                            assert_failed.insert(bb);
                            assert_proven.insert(bb, false);
                            tcx.dcx().span_err(
                                term.source_info.span,
                                format!(
                                    "verify-contracts: `{fn_name}` failed {msg:?} obligation; counterexample: {}",
                                    format_model(&model)
                                ),
                            );
                        }
                        CheckOutcome::Unknown(reason) => {
                            assert_unknown.insert(bb);
                            assert_proven.insert(bb, false);
                            tcx.dcx().span_note(
                                term.source_info.span,
                                format!(
                                    "verify-contracts: `{fn_name}` {msg:?} unknown ({reason}); check kept"
                                ),
                            );
                        }
                    }
                    // After passing the assert, subsequent statements may assume it held.
                    assumptions.push(obligation);
                }
                TerminatorKind::Return => {
                    if contracts.ensures_closures.is_empty() {
                        continue;
                    }
                    if !path_supported {
                        tcx.dcx().span_note(
                            term.source_info.span,
                            format!("verify-contracts: `{fn_name}` postcondition check skipped on unsupported path"),
                        );
                        continue;
                    }
                    let ret_val = env.get(&Local::from_usize(0)).copied();
                    for (closure_did, captures) in &contracts.ensures_closures {
                        match encode_contract_closure(
                            tcx,
                            typing_env,
                            ptr_bits,
                            *closure_did,
                            captures,
                            ret_val,
                            &env,
                            &mut tm,
                        ) {
                            Ok(post) => match solve_obligation(&mut tm, &assumptions, post, &param_vars) {
                                CheckOutcome::Unsat => {}
                                CheckOutcome::Sat(model) => {
                                    tcx.dcx().span_err(
                                        body.span,
                                        format!(
                                            "verify-contracts: `{fn_name}` postcondition (`#[ensures]`) violated; counterexample: {}",
                                            format_model(&model)
                                        ),
                                    );
                                }
                                CheckOutcome::Unknown(reason) => {
                                    tcx.dcx().span_note(
                                        body.span,
                                        format!(
                                            "verify-contracts: `{fn_name}` postcondition unknown ({reason})"
                                        ),
                                    );
                                }
                            },
                            Err(reason) => {
                                tcx.dcx().span_note(
                                    body.span,
                                    format!(
                                        "verify-contracts: `{fn_name}` unsupported postcondition ({reason}); failing closed"
                                    ),
                                );
                            }
                        }
                    }
                }
                TerminatorKind::Call {
                    func,
                    args,
                    destination,
                    ..
                } => {
                    // Calls to contract intrinsics are handled above; recognize
                    // `NonZero::<T>::get` and `<[T]>::len` as exact transparent ops.
                    let is_contract_call = matches!(
                        callee_def_id(func),
                        Some(did) if is_contract_fn(tcx, did)
                    );
                    if is_contract_call {
                        // handled above
                    } else if is_nonzero_get_call(tcx, func) {
                        if let Some(arg0) = args.first()
                            && let Ok(val) = eval_operand(
                                tcx,
                                typing_env,
                                body,
                                ptr_bits,
                                &arg0.node,
                                &env,
                                &mut tm,
                            )
                        {
                            env.insert(destination.local, val);
                        } else {
                            path_supported = false;
                        }
                    } else if is_slice_len_call(tcx, func) {
                        if let Some(arg0) = args.first()
                            && let Ok(SymVal::SliceLen(len_t, bits)) = eval_operand(
                                tcx,
                                typing_env,
                                body,
                                ptr_bits,
                                &arg0.node,
                                &env,
                                &mut tm,
                            )
                        {
                            env.insert(
                                destination.local,
                                SymVal::Int(len_t, IntSort::Unsigned(bits)),
                            );
                        } else {
                            path_supported = false;
                        }
                    } else {
                        path_supported = false;
                    }
                }
                _ => {}
            }

            // Record branch guard for the outgoing SwitchInt edge taken on this path.
            if let Some(&(src, branch_val, _dst)) = edges.get(step_idx) {
                if src == bb {
                    if let TerminatorKind::SwitchInt { discr, targets } = &term.kind {
                        match branch_val {
                            Some(val) => {
                                if let Ok(guard) = eval_switch_eq(
                                    tcx, typing_env, body, ptr_bits, discr, val, &env, &mut tm,
                                ) {
                                    assumptions.push(guard);
                                }
                            }
                            None => {
                                for (val, _) in targets.iter() {
                                    if let Ok(eq) = eval_switch_eq(
                                        tcx, typing_env, body, ptr_bits, discr, val, &env, &mut tm,
                                    ) {
                                        assumptions.push(tm.mk_not(eq));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Rewrite proven Assert terminators to Goto when `-Z elide-proven-checks` is enabled.
    if elide {
        for (bb, &proven) in &assert_proven {
            if proven && !assert_failed.contains(bb) && !assert_unknown.contains(bb) {
                let bb_data = &mut body.basic_blocks_mut()[*bb];
                if let TerminatorKind::Assert { target, .. } = bb_data.terminator.kind {
                    bb_data.terminator.kind = TerminatorKind::Goto {
                        target,
                        loop_hint_attrs: Default::default(),
                    };
                }
            }
        }
    }
}

fn find_contracts<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>) -> ContractInfo {
    let mut requires_closures = Vec::new();
    let mut ensures_closures = Vec::new();

    // Map local -> (closure_def_id, captured_locals) for AggregateKind::Closure and Option::Some wraps.
    let mut closure_defs: FxHashMap<Local, (DefId, Vec<Option<Local>>)> = FxHashMap::default();
    let mut alias_map: FxHashMap<Local, Local> = FxHashMap::default();

    for bb_data in body.basic_blocks.iter() {
        for stmt in &bb_data.statements {
            if let StatementKind::Assign(assign) = &stmt.kind {
                let (place, rvalue) = assign.as_ref();
                if !place.projection.is_empty() {
                    continue;
                }
                match rvalue {
                    Rvalue::Aggregate(kind, operands) => {
                        if let AggregateKind::Closure(did, _) = **kind {
                            let caps = operands
                                .iter()
                                .map(|op| match op {
                                    Operand::Copy(p) | Operand::Move(p) => {
                                        Some(resolve_alias(p.local, &alias_map))
                                    }
                                    _ => None,
                                })
                                .collect();
                            closure_defs.insert(place.local, (did, caps));
                        } else if let AggregateKind::Adt(_, _, _, _, _) = **kind {
                            // Handle `Some(closure)` wrapper for `contract_check_ensures`.
                            if operands.len() == 1 {
                                if let Operand::Copy(p) | Operand::Move(p) =
                                    &operands[rustc_abi::FieldIdx::from_usize(0)]
                                {
                                    if let Some(found) = closure_defs.get(&p.local).cloned() {
                                        closure_defs.insert(place.local, found);
                                    }
                                }
                            }
                        }
                    }
                    Rvalue::Use(Operand::Copy(p) | Operand::Move(p), _)
                    | Rvalue::Ref(_, _, p)
                    | Rvalue::CopyForDeref(p) => {
                        if p.projection.iter().all(|e| matches!(e, ProjectionElem::Deref)) {
                            alias_map.insert(place.local, resolve_alias(p.local, &alias_map));
                            if let Some(found) = closure_defs.get(&p.local).cloned() {
                                closure_defs.insert(place.local, found);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Also propagate through `build_check_ensures(closure)`.
        if let TerminatorKind::Call {
            func,
            args,
            destination,
            ..
        } = &bb_data.terminator.kind
        {
            if let Some(did) = callee_def_id(func) {
                let lang = tcx.lang_items();
                if lang.contract_build_check_ensures_fn() == Some(did) {
                    if let Some(arg0) = args.first() {
                        if let Operand::Copy(p) | Operand::Move(p) = &arg0.node {
                            if let Some(found) = closure_defs.get(&p.local).cloned() {
                                closure_defs.insert(destination.local, found);
                            }
                        }
                    }
                }
            }
        }
    }

    for bb_data in body.basic_blocks.iter() {
        if let TerminatorKind::Call { func, args, .. } = &bb_data.terminator.kind
        {
            if let Some(did) = callee_def_id(func) {
                let lang = tcx.lang_items();
                if lang.contract_check_requires_fn() == Some(did) {
                    if let Some(arg0) = args.first() {
                        if let Operand::Copy(p) | Operand::Move(p) = &arg0.node {
                            if let Some(found) = closure_defs.get(&p.local).cloned() {
                                requires_closures.push(found);
                            }
                        }
                    }
                } else if lang.contract_check_ensures_fn() == Some(did) {
                    if let Some(arg0) = args.first() {
                        if let Operand::Copy(p) | Operand::Move(p) = &arg0.node {
                            if let Some(found) = closure_defs.get(&p.local).cloned() {
                                ensures_closures.push(found);
                            }
                        }
                    }
                }
            }
        }
    }

    ContractInfo {
        requires_closures,
        ensures_closures,
    }
}

fn find_contract_guard_blocks(body: &Body<'_>) -> BTreeSet<BasicBlock> {
    let mut skip = BTreeSet::new();
    for bb_data in body.basic_blocks.iter() {
        let mut is_contract_guard = false;
        for stmt in &bb_data.statements {
            if let StatementKind::Assign(assign) = &stmt.kind {
                if matches!(
                    assign.1,
                    Rvalue::Use(Operand::RuntimeChecks(RuntimeChecks::ContractChecks), _)
                ) {
                    is_contract_guard = true;
                }
            }
        }
        if is_contract_guard {
            if let TerminatorKind::SwitchInt { targets, .. } = &bb_data.terminator.kind {
                // Skip the `true` branch (value 1) which enters the runtime contract check block.
                for (val, bb) in targets.iter() {
                    if val == 1 {
                        skip.insert(bb);
                    }
                }
            }
        }
    }
    skip
}

#[allow(clippy::too_many_arguments)]
fn collect_paths(
    body: &Body<'_>,
    skip_blocks: &BTreeSet<BasicBlock>,
    bb: BasicBlock,
    visited: &mut BTreeSet<BasicBlock>,
    cur_blocks: &mut Vec<BasicBlock>,
    cur_edges: &mut Vec<(BasicBlock, Option<u128>, BasicBlock)>,
    out: &mut Vec<(Vec<BasicBlock>, Vec<(BasicBlock, Option<u128>, BasicBlock)>)>,
    hit_loop: &mut bool,
) {
    if out.len() >= MAX_PATHS {
        *hit_loop = true;
        return;
    }
    if skip_blocks.contains(&bb) {
        return;
    }
    if !visited.insert(bb) {
        *hit_loop = true;
        return;
    }
    cur_blocks.push(bb);

    let term = &body.basic_blocks[bb].terminator;
    match &term.kind {
        TerminatorKind::Return | TerminatorKind::Unreachable | TerminatorKind::UnwindResume => {
            out.push((cur_blocks.clone(), cur_edges.clone()));
        }
        TerminatorKind::Goto { target, .. }
        | TerminatorKind::Assert { target, .. }
        | TerminatorKind::Drop { target, .. }
        | TerminatorKind::FalseEdge {
            real_target: target,
            ..
        }
        | TerminatorKind::FalseUnwind {
            real_target: target,
            ..
        } => {
            cur_edges.push((bb, None, *target));
            collect_paths(body, skip_blocks, *target, visited, cur_blocks, cur_edges, out, hit_loop);
            cur_edges.pop();
        }
        TerminatorKind::Call {
            target: Some(target),
            ..
        } => {
            cur_edges.push((bb, None, *target));
            collect_paths(body, skip_blocks, *target, visited, cur_blocks, cur_edges, out, hit_loop);
            cur_edges.pop();
        }
        TerminatorKind::Call { target: None, .. } => {
            out.push((cur_blocks.clone(), cur_edges.clone()));
        }
        TerminatorKind::SwitchInt { targets, .. } => {
            for (val, target) in targets.iter() {
                if !skip_blocks.contains(&target) {
                    cur_edges.push((bb, Some(val), target));
                    collect_paths(
                        body,
                        skip_blocks,
                        target,
                        visited,
                        cur_blocks,
                        cur_edges,
                        out,
                        hit_loop,
                    );
                    cur_edges.pop();
                }
            }
            let otherwise = targets.otherwise();
            if !skip_blocks.contains(&otherwise) {
                cur_edges.push((bb, None, otherwise));
                collect_paths(
                    body,
                    skip_blocks,
                    otherwise,
                    visited,
                    cur_blocks,
                    cur_edges,
                    out,
                    hit_loop,
                );
                cur_edges.pop();
            }
        }
        _ => {
            out.push((cur_blocks.clone(), cur_edges.clone()));
        }
    }

    cur_blocks.pop();
    visited.remove(&bb);
}

#[allow(clippy::too_many_arguments)]
fn encode_contract_closure<'tcx>(
    tcx: TyCtxt<'tcx>,
    typing_env: TypingEnv<'tcx>,
    ptr_bits: u32,
    closure_did: DefId,
    captures: &[Option<Local>],
    ret_arg: Option<SymVal>,
    parent_env: &FxHashMap<Local, SymVal>,
    tm: &mut TermManager,
) -> Result<TermId, String> {
    let Some(local_did) = closure_did.as_local() else {
        return Err("non-local contract closure".to_string());
    };
    let stolen = tcx.mir_drops_elaborated_and_const_checked(local_did);
    let cbody = stolen.borrow();

    // Map closure's captured fields (`_1.0`, `_1.1`, ...) to parent symbolic values.
    let mut cap_vals: FxHashMap<usize, SymVal> = FxHashMap::default();
    for (i, cap) in captures.iter().enumerate() {
        if let Some(parent_local) = cap {
            if let Some(&sym) = parent_env.get(parent_local) {
                cap_vals.insert(i, sym);
            }
        }
    }

    let mut env: FxHashMap<Local, SymVal> = FxHashMap::default();
    // For `ensures(|ret| ...)`, argument `_2` is `&ret`.
    if let Some(ret) = ret_arg {
        if cbody.arg_count >= 2 {
            env.insert(Local::from_usize(2), ret);
        }
    }

    let mut paths = Vec::new();
    let mut cur_blocks = Vec::new();
    let mut cur_edges = Vec::new();
    let mut visited = BTreeSet::new();
    let mut hit_loop = false;
    let empty_skip = BTreeSet::new();
    collect_paths(
        &cbody,
        &empty_skip,
        rustc_middle::mir::START_BLOCK,
        &mut visited,
        &mut cur_blocks,
        &mut cur_edges,
        &mut paths,
        &mut hit_loop,
    );
    if hit_loop || paths.is_empty() {
        return Err("contract closure has loop or empty CFG".to_string());
    }

    // Disjunction over all returning paths that return `true`:
    //   \/_p (path_guard_p /\ ret_p)
    let mut true_paths: Vec<TermId> = Vec::new();
    for (blocks, edges) in &paths {
        let mut local_env = env.clone();
        let mut guards: Vec<TermId> = Vec::new();
        let mut supported = true;

        for (step_idx, &bb) in blocks.iter().enumerate() {
            let bb_data = &cbody.basic_blocks[bb];
            for stmt in &bb_data.statements {
                if let StatementKind::Assign(assign) = &stmt.kind {
                    let (place, rvalue) = assign.as_ref();
                    if !place.projection.is_empty() {
                        continue;
                    }
                    // Resolve closure upvar access: `(*_1).i` or `_1.i`.
                    if let Rvalue::Use(Operand::Copy(p) | Operand::Move(p), _)
                    | Rvalue::Ref(_, _, p)
                    | Rvalue::CopyForDeref(p) = rvalue
                    {
                        if p.local == Local::from_usize(1) {
                            if let Some(field_idx) = extract_closure_field_idx(p) {
                                if let Some(&sv) = cap_vals.get(&field_idx) {
                                    local_env.insert(place.local, sv);
                                    continue;
                                }
                            }
                        }
                        if p.local == Local::from_usize(2)
                            && p.projection.iter().all(|e| matches!(e, ProjectionElem::Deref))
                        {
                            if let Some(ret) = ret_arg {
                                local_env.insert(place.local, ret);
                                continue;
                            }
                        }
                    }
                    // Also handle `let _tmp = Copy(*_captured_ref)` when a closure captures by shared ref.
                    if let Rvalue::Use(Operand::Copy(p) | Operand::Move(p), _) = rvalue {
                        if let Some(&sv) = local_env.get(&p.local) {
                            if p.projection.iter().all(|e| matches!(e, ProjectionElem::Deref)) {
                                local_env.insert(place.local, sv);
                                continue;
                            }
                        }
                    }
                    match eval_rvalue(tcx, typing_env, &cbody, ptr_bits, rvalue, &local_env, tm) {
                        Ok(val) => {
                            local_env.insert(place.local, val);
                        }
                        Err(_) => {
                            local_env.remove(&place.local);
                        }
                    }
                }
            }

            let term = &bb_data.terminator;
            if let TerminatorKind::Call { func, .. } = &term.kind {
                // Allow `<[T]>::len` and `NonZero::<T>::get` inside contract closures.
                if is_nonzero_get_call(tcx, func) {
                    if let TerminatorKind::Call {
                        args, destination, ..
                    } = &term.kind
                        && let Some(arg0) = args.first()
                        && let Ok(val) = eval_operand(
                            tcx,
                            typing_env,
                            &cbody,
                            ptr_bits,
                            &arg0.node,
                            &local_env,
                            tm,
                        )
                    {
                        local_env.insert(destination.local, val);
                    }
                } else if is_slice_len_call(tcx, func) {
                    if let TerminatorKind::Call {
                        args, destination, ..
                    } = &term.kind
                    {
                        if let Some(arg0) = args.first() {
                            if let Ok(SymVal::SliceLen(len_t, bits)) = eval_operand(
                                tcx,
                                typing_env,
                                &cbody,
                                ptr_bits,
                                &arg0.node,
                                &local_env,
                                tm,
                            ) {
                                local_env.insert(
                                    destination.local,
                                    SymVal::Int(len_t, IntSort::Unsigned(bits)),
                                );
                            }
                        }
                    }
                } else {
                    supported = false;
                }
            }
            if let TerminatorKind::Return = term.kind {
                if !supported {
                    return Err("unsupported operation in contract closure".to_string());
                }
                match local_env.get(&Local::from_usize(0)).copied() {
                    Some(SymVal::Bool(ret_bool)) => {
                        guards.push(ret_bool);
                        let conj = mk_and_all(tm, guards);
                        true_paths.push(conj);
                    }
                    _ => return Err("contract closure return value not symbolically tracked".to_string()),
                }
                break;
            }
            if let Some(&(src, branch_val, _dst)) = edges.get(step_idx) {
                if src == bb {
                    if let TerminatorKind::SwitchInt { discr, targets } = &term.kind {
                        match branch_val {
                            Some(val) => {
                                if let Ok(g) = eval_switch_eq(
                                    tcx,
                                    typing_env,
                                    &cbody,
                                    ptr_bits,
                                    discr,
                                    val,
                                    &local_env,
                                    tm,
                                ) {
                                    guards.push(g);
                                } else {
                                    supported = false;
                                }
                            }
                            None => {
                                for (val, _) in targets.iter() {
                                    if let Ok(eq) = eval_switch_eq(
                                        tcx,
                                        typing_env,
                                        &cbody,
                                        ptr_bits,
                                        discr,
                                        val,
                                        &local_env,
                                        tm,
                                    ) {
                                        guards.push(tm.mk_not(eq));
                                    } else {
                                        supported = false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if true_paths.is_empty() {
        return Err("no returning path in contract closure".to_string());
    }
    Ok(mk_or_all(tm, true_paths))
}

fn eval_rvalue<'tcx>(
    tcx: TyCtxt<'tcx>,
    typing_env: TypingEnv<'tcx>,
    body: &Body<'tcx>,
    ptr_bits: u32,
    rvalue: &Rvalue<'tcx>,
    env: &FxHashMap<Local, SymVal>,
    tm: &mut TermManager,
) -> Result<SymVal, String> {
    match rvalue {
        Rvalue::Use(op, _) => eval_operand(tcx, typing_env, body, ptr_bits, op, env, tm),
        Rvalue::CopyForDeref(place) => eval_place(body, ptr_bits, place, env, tm),
        Rvalue::Ref(_, BorrowKind::Shared, place) => eval_place(body, ptr_bits, place, env, tm),
        Rvalue::UnaryOp(UnOp::PtrMetadata, op) => {
            match eval_operand(tcx, typing_env, body, ptr_bits, op, env, tm)? {
                SymVal::SliceLen(len, bits) => Ok(SymVal::Int(len, IntSort::Unsigned(bits))),
                _ => Err("PtrMetadata on non-slice".to_string()),
            }
        }
        Rvalue::UnaryOp(UnOp::Not, op) => {
            match eval_operand(tcx, typing_env, body, ptr_bits, op, env, tm)? {
                SymVal::Bool(b) => Ok(SymVal::Bool(tm.mk_not(b))),
                SymVal::Int(v, sort) => Ok(SymVal::Int(tm.mk_bv_not(v), sort)),
                _ => Err("unsupported Not operand".to_string()),
            }
        }
        Rvalue::UnaryOp(UnOp::Neg, op) => {
            match eval_operand(tcx, typing_env, body, ptr_bits, op, env, tm)? {
                SymVal::Int(v, sort) => Ok(SymVal::Int(tm.mk_bv_neg(v), sort)),
                _ => Err("unsupported Neg operand".to_string()),
            }
        }
        Rvalue::Cast(CastKind::IntToInt, op, target_ty) => {
            let SymVal::Int(v, src_sort) =
                eval_operand(tcx, typing_env, body, ptr_bits, op, env, tm)?
            else {
                return Err("non-int IntToInt cast".to_string());
            };
            let dst_sort = ty_int_sort(*target_ty, ptr_bits).ok_or("unsupported cast target")?;
            let term = match dst_sort.bits().cmp(&src_sort.bits()) {
                std::cmp::Ordering::Equal => v,
                std::cmp::Ordering::Less => tm.mk_bv_extract(dst_sort.bits() - 1, 0, v),
                std::cmp::Ordering::Greater => {
                    bv_extend(tm, v, src_sort.bits(), dst_sort.bits(), src_sort.is_signed())?
                }
            };
            Ok(SymVal::Int(term, dst_sort))
        }
        Rvalue::Aggregate(kind, ops) => {
            if let AggregateKind::Adt(did, _, _, _, _) = **kind
                && ops.len() == 1
                && (is_wrapping_adt(tcx, did) || is_nonzero_adt(tcx, did))
            {
                eval_operand(
                    tcx,
                    typing_env,
                    body,
                    ptr_bits,
                    &ops[rustc_abi::FieldIdx::from_usize(0)],
                    env,
                    tm,
                )
            } else {
                Err("unsupported aggregate".to_string())
            }
        }
        Rvalue::BinaryOp(op, ops) => {
            let lhs = eval_operand(tcx, typing_env, body, ptr_bits, &ops.0, env, tm)?;
            let rhs = eval_operand(tcx, typing_env, body, ptr_bits, &ops.1, env, tm)?;
            eval_binop(*op, lhs, rhs, tm)
        }
        _ => Err("unsupported rvalue".to_string()),
    }
}

fn eval_binop(
    op: BinOp,
    lhs: SymVal,
    rhs: SymVal,
    tm: &mut TermManager,
) -> Result<SymVal, String> {
    match (lhs, rhs) {
        (SymVal::Bool(a), SymVal::Bool(b)) => match op {
            BinOp::Eq => Ok(SymVal::Bool(tm.mk_eq(a, b))),
            BinOp::Ne => {
                let eq = tm.mk_eq(a, b);
                Ok(SymVal::Bool(tm.mk_not(eq)))
            }
            BinOp::BitAnd => Ok(SymVal::Bool(tm.mk_and(vec![a, b]))),
            BinOp::BitOr => Ok(SymVal::Bool(tm.mk_or(vec![a, b]))),
            BinOp::BitXor => {
                let eq = tm.mk_eq(a, b);
                Ok(SymVal::Bool(tm.mk_not(eq)))
            }
            _ => Err("unsupported bool binop".to_string()),
        },
        (SymVal::Int(a, sa), SymVal::Int(b, sb)) => {
            let bits = sa.bits();
            let signed = sa.is_signed();
            let align_rhs = |tm: &mut TermManager| -> Result<TermId, String> {
                match sb.bits().cmp(&bits) {
                    std::cmp::Ordering::Equal => Ok(b),
                    std::cmp::Ordering::Less => bv_extend(tm, b, sb.bits(), bits, sb.is_signed()),
                    std::cmp::Ordering::Greater => Ok(tm.mk_bv_extract(bits - 1, 0, b)),
                }
            };
            match op {
                BinOp::Add => Ok(SymVal::Int(tm.mk_bv_add(a, b), sa)),
                BinOp::Sub => Ok(SymVal::Int(tm.mk_bv_sub(a, b), sa)),
                BinOp::Mul => Ok(SymVal::Int(tm.mk_bv_mul(a, b), sa)),
                BinOp::Div => Ok(SymVal::Int(
                    if signed {
                        tm.mk_bv_sdiv(a, b)
                    } else {
                        tm.mk_bv_udiv(a, b)
                    },
                    sa,
                )),
                BinOp::Rem => Ok(SymVal::Int(
                    if signed {
                        tm.mk_bv_srem(a, b)
                    } else {
                        tm.mk_bv_urem(a, b)
                    },
                    sa,
                )),
                BinOp::Shl => {
                    let rhs = align_rhs(tm)?;
                    let shift = if bits.is_power_of_two() {
                        let mask = tm.mk_bitvec(u64::from(bits - 1), bits);
                        tm.mk_bv_and(rhs, mask)
                    } else {
                        rhs
                    };
                    Ok(SymVal::Int(tm.mk_bv_shl(a, shift), sa))
                }
                BinOp::ShlUnchecked => {
                    let rhs = align_rhs(tm)?;
                    Ok(SymVal::Int(tm.mk_bv_shl(a, rhs), sa))
                }
                BinOp::Shr => {
                    let rhs = align_rhs(tm)?;
                    let shift = if bits.is_power_of_two() {
                        let mask = tm.mk_bitvec(u64::from(bits - 1), bits);
                        tm.mk_bv_and(rhs, mask)
                    } else {
                        rhs
                    };
                    Ok(SymVal::Int(
                        if signed {
                            tm.mk_bv_ashr(a, shift)
                        } else {
                            tm.mk_bv_lshr(a, shift)
                        },
                        sa,
                    ))
                }
                BinOp::ShrUnchecked => {
                    let rhs = align_rhs(tm)?;
                    Ok(SymVal::Int(
                        if signed {
                            tm.mk_bv_ashr(a, rhs)
                        } else {
                            tm.mk_bv_lshr(a, rhs)
                        },
                        sa,
                    ))
                }
                BinOp::BitAnd => Ok(SymVal::Int(tm.mk_bv_and(a, b), sa)),
                BinOp::BitOr => Ok(SymVal::Int(tm.mk_bv_or(a, b), sa)),
                BinOp::BitXor => Ok(SymVal::Int(tm.mk_bv_xor(a, b), sa)),
                BinOp::Eq => Ok(SymVal::Bool(tm.mk_eq(a, b))),
                BinOp::Ne => {
                    let eq = tm.mk_eq(a, b);
                    Ok(SymVal::Bool(tm.mk_not(eq)))
                }
                BinOp::Lt => Ok(SymVal::Bool(if signed {
                    tm.mk_bv_slt(a, b)
                } else {
                    tm.mk_bv_ult(a, b)
                })),
                BinOp::Le => Ok(SymVal::Bool(if signed {
                    tm.mk_bv_sle(a, b)
                } else {
                    tm.mk_bv_ule(a, b)
                })),
                BinOp::Gt => Ok(SymVal::Bool(if signed {
                    tm.mk_bv_slt(b, a)
                } else {
                    tm.mk_bv_ult(b, a)
                })),
                BinOp::Ge => Ok(SymVal::Bool(if signed {
                    tm.mk_bv_sle(b, a)
                } else {
                    tm.mk_bv_ule(b, a)
                })),
                BinOp::AddWithOverflow => {
                    let res = tm.mk_bv_add(a, b);
                    let ov = if signed {
                        let zero = tm.mk_bitvec(0u64, bits);
                        let xn = tm.mk_bv_slt(a, zero);
                        let yn = tm.mk_bv_slt(b, zero);
                        let rn = tm.mk_bv_slt(res, zero);
                        let nrn = tm.mk_not(rn);
                        let nxn = tm.mk_not(xn);
                        let nyn = tm.mk_not(yn);
                        let p1 = tm.mk_and(vec![xn, yn, nrn]);
                        let p2 = tm.mk_and(vec![nxn, nyn, rn]);
                        tm.mk_or(vec![p1, p2])
                    } else {
                        tm.mk_bv_ult(res, a)
                    };
                    Ok(SymVal::OverflowPair(res, sa, ov))
                }
                BinOp::SubWithOverflow => {
                    let res = tm.mk_bv_sub(a, b);
                    let ov = if signed {
                        let zero = tm.mk_bitvec(0u64, bits);
                        let xn = tm.mk_bv_slt(a, zero);
                        let yn = tm.mk_bv_slt(b, zero);
                        let rn = tm.mk_bv_slt(res, zero);
                        let nrn = tm.mk_not(rn);
                        let nxn = tm.mk_not(xn);
                        let nyn = tm.mk_not(yn);
                        let p1 = tm.mk_and(vec![xn, nyn, nrn]);
                        let p2 = tm.mk_and(vec![nxn, yn, rn]);
                        tm.mk_or(vec![p1, p2])
                    } else {
                        tm.mk_bv_ult(a, b)
                    };
                    Ok(SymVal::OverflowPair(res, sa, ov))
                }
                BinOp::MulWithOverflow => {
                    let res = tm.mk_bv_mul(a, b);
                    let wide = bits.checked_mul(2).ok_or("bv width overflow")?;
                    let wa = bv_extend(tm, a, bits, wide, signed)?;
                    let wb = bv_extend(tm, b, bits, wide, signed)?;
                    let wres = tm.mk_bv_mul(wa, wb);
                    let ext_res = bv_extend(tm, res, bits, wide, signed)?;
                    let eq = tm.mk_eq(wres, ext_res);
                    let ov = tm.mk_not(eq);
                    Ok(SymVal::OverflowPair(res, sa, ov))
                }
                _ => Err("unsupported int binop".to_string()),
            }
        }
        _ => Err("mismatched operand sorts".to_string()),
    }
}

fn eval_operand<'tcx>(
    tcx: TyCtxt<'tcx>,
    typing_env: TypingEnv<'tcx>,
    body: &Body<'tcx>,
    ptr_bits: u32,
    op: &Operand<'tcx>,
    env: &FxHashMap<Local, SymVal>,
    tm: &mut TermManager,
) -> Result<SymVal, String> {
    match op {
        Operand::Copy(p) | Operand::Move(p) => eval_place(body, ptr_bits, p, env, tm),
        Operand::Constant(c) => {
            let cty = c.ty();
            let val = match c.const_ {
                Const::Val(cv, _) => cv,
                Const::Unevaluated(uv, _) => tcx
                    .const_eval_resolve(typing_env, uv, rustc_span::DUMMY_SP)
                    .map_err(|_| "unevaluated const failed".to_string())?,
                _ => return Err("unsupported constant kind".to_string()),
            };
            let ConstValue::Scalar(scalar) = val else {
                return Err("non-scalar constant".to_string());
            };
            let scalar_int = scalar.try_to_scalar_int().map_err(|_| "pointer constant")?;
            let bits = scalar_int.to_bits(scalar_int.size());
            if cty.is_bool() {
                Ok(SymVal::Bool(tm.mk_bool(bits != 0)))
            } else if let Some(sort) = ty_int_sort(cty, ptr_bits) {
                let v = u64::try_from(bits).map_err(|_| "constant > 64 bits")?;
                Ok(SymVal::Int(tm.mk_bitvec(v, sort.bits()), sort))
            } else {
                Err("unsupported constant type".to_string())
            }
        }
        Operand::RuntimeChecks(_) => Err("runtime check operand".to_string()),
    }
}

fn eval_place<'tcx>(
    _body: &Body<'tcx>,
    _ptr_bits: u32,
    place: &Place<'tcx>,
    env: &FxHashMap<Local, SymVal>,
    _tm: &mut TermManager,
) -> Result<SymVal, String> {
    let base = env.get(&place.local).copied().ok_or("untracked local")?;
    if place.projection.is_empty() {
        return Ok(base);
    }
    if place.projection.iter().all(|p| matches!(p, ProjectionElem::Deref)) {
        return Ok(base);
    }
    if let [ProjectionElem::Field(f_idx, _)] = place.projection.as_slice() {
        if let SymVal::OverflowPair(val, sort, flag) = base {
            return match f_idx.as_usize() {
                0 => Ok(SymVal::Int(val, sort)),
                1 => Ok(SymVal::Bool(flag)),
                _ => Err("bad tuple field".to_string()),
            };
        }
        if let SymVal::Int(..) = base
            && f_idx.as_usize() == 0
        {
            return Ok(base);
        }
    }
    Err("unsupported projection".to_string())
}

fn eval_switch_eq<'tcx>(
    tcx: TyCtxt<'tcx>,
    typing_env: TypingEnv<'tcx>,
    body: &Body<'tcx>,
    ptr_bits: u32,
    discr: &Operand<'tcx>,
    val: u128,
    env: &FxHashMap<Local, SymVal>,
    tm: &mut TermManager,
) -> Result<TermId, String> {
    match eval_operand(tcx, typing_env, body, ptr_bits, discr, env, tm)? {
        SymVal::Bool(b) => Ok(if val == 0 { tm.mk_not(b) } else { b }),
        SymVal::Int(v, sort) => {
            let v64 = u64::try_from(val).map_err(|_| "switch discr > 64 bits")?;
            let c = tm.mk_bitvec(v64, sort.bits());
            Ok(tm.mk_eq(v, c))
        }
        _ => Err("unsupported switch discr".to_string()),
    }
}

enum CheckOutcome {
    Unsat,
    Sat(BTreeMap<String, String>),
    Unknown(String),
}

fn solve_obligation(
    tm: &mut TermManager,
    assumptions: &[TermId],
    obligation: TermId,
    param_vars: &[(String, TermId, IntSort)],
) -> CheckOutcome {
    let mut solver = Solver::with_config(SolverConfig {
        timeout_ms: SOLVER_TIMEOUT_MS,
        model: true,
        ..SolverConfig::default()
    });
    solver.set_logic("QF_BV");
    for &a in assumptions {
        solver.assert(a, tm);
    }
    let neg = tm.mk_not(obligation);
    solver.assert(neg, tm);

    match solver.check(tm) {
        SolverResult::Unsat => CheckOutcome::Unsat,
        SolverResult::Unknown => {
            CheckOutcome::Unknown(format!("oxiz timeout ({SOLVER_TIMEOUT_MS} ms)"))
        }
        SolverResult::Sat => {
            let mut out = BTreeMap::new();
            if let Some(model) = solver.model() {
                for (name, var, sort) in param_vars {
                    let evaluated = model.eval(*var, tm);
                    let val_str =
                        decode_bv_value(tm, evaluated, *sort).unwrap_or_else(|| "0".to_string());
                    out.insert(name.clone(), val_str);
                }
            }
            CheckOutcome::Sat(out)
        }
    }
}

fn decode_bv_value(tm: &TermManager, term: TermId, sort: IntSort) -> Option<String> {
    match &tm.get(term)?.kind {
        TermKind::BitVecConst { value, width } => {
            let unsigned: u128 = value.to_string().parse().ok()?;
            if sort.is_signed() && *width > 0 && *width <= 64 {
                let sign_bit = 1u128 << (width - 1);
                let signed = if unsigned & sign_bit != 0 {
                    (unsigned as i128) - (1i128 << width)
                } else {
                    unsigned as i128
                };
                Some(signed.to_string())
            } else {
                Some(unsigned.to_string())
            }
        }
        _ => None,
    }
}

fn format_model(model: &BTreeMap<String, String>) -> String {
    model
        .iter()
        .map(|(k, v)| format!("{k} = {v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn mk_and_all(tm: &mut TermManager, mut terms: Vec<TermId>) -> TermId {
    match terms.len() {
        0 => tm.mk_bool(true),
        1 => terms.pop().unwrap(),
        _ => tm.mk_and(terms),
    }
}

fn mk_or_all(tm: &mut TermManager, mut terms: Vec<TermId>) -> TermId {
    match terms.len() {
        0 => tm.mk_bool(false),
        1 => terms.pop().unwrap(),
        _ => tm.mk_or(terms),
    }
}

fn is_wrapping_adt(tcx: TyCtxt<'_>, did: DefId) -> bool {
    let krate = tcx.crate_name(did.krate);
    krate.as_str() == "core"
        && tcx
            .def_path(did)
            .to_string_no_crate_verbose()
            .ends_with("::Wrapping")
}

fn is_nonzero_adt(tcx: TyCtxt<'_>, did: DefId) -> bool {
    let krate = tcx.crate_name(did.krate);
    krate.as_str() == "core"
        && tcx
            .def_path(did)
            .to_string_no_crate_verbose()
            .ends_with("::NonZero")
}

fn ty_int_sort_with_nonzero(tcx: TyCtxt<'_>, ty: Ty<'_>, ptr_bits: u32) -> Option<(IntSort, bool)> {
    if let Some(s) = ty_int_sort(ty, ptr_bits) {
        return Some((s, false));
    }
    if let ty::Adt(adt_def, args) = ty.kind() {
        if is_wrapping_adt(tcx, adt_def.did())
            && let Some(inner) = args.types().next()
        {
            return ty_int_sort(inner, ptr_bits).map(|s| (s, false));
        }
        if is_nonzero_adt(tcx, adt_def.did())
            && let Some(inner) = args.types().next()
        {
            return ty_int_sort(inner, ptr_bits).map(|s| (s, true));
        }
    }
    None
}

fn is_nonzero_get_call(tcx: TyCtxt<'_>, func: &Operand<'_>) -> bool {
    let Some(did) = callee_def_id(func) else {
        return false;
    };
    let krate = tcx.crate_name(did.krate);
    let path = tcx.def_path(did).to_string_no_crate_verbose();
    krate.as_str() == "core" && path.contains("nonzero") && path.ends_with("::get")
}

fn ty_int_sort(ty: Ty<'_>, ptr_bits: u32) -> Option<IntSort> {
    match ty.kind() {
        ty::Int(IntTy::I8) => Some(IntSort::Signed(8)),
        ty::Int(IntTy::I16) => Some(IntSort::Signed(16)),
        ty::Int(IntTy::I32) => Some(IntSort::Signed(32)),
        ty::Int(IntTy::I64) => Some(IntSort::Signed(64)),
        ty::Int(IntTy::Isize) => Some(IntSort::Signed(ptr_bits)),
        ty::Uint(UintTy::U8) => Some(IntSort::Unsigned(8)),
        ty::Uint(UintTy::U16) => Some(IntSort::Unsigned(16)),
        ty::Uint(UintTy::U32) => Some(IntSort::Unsigned(32)),
        ty::Uint(UintTy::U64) => Some(IntSort::Unsigned(64)),
        ty::Uint(UintTy::Usize) => Some(IntSort::Unsigned(ptr_bits)),
        _ => None,
    }
}

fn is_slice_ref(ty: Ty<'_>) -> bool {
    matches!(ty.kind(), ty::Ref(_, inner, _) if matches!(inner.kind(), ty::Slice(_)))
}

fn resolve_alias(mut local: Local, map: &FxHashMap<Local, Local>) -> Local {
    let mut steps = 0;
    while let Some(&next) = map.get(&local) {
        if next == local || steps > 16 {
            break;
        }
        local = next;
        steps += 1;
    }
    local
}

fn extract_closure_field_idx(p: &Place<'_>) -> Option<usize> {
    match p.projection.as_slice() {
        [ProjectionElem::Deref, ProjectionElem::Field(f, _)]
        | [ProjectionElem::Deref, ProjectionElem::Field(f, _), ProjectionElem::Deref]
        | [ProjectionElem::Field(f, _)]
        | [ProjectionElem::Field(f, _), ProjectionElem::Deref] => Some(f.as_usize()),
        _ => None,
    }
}

fn callee_def_id(func: &Operand<'_>) -> Option<DefId> {
    match func {
        Operand::Constant(c) => match c.ty().kind() {
            ty::FnDef(did, _) => Some(did),
            _ => None,
        },
        _ => None,
    }
}

fn bv_extend(
    tm: &mut TermManager,
    x: TermId,
    from_width: u32,
    to_width: u32,
    signed: bool,
) -> Result<TermId, String> {
    if to_width == from_width {
        return Ok(x);
    }
    if from_width == 0 || to_width < from_width {
        return Err("invalid bitvector extension".to_string());
    }
    let high_width = to_width - from_width;
    let high = if signed {
        let sign = tm.mk_bv_extract(from_width - 1, from_width - 1, x);
        let one = tm.mk_bitvec(1u8, 1);
        let is_neg = tm.mk_eq(sign, one);
        let all_ones = if high_width == 128 {
            u128::MAX
        } else {
            (1u128 << high_width) - 1
        };
        let ones = tm.mk_bitvec(all_ones, high_width);
        let zeros = tm.mk_bitvec(0u8, high_width);
        tm.mk_ite(is_neg, ones, zeros)
    } else {
        tm.mk_bitvec(0u8, high_width)
    };
    tm.try_mk_bv_concat(high, x)
        .map_err(|e| format!("bv concat failed: {e:?}"))
}

fn is_contract_fn(tcx: TyCtxt<'_>, did: DefId) -> bool {
    let lang = tcx.lang_items();
    lang.contract_check_requires_fn() == Some(did)
        || lang.contract_check_ensures_fn() == Some(did)
        || lang.contract_build_check_ensures_fn() == Some(did)
}

fn is_slice_len_call(tcx: TyCtxt<'_>, func: &Operand<'_>) -> bool {
    let Some(did) = callee_def_id(func) else {
        return false;
    };
    let path = tcx.def_path_str(did);
    path.ends_with("::len") && (path.contains("[T]") || path.contains("slice"))
}
