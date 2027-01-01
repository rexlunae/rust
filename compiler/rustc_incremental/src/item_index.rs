//! Deterministic per-`DefId` content and dependency index exporter (EXP-01).
//!
//! Strictly opt-in via `-Z emit-dep-index=<path>`. Emits a sorted JSON document
//! (`schema_version = 2`) with zero timestamps, zero spans/line numbers, and
//! zero absolute paths, so comment-only and whitespace-only edits yield
//! byte-identical indexes.
//!
//! Calls into `core`/`std` and other external crates are tracked by their
//! upstream crate hash (`tcx.crate_hash`) rather than marked unresolved,
//! unlocking sound within-crate affected-test selection without a redundant
//! external driver pass.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use rustc_attr_ir::find_attr;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{CrateNum, DefId, LOCAL_CRATE, LocalDefId};
use rustc_middle::mir::interpret::GlobalAlloc;
use rustc_middle::mir::{
    AggregateKind, Body, Const, ConstValue, Operand, Rvalue, StatementKind, TerminatorKind,
};
use rustc_middle::ty::{self, TyCtxt, TypingEnv};

/// Emit a deterministic per-`DefId` dependency index JSON file to `path`.
pub fn emit_dep_index(tcx: TyCtxt<'_>, path: &Path) {
    let crate_name = tcx.crate_name(LOCAL_CRATE).to_string();
    let mut local_ids: Vec<LocalDefId> = tcx.mir_keys(()).iter().copied().collect();
    local_ids.sort_by_key(|id| id.local_def_index);

    let mut items: Vec<ItemRecord> = Vec::new();
    let mut external_crates: BTreeMap<String, String> = BTreeMap::new();

    rustc_middle::ty::print::with_no_trimmed_paths!({
        for local_id in local_ids {
            let def_kind = tcx.def_kind(local_id);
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
            if tcx.is_trivial_const(local_id) || tcx.is_intrinsic_that_must_be_overridden(local_id) {
                continue;
            }

            let did = local_id.to_def_id();
            let def_path = canonical_path(tcx, did);
            let is_test = find_attr!(tcx, did, RustcTestMarker(..));
            let body = tcx.instance_mir(ty::InstanceKind::Item(did));

            let mut sig_h = Hasher128::new();
            sig_h.write_str(&def_path);
            sig_h.write_str(&format!("{:?}", def_kind));
            sig_h.write_str(&format!("{:?}", tcx.visibility(did)));
            sig_h.write_str(&format!("{}", tcx.type_of(did).instantiate_identity().skip_norm_wip()));
            sig_h.write_u8(u8::from(is_test));
            let signature_hash = sig_h.finish_hex();

            let mut body_h = Hasher128::new();
            let mut local_callees = BTreeSet::new();
            let mut unresolvable_markers = BTreeSet::new();
            let typing_env = TypingEnv::non_body_analysis(tcx, did);

            hash_body(
                tcx,
                typing_env,
                body,
                &mut body_h,
                &mut local_callees,
                &mut external_crates,
                &mut unresolvable_markers,
            );
            let body_hash = body_h.finish_hex();

            items.push(ItemRecord {
                def_path,
                kind: format!("{def_kind:?}"),
                is_test,
                signature_hash,
                body_hash,
                local_callees,
                unresolvable_markers,
            });
        }
    });

    items.sort_by(|a, b| a.def_path.cmp(&b.def_path));

    let json = render_json(&crate_name, &external_crates, &items);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Err(err) = fs::create_dir_all(parent)
    {
        tcx.dcx().fatal(format!(
            "emit-dep-index: failed to create parent directory `{}`: {err}",
            parent.display()
        ));
    }

    let tmp_path = path.with_extension("json.tmp");
    if let Err(err) = fs::write(&tmp_path, json.as_bytes()) {
        tcx.dcx().fatal(format!(
            "emit-dep-index: failed to write `{}`: {err}",
            tmp_path.display()
        ));
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        tcx.dcx().fatal(format!(
            "emit-dep-index: failed to atomically rename `{}` -> `{}`: {err}",
            tmp_path.display(),
            path.display()
        ));
    }
}

struct ItemRecord {
    def_path: String,
    kind: String,
    is_test: bool,
    signature_hash: String,
    body_hash: String,
    local_callees: BTreeSet<String>,
    unresolvable_markers: BTreeSet<String>,
}

fn canonical_path(tcx: TyCtxt<'_>, did: DefId) -> String {
    let krate = tcx.crate_name(did.krate);
    format!("{krate}{}", tcx.def_path(did).to_string_no_crate_verbose())
}

fn record_ext_crate(
    tcx: TyCtxt<'_>,
    krate: CrateNum,
    external_crates: &mut BTreeMap<String, String>,
) {
    if krate == LOCAL_CRATE {
        return;
    }
    let name = tcx.crate_name(krate).to_string();
    external_crates
        .entry(name)
        .or_insert_with(|| format!("{}", tcx.crate_hash(krate)));
}

fn hash_body<'tcx>(
    tcx: TyCtxt<'tcx>,
    typing_env: TypingEnv<'tcx>,
    body: &Body<'tcx>,
    h: &mut Hasher128,
    local_callees: &mut BTreeSet<String>,
    external_crates: &mut BTreeMap<String, String>,
    unresolvable_markers: &mut BTreeSet<String>,
) {
    h.write_u64(body.arg_count as u64);
    h.write_u64(body.local_decls.len() as u64);
    for decl in body.local_decls.iter() {
        h.write_str(&format!("{}", decl.ty));
    }
    h.write_u64(body.basic_blocks.len() as u64);

    for bb in body.basic_blocks.iter() {
        h.write_u64(bb.statements.len() as u64);
        for stmt in &bb.statements {
            match &stmt.kind {
                StatementKind::Assign(assign) => {
                    let (place, rvalue) = assign.as_ref();
                    h.write_u8(1);
                    h.write_u64(place.local.as_u32() as u64);
                    h.write_u64(place.projection.len() as u64);
                    for proj in place.projection.iter() {
                        h.write_str(&format!("{proj:?}"));
                    }
                    match rvalue {
                        Rvalue::Use(op, _) => {
                            h.write_u8(10);
                            hash_operand(tcx, op, h);
                        }
                        Rvalue::BinaryOp(op, ops) => {
                            h.write_u8(11);
                            h.write_str(&format!("{op:?}"));
                            hash_operand(tcx, &ops.0, h);
                            hash_operand(tcx, &ops.1, h);
                        }
                        Rvalue::UnaryOp(op, operand) => {
                            h.write_u8(12);
                            h.write_str(&format!("{op:?}"));
                            hash_operand(tcx, operand, h);
                        }
                        Rvalue::Cast(kind, operand, ty) => {
                            h.write_u8(13);
                            h.write_str(&format!("{kind:?}:{ty}"));
                            hash_operand(tcx, operand, h);
                        }
                        Rvalue::Aggregate(kind, ops) => {
                            h.write_u8(14);
                            if let AggregateKind::Closure(did, _) = **kind {
                                if did.is_local() {
                                    local_callees.insert(canonical_path(tcx, did));
                                } else {
                                    record_ext_crate(tcx, did.krate, external_crates);
                                }
                            }
                            h.write_u64(ops.len() as u64);
                            for op in ops.iter() {
                                hash_operand(tcx, op, h);
                            }
                        }
                        Rvalue::Ref(_, bk, p) => {
                            h.write_u8(15);
                            h.write_str(&format!("{bk:?}:{}", p.local.as_u32()));
                        }
                        Rvalue::Discriminant(p) => {
                            h.write_u8(16);
                            h.write_u64(p.local.as_u32() as u64);
                        }
                        _ => {
                            h.write_u8(19);
                            h.write_str(&format!("{rvalue:?}"));
                        }
                    }
                }
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Nop
                | StatementKind::FakeRead(_)
                | StatementKind::PlaceMention(_)
                | StatementKind::AscribeUserType(..)
                | StatementKind::Coverage(_)
                | StatementKind::ConstEvalCounter => {
                    // Metadata/span-adjacent statements do not affect semantics.
                }
                other => {
                    h.write_u8(2);
                    h.write_str(&format!("{other:?}"));
                }
            }
        }

        match &bb.terminator.kind {
            TerminatorKind::Goto { target, .. } => {
                h.write_u8(30);
                h.write_u64(target.as_u32() as u64);
            }
            TerminatorKind::SwitchInt { discr, targets } => {
                h.write_u8(31);
                hash_operand(tcx, discr, h);
                for (val, tgt) in targets.iter() {
                    h.write_u64(val as u64);
                    h.write_u64((val >> 64) as u64);
                    h.write_u64(tgt.as_u32() as u64);
                }
                h.write_u64(targets.otherwise().as_u32() as u64);
            }
            TerminatorKind::Return => h.write_u8(32),
            TerminatorKind::Unreachable => h.write_u8(33),
            TerminatorKind::Assert {
                cond,
                expected,
                target,
                ..
            } => {
                h.write_u8(34);
                hash_operand(tcx, cond, h);
                h.write_u8(u8::from(*expected));
                h.write_u64(target.as_u32() as u64);
            }
            TerminatorKind::Call {
                func,
                args,
                destination,
                target,
                ..
            } => {
                h.write_u8(35);
                let func_ty = func.ty(body, tcx);
                match func_ty.kind() {
                    ty::FnDef(did, substs) => {
                        let cpath = canonical_path(tcx, did);
                        h.write_str(&cpath);
                        let substs = substs.skip_binder();
                        if let Ok(Some(inst)) =
                            ty::Instance::try_resolve(tcx, typing_env, did, substs)
                        {
                            if let ty::InstanceKind::Virtual(..) = inst.def {
                                unresolvable_markers.insert(format!("dyn:{cpath}"));
                            } else if inst.def_id().is_local() {
                                if tcx.trait_of_assoc(inst.def_id()).is_some() {
                                    unresolvable_markers.insert(format!("trait:{cpath}"));
                                } else {
                                    local_callees.insert(canonical_path(tcx, inst.def_id()));
                                }
                            } else {
                                record_ext_crate(tcx, inst.def_id().krate, external_crates);
                            }
                        } else if did.is_local() {
                            if tcx.trait_of_assoc(did).is_some() {
                                unresolvable_markers.insert(format!("trait:{cpath}"));
                            } else {
                                local_callees.insert(cpath);
                            }
                        } else {
                            record_ext_crate(tcx, did.krate, external_crates);
                        }
                    }
                    ty::FnPtr(..) => {
                        unresolvable_markers.insert("fn_ptr".to_string());
                        h.write_str("fn_ptr");
                    }
                    ty::Dynamic(..) => {
                        unresolvable_markers.insert(format!("dyn:{func_ty}"));
                        h.write_str("dyn");
                    }
                    _ => {
                        unresolvable_markers.insert(format!("indirect:{func_ty}"));
                        h.write_str("indirect");
                    }
                }
                for arg in args {
                    hash_operand(tcx, &arg.node, h);
                }
                h.write_u64(destination.local.as_u32() as u64);
                h.write_u64(target.map_or(u64::MAX, |t| t.as_u32() as u64));
            }
            TerminatorKind::Drop { place, target, .. } => {
                h.write_u8(36);
                h.write_u64(place.local.as_u32() as u64);
                h.write_u64(target.as_u32() as u64);
            }
            TerminatorKind::InlineAsm { .. } => {
                h.write_u8(37);
                unresolvable_markers.insert("inline_asm".to_string());
            }
            TerminatorKind::UnwindResume => h.write_u8(38),
            TerminatorKind::FalseEdge { real_target, .. }
            | TerminatorKind::FalseUnwind { real_target, .. } => {
                h.write_u8(39);
                h.write_u64(real_target.as_u32() as u64);
            }
            _ => h.write_u8(49),
        }
    }
}

fn hash_global_alloc<'tcx>(tcx: TyCtxt<'tcx>, alloc_id: rustc_middle::mir::interpret::AllocId, offset: usize, len: Option<usize>, h: &mut Hasher128) {
    match tcx.try_get_global_alloc(alloc_id) {
        Some(GlobalAlloc::Memory(mem)) => {
            let alloc = mem.inner();
            let total = alloc.len();
            let start = offset.min(total);
            let end = len.map_or(total, |l| start.saturating_add(l).min(total));
            h.write_u8(1);
            let bytes = alloc.inspect_with_uninit_and_ptr_outside_interpreter(start..end);
            h.write_u64(bytes.len() as u64);
            for &b in bytes {
                h.write_u8(b);
            }
        }
        Some(GlobalAlloc::Static(did)) => {
            h.write_u8(2);
            h.write_str(&canonical_path(tcx, did));
        }
        Some(GlobalAlloc::Function { instance }) => {
            h.write_u8(3);
            h.write_str(&canonical_path(tcx, instance.def_id()));
        }
        Some(GlobalAlloc::VTable(ty, preds)) => {
            h.write_u8(4);
            h.write_str(&format!("{ty}:{preds:?}"));
        }
        Some(GlobalAlloc::TypeId { ty }) => {
            h.write_u8(5);
            h.write_str(&format!("{ty}"));
        }
        None => {
            h.write_u8(0);
        }
    }
}

fn hash_operand<'tcx>(tcx: TyCtxt<'tcx>, op: &Operand<'tcx>, h: &mut Hasher128) {
    match op {
        Operand::Copy(p) => {
            h.write_u8(1);
            h.write_u64(p.local.as_u32() as u64);
            for proj in p.projection.iter() {
                h.write_str(&format!("{proj:?}"));
            }
        }
        Operand::Move(p) => {
            h.write_u8(2);
            h.write_u64(p.local.as_u32() as u64);
            for proj in p.projection.iter() {
                h.write_str(&format!("{proj:?}"));
            }
        }
        Operand::Constant(c) => {
            h.write_u8(3);
            let ty_str = format!("{}", c.ty());
            h.write_str(&ty_str);
            if ty_str.contains("panic::Location") {
                h.write_str("panic_location");
                return;
            }
            match c.const_ {
                Const::Val(ConstValue::Scalar(s), _) => {
                    if let Ok(si) = s.try_to_scalar_int() {
                        h.write_u8(10);
                        let bits = si.to_bits(si.size());
                        h.write_u64(bits as u64);
                        h.write_u64((bits >> 64) as u64);
                    } else {
                        let ptr = s.to_pointer(&tcx);
                        let (prov, offset) = ptr.into_raw_parts();
                        if let Some(prov) = prov {
                            h.write_u8(11);
                            hash_global_alloc(tcx, prov.alloc_id(), offset.bytes_usize(), None, h);
                        } else {
                            h.write_u8(12);
                            h.write_u64(offset.bytes());
                        }
                    }
                }
                Const::Val(ConstValue::ZeroSized, _) => {
                    h.write_u8(20);
                }
                Const::Val(ConstValue::Slice { alloc_id, meta }, _) => {
                    h.write_u8(21);
                    h.write_u64(meta);
                    hash_global_alloc(tcx, alloc_id, 0, Some(meta as usize), h);
                }
                Const::Val(ConstValue::Indirect { alloc_id, offset }, _) => {
                    h.write_u8(22);
                    h.write_u64(offset.bytes());
                    hash_global_alloc(tcx, alloc_id, offset.bytes_usize(), None, h);
                }
                Const::Unevaluated(uv, _) => {
                    h.write_u8(23);
                    h.write_str(&canonical_path(tcx, uv.def));
                }
                _ => {
                    h.write_u8(29);
                    h.write_str(&format!("{:?}", c.const_));
                }
            }
        }
        Operand::RuntimeChecks(rc) => {
            h.write_u8(4);
            h.write_str(&format!("{rc:?}"));
        }
    }
}

/// Deterministic FNV-1a 128-bit hasher (zero external dependencies).
struct Hasher128(u128);

impl Hasher128 {
    fn new() -> Self {
        Self(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d)
    }

    fn write_u8(&mut self, b: u8) {
        self.0 ^= u128::from(b);
        self.0 = self.0.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
    }

    fn write_u64(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.write_u8(b);
        }
    }

    fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        for &b in s.as_bytes() {
            self.write_u8(b);
        }
    }

    fn finish_hex(self) -> String {
        format!("{:032x}", self.0)
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn render_json(
    crate_name: &str,
    external_crates: &BTreeMap<String, String>,
    items: &[ItemRecord],
) -> String {
    let mut out = String::new();
    out.push_str("{\n");
    out.push_str("  \"schema_version\": 2,\n");
    out.push_str(&format!("  \"crate\": {},\n", json_escape(crate_name)));
    out.push_str("  \"external_crates\": {");
    for (i, (name, hash)) in external_crates.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("\n    {}: {}", json_escape(name), json_escape(hash)));
    }
    if !external_crates.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("},\n");
    out.push_str("  \"items\": [");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("\n    {\n");
        out.push_str(&format!("      \"def_path\": {},\n", json_escape(&item.def_path)));
        out.push_str(&format!("      \"kind\": {},\n", json_escape(&item.kind)));
        out.push_str(&format!("      \"is_test\": {},\n", item.is_test));
        out.push_str(&format!("      \"signature_hash\": {},\n", json_escape(&item.signature_hash)));
        out.push_str(&format!("      \"body_hash\": {},\n", json_escape(&item.body_hash)));
        out.push_str("      \"local_callees\": [");
        for (j, callee) in item.local_callees.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            out.push_str(&json_escape(callee));
        }
        out.push_str("],\n");
        out.push_str("      \"unresolvable_markers\": [");
        for (j, marker) in item.unresolvable_markers.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            out.push_str(&json_escape(marker));
        }
        out.push_str("]\n    }");
    }
    if !items.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("]\n}\n");
    out
}
