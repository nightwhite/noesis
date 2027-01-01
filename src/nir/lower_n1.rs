//! Lowering pass from legacy `!N1` reflex capsules (`crate::ir::Module`) into
//! canonical typed SSA/CFG `NIR` (`NirModule`).
//!
//! Preserves 100% behavioral & numerical fidelity:
//! - Lazy `?` (`Expr::Select`) lowers to explicit CFG `CondBranch` diamond blocks.
//! - Bounded `G` (`Expr::Generate`) lowers to explicit CFG counted loops with
//!   `SeqBufNew` / `SeqBufPush` / `SeqBufFinish` and `NirLoopKind::ReflexGenerate`.
//! - Inline `@Q8` [`ReflexCell`] tables transfer losslessly into `NirModule::cells`.

use crate::ir::{BinaryOp, Expr, Module, UnaryOp};
use crate::nir::ir::{
    BlockId, NirBinOp, NirBlock, NirConst, NirDialect, NirFunction, NirInst, NirLoopHint,
    NirLoopKind, NirModule, NirOperand, NirParam, NirSlot, NirTerminator, NirType, NirUnaryOp,
    SlotId, ValueId,
};
use crate::sys::ast::{CmpOp, ScalarType};

/// Name of the canonical entry function generated when lowering a `!N1` reflex capsule.
pub const REFLEX_ENTRY_FN: &str = "reflex_entry";

/// Lowers a parsed `!N1` [`Module`] capsule into a unified, validated [`NirModule`].
pub fn lower_n1_module(module: &Module) -> Result<NirModule, String> {
    let mut b = N1Builder::new(module.in_arity);
    b.lower_module(module)?;
    let func = b.finish();

    let nir = NirModule {
        dialect: NirDialect::ReflexN1,
        schemas: Vec::new(),
        cells: module.cells.clone(),
        extern_fns: Vec::new(),
        functions: vec![func],
        entry: Some(0),
    };
    nir.validate()?;
    Ok(nir)
}

struct N1Builder {
    params: Vec<NirParam>,
    value_types: Vec<NirType>,
    slots: Vec<NirSlot>,
    blocks: Vec<NirBlock>,
    loop_hints: Vec<NirLoopHint>,
    current_bb: BlockId,
    /// Maps `!N1` SSA registers (`r0 .. rK`) to their lowered NIR operand and static type.
    regs: Vec<(NirOperand, NirType)>,
    /// Active `Generate` loop induction variables (`i0`, `i1`, ...) as `f64` SSA values.
    loop_vars: Vec<ValueId>,
    ret_type: NirType,
}

impl N1Builder {
    fn new(in_arity: u16) -> Self {
        let mut params = Vec::with_capacity(usize::from(in_arity));
        let mut value_types = Vec::with_capacity(usize::from(in_arity));
        let mut regs = Vec::with_capacity(usize::from(in_arity));

        for idx in 0..in_arity {
            let vid = ValueId(u32::from(idx));
            let ty = NirType::Scalar(ScalarType::F64);
            params.push(NirParam {
                value: vid,
                ty: ty.clone(),
            });
            value_types.push(ty.clone());
            regs.push((NirOperand::Value(vid), ty));
        }

        let entry_bb = NirBlock {
            id: BlockId(0),
            insts: Vec::new(),
            terminator: NirTerminator::Unreachable,
        };

        Self {
            params,
            value_types,
            slots: Vec::new(),
            blocks: vec![entry_bb],
            loop_hints: Vec::new(),
            current_bb: BlockId(0),
            regs,
            loop_vars: Vec::new(),
            ret_type: NirType::Scalar(ScalarType::F64),
        }
    }

    fn alloc_value(&mut self, ty: NirType) -> ValueId {
        let id = ValueId(self.value_types.len() as u32);
        self.value_types.push(ty);
        id
    }

    fn alloc_slot(&mut self, ty: NirType) -> SlotId {
        let id = SlotId(self.slots.len() as u32);
        self.slots.push(NirSlot { id, ty });
        id
    }

    fn alloc_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(NirBlock {
            id,
            insts: Vec::new(),
            terminator: NirTerminator::Unreachable,
        });
        id
    }

    fn emit(&mut self, inst: NirInst) {
        self.blocks[self.current_bb.0 as usize].insts.push(inst);
    }

    fn terminate(&mut self, term: NirTerminator) {
        self.blocks[self.current_bb.0 as usize].terminator = term;
    }

    fn lower_module(&mut self, module: &Module) -> Result<(), String> {
        for expr in &module.bindings {
            let (op, ty) = self.lower_expr(expr)?;
            self.regs.push((op, ty));
        }
        let (out_op, out_ty) = self.lower_expr(&module.output)?;
        self.ret_type = out_ty;
        self.terminate(NirTerminator::Return(Some(out_op)));
        Ok(())
    }

    fn lower_expr(&mut self, expr: &Expr) -> Result<(NirOperand, NirType), String> {
        match expr {
            Expr::Const(v) => Ok((
                NirOperand::Const(NirConst::F64(*v)),
                NirType::Scalar(ScalarType::F64),
            )),
            Expr::Reg(r) => self
                .regs
                .get(usize::from(*r))
                .cloned()
                .ok_or_else(|| format!("!N1 lowering error: register r{r} out of bounds")),
            Expr::LoopVar(d) => {
                let vid = *self.loop_vars.get(usize::from(*d)).ok_or_else(|| {
                    format!("!N1 lowering error: loop variable i{d} outside loop scope")
                })?;
                Ok((NirOperand::Value(vid), NirType::Scalar(ScalarType::F64)))
            }
            Expr::Unary(op, arg) => {
                let (src, arg_ty) = self.lower_expr(arg)?;
                let (nir_op, out_ty) = match op {
                    UnaryOp::Neg => (NirUnaryOp::Neg, arg_ty),
                    UnaryOp::Abs => (NirUnaryOp::Abs, arg_ty),
                    UnaryOp::Sqrt => (NirUnaryOp::Sqrt, arg_ty),
                    UnaryOp::Tanh => (NirUnaryOp::Tanh, arg_ty),
                    UnaryOp::Sin => (NirUnaryOp::Sin, arg_ty),
                    UnaryOp::Cos => (NirUnaryOp::Cos, arg_ty),
                    UnaryOp::Exp => (NirUnaryOp::Exp, arg_ty),
                    UnaryOp::Floor => (NirUnaryOp::Floor, arg_ty),
                    UnaryOp::ArgMax => (NirUnaryOp::ArgMax, NirType::Scalar(ScalarType::F64)),
                    UnaryOp::Sum => (NirUnaryOp::Sum, NirType::Scalar(ScalarType::F64)),
                };
                let dst = self.alloc_value(out_ty.clone());
                self.emit(NirInst::UnaryOp {
                    dst,
                    op: nir_op,
                    src,
                });
                Ok((NirOperand::Value(dst), out_ty))
            }
            Expr::Binary(op, lhs, rhs) => {
                let (a, a_ty) = self.lower_expr(lhs)?;
                let (b, b_ty) = self.lower_expr(rhs)?;
                let (nir_op, out_ty) = match op {
                    BinaryOp::Add => (NirBinOp::Add, broadcast_type(&a_ty, &b_ty)),
                    BinaryOp::Sub => (NirBinOp::Sub, broadcast_type(&a_ty, &b_ty)),
                    BinaryOp::Mul => (NirBinOp::Mul, broadcast_type(&a_ty, &b_ty)),
                    BinaryOp::Div => (NirBinOp::Div, broadcast_type(&a_ty, &b_ty)),
                    BinaryOp::Mod => (NirBinOp::EuclidMod, broadcast_type(&a_ty, &b_ty)),
                    BinaryOp::Pow => (NirBinOp::Pow, broadcast_type(&a_ty, &b_ty)),
                    BinaryOp::Atan2 => (NirBinOp::Atan2, broadcast_type(&a_ty, &b_ty)),
                    BinaryOp::Gt => (NirBinOp::GtFloat, broadcast_type(&a_ty, &b_ty)),
                    BinaryOp::Lt => (NirBinOp::LtFloat, broadcast_type(&a_ty, &b_ty)),
                    BinaryOp::Dot => (NirBinOp::Dot, NirType::Scalar(ScalarType::F64)),
                    BinaryOp::Index => (NirBinOp::VecIndex, NirType::Scalar(ScalarType::F64)),
                };
                let dst = self.alloc_value(out_ty.clone());
                self.emit(NirInst::BinOp {
                    dst,
                    op: nir_op,
                    lhs: a,
                    rhs: b,
                });
                Ok((NirOperand::Value(dst), out_ty))
            }
            Expr::Clamp(x, lo, hi) => {
                let (xv, _) = self.lower_expr(x)?;
                let (lov, _) = self.lower_expr(lo)?;
                let (hiv, _) = self.lower_expr(hi)?;
                let out_ty = NirType::Scalar(ScalarType::F64);
                let dst = self.alloc_value(out_ty.clone());
                self.emit(NirInst::Clamp {
                    dst,
                    x: xv,
                    lo: lov,
                    hi: hiv,
                });
                Ok((NirOperand::Value(dst), out_ty))
            }
            Expr::Select(cond, then_expr, else_expr) => {
                // Lazy CFG lowering matching NoesisVm::eval_expr (`cond > 0.0`)
                let (cond_op, _) = self.lower_expr(cond)?;
                let cond_bool = self.alloc_value(NirType::Scalar(ScalarType::Bool));
                self.emit(NirInst::Cmp {
                    dst: cond_bool,
                    op: CmpOp::Gt,
                    lhs: cond_op,
                    rhs: NirOperand::Const(NirConst::F64(0.0)),
                });

                let merge_slot = self.alloc_slot(NirType::ReflexDyn);
                let then_bb = self.alloc_block();
                let else_bb = self.alloc_block();
                let merge_bb = self.alloc_block();

                self.terminate(NirTerminator::CondBranch {
                    cond: NirOperand::Value(cond_bool),
                    then_bb,
                    else_bb,
                });

                self.current_bb = then_bb;
                let (t_op, t_ty) = self.lower_expr(then_expr)?;
                self.emit(NirInst::SlotStore {
                    slot: merge_slot,
                    value: t_op,
                });
                self.terminate(NirTerminator::Jump(merge_bb));

                self.current_bb = else_bb;
                let (f_op, f_ty) = self.lower_expr(else_expr)?;
                self.emit(NirInst::SlotStore {
                    slot: merge_slot,
                    value: f_op,
                });
                self.terminate(NirTerminator::Jump(merge_bb));

                let merged_ty = unify_branch_types(&t_ty, &f_ty);
                self.slots[merge_slot.0 as usize].ty = merged_ty.clone();

                self.current_bb = merge_bb;
                let dst = self.alloc_value(merged_ty.clone());
                self.emit(NirInst::SlotLoad {
                    dst,
                    slot: merge_slot,
                });
                Ok((NirOperand::Value(dst), merged_ty))
            }
            Expr::Lookup { cell_id, index } => {
                let (idx_op, _) = self.lower_expr(index)?;
                let out_ty = NirType::ReflexVec;
                let dst = self.alloc_value(out_ty.clone());
                self.emit(NirInst::CellLookup {
                    dst,
                    cell_id: *cell_id,
                    row_index: idx_op,
                });
                Ok((NirOperand::Value(dst), out_ty))
            }
            Expr::MatVec { cell_id, vector } => {
                let (vec_op, _) = self.lower_expr(vector)?;
                let out_ty = NirType::ReflexVec;
                let dst = self.alloc_value(out_ty.clone());
                self.emit(NirInst::CellMatVec {
                    dst,
                    cell_id: *cell_id,
                    vector: vec_op,
                });
                Ok((NirOperand::Value(dst), out_ty))
            }
            Expr::VecPack(items) => {
                let mut ops = Vec::with_capacity(items.len());
                for item in items {
                    let (op, _) = self.lower_expr(item)?;
                    ops.push(op);
                }
                let out_ty = NirType::ReflexVec;
                let dst = self.alloc_value(out_ty.clone());
                self.emit(NirInst::VecPack { dst, items: ops });
                Ok((NirOperand::Value(dst), out_ty))
            }
            Expr::Generate { count, body } => {
                let buf_slot = self.alloc_slot(NirType::ReflexBuf);
                let iv_slot = self.alloc_slot(NirType::Scalar(ScalarType::Usize));

                self.emit(NirInst::SeqBufNew {
                    slot: buf_slot,
                    capacity: *count,
                });
                self.emit(NirInst::SlotStore {
                    slot: iv_slot,
                    value: NirOperand::Const(NirConst::Usize(0)),
                });

                let header_bb = self.alloc_block();
                let body_bb = self.alloc_block();
                let exit_bb = self.alloc_block();
                self.terminate(NirTerminator::Jump(header_bb));

                // Loop header: check `iv < count`
                self.current_bb = header_bb;
                let iv_val = self.alloc_value(NirType::Scalar(ScalarType::Usize));
                self.emit(NirInst::SlotLoad {
                    dst: iv_val,
                    slot: iv_slot,
                });
                let cond_val = self.alloc_value(NirType::Scalar(ScalarType::Bool));
                self.emit(NirInst::Cmp {
                    dst: cond_val,
                    op: CmpOp::Lt,
                    lhs: NirOperand::Value(iv_val),
                    rhs: NirOperand::Const(NirConst::Usize(u64::from(*count))),
                });
                self.terminate(NirTerminator::CondBranch {
                    cond: NirOperand::Value(cond_val),
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                // Loop body: bind `i<depth> = cast f64 iv`, evaluate body, push, step
                self.current_bb = body_bb;
                let iv_f64 = self.alloc_value(NirType::Scalar(ScalarType::F64));
                self.emit(NirInst::Cast {
                    dst: iv_f64,
                    src: NirOperand::Value(iv_val),
                });
                self.loop_vars.push(iv_f64);
                let (elem_op, elem_ty) = self.lower_expr(body)?;
                self.loop_vars.pop();

                self.emit(NirInst::SeqBufPush {
                    slot: buf_slot,
                    elem: elem_op,
                });
                let iv_next = self.alloc_value(NirType::Scalar(ScalarType::Usize));
                self.emit(NirInst::BinOp {
                    dst: iv_next,
                    op: NirBinOp::Add,
                    lhs: NirOperand::Value(iv_val),
                    rhs: NirOperand::Const(NirConst::Usize(1)),
                });
                self.emit(NirInst::SlotStore {
                    slot: iv_slot,
                    value: NirOperand::Value(iv_next),
                });
                let latch_bb = self.current_bb;
                self.terminate(NirTerminator::Jump(header_bb));

                self.loop_hints.push(NirLoopHint {
                    header: header_bb,
                    latch: latch_bb,
                    exit: exit_bb,
                    kind: NirLoopKind::ReflexGenerate { count: *count },
                });

                // Loop exit: materialize Vec or Seq
                self.current_bb = exit_bb;
                let out_ty = match elem_ty {
                    NirType::Scalar(ScalarType::F64) => NirType::ReflexVec,
                    NirType::ReflexVec => NirType::ReflexSeq,
                    _ => NirType::ReflexDyn,
                };
                let dst = self.alloc_value(out_ty.clone());
                self.emit(NirInst::SeqBufFinish {
                    dst,
                    slot: buf_slot,
                });
                Ok((NirOperand::Value(dst), out_ty))
            }
        }
    }

    fn finish(self) -> NirFunction {
        NirFunction {
            name: REFLEX_ENTRY_FN.to_string(),
            params: self.params,
            ret_type: self.ret_type,
            total_arith: true,
            value_types: self.value_types,
            slots: self.slots,
            blocks: self.blocks,
            loop_hints: self.loop_hints,
        }
    }
}

fn broadcast_type(a: &NirType, b: &NirType) -> NirType {
    match (a, b) {
        (NirType::ReflexVec, _) | (_, NirType::ReflexVec) => NirType::ReflexVec,
        (NirType::ReflexDyn, _) | (_, NirType::ReflexDyn) => NirType::ReflexDyn,
        _ => NirType::Scalar(ScalarType::F64),
    }
}

fn unify_branch_types(a: &NirType, b: &NirType) -> NirType {
    if a == b {
        a.clone()
    } else {
        NirType::ReflexDyn
    }
}
