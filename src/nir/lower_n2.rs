//! Lowering pass from `!N2` general systems AST (`crate::sys::ast::SysModule`)
//! into canonical typed SSA/CFG `NIR` (`NirModule`).
//!
//! Lowers every `!N2` construct without data loss:
//! - Structured control flow (`for_range`, `par_for`, `while_lt`, `if_cond`/`else_br`,
//!   `break_loop`, `continue_loop`, `reduce_*`, `try_ret`) into explicit CFG basic blocks.
//! - Mutable `var`/`set` bindings into typed stack slots (`SlotLoad`/`SlotStore`), while
//!   immutable `let`, capability projections (`col_ro`, `col_mut`, `arena_alloc`, `split_mut`),
//!   and loop induction variables remain pure strict-SSA `ValueId`s.
//! - Schemas (`NirSchema`), inline `@Q8` `ReflexCell` tables, and `NirLoopHint` vectorization
//!   annotations are preserved losslessly.

use std::collections::HashMap;

use crate::nir::ir::{
    BlockId, NirBinOp, NirBlock, NirConst, NirDialect, NirExternFn, NirFunction, NirInst,
    NirLoopHint, NirLoopKind, NirModule, NirOperand, NirParam, NirSchema, NirSchemaField, NirSlot,
    NirTerminator, NirType, NirUnaryOp, SlotId, ValueId,
};
use crate::sys::ast::{
    f32_to_bf16_bits, f32_to_f16_bits, BinAluOp, CmpOp, Function, Operand, ReduceKind, Rhs,
    ScalarType, Stmt, SysModule, SysType, UnaryAluOp,
};

/// Lowers a parsed `!N2` [`SysModule`] into a unified, validated [`NirModule`].
pub fn lower_n2_module(module: &SysModule) -> Result<NirModule, String> {
    let schemas: Vec<NirSchema> = module
        .schemas
        .iter()
        .map(|s| NirSchema {
            name: s.name.clone(),
            align: s.align,
            fields: s
                .fields
                .iter()
                .map(|f| NirSchemaField {
                    name: f.name.clone(),
                    ty: f.ty,
                })
                .collect(),
        })
        .collect();

    let extern_fns: Vec<NirExternFn> = module
        .extern_fns
        .iter()
        .map(|e| NirExternFn {
            name: e.name.clone(),
            params: e.params.iter().map(lower_sys_type).collect(),
            ret_type: match e.ret_ty {
                Some(s) => NirType::Scalar(s),
                None => NirType::Void,
            },
        })
        .collect();

    let mut fn_sigs: HashMap<&str, (Vec<SysType>, SysType)> =
        HashMap::with_capacity(module.functions.len() + module.extern_fns.len());
    for f in &module.functions {
        fn_sigs.insert(
            f.name.as_str(),
            (
                f.params.iter().map(|p| p.ty.clone()).collect(),
                f.ret_type.clone(),
            ),
        );
    }
    for e in &module.extern_fns {
        fn_sigs.insert(
            e.name.as_str(),
            (
                e.params.clone(),
                match e.ret_ty {
                    Some(s) => SysType::Scalar(s),
                    None => SysType::Void,
                },
            ),
        );
    }

    let mut functions = Vec::with_capacity(module.functions.len());
    for func in &module.functions {
        let mut builder = N2FnBuilder::new(func, &fn_sigs);
        builder.lower_function(func)?;
        functions.push(builder.finish());
    }

    let entry = if functions.is_empty() { None } else { Some(0) };
    let nir = NirModule {
        dialect: NirDialect::SystemsN2,
        schemas,
        cells: module.cells.clone(),
        extern_fns,
        functions,
        entry,
    };
    nir.validate()?;
    Ok(nir)
}

pub(crate) fn lower_sys_type(ty: &SysType) -> NirType {
    match ty {
        SysType::Scalar(s) => NirType::Scalar(*s),
        SysType::Vec(elem, lanes) => NirType::Vec(*elem, *lanes),
        SysType::RoSlice(s) => NirType::RoSlice(*s),
        SysType::MutSlice(s) => NirType::MutSlice(*s),
        SysType::Own(s) => NirType::Own(*s),
        SysType::SoaRo(name) => NirType::SoaRo(name.clone()),
        SysType::SoaMut(name) => NirType::SoaMut(name.clone()),
        SysType::Res(ok, err) => NirType::Res(*ok, *err),
        SysType::Arena => NirType::Arena,
        SysType::Void => NirType::Void,
    }
}

fn lower_bin_alu(op: BinAluOp) -> NirBinOp {
    match op {
        BinAluOp::Add => NirBinOp::Add,
        BinAluOp::Sub => NirBinOp::Sub,
        BinAluOp::Mul => NirBinOp::Mul,
        BinAluOp::Div => NirBinOp::Div,
        BinAluOp::Rem => NirBinOp::Rem,
        BinAluOp::Min => NirBinOp::Min,
        BinAluOp::Max => NirBinOp::Max,
        BinAluOp::And => NirBinOp::And,
        BinAluOp::Or => NirBinOp::Or,
        BinAluOp::Xor => NirBinOp::Xor,
        BinAluOp::Shl => NirBinOp::Shl,
        BinAluOp::Shr => NirBinOp::Shr,
        BinAluOp::Atan2 => NirBinOp::Atan2,
        BinAluOp::Rotl => NirBinOp::Rotl,
        BinAluOp::Rotr => NirBinOp::Rotr,
        BinAluOp::AddSat => NirBinOp::AddSat,
        BinAluOp::SubSat => NirBinOp::SubSat,
        BinAluOp::MulHi => NirBinOp::MulHi,
    }
}

fn lower_unary_alu(op: UnaryAluOp) -> NirUnaryOp {
    match op {
        UnaryAluOp::Neg => NirUnaryOp::Neg,
        UnaryAluOp::Abs => NirUnaryOp::Abs,
        UnaryAluOp::Not => NirUnaryOp::Not,
        UnaryAluOp::Sqrt => NirUnaryOp::Sqrt,
        UnaryAluOp::Sin => NirUnaryOp::Sin,
        UnaryAluOp::Cos => NirUnaryOp::Cos,
        UnaryAluOp::Tanh => NirUnaryOp::Tanh,
        UnaryAluOp::Exp => NirUnaryOp::Exp,
        UnaryAluOp::Floor => NirUnaryOp::Floor,
        UnaryAluOp::Popcnt => NirUnaryOp::Popcnt,
        UnaryAluOp::Clz => NirUnaryOp::Clz,
        UnaryAluOp::Ctz => NirUnaryOp::Ctz,
        UnaryAluOp::Bswap => NirUnaryOp::Bswap,
        UnaryAluOp::Bitrev => NirUnaryOp::Bitrev,
    }
}

fn reduce_kind_to_binop(kind: ReduceKind) -> NirBinOp {
    match kind {
        ReduceKind::Add => NirBinOp::Add,
        ReduceKind::Max => NirBinOp::Max,
        ReduceKind::Min => NirBinOp::Min,
        ReduceKind::Xor => NirBinOp::Xor,
    }
}

#[derive(Debug, Clone)]
enum RegBinding {
    Value(ValueId, NirType),
    Slot(SlotId, NirType),
}

impl RegBinding {
    fn ty(&self) -> &NirType {
        match self {
            Self::Value(_, ty) | Self::Slot(_, ty) => ty,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct LoopTargets {
    continue_bb: BlockId,
    break_bb: BlockId,
}

struct N2FnBuilder<'a> {
    name: String,
    params: Vec<NirParam>,
    ret_type: NirType,
    value_types: Vec<NirType>,
    slots: Vec<NirSlot>,
    blocks: Vec<NirBlock>,
    loop_hints: Vec<NirLoopHint>,
    current_bb: BlockId,
    terminated: bool,
    bindings: HashMap<u32, RegBinding>,
    loop_stack: Vec<LoopTargets>,
    fn_sigs: &'a HashMap<&'a str, (Vec<SysType>, SysType)>,
}

impl<'a> N2FnBuilder<'a> {
    fn new(func: &Function, fn_sigs: &'a HashMap<&'a str, (Vec<SysType>, SysType)>) -> Self {
        let mut params = Vec::with_capacity(func.params.len());
        let mut value_types = Vec::with_capacity(func.params.len());
        let mut bindings = HashMap::with_capacity(func.params.len() * 2);

        for (idx, p) in func.params.iter().enumerate() {
            let vid = ValueId(idx as u32);
            let ty = lower_sys_type(&p.ty);
            params.push(NirParam {
                value: vid,
                ty: ty.clone(),
            });
            value_types.push(ty.clone());
            bindings.insert(p.reg, RegBinding::Value(vid, ty));
        }

        let entry_bb = NirBlock {
            id: BlockId(0),
            insts: Vec::new(),
            terminator: NirTerminator::Unreachable,
        };

        Self {
            name: func.name.clone(),
            params,
            ret_type: lower_sys_type(&func.ret_type),
            value_types,
            slots: Vec::new(),
            blocks: vec![entry_bb],
            loop_hints: Vec::new(),
            current_bb: BlockId(0),
            terminated: false,
            bindings,
            loop_stack: Vec::new(),
            fn_sigs,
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
        self.terminated = true;
    }

    fn terminate_block(&mut self, bb: BlockId, term: NirTerminator) {
        self.blocks[bb.0 as usize].terminator = term;
    }

    fn resolve_reg_value(&mut self, reg: u32) -> Result<(ValueId, NirType), String> {
        let binding = self.bindings.get(&reg).cloned().ok_or_else(|| {
            format!(
                "!N2 lowering error in `{}`: undefined register %{reg}",
                self.name
            )
        })?;
        match binding {
            RegBinding::Value(vid, ty) => Ok((vid, ty)),
            RegBinding::Slot(sid, ty) => {
                let dst = self.alloc_value(ty.clone());
                self.emit(NirInst::SlotLoad { dst, slot: sid });
                Ok((dst, ty))
            }
        }
    }

    fn lower_scalar_const(&self, op: &Operand, ty: ScalarType) -> Result<NirConst, String> {
        match op {
            Operand::BoolLit(b) => Ok(NirConst::Bool(*b)),
            Operand::IntLit(v) => Ok(match ty {
                ScalarType::I8 => NirConst::I8(*v as i8),
                ScalarType::I16 => NirConst::I16(*v as i16),
                ScalarType::I32 => NirConst::I32(*v as i32),
                ScalarType::I64 => NirConst::I64(*v as i64),
                ScalarType::I128 => NirConst::I128(*v),
                ScalarType::U8 => NirConst::U8(*v as u8),
                ScalarType::U16 => NirConst::U16(*v as u16),
                ScalarType::U32 => NirConst::U32(*v as u32),
                ScalarType::U64 => NirConst::U64(*v as u64),
                ScalarType::U128 => NirConst::U128(*v as u128),
                ScalarType::Usize => NirConst::Usize(*v as u64),
                ScalarType::F16 => NirConst::F16(f32_to_f16_bits(*v as f32)),
                ScalarType::BF16 => NirConst::BF16(f32_to_bf16_bits(*v as f32)),
                ScalarType::F32 => NirConst::F32(*v as f32),
                ScalarType::F64 => NirConst::F64(*v as f64),
                ScalarType::Bool => NirConst::Bool(*v != 0),
            }),
            Operand::UIntLit(uv) => Ok(match ty {
                ScalarType::U128 => NirConst::U128(*uv),
                _ => {
                    return Err(format!(
                        "!N2 lowering error in `{}`: u128 literal used as `{}`",
                        self.name,
                        ty.name()
                    ));
                }
            }),
            Operand::FloatLit(fv) => Ok(match ty {
                ScalarType::F16 => NirConst::F16(f32_to_f16_bits(*fv as f32)),
                ScalarType::BF16 => NirConst::BF16(f32_to_bf16_bits(*fv as f32)),
                ScalarType::F32 => NirConst::F32(*fv as f32),
                ScalarType::F64 => NirConst::F64(*fv),
                _ => {
                    return Err(format!(
                        "!N2 lowering error in `{}`: float literal used as `{}`",
                        self.name,
                        ty.name()
                    ));
                }
            }),
            Operand::Reg(_) => unreachable!("handled by lower_operand"),
        }
    }

    fn lower_operand_scalar(
        &mut self,
        op: &Operand,
        expected: ScalarType,
    ) -> Result<NirOperand, String> {
        match op {
            Operand::Reg(r) => {
                let (vid, _) = self.resolve_reg_value(*r)?;
                Ok(NirOperand::Value(vid))
            }
            _ => Ok(NirOperand::Const(self.lower_scalar_const(op, expected)?)),
        }
    }

    fn lower_operand_typed(
        &mut self,
        op: &Operand,
        expected: &NirType,
    ) -> Result<NirOperand, String> {
        match (op, expected) {
            (Operand::Reg(r), _) => {
                let (vid, _) = self.resolve_reg_value(*r)?;
                Ok(NirOperand::Value(vid))
            }
            (_, NirType::Scalar(s)) => Ok(NirOperand::Const(self.lower_scalar_const(op, *s)?)),
            _ => Err(format!(
                "!N2 lowering error in `{}`: literal operand incompatible with `{}`",
                self.name,
                expected.display_name()
            )),
        }
    }

    fn infer_scalar_pair(&self, a: &Operand, b: &Operand, default_int: ScalarType) -> ScalarType {
        for op in [a, b] {
            if let Operand::Reg(r) = op {
                if let Some(binding) = self.bindings.get(r) {
                    if let NirType::Scalar(s) = binding.ty() {
                        return *s;
                    }
                }
            }
        }
        match (a, b) {
            (Operand::FloatLit(_), _) | (_, Operand::FloatLit(_)) => ScalarType::F64,
            (Operand::BoolLit(_), _) | (_, Operand::BoolLit(_)) => ScalarType::Bool,
            (Operand::UIntLit(_), _) | (_, Operand::UIntLit(_)) => ScalarType::U128,
            (Operand::IntLit(v), _) | (_, Operand::IntLit(v))
                if *v > i128::from(u64::MAX) || *v < i128::from(i64::MIN) =>
            {
                ScalarType::I128
            }
            (Operand::IntLit(v), _) | (_, Operand::IntLit(v)) if *v > i128::from(i64::MAX) => {
                ScalarType::U64
            }
            _ => default_int,
        }
    }

    fn infer_single_scalar(&self, op: &Operand) -> ScalarType {
        match op {
            Operand::Reg(r) => match self.bindings.get(r).map(RegBinding::ty) {
                Some(NirType::Scalar(s)) => *s,
                _ => ScalarType::Usize,
            },
            Operand::BoolLit(_) => ScalarType::Bool,
            Operand::FloatLit(_) => ScalarType::F64,
            Operand::UIntLit(_) => ScalarType::U128,
            Operand::IntLit(v) => {
                if *v > i128::from(u64::MAX) || *v < i128::from(i64::MIN) {
                    ScalarType::I128
                } else if *v > i128::from(i64::MAX) {
                    ScalarType::U64
                } else {
                    ScalarType::I64
                }
            }
        }
    }

    fn lower_function(&mut self, func: &Function) -> Result<(), String> {
        self.lower_stmts(&func.body)?;
        if !self.terminated {
            if self.ret_type == NirType::Void {
                self.terminate(NirTerminator::Return(None));
            } else {
                self.terminate(NirTerminator::Unreachable);
            }
        }
        Ok(())
    }

    fn lower_stmts(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        for stmt in stmts {
            if self.terminated {
                break;
            }
            self.lower_stmt(stmt)?;
        }
        Ok(())
    }

    fn lower_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Requires(clause) => {
                self.emit(NirInst::Requires(clause.clone()));
            }
            Stmt::Ensures(clause) => {
                self.emit(NirInst::Ensures(clause.clone()));
            }
            Stmt::GuardLe { lhs, rhs } => {
                let a = self.lower_operand_scalar(lhs, ScalarType::Usize)?;
                let b = self.lower_operand_scalar(rhs, ScalarType::Usize)?;
                self.emit(NirInst::GuardLe { lhs: a, rhs: b });
            }
            Stmt::GuardPow2 { op } => {
                let v = self.lower_operand_scalar(op, ScalarType::Usize)?;
                self.emit(NirInst::GuardPow2 { op: v });
            }
            Stmt::ArenaAlloc {
                dst_reg,
                elem_ty,
                arena_reg,
                count,
                align,
            } => {
                let (arena_vid, _) = self.resolve_reg_value(*arena_reg)?;
                let cnt = self.lower_operand_scalar(count, ScalarType::Usize)?;
                let dst_ty = NirType::MutSlice(*elem_ty);
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::ArenaAlloc {
                    dst,
                    arena: arena_vid,
                    count: cnt,
                    align: *align,
                });
                self.bindings
                    .insert(*dst_reg, RegBinding::Value(dst, dst_ty));
            }
            Stmt::OwnAlloc {
                dst_reg,
                elem_ty,
                count,
                align,
            } => {
                let cnt = self.lower_operand_scalar(count, ScalarType::Usize)?;
                let dst_ty = NirType::Own(*elem_ty);
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::OwnAlloc {
                    dst,
                    count: cnt,
                    align: *align,
                });
                self.bindings
                    .insert(*dst_reg, RegBinding::Value(dst, dst_ty));
            }
            Stmt::OwnRo {
                dst_reg,
                elem_ty,
                owner_reg,
            } => {
                let (owner, _) = self.resolve_reg_value(*owner_reg)?;
                let dst_ty = NirType::RoSlice(*elem_ty);
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::OwnRo { dst, owner });
                self.bindings
                    .insert(*dst_reg, RegBinding::Value(dst, dst_ty));
            }
            Stmt::OwnMut {
                dst_reg,
                elem_ty,
                owner_reg,
            } => {
                let (owner, _) = self.resolve_reg_value(*owner_reg)?;
                let dst_ty = NirType::MutSlice(*elem_ty);
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::OwnMut { dst, owner });
                self.bindings
                    .insert(*dst_reg, RegBinding::Value(dst, dst_ty));
            }
            Stmt::OwnMove {
                dst_reg,
                elem_ty,
                src_reg,
            } => {
                let (src, _) = self.resolve_reg_value(*src_reg)?;
                let dst_ty = NirType::Own(*elem_ty);
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::OwnMove { dst, src });
                self.bindings
                    .insert(*dst_reg, RegBinding::Value(dst, dst_ty));
            }
            Stmt::OwnFree { owner_reg } => {
                let (owner, _) = self.resolve_reg_value(*owner_reg)?;
                self.emit(NirInst::OwnFree { owner });
            }
            Stmt::SplitMut {
                src_reg,
                mid,
                left_reg,
                right_reg,
            } => {
                let (src_vid, src_ty) = self.resolve_reg_value(*src_reg)?;
                let elem_ty = src_ty.slice_elem().ok_or_else(|| {
                    format!(
                        "!N2 lowering error in `{}`: split_mut on non-slice %{src_reg}",
                        self.name
                    )
                })?;
                let mid_op = self.lower_operand_scalar(mid, ScalarType::Usize)?;
                let slice_ty = NirType::MutSlice(elem_ty);
                let left = self.alloc_value(slice_ty.clone());
                let right = self.alloc_value(slice_ty.clone());
                self.emit(NirInst::SplitMut {
                    src: src_vid,
                    mid: mid_op,
                    left,
                    right,
                });
                self.bindings
                    .insert(*left_reg, RegBinding::Value(left, slice_ty.clone()));
                self.bindings
                    .insert(*right_reg, RegBinding::Value(right, slice_ty));
            }
            Stmt::ColRo {
                dst_reg,
                elem_ty,
                table_reg,
                field,
            } => {
                let (tbl_vid, _) = self.resolve_reg_value(*table_reg)?;
                let dst_ty = NirType::RoSlice(*elem_ty);
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::ColRo {
                    dst,
                    table: tbl_vid,
                    field: field.clone(),
                });
                self.bindings
                    .insert(*dst_reg, RegBinding::Value(dst, dst_ty));
            }
            Stmt::ColMut {
                dst_reg,
                elem_ty,
                table_reg,
                field,
            } => {
                let (tbl_vid, _) = self.resolve_reg_value(*table_reg)?;
                let dst_ty = NirType::MutSlice(*elem_ty);
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::ColMut {
                    dst,
                    table: tbl_vid,
                    field: field.clone(),
                });
                self.bindings
                    .insert(*dst_reg, RegBinding::Value(dst, dst_ty));
            }
            Stmt::TryRet {
                dst_reg,
                dst_ty,
                res_reg,
            } => {
                let NirType::Res(fn_ok, fn_err) = self.ret_type else {
                    return Err(format!(
                        "!N2 lowering error in `{}`: try_ret inside non-res function",
                        self.name
                    ));
                };
                let (res_vid, _) = self.resolve_reg_value(*res_reg)?;
                let is_ok = self.alloc_value(NirType::Scalar(ScalarType::Bool));
                self.emit(NirInst::ResIsOk {
                    dst: is_ok,
                    res: res_vid,
                });

                let ok_bb = self.alloc_block();
                let err_bb = self.alloc_block();
                self.terminate(NirTerminator::CondBranch {
                    cond: NirOperand::Value(is_ok),
                    then_bb: ok_bb,
                    else_bb: err_bb,
                });

                // Early error propagation path
                self.current_bb = err_bb;
                self.terminated = false;
                let err_val = self.alloc_value(NirType::Scalar(fn_err));
                self.emit(NirInst::ResUnwrapErr {
                    dst: err_val,
                    res: res_vid,
                });
                let ret_err = self.alloc_value(NirType::Res(fn_ok, fn_err));
                self.emit(NirInst::ResErr {
                    dst: ret_err,
                    error: NirOperand::Value(err_val),
                });
                self.terminate(NirTerminator::Return(Some(NirOperand::Value(ret_err))));

                // Happy path continuation
                self.current_bb = ok_bb;
                self.terminated = false;
                let ok_ty = NirType::Scalar(*dst_ty);
                let ok_val = self.alloc_value(ok_ty.clone());
                self.emit(NirInst::ResUnwrapOk {
                    dst: ok_val,
                    res: res_vid,
                });
                self.bindings
                    .insert(*dst_reg, RegBinding::Value(ok_val, ok_ty));
            }
            Stmt::CallVoid { callee, args } => {
                let (callee_params, _) = self.fn_sigs.get(callee.as_str()).ok_or_else(|| {
                    format!(
                        "!N2 lowering error in `{}`: call to undefined function `{callee}`",
                        self.name
                    )
                })?;
                if args.len() != callee_params.len() {
                    return Err(format!(
                        "!N2 lowering error in `{}`: call `{callee}` arity mismatch (got {}, expected {})",
                        self.name,
                        args.len(),
                        callee_params.len()
                    ));
                }
                let mut nir_args = Vec::with_capacity(args.len());
                for (arg, param_ty) in args.iter().zip(callee_params.iter()) {
                    let p_ty = lower_sys_type(param_ty);
                    nir_args.push(self.lower_operand_typed(arg, &p_ty)?);
                }
                self.emit(NirInst::Call {
                    dst: None,
                    callee: callee.clone(),
                    args: nir_args,
                });
            }
            Stmt::Let { reg, ty, rhs } => {
                let dst_ty = lower_sys_type(ty);
                self.lower_let(*reg, dst_ty, rhs)?;
            }
            Stmt::Var { reg, ty, init } => {
                let slot_ty = lower_sys_type(ty);
                let init_op = self.lower_operand_typed(init, &slot_ty)?;
                let sid = self.alloc_slot(slot_ty.clone());
                self.emit(NirInst::SlotStore {
                    slot: sid,
                    value: init_op,
                });
                self.bindings.insert(*reg, RegBinding::Slot(sid, slot_ty));
            }
            Stmt::Set { reg, value } => {
                let (sid, slot_ty) = match self.bindings.get(reg).cloned() {
                    Some(RegBinding::Slot(sid, ty)) => (sid, ty),
                    _ => {
                        return Err(format!(
                            "!N2 lowering error in `{}`: `set` on non-var register %{reg}",
                            self.name
                        ));
                    }
                };
                let val_op = self.lower_operand_typed(value, &slot_ty)?;
                self.emit(NirInst::SlotStore {
                    slot: sid,
                    value: val_op,
                });
            }
            Stmt::Store {
                slice_reg,
                index,
                value,
            } => {
                let (slice_vid, slice_ty) = self.resolve_reg_value(*slice_reg)?;
                let elem_ty = slice_ty.slice_elem().ok_or_else(|| {
                    format!(
                        "!N2 lowering error in `{}`: `st` on non-slice %{slice_reg}",
                        self.name
                    )
                })?;
                let idx_op = self.lower_operand_scalar(index, ScalarType::Usize)?;
                let val_op = self.lower_operand_scalar(value, elem_ty)?;
                self.emit(NirInst::SliceStore {
                    slice: slice_vid,
                    index: idx_op,
                    value: val_op,
                });
            }
            Stmt::VStore {
                slice_reg,
                index,
                value,
            } => {
                let (slice_vid, _) = self.resolve_reg_value(*slice_reg)?;
                let idx_op = self.lower_operand_scalar(index, ScalarType::Usize)?;
                let val_reg = value.as_reg().ok_or_else(|| {
                    format!(
                        "!N2 lowering error in `{}`: `v_store` value must be a SIMD register",
                        self.name
                    )
                })?;
                let (val_vid, _) = self.resolve_reg_value(val_reg)?;
                self.emit(NirInst::VStore {
                    slice: slice_vid,
                    index: idx_op,
                    value: NirOperand::Value(val_vid),
                });
            }
            Stmt::Prefetch { slice_reg, index } => {
                let (slice_vid, _) = self.resolve_reg_value(*slice_reg)?;
                let idx_op = self.lower_operand_scalar(index, ScalarType::Usize)?;
                self.emit(NirInst::Prefetch {
                    slice: slice_vid,
                    index: idx_op,
                });
            }
            Stmt::ForRange {
                idx_reg,
                start,
                end,
                parallel,
                body,
            } => {
                let start_op = self.lower_operand_scalar(start, ScalarType::Usize)?;
                // Evaluate loop upper bound once in preheader (matches `!N2` semantics)
                let end_op = self.lower_operand_scalar(end, ScalarType::Usize)?;
                let iv_slot = self.alloc_slot(NirType::Scalar(ScalarType::Usize));
                self.emit(NirInst::SlotStore {
                    slot: iv_slot,
                    value: start_op,
                });

                let header_bb = self.alloc_block();
                let body_bb = self.alloc_block();
                let step_bb = self.alloc_block();
                let exit_bb = self.alloc_block();

                self.terminate(NirTerminator::Jump(header_bb));

                // Header: load induction variable & check `iv < end`
                self.current_bb = header_bb;
                self.terminated = false;
                let iv_vid = self.alloc_value(NirType::Scalar(ScalarType::Usize));
                self.emit(NirInst::SlotLoad {
                    dst: iv_vid,
                    slot: iv_slot,
                });
                self.bindings.insert(
                    *idx_reg,
                    RegBinding::Value(iv_vid, NirType::Scalar(ScalarType::Usize)),
                );
                let cond_vid = self.alloc_value(NirType::Scalar(ScalarType::Bool));
                self.emit(NirInst::Cmp {
                    dst: cond_vid,
                    op: CmpOp::Lt,
                    lhs: NirOperand::Value(iv_vid),
                    rhs: end_op,
                });
                self.terminate(NirTerminator::CondBranch {
                    cond: NirOperand::Value(cond_vid),
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                // Body
                self.loop_stack.push(LoopTargets {
                    continue_bb: step_bb,
                    break_bb: exit_bb,
                });
                self.current_bb = body_bb;
                self.terminated = false;
                self.lower_stmts(body)?;
                if !self.terminated {
                    self.terminate(NirTerminator::Jump(step_bb));
                }
                self.loop_stack.pop();

                // Latch / step block: `iv = iv + 1` -> header
                self.current_bb = step_bb;
                self.terminated = false;
                let iv_cur = self.alloc_value(NirType::Scalar(ScalarType::Usize));
                self.emit(NirInst::SlotLoad {
                    dst: iv_cur,
                    slot: iv_slot,
                });
                let iv_next = self.alloc_value(NirType::Scalar(ScalarType::Usize));
                self.emit(NirInst::BinOp {
                    dst: iv_next,
                    op: NirBinOp::Add,
                    lhs: NirOperand::Value(iv_cur),
                    rhs: NirOperand::Const(NirConst::Usize(1)),
                });
                self.emit(NirInst::SlotStore {
                    slot: iv_slot,
                    value: NirOperand::Value(iv_next),
                });
                self.terminate(NirTerminator::Jump(header_bb));

                self.loop_hints.push(NirLoopHint {
                    header: header_bb,
                    latch: step_bb,
                    exit: exit_bb,
                    kind: NirLoopKind::ForRange {
                        parallel: *parallel,
                    },
                });

                // Exit continuation
                self.current_bb = exit_bb;
                self.terminated = false;
            }
            Stmt::WhileLt { lhs, rhs, body } => {
                let header_bb = self.alloc_block();
                let body_bb = self.alloc_block();
                let exit_bb = self.alloc_block();
                self.terminate(NirTerminator::Jump(header_bb));

                // Header re-reads mutable `var`s on every iteration
                self.current_bb = header_bb;
                self.terminated = false;
                let cmp_ty = self.infer_scalar_pair(lhs, rhs, ScalarType::Usize);
                let l_op = self.lower_operand_scalar(lhs, cmp_ty)?;
                let r_op = self.lower_operand_scalar(rhs, cmp_ty)?;
                let cond_vid = self.alloc_value(NirType::Scalar(ScalarType::Bool));
                self.emit(NirInst::Cmp {
                    dst: cond_vid,
                    op: CmpOp::Lt,
                    lhs: l_op,
                    rhs: r_op,
                });
                self.terminate(NirTerminator::CondBranch {
                    cond: NirOperand::Value(cond_vid),
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                self.loop_stack.push(LoopTargets {
                    continue_bb: header_bb,
                    break_bb: exit_bb,
                });
                self.current_bb = body_bb;
                self.terminated = false;
                self.lower_stmts(body)?;
                let latch_bb = self.current_bb;
                if !self.terminated {
                    self.terminate(NirTerminator::Jump(header_bb));
                }
                self.loop_stack.pop();

                self.loop_hints.push(NirLoopHint {
                    header: header_bb,
                    latch: latch_bb,
                    exit: exit_bb,
                    kind: NirLoopKind::WhileLt,
                });

                self.current_bb = exit_bb;
                self.terminated = false;
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_op = self.lower_operand_scalar(cond, ScalarType::Bool)?;
                if else_body.is_empty() {
                    let then_bb = self.alloc_block();
                    let merge_bb = self.alloc_block();
                    self.terminate(NirTerminator::CondBranch {
                        cond: cond_op,
                        then_bb,
                        else_bb: merge_bb,
                    });

                    self.current_bb = then_bb;
                    self.terminated = false;
                    self.lower_stmts(then_body)?;
                    if !self.terminated {
                        self.terminate(NirTerminator::Jump(merge_bb));
                    }

                    self.current_bb = merge_bb;
                    self.terminated = false;
                } else {
                    let then_bb = self.alloc_block();
                    let else_bb = self.alloc_block();
                    self.terminate(NirTerminator::CondBranch {
                        cond: cond_op,
                        then_bb,
                        else_bb,
                    });

                    self.current_bb = then_bb;
                    self.terminated = false;
                    self.lower_stmts(then_body)?;
                    let then_open = (!self.terminated).then_some(self.current_bb);

                    self.current_bb = else_bb;
                    self.terminated = false;
                    self.lower_stmts(else_body)?;
                    let else_open = (!self.terminated).then_some(self.current_bb);

                    match (then_open, else_open) {
                        (None, None) => {
                            self.terminated = true;
                        }
                        (t, e) => {
                            let merge_bb = self.alloc_block();
                            if let Some(tb) = t {
                                self.terminate_block(tb, NirTerminator::Jump(merge_bb));
                            }
                            if let Some(eb) = e {
                                self.terminate_block(eb, NirTerminator::Jump(merge_bb));
                            }
                            self.current_bb = merge_bb;
                            self.terminated = false;
                        }
                    }
                }
            }
            Stmt::Break => {
                let target = self
                    .loop_stack
                    .last()
                    .ok_or_else(|| {
                        format!(
                            "!N2 lowering error in `{}`: `break_loop` outside loop",
                            self.name
                        )
                    })?
                    .break_bb;
                self.terminate(NirTerminator::Jump(target));
            }
            Stmt::Continue => {
                let target = self
                    .loop_stack
                    .last()
                    .ok_or_else(|| {
                        format!(
                            "!N2 lowering error in `{}`: `continue_loop` outside loop",
                            self.name
                        )
                    })?
                    .continue_bb;
                self.terminate(NirTerminator::Jump(target));
            }
            Stmt::Return(None) => {
                self.terminate(NirTerminator::Return(None));
            }
            Stmt::Return(Some(op)) => {
                let expected = self.ret_type.clone();
                let val_op = self.lower_operand_typed(op, &expected)?;
                self.terminate(NirTerminator::Return(Some(val_op)));
            }
        }
        Ok(())
    }

    fn lower_let(&mut self, reg: u32, dst_ty: NirType, rhs: &Rhs) -> Result<(), String> {
        match rhs {
            Rhs::Const(op) => {
                let src = self.lower_operand_typed(op, &dst_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::Copy { dst, src });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Len(slice_reg) => {
                let (src, _) = self.resolve_reg_value(*slice_reg)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::Len { dst, src });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::MulChecked(a, b) => {
                let lhs = self.lower_operand_scalar(a, ScalarType::Usize)?;
                let rhs = self.lower_operand_scalar(b, ScalarType::Usize)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::MulChecked { dst, lhs, rhs });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::BinOp(op, a, b) => {
                let NirType::Scalar(s) = dst_ty else {
                    return Err(format!(
                        "!N2 lowering error in `{}`: binary op on non-scalar type",
                        self.name
                    ));
                };
                let lhs = self.lower_operand_scalar(a, s)?;
                let rhs = self.lower_operand_scalar(b, s)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::BinOp {
                    dst,
                    op: lower_bin_alu(*op),
                    lhs,
                    rhs,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Fma(a, b, c) => {
                let NirType::Scalar(s) = dst_ty else {
                    return Err(format!(
                        "!N2 lowering error in `{}`: fma on non-scalar type",
                        self.name
                    ));
                };
                let av = self.lower_operand_scalar(a, s)?;
                let bv = self.lower_operand_scalar(b, s)?;
                let cv = self.lower_operand_scalar(c, s)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::Fma {
                    dst,
                    a: av,
                    b: bv,
                    c: cv,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Clamp(x, lo, hi) => {
                let NirType::Scalar(s) = dst_ty else {
                    return Err(format!(
                        "!N2 lowering error in `{}`: clamp on non-scalar type",
                        self.name
                    ));
                };
                let xv = self.lower_operand_scalar(x, s)?;
                let lov = self.lower_operand_scalar(lo, s)?;
                let hiv = self.lower_operand_scalar(hi, s)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::Clamp {
                    dst,
                    x: xv,
                    lo: lov,
                    hi: hiv,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::UnaryOp(op, a) => {
                let NirType::Scalar(s) = dst_ty else {
                    return Err(format!(
                        "!N2 lowering error in `{}`: unary op on non-scalar type",
                        self.name
                    ));
                };
                let src = self.lower_operand_scalar(a, s)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::UnaryOp {
                    dst,
                    op: lower_unary_alu(*op),
                    src,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Cmp(op, a, b) => {
                let cmp_ty = self.infer_scalar_pair(a, b, ScalarType::I64);
                let lhs = self.lower_operand_scalar(a, cmp_ty)?;
                let rhs = self.lower_operand_scalar(b, cmp_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::Cmp {
                    dst,
                    op: *op,
                    lhs,
                    rhs,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Select(c, t, f) => {
                let cond = self.lower_operand_scalar(c, ScalarType::Bool)?;
                let on_true = self.lower_operand_typed(t, &dst_ty)?;
                let on_false = self.lower_operand_typed(f, &dst_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::Select {
                    dst,
                    cond,
                    on_true,
                    on_false,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Cast(_target, a) => {
                let src_ty = self.infer_single_scalar(a);
                let src = self.lower_operand_scalar(a, src_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::Cast { dst, src });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Load { slice_reg, index } => {
                let (slice, _) = self.resolve_reg_value(*slice_reg)?;
                let idx_op = self.lower_operand_scalar(index, ScalarType::Usize)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::SliceLoad {
                    dst,
                    slice,
                    index: idx_op,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::VSplat {
                elem_ty,
                lanes: _,
                value,
            } => {
                let val_op = self.lower_operand_scalar(value, *elem_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::VSplat { dst, value: val_op });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::VLoad { slice_reg, index } => {
                let (slice, _) = self.resolve_reg_value(*slice_reg)?;
                let idx_op = self.lower_operand_scalar(index, ScalarType::Usize)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::VLoad {
                    dst,
                    slice,
                    index: idx_op,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::VBinOp(op, a, b) => {
                let lhs = self.lower_operand_typed(a, &dst_ty)?;
                let rhs = self.lower_operand_typed(b, &dst_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::VBinOp {
                    dst,
                    op: *op,
                    lhs,
                    rhs,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::VFma(a, b, c) => {
                let av = self.lower_operand_typed(a, &dst_ty)?;
                let bv = self.lower_operand_typed(b, &dst_ty)?;
                let cv = self.lower_operand_typed(c, &dst_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::VFma {
                    dst,
                    a: av,
                    b: bv,
                    c: cv,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::VCmp(op, a, b) => {
                let (av, _) = self.resolve_reg_value(a.as_reg().ok_or_else(|| {
                    format!(
                        "!N2 lowering error in `{}`: `{}` lhs must be a SIMD register",
                        self.name,
                        op.name()
                    )
                })?)?;
                let (bv, _) = self.resolve_reg_value(b.as_reg().ok_or_else(|| {
                    format!(
                        "!N2 lowering error in `{}`: `{}` rhs must be a SIMD register",
                        self.name,
                        op.name()
                    )
                })?)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::VCmp {
                    dst,
                    op: *op,
                    lhs: NirOperand::Value(av),
                    rhs: NirOperand::Value(bv),
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::VSelect(mask, a, b) => {
                let (mv, _) = self.resolve_reg_value(mask.as_reg().ok_or_else(|| {
                    format!(
                        "!N2 lowering error in `{}`: `v_select` mask must be a SIMD register",
                        self.name
                    )
                })?)?;
                let on_true = self.lower_operand_typed(a, &dst_ty)?;
                let on_false = self.lower_operand_typed(b, &dst_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::VSelect {
                    dst,
                    mask: NirOperand::Value(mv),
                    on_true,
                    on_false,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::VReduce(op, vec_op) => {
                let (vv, _) = self.resolve_reg_value(vec_op.as_reg().ok_or_else(|| {
                    format!(
                        "!N2 lowering error in `{}`: `{}` operand must be a SIMD register",
                        self.name,
                        op.name()
                    )
                })?)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::VReduce {
                    dst,
                    op: *op,
                    vec: NirOperand::Value(vv),
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::VExtract { vec, lane } => {
                let (vv, _) = self.resolve_reg_value(vec.as_reg().ok_or_else(|| {
                    format!(
                        "!N2 lowering error in `{}`: `v_extract` operand must be a SIMD register",
                        self.name
                    )
                })?)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::VExtract {
                    dst,
                    vec: NirOperand::Value(vv),
                    lane: *lane,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::VShuffle { lhs, rhs, indices } => {
                let av = self.lower_operand_typed(lhs, &dst_ty)?;
                let bv = self.lower_operand_typed(rhs, &dst_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::VShuffle {
                    dst,
                    lhs: av,
                    rhs: bv,
                    indices: indices.clone(),
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Q8Load { cell_id, row, col } => {
                let r_op = self.lower_operand_scalar(row, ScalarType::Usize)?;
                let c_op = self.lower_operand_scalar(col, ScalarType::Usize)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::Q8Load {
                    dst,
                    cell_id: *cell_id,
                    row: r_op,
                    col: c_op,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Ok(val_op) => {
                let NirType::Res(ok_ty, _) = dst_ty else {
                    return Err(format!(
                        "!N2 lowering error in `{}`: `ok` on non-res type",
                        self.name
                    ));
                };
                let value = self.lower_operand_scalar(val_op, ok_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::ResOk { dst, value });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Err(err_op) => {
                let NirType::Res(_, err_ty) = dst_ty else {
                    return Err(format!(
                        "!N2 lowering error in `{}`: `err` on non-res type",
                        self.name
                    ));
                };
                let error = self.lower_operand_scalar(err_op, err_ty)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::ResErr { dst, error });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::IsOk(res_reg) => {
                let (res, _) = self.resolve_reg_value(*res_reg)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::ResIsOk { dst, res });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::UnwrapOk(res_reg) => {
                let (res, _) = self.resolve_reg_value(*res_reg)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::ResUnwrapOk { dst, res });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::UnwrapErr(res_reg) => {
                let (res, _) = self.resolve_reg_value(*res_reg)?;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::ResUnwrapErr { dst, res });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
            Rhs::Call { callee, args } => {
                let (callee_params, _) = self.fn_sigs.get(callee.as_str()).ok_or_else(|| {
                    format!(
                        "!N2 lowering error in `{}`: call to undefined function `{callee}`",
                        self.name
                    )
                })?;
                if args.len() != callee_params.len() {
                    return Err(format!(
                        "!N2 lowering error in `{}`: call `{callee}` arity mismatch (got {}, expected {})",
                        self.name,
                        args.len(),
                        callee_params.len()
                    ));
                }
                let mut nir_args = Vec::with_capacity(args.len());
                for (arg, param_ty) in args.iter().zip(callee_params.iter()) {
                    let p_ty = lower_sys_type(param_ty);
                    nir_args.push(self.lower_operand_typed(arg, &p_ty)?);
                }
                if dst_ty == NirType::Void {
                    self.emit(NirInst::Call {
                        dst: None,
                        callee: callee.clone(),
                        args: nir_args,
                    });
                } else {
                    let dst = self.alloc_value(dst_ty.clone());
                    self.emit(NirInst::Call {
                        dst: Some(dst),
                        callee: callee.clone(),
                        args: nir_args,
                    });
                    self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
                }
            }
            Rhs::Reduce {
                kind,
                acc_type,
                init,
                count,
                idx_reg,
                body,
                yield_op,
            } => {
                let init_op = self.lower_operand_scalar(init, *acc_type)?;
                let count_op = self.lower_operand_scalar(count, ScalarType::Usize)?;

                let acc_slot = self.alloc_slot(NirType::Scalar(*acc_type));
                let iv_slot = self.alloc_slot(NirType::Scalar(ScalarType::Usize));
                self.emit(NirInst::SlotStore {
                    slot: acc_slot,
                    value: init_op,
                });
                self.emit(NirInst::SlotStore {
                    slot: iv_slot,
                    value: NirOperand::Const(NirConst::Usize(0)),
                });

                let header_bb = self.alloc_block();
                let body_bb = self.alloc_block();
                let exit_bb = self.alloc_block();
                self.terminate(NirTerminator::Jump(header_bb));

                // Header: load induction var & check `iv < count`
                self.current_bb = header_bb;
                self.terminated = false;
                let iv_vid = self.alloc_value(NirType::Scalar(ScalarType::Usize));
                self.emit(NirInst::SlotLoad {
                    dst: iv_vid,
                    slot: iv_slot,
                });
                self.bindings.insert(
                    *idx_reg,
                    RegBinding::Value(iv_vid, NirType::Scalar(ScalarType::Usize)),
                );
                let cond_vid = self.alloc_value(NirType::Scalar(ScalarType::Bool));
                self.emit(NirInst::Cmp {
                    dst: cond_vid,
                    op: CmpOp::Lt,
                    lhs: NirOperand::Value(iv_vid),
                    rhs: count_op,
                });
                self.terminate(NirTerminator::CondBranch {
                    cond: NirOperand::Value(cond_vid),
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                // Body + associative reduction update
                self.current_bb = body_bb;
                self.terminated = false;
                self.lower_stmts(body)?;
                let yield_val = self.lower_operand_scalar(yield_op, *acc_type)?;
                let cur_acc = self.alloc_value(NirType::Scalar(*acc_type));
                self.emit(NirInst::SlotLoad {
                    dst: cur_acc,
                    slot: acc_slot,
                });
                let next_acc = self.alloc_value(NirType::Scalar(*acc_type));
                self.emit(NirInst::BinOp {
                    dst: next_acc,
                    op: reduce_kind_to_binop(*kind),
                    lhs: NirOperand::Value(cur_acc),
                    rhs: yield_val,
                });
                self.emit(NirInst::SlotStore {
                    slot: acc_slot,
                    value: NirOperand::Value(next_acc),
                });
                let iv_next = self.alloc_value(NirType::Scalar(ScalarType::Usize));
                self.emit(NirInst::BinOp {
                    dst: iv_next,
                    op: NirBinOp::Add,
                    lhs: NirOperand::Value(iv_vid),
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
                    kind: NirLoopKind::Reduce {
                        kind: *kind,
                        acc_type: *acc_type,
                    },
                });

                // Exit: load final reduced scalar into `%reg`
                self.current_bb = exit_bb;
                self.terminated = false;
                let dst = self.alloc_value(dst_ty.clone());
                self.emit(NirInst::SlotLoad {
                    dst,
                    slot: acc_slot,
                });
                self.bindings.insert(reg, RegBinding::Value(dst, dst_ty));
            }
        }
        Ok(())
    }

    fn finish(self) -> NirFunction {
        NirFunction {
            name: self.name,
            params: self.params,
            ret_type: self.ret_type,
            total_arith: false,
            value_types: self.value_types,
            slots: self.slots,
            blocks: self.blocks,
            loop_hints: self.loop_hints,
        }
    }
}
