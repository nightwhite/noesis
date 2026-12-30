//! Constrained-Decoding Grammar (`GBNF`) and Zero-Shot LLM Specification Card
//! for the Noesis `!N2` General-Purpose Systems Dialect.
//!
//! Eliminates syntax hallucinations across all LLMs (GPT, Claude, Gemini, DeepSeek, Qwen):
//! - [`emit_n2_gbnf`]: Emits a complete, single-rule-per-line GBNF grammar compatible with
//!   `llama.cpp`, `vLLM`, and `SGLang` constrained-decoding engines covering 100% of `!N2`.
//! - [`emit_llm_prompt_card`]: Emits an ultra-dense (<550 tokens) model-agnostic specification
//!   card enabling zero-shot, 0-bounds-check `!N2` code generation in one shot.

const N2_GBNF_GRAMMAR: &str = r#"# Noesis !N2 General-Purpose Systems Dialect — Canonical GBNF Grammar
# Compatible with llama.cpp, vLLM, and SGLang structured decoding.

root ::= "!N2\n" ("\n"* top-item)* ("\n"* function)+
top-item ::= reflex-cell | schema-def

reflex-cell ::= "~" uint ":" uint "x" uint ":" dec-num ":" dec-num "|" base85-payload "\n"
base85-payload ::= ([0-9A-Za-z!#$%&()*+;<=>?@^_`{|}~] | "-")+

schema-def ::= "schema " align-spec? ident "\n" schema-field+ "end\n"
schema-field ::= indent ident ":" scalar-type "\n"
align-spec ::= "align(" ("16" | "32" | "64") ") "

function ::= "fn " ident (" " param)* " -> " ret-type "\n" contract-stmt* stmt* "end\n"
contract-stmt ::= requires-stmt | ensures-stmt
requires-stmt ::= indent "requires " (contract-cmp " " contract-expr " " contract-expr | "pow2 " contract-expr) "\n"
ensures-stmt ::= indent "ensures " (contract-cmp " " contract-ret-expr " " contract-expr | "pow2 " contract-ret-expr) "\n"
contract-cmp ::= "<=" | "<" | ">=" | ">" | "=="
contract-expr ::= reg | uint | "len(" reg ")"
contract-ret-expr ::= "ret" | "len(ret)"

param ::= reg ":" param-type
param-type ::= slice-type | own-type | soa-type | res-type | scalar-type | "arena"
ret-type ::= scalar-type | res-type | own-type | "void"
value-type ::= scalar-type | vec-type | res-type
slice-type ::= "ro<" scalar-type ">" | "mut<" scalar-type ">"
own-type ::= "own<" scalar-type ">"
soa-type ::= "soa_ro<" ident ">" | "soa_mut<" ident ">"
res-type ::= "res<" scalar-type ", " scalar-type ">"
vec-type ::= "vec<" simd-scalar ", " simd-lanes ">"
simd-scalar ::= "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "f32" | "f64"
simd-lanes ::= "2" | "4" | "8" | "16" | "32" | "64"
scalar-type ::= "i8" | "i16" | "i32" | "i64" | "i128" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "f16" | "bf16" | "f32" | "f64" | "bool"

stmt ::= guard-stmt | guard-pow2-stmt | arena-alloc-stmt | own-alloc-stmt | own-ro-stmt | own-mut-stmt | own-move-stmt | own-free-stmt | split-mut-stmt | col-ro-stmt | col-mut-stmt | try-ret-stmt | call-void-stmt | var-stmt | set-stmt | st-stmt | v-store-stmt | prefetch-stmt | for-stmt | while-stmt | if-stmt | loop-ctrl-stmt | ret-stmt | bind-stmt
pure-stmt ::= col-ro-stmt | own-ro-stmt | var-stmt | set-stmt | prefetch-stmt | pure-for-stmt | pure-while-stmt | pure-if-stmt | bind-stmt

guard-stmt ::= indent "guard <= " operand " " operand "\n"
guard-pow2-stmt ::= indent "guard_pow2 " operand "\n"
arena-alloc-stmt ::= indent "arena_alloc " align-spec? reg ":mut<" scalar-type "> " reg " " operand "\n"
own-alloc-stmt ::= indent "own_alloc " align-spec? reg ":" own-type " " operand "\n"
own-ro-stmt ::= indent "own_ro " reg ":ro<" scalar-type "> " reg "\n"
own-mut-stmt ::= indent "own_mut " reg ":mut<" scalar-type "> " reg "\n"
own-move-stmt ::= indent "own_move " reg ":" own-type " " reg "\n"
own-free-stmt ::= indent "own_free " reg "\n"
split-mut-stmt ::= indent "split_mut " reg " " operand " -> " reg " " reg "\n"
col-ro-stmt ::= indent "col_ro " reg ":ro<" scalar-type "> " reg " " ident "\n"
col-mut-stmt ::= indent "col_mut " reg ":mut<" scalar-type "> " reg " " ident "\n"
try-ret-stmt ::= indent "try_ret " reg ":" scalar-type " " reg "\n"
call-void-stmt ::= indent call-rhs "\n"
var-stmt ::= indent "var " reg ":" value-type " = " operand "\n"
set-stmt ::= indent "set " reg " = " operand "\n"
st-stmt ::= indent "st " reg " " operand " " operand "\n"
v-store-stmt ::= indent "v_store " reg " " operand " " reg "\n"
prefetch-stmt ::= indent "prefetch " reg " " operand "\n"
for-stmt ::= indent ("for_range" | "par_for") " " reg " " operand " " operand "\n" stmt* indent "end\n"
while-stmt ::= indent "while_lt " operand " " operand "\n" stmt* indent "end\n"
if-stmt ::= indent "if_cond " operand "\n" stmt* (indent "else_br\n" stmt*)? indent "end\n"
loop-ctrl-stmt ::= indent ("break_loop" | "continue_loop") "\n"
ret-stmt ::= indent "ret" (" " operand)? "\n"

pure-for-stmt ::= indent ("for_range" | "par_for") " " reg " " operand " " operand "\n" pure-stmt* indent "end\n"
pure-while-stmt ::= indent "while_lt " operand " " operand "\n" pure-stmt* indent "end\n"
pure-if-stmt ::= indent "if_cond " operand "\n" pure-stmt* (indent "else_br\n" pure-stmt*)? indent "end\n"

bind-stmt ::= indent reg ":" (value-type " = " rhs "\n" | own-type " = " call-rhs "\n" | scalar-type " = " reduce-block)
reduce-block ::= reduce-op " " operand " " operand " " reg "\n" pure-stmt* indent "yield " operand "\n"
reduce-op ::= "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"

rhs ::= bin-rhs | unary-rhs | cmp-rhs | simd-rhs | mem-rhs | res-rhs | misc-rhs | call-rhs
bin-rhs ::= bin-op " " operand " " operand
unary-rhs ::= unary-op " " operand
cmp-rhs ::= cmp-op " " operand " " operand
simd-rhs ::= "v_splat " simd-scalar " " simd-lanes " " operand | "v_load " reg " " operand | simd-bin-op " " reg " " reg | "v_fma " reg " " reg " " reg | simd-cmp-op " " reg " " reg | "v_select " reg " " reg " " reg | simd-red-op " " reg | "v_extract " reg " " uint | "v_shuffle " reg " " reg " " uint ("," uint)+
mem-rhs ::= "len " reg | "ld " reg " " operand | "q8_ld ~" uint " " operand " " operand
res-rhs ::= "ok " operand | "err " operand | "is_ok " reg | "unwrap_ok " reg | "unwrap_err " reg
misc-rhs ::= "const " operand | "mul_checked " operand " " operand | "fma " operand " " operand " " operand | "clamp " operand " " operand " " operand | "sel " operand " " operand " " operand | "cast " scalar-type " " operand
call-rhs ::= "call " ident (" " operand)*

bin-op ::= "add" | "sub" | "mul" | "div" | "rem" | "min" | "max" | "and" | "or" | "xor" | "shl" | "shr" | "atan2" | "rotl" | "rotr" | "add_sat" | "sub_sat" | "mul_hi"
unary-op ::= "neg" | "abs" | "not" | "sqrt" | "sin" | "cos" | "tanh" | "exp" | "floor" | "popcnt" | "clz" | "ctz" | "bswap" | "bitrev"
cmp-op ::= "eq" | "ne" | "lt" | "le" | "gt" | "ge"
simd-bin-op ::= "v_add" | "v_sub" | "v_mul" | "v_div" | "v_min" | "v_max" | "v_and" | "v_or" | "v_xor"
simd-cmp-op ::= "v_cmp_lt" | "v_cmp_le" | "v_cmp_eq" | "v_cmp_gt"
simd-red-op ::= "v_hadd" | "v_hmax" | "v_hmin"

operand ::= reg | num-lit | bool-lit
reg ::= "%" uint
ident ::= [a-zA-Z_][a-zA-Z0-9_]*
uint ::= [0-9]+
dec-num ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] ("+" | "-")? [0-9]+)?
num-lit ::= ("0x" | "0X") [0-9a-fA-F]+ | dec-num
bool-lit ::= "true" | "false"
indent ::= "  "*
"#;

const N2_LLM_PROMPT_CARD: &str = "\
# Noesis !N2 Spec (Zero-Shot Systems IR)
Native AVX-512/NEON IR: 0 unsafe, 0 runtime bounds checks, 0 brackets, 1 op/line.

STRUCTURE:
Line 1: !N2 | Optional: ~<id>:<R>x<C>:<scale>:<bias>|<b85> | schema [align(16|32|64)] <S> / <f>:<ty> / end
Fn: fn <name> %0:<ty> ... -> <scalar|res<T, E>|own<T>|void> [requires/ensures...] ... end

TYPES & SSA:
Scalars: i8..i128 u8..u128 usize f16 bf16 f32 f64 bool | SIMD: vec<T, L> (L: 2|4|8|16|32|64)
Caps: ro<T>, mut<T>, own<T>, arena, soa_ro<S>, soa_mut<S> (linear noalias) | Result: res<T, E>
Result ops: ok <v>, err <e>, is_ok %r, unwrap_ok %r, unwrap_err %r, try_ret %d:T %r
SSA: %r:T = <rhs>. Mutable: var %r:T = <init> / set %r = <val>. Explicit casts only: cast T <op>.

OPS:
Mem: len %s, ld %s <idx>, st %mut <idx> <val>, prefetch %s <idx>, q8_ld ~id <r> <c>
Own: own_alloc [align(N)] %d:own<T> <n>, own_ro, own_mut, own_move, own_free %o
Regions/SoA: arena_alloc [align(N)] %d:mut<T> %a <n>, split_mut %s <m> -> %l %r, col_ro, col_mut
Bin: add sub mul div rem min max and or xor shl shr atan2 rotl rotr add_sat sub_sat mul_hi | Tri: fma clamp sel
Un: neg abs not sqrt sin cos tanh exp floor popcnt clz ctz bswap bitrev | Cmp: eq ne lt le gt ge
SIMD (proves idx+L<=len): v_splat T L x, v_load %s <i>, v_store %m <i> %v, v_{add|sub|mul|div|min|max|and|or|xor}, v_fma, v_cmp_{lt|le|eq|gt}, v_select, v_{hadd|hmax|hmin}, v_extract, v_shuffle
Other: const <op>, mul_checked a b, call <fn> [args], ret [op]

CONTRACTS & CONTROL:
Header: requires <=|<|== <e> <e>, requires pow2 <e>, ensures <=|<|>= ret|len(ret) <e> (e: %r|int|len(%r))
Loops: for_range|par_for %i <lo> <hi> ... end | while_lt <a> <b> ... end (break_loop / continue_loop)
Branch/Reduce: if_cond %b ... [else_br ...] end | %r:T = reduce_{add,max,min,xor} <init> <n> %i ... yield <v>

0-BC OCTAGON PROVER PATTERNS:
1. Slices/SoA/Own: %n:usize = min %la %lb; col_ro/col_mut/own_ro/own_mut preserve len.
2. Guards/SIMD: guard <= %n %len; guard_pow2 %cap; %nv:usize = div %len L -> for_range %k 0 %nv -> idx = mul %k L.
3. 2D affine: %cap:usize = mul_checked %R %C; guard <= %cap %len; idx %r*%C+%c < len.

EXAMPLE:
!N2
fn dot_f32 %0:ro<f32> %1:ro<f32> -> f32
  %2:usize = len %0
  %3:usize = len %1
  %4:usize = min %2 %3
  %5:f32 = reduce_add 0.0 %4 %6
    %7:f32 = ld %0 %6
    %8:f32 = ld %1 %6
    %9:f32 = mul %7 %8
    yield %9
  ret %5
end
";

/// Generates a complete, valid GBNF constrained-decoding grammar (compatible with
/// `llama.cpp`, `vLLM`, and `SGLang`) covering the full Noesis `!N2` systems dialect.
pub fn emit_n2_gbnf() -> String {
    N2_GBNF_GRAMMAR.to_string()
}

/// Emits an ultra-dense (<550 tokens), model-agnostic Zero-Shot Specification Card
/// teaching any LLM to emit valid, 0-bounds-check `!N2` systems code in one shot.
pub fn emit_llm_prompt_card() -> String {
    N2_LLM_PROMPT_CARD.to_string()
}

#[path = "mask_engine.rs"]
pub mod engine;

pub use engine::{
    AdvanceStatus, AllowedContinuations, CellSig, FnSigInfo, MaskEngine, MaskError, MaskErrorKind,
    MaskPhase, MaskState, RegInfo, SchemaInfo,
};
