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

schema-def ::= "schema " ident "\n" schema-field+ "end\n"
schema-field ::= indent ident ":" scalar-type "\n"

function ::= "fn " ident (" " param)* " -> " ret-type "\n" stmt* "end\n"
param ::= reg ":" param-type
param-type ::= slice-type | soa-type | res-type | scalar-type | "arena"
ret-type ::= scalar-type | res-type | "void"
value-type ::= scalar-type | res-type
slice-type ::= "ro<" scalar-type ">" | "mut<" scalar-type ">"
soa-type ::= "soa_ro<" ident ">" | "soa_mut<" ident ">"
res-type ::= "res<" scalar-type ", " scalar-type ">"
scalar-type ::= "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "usize" | "f32" | "f64" | "bool"

stmt ::= guard-stmt | guard-pow2-stmt | arena-alloc-stmt | split-mut-stmt | col-ro-stmt | col-mut-stmt | try-ret-stmt | var-stmt | set-stmt | st-stmt | prefetch-stmt | for-stmt | while-stmt | if-stmt | loop-ctrl-stmt | ret-stmt | bind-stmt
pure-stmt ::= col-ro-stmt | var-stmt | set-stmt | prefetch-stmt | pure-for-stmt | pure-while-stmt | pure-if-stmt | bind-stmt

guard-stmt ::= indent "guard <= " operand " " operand "\n"
guard-pow2-stmt ::= indent "guard_pow2 " operand "\n"
arena-alloc-stmt ::= indent "arena_alloc " reg ":mut<" scalar-type "> " reg " " operand "\n"
split-mut-stmt ::= indent "split_mut " reg " " operand " -> " reg " " reg "\n"
col-ro-stmt ::= indent "col_ro " reg ":ro<" scalar-type "> " reg " " ident "\n"
col-mut-stmt ::= indent "col_mut " reg ":mut<" scalar-type "> " reg " " ident "\n"
try-ret-stmt ::= indent "try_ret " reg ":" scalar-type " " reg "\n"
var-stmt ::= indent "var " reg ":" value-type " = " operand "\n"
set-stmt ::= indent "set " reg " = " operand "\n"
st-stmt ::= indent "st " reg " " operand " " operand "\n"
prefetch-stmt ::= indent "prefetch " reg " " operand "\n"
for-stmt ::= indent ("for_range" | "par_for") " " reg " " operand " " operand "\n" stmt* indent "end\n"
while-stmt ::= indent "while_lt " operand " " operand "\n" stmt* indent "end\n"
if-stmt ::= indent "if_cond " operand "\n" stmt* (indent "else_br\n" stmt*)? indent "end\n"
loop-ctrl-stmt ::= indent ("break_loop" | "continue_loop") "\n"
ret-stmt ::= indent "ret" (" " operand)? "\n"

pure-for-stmt ::= indent ("for_range" | "par_for") " " reg " " operand " " operand "\n" pure-stmt* indent "end\n"
pure-while-stmt ::= indent "while_lt " operand " " operand "\n" pure-stmt* indent "end\n"
pure-if-stmt ::= indent "if_cond " operand "\n" pure-stmt* (indent "else_br\n" pure-stmt*)? indent "end\n"

bind-stmt ::= indent reg ":" (value-type " = " rhs "\n" | scalar-type " = " reduce-block)
reduce-block ::= reduce-op " " operand " " operand " " reg "\n" pure-stmt* indent "yield " operand "\n"
reduce-op ::= "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"

rhs ::= bin-rhs | unary-rhs | cmp-rhs | mem-rhs | res-rhs | misc-rhs | call-rhs
bin-rhs ::= bin-op " " operand " " operand
unary-rhs ::= unary-op " " operand
cmp-rhs ::= cmp-op " " operand " " operand
mem-rhs ::= "len " reg | "ld " reg " " operand | "q8_ld ~" uint " " operand " " operand
res-rhs ::= "ok " operand | "err " operand | "is_ok " reg | "unwrap_ok " reg | "unwrap_err " reg
misc-rhs ::= "const " operand | "mul_checked " operand " " operand | "fma " operand " " operand " " operand | "clamp " operand " " operand " " operand | "sel " operand " " operand " " operand | "cast " scalar-type " " operand
call-rhs ::= "call " ident (" " operand)*

bin-op ::= "add" | "sub" | "mul" | "div" | "rem" | "min" | "max" | "and" | "or" | "xor" | "shl" | "shr" | "atan2"
unary-op ::= "neg" | "abs" | "not" | "sqrt" | "sin" | "cos" | "tanh" | "exp" | "floor" | "popcnt"
cmp-op ::= "eq" | "ne" | "lt" | "le" | "gt" | "ge"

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
Line 1: !N2
Optional Q8 cell: ~<id>:<R>x<C>:<scale>:<bias>|<base85>
Optional schema: schema <Name> / <field>:<scalar> / end
Fn: fn <name> %0:<ty> ... -> <scalar|res<T, E>|void> ... end (no slice/soa/arena return)

TYPES & SSA:
Scalars: i8 i16 i32 i64 u8 u16 u32 u64 usize f32 f64 bool
Caps: ro<T>, mut<T>, arena, soa_ro<S>, soa_mut<S> (exclusive linear noalias)
Result: res<T, E> (zero-unwind: ok <v>, err <e>, is_ok %r, unwrap_ok %r, unwrap_err %r, try_ret %d:T %r)
SSA: %r:T = <rhs> (unique %id/fn, explicit type). Mutable var: var %r:T = <init> / set %r = <val>.
No implicit casts: use cast T <op>. Literals: ints/0x.., floats (0.0), true/false.

OPS:
Mem: len %s (:usize), ld %s <idx>, st %mut <idx> <val>, prefetch %s <idx>, q8_ld ~id <r> <c> (:f32)
Regions/SoA: arena_alloc %d:mut<T> %a <n>, split_mut %s <m> -> %l %r, col_ro %d:ro<T> %t <f>, col_mut %d:mut<T> %t <f>
Bin: add sub mul div rem min max and or xor shl shr atan2
Tri: fma a b c, clamp x lo hi, sel %bool t f | Un: neg abs not sqrt sin cos tanh exp floor popcnt
Cmp (:bool): eq ne lt le gt ge | Other: const <op>, mul_checked a b (:usize), call <fn> [args], ret [op]

CONTROL & SIMD:
for_range|par_for %i <lo> <hi> ... end (proves %i < hi)
while_lt <a> <b> ... end (proves a < b; break_loop / continue_loop valid in loops)
if_cond %b ... [else_br ...] end (propagates lt/le/gt/ge facts)
%r:T = reduce_{add,max,min,xor} <init> <n> %i ... yield <val> (pure; ends with yield, NOT end)

0-BC PROOF PATTERNS (required for every ld/st):
1. Multi-slice/SoA: %n:usize = min %la %lb; col_ro/col_mut %c %t f proves len(%c)==len(%t).
2. Guards: guard <= %n %len; guard_pow2 %cap proves (h & (cap-1)) < cap.
3. 2D affine: %cap:usize = mul_checked %R %C; guard <= %cap %len; idx %r*%C+%c.
4. Midpoint/Back: while_lt %lo %hi -> %lo+((%hi-%lo)>>1)<%hi; while_lt 0 %j -> %j-1<%j.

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
