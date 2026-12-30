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

root ::= "!N2\n" ("\n"* reflex-cell)* ("\n"* function)+

reflex-cell ::= "~" uint ":" uint "x" uint ":" dec-num ":" dec-num "|" base85-payload "\n"
base85-payload ::= ([0-9A-Za-z!#$%&()*+;<=>?@^_`{|}~] | "-")+

function ::= "fn " ident (" " param)* " -> " ret-type "\n" stmt* "end\n"
param ::= reg ":" param-type
param-type ::= slice-type | scalar-type
ret-type ::= scalar-type | "void"
slice-type ::= "ro<" scalar-type ">" | "mut<" scalar-type ">"
scalar-type ::= "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "usize" | "f32" | "f64" | "bool"

stmt ::= guard-stmt | var-stmt | set-stmt | st-stmt | prefetch-stmt | for-stmt | while-stmt | if-stmt | ret-stmt | bind-stmt
pure-stmt ::= var-stmt | set-stmt | prefetch-stmt | pure-for-stmt | pure-while-stmt | pure-if-stmt | bind-stmt

guard-stmt ::= indent "guard <= " operand " " operand "\n"
var-stmt ::= indent "var " reg ":" scalar-type " = " operand "\n"
set-stmt ::= indent "set " reg " = " operand "\n"
st-stmt ::= indent "st " reg " " operand " " operand "\n"
prefetch-stmt ::= indent "prefetch " reg " " operand "\n"
for-stmt ::= indent ("for_range" | "par_for") " " reg " " operand " " operand "\n" stmt* indent "end\n"
while-stmt ::= indent "while_lt " operand " " operand "\n" stmt* indent "end\n"
if-stmt ::= indent "if_cond " operand "\n" stmt* (indent "else_br\n" stmt*)? indent "end\n"
ret-stmt ::= indent "ret" (" " operand)? "\n"

pure-for-stmt ::= indent ("for_range" | "par_for") " " reg " " operand " " operand "\n" pure-stmt* indent "end\n"
pure-while-stmt ::= indent "while_lt " operand " " operand "\n" pure-stmt* indent "end\n"
pure-if-stmt ::= indent "if_cond " operand "\n" pure-stmt* (indent "else_br\n" pure-stmt*)? indent "end\n"

bind-stmt ::= indent reg ":" scalar-type " = " (rhs "\n" | reduce-block)
reduce-block ::= reduce-op " " operand " " operand " " reg "\n" pure-stmt* indent "yield " operand "\n"
reduce-op ::= "reduce_add" | "reduce_max" | "reduce_min" | "reduce_xor"

rhs ::= bin-rhs | unary-rhs | cmp-rhs | mem-rhs | misc-rhs | call-rhs
bin-rhs ::= bin-op " " operand " " operand
unary-rhs ::= unary-op " " operand
cmp-rhs ::= cmp-op " " operand " " operand
mem-rhs ::= "len " reg | "ld " reg " " operand | "q8_ld ~" uint " " operand " " operand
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
Fn: fn <name> %0:<ty> ... -> <scalar|void> ... end (no slice return; mutate mut<T>)

TYPES & SSA:
Scalars: i8 i16 i32 i64 u8 u16 u32 u64 usize f32 f64 bool
Slices: ro<T> (read-only), mut<T> (exclusive; never alias same slice across call args)
SSA: %r:T = <rhs> (unique %id/fn, explicit type). Mutable var: var %r:T = <init> / set %r = <val>.
No implicit casts: use cast T <op>. Literals: ints/0x.., floats (0.0), true/false.

OPS:
Mem: len %s (:usize), ld %s <idx>, st %mut <idx> <val>, prefetch %s <idx>, q8_ld ~id <r> <c> (:f32)
Bin: add sub mul div rem min max and or xor shl shr atan2
Tri: fma a b c, clamp x lo hi, sel %bool t f | Un: neg abs not sqrt sin cos tanh exp floor popcnt
Cmp (:bool): eq ne lt le gt ge | Other: const <op>, mul_checked a b (:usize), call <fn> [args], ret [op]

CONTROL & SIMD:
for_range|par_for %i <lo> <hi> ... end (proves %i < hi)
while_lt <a> <b> ... end (proves a < b; non-increasing var keeps <= U)
if_cond %b ... [else_br ...] end (propagates lt/le/gt/ge facts)
%r:T = reduce_{add,max,min,xor} <init> <n> %i ... yield <val> (pure: no st/ret/guard; ends with yield, NOT end)

0-BC PROOF PATTERNS (required for every ld/st):
1. Multi-slice: %n:usize = min %la %lb, loop 0..%n or reduce_* <init> %n %i.
2. Guard: guard <= %n %len (returns 0/void if false; proves %n <= %len).
3. 2D affine: %cap:usize = mul_checked %R %C; guard <= %cap %len; loops 0..%R, 0..%C; idx %r*%C+%c.
4. Midpoint: in while_lt %lo %hi, %lo + ((%hi - %lo) >> 1) proves < %hi.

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
