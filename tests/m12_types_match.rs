//! TDD Integration & Conformance Suite for M12-1 (#101):
//! General Composite Types in `!N3` — `struct`, tagged `enum` (ADT),
//! Compile-Time Exhaustive `match`, and `impl` Methods.
//!
//! Verifies:
//! 1. Nested `struct` (`Point` + `Rect`) + `impl` methods + static associated functions
//!    and mutable `var` field updates (`p.x += 5`, `r.origin.y += 3`) + struct return values
//!    compiled to W^X JIT & executed bit-exact.
//! 2. Tagged `enum` (`OrderState` with 0-, 1-, and 2-field payloads) + `match` expression,
//!    `match` statement, `impl OrderState` methods, and enum reassignment compiled to JIT
//!    and executed across ALL variants.
//! 3. Compile-time safety checks:
//!    - Non-exhaustive `match` on enum fails `lower_n3_to_n2` naming both enum & missing variant(s).
//!    - Unknown variant name fails cleanly.
//!    - Wrong payload arity (constructor & match pattern) fails cleanly.
//!    - Duplicate match arm fails cleanly.
//!    - Built-in `!N3` methods (`buf.at`, `buf.at_ci`, `out.put`, `arr.swap`) remain unaffected.
//! 4. Real end-to-end order-processing state machine combining `struct Order`,
//!    `enum OrderState`, `enum OrderEvent`, `impl Order`, `match`, and loops compiled via
//!    `noesis build --backend llvm --crate-type bin` AND JIT, verified bit-exact.

use std::process::Command;

use noesis::jit::JitModule;
use noesis::nir::lower_n2_module;
use noesis::sys::frontend::n3::lower_n3_to_n2;
use noesis::sys::frontend::FrontendErrorKind;
use noesis::sys::{parse_sys_noe, verify_sys_module};

#[test]
fn m12_nested_struct_impl_methods_and_mut_fields_jit() {
    let src = r#"!N3
struct Point {
    x: i64,
    y: i64,
}

struct Rect {
    origin: Point
    w: i64
    h: i64
}

impl Point {
    fn origin() -> Point {
        ret Point { x: 0, y: 0 }
    }

    fn manhattan(self) -> i64 {
        let ax = self.x < 0 ? -self.x : self.x
        let ay = self.y < 0 ? -self.y : self.y
        ret ax + ay
    }
}

impl Rect {
    fn area(self) -> i64 {
        ret self.w * self.h
    }

    fn perimeter(self) -> i64 {
        ret 2 * (self.w + self.h)
    }

    fn scale(self, k: i64) -> i64 {
        ret self.w * k + self.h * k
    }
}

fn rect_area_fn(r: Rect) -> i64 {
    ret r.area()
}

fn test_nested_struct(dx: i64, dy: i64, w: i64, h: i64) -> i64 {
    var p = Point::origin()
    p.x = 10
    p.y = 20
    p.x += dx
    p.y += dy

    var r = Rect {
        origin: Point { x: p.x, y: p.y },
        w: w,
        h: h,
    }
    r.origin.y += 3

    let a1 = r.area()
    let a2 = rect_area_fn(r)
    let per = r.perimeter()
    let sc = r.scale(2)
    let dist = r.origin.manhattan()
    // Verify a1 == a2 and combine all computed values into one deterministic checksum
    ret a1 + a2 + per + sc + dist
}
"#;

    let n2 = lower_n3_to_n2(src).expect("lower nested struct + impl !N3");
    let sys_mod = parse_sys_noe(&n2).expect("parse lowered !N2");
    verify_sys_module(&sys_mod).expect("Octagon formal proof (0 unsafe, 0 trusted)");

    let nir = lower_n2_module(&sys_mod).expect("lower NIR");
    let jit = JitModule::compile(&nir).expect("compile JIT");
    let f: unsafe extern "C" fn(i64, i64, i64, i64) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("test_nested_struct").unwrap()) };

    // p starts (0,0) -> (10,20) -> (15, 27); r.origin = (15, 30); w=30, h=40
    // a1 = 1200, a2 = 1200, per = 140, sc = 140, dist = 45 -> sum = 2725
    assert_eq!(unsafe { f(5, 7, 30, 40) }, 2725);

    // Negative delta: p = (10-12, 20-25) = (-2, -5); r.origin = (-2, -2); w=4, h=9
    // a1 = 36, a2 = 36, per = 26, sc = 26, dist = 4 -> sum = 128
    assert_eq!(unsafe { f(-12, -25, 4, 9) }, 128);
}

#[test]
fn m12_tagged_enum_match_expr_stmt_and_impl_all_variants_jit() {
    let src = r#"!N3
enum OrderState {
    Pending,
    Paid(i64),
    Refunded(i64, i64),
    Cancelled,
}

impl OrderState {
    fn is_final(self) -> bool {
        ret match self {
            OrderState::Pending => false,
            OrderState::Paid(_) => false,
            OrderState::Refunded(_, _) => true,
            OrderState::Cancelled => true,
        }
    }

    fn net_amount(self) -> i64 {
        ret match self {
            OrderState::Pending => 0,
            OrderState::Paid(amt) => amt,
            OrderState::Refunded(amt, fee) => amt - fee,
            OrderState::Cancelled => -1,
        }
    }
}

fn score_state(s: OrderState) -> i64 {
    let base = match s {
        OrderState::Pending => 10,
        OrderState::Paid(amt) => amt,
        OrderState::Refunded(amt, fee) => amt - fee,
        OrderState::Cancelled => -5,
    }
    var bonus: i64 = 0
    match s {
        OrderState::Paid(amt) => {
            bonus += amt / 10
        }
        OrderState::Refunded(amt, fee) => {
            bonus += (amt - fee) / 100
        }
        _ => {
            bonus += 0
        }
    }
    let fin = OrderState::is_final(s) ? i64(1000) : i64(0)
    ret base + bonus + fin
}

fn eval_variant(kind: i64, a: i64, b: i64) -> i64 {
    var st = OrderState::Pending
    if kind == 1 {
        st = OrderState::Paid(a)
    } else if kind == 2 {
        st = OrderState::Refunded(a, b)
    } else if kind == 3 {
        st = OrderState::Cancelled
    }
    let direct = st.net_amount()
    let scored = score_state(st)
    ret direct * 10000 + scored
}
"#;

    let n2 = lower_n3_to_n2(src).expect("lower tagged enum + match + impl !N3");
    let sys_mod = parse_sys_noe(&n2).expect("parse lowered !N2");
    verify_sys_module(&sys_mod).expect("Octagon formal proof");

    let nir = lower_n2_module(&sys_mod).expect("lower NIR");
    let jit = JitModule::compile(&nir).expect("compile JIT");
    let f: unsafe extern "C" fn(i64, i64, i64) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("eval_variant").unwrap()) };

    // Pending: direct = 0, scored = 10 + 0 + 0 = 10
    assert_eq!(unsafe { f(0, 0, 0) }, 10);
    // Paid(500): direct = 500, scored = 500 + 50 + 0 = 550
    assert_eq!(unsafe { f(1, 500, 0) }, 500 * 10000 + 550);
    // Refunded(500, 50): direct = 450, scored = 450 + 4 + 1000 = 1454
    assert_eq!(unsafe { f(2, 500, 50) }, 450 * 10000 + 1454);
    // Cancelled: direct = -1, scored = -5 + 0 + 1000 = 995
    assert_eq!(unsafe { f(3, 0, 0) }, -10000 + 995);
}

#[test]
fn m12_compile_time_exhaustiveness_and_arity_safety_errors() {
    // 1. Non-exhaustive match omitting `OrderState::Cancelled`
    let non_exhaustive = r#"!N3
enum OrderState {
    Pending,
    Paid(i64),
    Refunded(i64, i64),
    Cancelled,
}

fn bad_match(s: OrderState) -> i64 {
    ret match s {
        OrderState::Pending => 0,
        OrderState::Paid(amt) => amt,
        OrderState::Refunded(amt, fee) => amt - fee,
    }
}
"#;
    let err = lower_n3_to_n2(non_exhaustive).expect_err("non-exhaustive match must fail");
    assert_eq!(err.kind, FrontendErrorKind::NonExhaustiveMatch);
    assert!(
        err.message.contains("OrderState") && err.message.contains("Cancelled"),
        "expected error naming OrderState and Cancelled, got: {}",
        err.message
    );

    // 2. Wrong payload arity at construction site (`OrderState::Paid(1, 2)`)
    let bad_ctor_arity = r#"!N3
enum OrderState {
    Pending,
    Paid(i64),
    Cancelled,
}

fn bad_ctor() -> i64 {
    let st = OrderState::Paid(1, 2)
    ret match st {
        OrderState::Pending => 0,
        OrderState::Paid(x) => x,
        OrderState::Cancelled => -1,
    }
}
"#;
    let err2 = lower_n3_to_n2(bad_ctor_arity).expect_err("wrong constructor arity must fail");
    assert_eq!(err2.kind, FrontendErrorKind::EnumPayloadMismatch);
    assert!(
        err2.message.contains("Paid"),
        "expected error naming Paid, got: {}",
        err2.message
    );

    // 3. Wrong payload arity in match arm pattern
    let bad_arm_arity = r#"!N3
enum OrderState {
    Pending,
    Paid(i64),
    Cancelled,
}

fn bad_arm(st: OrderState) -> i64 {
    ret match st {
        OrderState::Pending => 0,
        OrderState::Paid(a, b) => a + b,
        OrderState::Cancelled => -1,
    }
}
"#;
    let err3 = lower_n3_to_n2(bad_arm_arity).expect_err("wrong pattern arity must fail");
    assert_eq!(err3.kind, FrontendErrorKind::EnumPayloadMismatch);

    // 4. Unknown variant name in constructor and in match
    let unknown_var = r#"!N3
enum OrderState {
    Pending,
    Cancelled,
}

fn bad_var() -> i64 {
    let st = OrderState::Shipped
    ret match st {
        OrderState::Pending => 0,
        OrderState::Cancelled => 1,
    }
}
"#;
    let err4 = lower_n3_to_n2(unknown_var).expect_err("unknown variant must fail");
    assert_eq!(err4.kind, FrontendErrorKind::UnknownEnumVariant);
    assert!(err4.message.contains("Shipped"));

    // 5. Duplicate match arm
    let dup_arm = r#"!N3
enum OrderState {
    Pending,
    Cancelled,
}

fn bad_dup(st: OrderState) -> i64 {
    ret match st {
        OrderState::Pending => 0,
        OrderState::Pending => 1,
        OrderState::Cancelled => 2,
    }
}
"#;
    let err5 = lower_n3_to_n2(dup_arm).expect_err("duplicate match arm must fail");
    assert_eq!(err5.kind, FrontendErrorKind::DuplicateMatchArm);

    // 6. Built-in `!N3` methods (`buf.at`, `buf.at_ci`, `out.put`, `arr.swap`) coexist cleanly
    let builtins_coexist = r#"!N3
struct Tag {
    code: i64,
}

impl Tag {
    fn boost(self, n: i64) -> i64 {
        ret self.code + n
    }
}

fn check_builtin_and_struct(buf: ro<u8>, out: mut<u8>, arr: mut<u64>) -> i64 {
    let t = Tag { code: 10 }
    if arr.swap(0, 1) {
        // ok
    }
    if buf.at(0, "OK") && buf.at_ci(2, ":hi") {
        let p = out.put(0, "YES")
        ret t.boost(i64(p))
    }
    ret 0
}
"#;
    let n2 = lower_n3_to_n2(builtins_coexist).expect("built-in methods must coexist with struct");
    let sys_mod = parse_sys_noe(&n2).expect("parse coexist !N2");
    verify_sys_module(&sys_mod).expect("verify coexist !N2");
    let nir = lower_n2_module(&sys_mod).expect("lower coexist NIR");
    let jit = JitModule::compile(&nir).expect("compile coexist JIT");
    let f: unsafe extern "C" fn(*const u8, usize, *mut u8, usize, *mut u64, usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("check_builtin_and_struct").unwrap()) };
    let buf = b"OK:HI";
    let mut out = [0u8; 8];
    let mut arr = [1u64, 2u64];
    let r = unsafe {
        f(
            buf.as_ptr(),
            buf.len(),
            out.as_mut_ptr(),
            out.len(),
            arr.as_mut_ptr(),
            arr.len(),
        )
    };
    assert_eq!(r, 13);
    assert_eq!(&out[..3], b"YES");
    assert_eq!(arr, [2, 1]);
}

#[test]
fn m12_order_state_machine_e2e_jit_and_llvm_bin() {
    let src = r#"!N3
enum OrderState {
    Pending,
    Paid(i64),
    Refunded(i64, i64),
    Cancelled,
}

enum OrderEvent {
    Pay(i64),
    Refund(i64),
    Cancel,
    NoOp,
}

struct Order {
    id: i64,
    state: OrderState,
    transitions: i64,
}

impl Order {
    fn new(id: i64) -> Order {
        ret Order {
            id: id,
            state: OrderState::Pending,
            transitions: 0,
        }
    }

    fn apply(self, ev: OrderEvent) -> Order {
        var next_state = self.state
        var next_tr = self.transitions
        match ev {
            OrderEvent::Pay(amt) => {
                match self.state {
                    OrderState::Pending => {
                        next_state = OrderState::Paid(amt)
                        next_tr += 1
                    }
                    _ => {}
                }
            }
            OrderEvent::Refund(fee) => {
                match self.state {
                    OrderState::Paid(amt) => {
                        next_state = OrderState::Refunded(amt, fee)
                        next_tr += 1
                    }
                    _ => {}
                }
            }
            OrderEvent::Cancel => {
                match self.state {
                    OrderState::Pending => {
                        next_state = OrderState::Cancelled
                        next_tr += 1
                    }
                    _ => {}
                }
            }
            OrderEvent::NoOp => {}
        }
        ret Order {
            id: self.id,
            state: next_state,
            transitions: next_tr,
        }
    }

    fn net_settlement(self) -> i64 {
        let amt = match self.state {
            OrderState::Pending => 0,
            OrderState::Paid(a) => a,
            OrderState::Refunded(a, fee) => a - fee,
            OrderState::Cancelled => 0,
        }
        ret amt + self.transitions
    }
}

fn simulate_batch(steps: usize) -> i64 {
    var acc: i64 = 0
    for i in 0..steps {
        let idx = i64(i)
        var ord = Order::new(idx + 1)
        let rem = idx % 3
        if rem == 0 {
            ord = ord.apply(OrderEvent::Pay(20))
            ord = ord.apply(OrderEvent::NoOp)
        } else if rem == 1 {
            ord = ord.apply(OrderEvent::Pay(25))
            ord = ord.apply(OrderEvent::Refund(5))
            // Second cancel after Refunded must be ignored
            ord = ord.apply(OrderEvent::Cancel)
        } else {
            ord = ord.apply(OrderEvent::Cancel)
            // Pay after Cancelled must be ignored
            ord = ord.apply(OrderEvent::Pay(999))
        }
        acc += ord.net_settlement()
    }
    ret acc
}

fn main() -> i32 {
    // steps = 3:
    //   i=0: Paid(20), tr=1 -> 21
    //   i=1: Refunded(25, 5), tr=2 -> 20 + 2 = 22
    //   i=2: Cancelled, tr=1 -> 0 + 1 = 1
    //   total = 44
    ret i32(simulate_batch(3))
}
"#;

    // 1. Verify lowering + Octagon formal verification + JIT execution
    let n2 = lower_n3_to_n2(src).expect("lower order state machine !N3");
    let sys_mod = parse_sys_noe(&n2).expect("parse lowered state machine !N2");
    verify_sys_module(&sys_mod).expect("Octagon formal proof on state machine");

    let nir = lower_n2_module(&sys_mod).expect("lower state machine NIR");
    let jit = JitModule::compile(&nir).expect("compile state machine JIT");
    let sim: unsafe extern "C" fn(usize) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("simulate_batch").unwrap()) };

    // 3 steps: 21 + 22 + 1 = 44
    assert_eq!(unsafe { sim(3) }, 44);
    // 6 steps: 2 * 44 = 88
    assert_eq!(unsafe { sim(6) }, 88);
    // 1 step: i=0 -> 21
    assert_eq!(unsafe { sim(1) }, 21);

    // 2. Compile to standalone native executable via `noesis build --backend llvm --crate-type bin`
    //    and verify exit code bit-exact!
    let bin = env!("CARGO_BIN_EXE_noesis");
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("noesis_m12_order_sm_{pid}"));
    let _ = std::fs::create_dir_all(&dir);
    let noe_path = dir.join("order_sm.noe");
    let exe_path = dir.join("order_sm_bin");
    std::fs::write(&noe_path, src).unwrap();

    let bld = Command::new(bin)
        .args(["build"])
        .arg(&noe_path)
        .arg("-o")
        .arg(&exe_path)
        .args(["--backend", "llvm", "--crate-type", "bin"])
        .output()
        .expect("run noesis build --backend llvm --crate-type bin");
    assert!(
        bld.status.success(),
        "LLVM bin build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&bld.stdout),
        String::from_utf8_lossy(&bld.stderr)
    );

    let run = Command::new(&exe_path)
        .status()
        .expect("execute compiled LLVM binary");
    assert_eq!(
        run.code(),
        Some(44),
        "expected exit code 44 from LLVM binary"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn m12_heterogeneous_enum_payloads_mut_self_and_snapshot_semantics() {
    use noesis::sys::frontend::n3_types::needs_composite_desugaring;

    // Pure !N3 with keywords only inside comments/strings must NOT trigger desugaring!
    let pure_with_comments = r#"!N3
// struct enum impl match inside a comment
fn id(buf: ro<u8>) -> bool {
    ret buf.at(0, "struct match enum impl")
}
"#;
    assert!(!needs_composite_desugaring(pure_with_comments));

    let src = r#"!N3
struct Vec2 {
    x: i64,
    y: i64,
}

impl Vec2 {
    fn translate(var self, dx: i64, dy: i64) {
        self.x += dx
        self.y += dy
    }
}

enum Shape {
    Empty,
    Dot(Vec2),
    Circle(f64),
    Flagged(bool, i64),
}

fn clamp_vec(v: Vec2, max_x: i64) -> Vec2 {
    if v.x > max_x {
        ret Vec2 { x: max_x, y: v.y }
    }
    ret v
}

fn eval_shape(sh: Shape) -> i64 {
    ret match sh {
        Shape::Empty => 0,
        Shape::Dot(pt) => pt.x * 10 + pt.y,
        Shape::Circle(r) => i64(r * 2.0),
        Shape::Flagged(flag, v) => flag ? v : -v,
    }
}

fn run_extra(mode: i64) -> i64 {
    var p = Vec2 { x: 3, y: 8 }
    let snap = p
    // Self-referential swap must not alias!
    p = Vec2 { x: p.y, y: p.x }
    // Now p = (8, 3), snap = (3, 8)
    p.translate(10, 2)
    // Now p = (18, 5)
    let clamped = clamp_vec(p, 12)
    // Now clamped = (12, 5)

    if mode == 0 {
        // snap.x (3) * 1000 + clamped.x (12) * 10 + clamped.y (5) = 3125
        ret snap.x * 1000 + clamped.x * 10 + clamped.y
    }
    if mode == 1 {
        let s = Shape::Dot(clamped)
        ret eval_shape(s)
    }
    if mode == 2 {
        let s = Shape::Circle(7.5)
        ret eval_shape(s)
    }
    if mode == 3 {
        let s = Shape::Flagged(true, 42)
        ret eval_shape(s)
    }
    let s = Shape::Flagged(false, 42)
    ret eval_shape(s)
}
"#;

    let n2 = lower_n3_to_n2(src).expect("lower heterogeneous enum + mut self !N3");
    let sys_mod = parse_sys_noe(&n2).expect("parse !N2");
    verify_sys_module(&sys_mod).expect("verify !N2");

    let nir = lower_n2_module(&sys_mod).expect("lower NIR");
    let jit = JitModule::compile(&nir).expect("compile JIT");
    let f: unsafe extern "C" fn(i64) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr("run_extra").unwrap()) };

    assert_eq!(unsafe { f(0) }, 3125);
    assert_eq!(unsafe { f(1) }, 125);
    assert_eq!(unsafe { f(2) }, 15);
    assert_eq!(unsafe { f(3) }, 42);
    assert_eq!(unsafe { f(4) }, -42);
}
