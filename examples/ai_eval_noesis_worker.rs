//! Private Linux x86-64 adapter. Exit 64 = static rejection, 65 = verified
//! program with an incorrect entry type, 70 = infrastructure failure.
use noesis::jit::{JitArg, JitModule, JitValue};
use noesis::nir::{lower_n2_module, NirInst, NirType};
use noesis::sys::ast::ScalarType;
use noesis::sys::{parse_sys_noe, verify_sys_module};
use std::io::{self, Read};
use std::process::exit;

fn reject(code: i32, message: &str) -> ! {
    eprintln!("{message}");
    exit(code)
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).is_some_and(|a| a == "probe") && args.len() == 2 {
        return;
    }
    let [_, phase, task] = &args[..] else {
        reject(70, "invalid adapter request")
    };
    let elem = match task.as_str() {
        "lower_bound_u64" => ScalarType::U64,
        "count_byte_runs" => ScalarType::U8,
        _ => reject(70, "unknown contract"),
    };
    let src = std::fs::read_to_string("/input").unwrap_or_else(|_| reject(64, "expected text"));
    let ast = parse_sys_noe(&src).unwrap_or_else(|e| reject(64, &e.to_string()));
    if !ast.extern_fns.is_empty() || !ast.cells.is_empty() || !ast.schemas.is_empty() {
        reject(64, "expected a pure pilot kernel")
    }
    verify_sys_module(&ast).unwrap_or_else(|e| reject(64, &e.to_string()));
    let nir = lower_n2_module(&ast).unwrap_or_else(|e| reject(70, &e));
    for f in &nir.functions {
        for i in f.blocks.iter().flat_map(|b| &b.insts) {
            // New instructions/capabilities require explicit review.
            if !matches!(
                i,
                NirInst::Copy { .. }
                    | NirInst::SlotLoad { .. }
                    | NirInst::SlotStore { .. }
                    | NirInst::Len { .. }
                    | NirInst::MulChecked { .. }
                    | NirInst::BinOp { .. }
                    | NirInst::UnaryOp { .. }
                    | NirInst::Cmp { .. }
                    | NirInst::Select { .. }
                    | NirInst::Cast { .. }
                    | NirInst::SliceLoad { .. }
                    | NirInst::GuardLe { .. }
                    | NirInst::GuardPow2 { .. }
                    | NirInst::Requires(_)
                    | NirInst::Ensures(_)
            ) && !matches!(i,NirInst::Call{callee,..} if nir.function(callee).is_some())
            {
                reject(64, "instruction outside pure pilot subset")
            }
        }
    }
    let jit = JitModule::compile(&nir).unwrap_or_else(|e| reject(70, &e.to_string()));
    let m = jit
        .function_meta(task)
        .unwrap_or_else(|| reject(65, "missing named entry"));
    if m.params != [NirType::RoSlice(elem), NirType::Scalar(elem)]
        || m.ret_type != NirType::Scalar(ScalarType::U64)
    {
        reject(65, "incorrect named entry signature")
    }
    if phase == "check" {
        return;
    }
    if phase != "run" {
        reject(70, "invalid phase")
    }
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut nums = input
        .split_ascii_whitespace()
        .map(|s| s.parse::<u64>().unwrap());
    let k = nums.next().unwrap();
    let words: Vec<_> = nums.collect();
    let bytes: Vec<u8>;
    let (ptr, key) = match elem {
        ScalarType::U64 => (words.as_ptr().cast::<u8>(), JitArg::U64(k)),
        ScalarType::U8 => {
            bytes = words.iter().map(|&n| u8::try_from(n).unwrap()).collect();
            (bytes.as_ptr(), JitArg::U8(u8::try_from(k).unwrap()))
        }
        _ => unreachable!(),
    };
    match jit.call_dynamic(
        task,
        &[
            JitArg::RoSlice {
                ptr,
                len: words.len(),
            },
            key,
        ],
    ) {
        Ok(JitValue::U64(n)) => println!("{n}"),
        _ => reject(70, "adapter could not call checked entry"),
    }
}
