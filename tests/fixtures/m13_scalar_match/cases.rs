// Exact paired fixtures and immutable canonical N2 oracles from the predecessor's hosted probe.
#[derive(Clone, Copy, Debug)]
pub enum Fault {
    Bounds,
    Unreachable,
}

pub struct Case {
    pub name: String,
    pub source: String,
    pub fault: Option<Fault>,
    pub line: usize,
    pub target: &'static str,
    pub functions: usize,
    pub checks: usize,
    pub snapshot: Option<&'static str>,
}

pub fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    let prelude = "!N3\nfn label_len() -> i64 {\n    let label = \"x\"\n    ret label.len()\n}\n\n";
    for raii in [false, true] {
        let (header, shift, functions, checks) = if raii {
            (prelude, 5, 3, 1)
        } else {
            ("!N3\n", 0, 1, 0)
        };
        for fault in [Fault::Bounds, Fault::Unreachable] {
            for valid in [true, false] {
                let (arms, pattern, rhs, bad_line, target) = match (fault, valid) {
                    (Fault::Bounds, false) => ("true => a[i],", "_", "0", 4, "true => a[i],"),
                    (Fault::Bounds, true) => ("true => 0,", "_", "0", 4, "true => 0,"),
                    (Fault::Unreachable, false) => ("_ => 0,", "true", "1", 5, "true => 1,"),
                    (Fault::Unreachable, true) => ("true => 1,", "_", "0", 4, "true => 1,"),
                };
                let snapshot = match (raii, fault, valid) {
                    (false, Fault::Bounds, false) => Some(include_str!("plain_bounds_bad.n2")),
                    (false, Fault::Bounds, true) => Some(include_str!("plain_bounds_ok.n2")),
                    (false, Fault::Unreachable, true) => {
                        Some(include_str!("plain_unreachable_ok.n2"))
                    }
                    (true, Fault::Bounds, false) => Some(include_str!("raii_bounds_bad.n2")),
                    (true, Fault::Bounds, true) => Some(include_str!("raii_bounds_ok.n2")),
                    (true, Fault::Unreachable, true) => {
                        Some(include_str!("raii_unreachable_ok.n2"))
                    }
                    (_, Fault::Unreachable, false) => None,
                };
                for layout in ["base", "between", "rhs"] {
                    let (arms_text, line, marker) = match layout {
                        "between" => (
                            format!("        {arms}\n        // between arms\n\n        {pattern} => {rhs},\n"),
                            bad_line + usize::from(bad_line == 5) * 2,
                            target,
                        ),
                        "rhs" if matches!(fault, Fault::Bounds) => {
                            let (p, e) = arms.split_once(" => ").unwrap();
                            (
                                format!("        {p} =>\n            {e}\n        {pattern} => {rhs},\n"),
                                5,
                                if valid { "0," } else { "a[i]," },
                            )
                        }
                        "rhs" => (
                            format!("        {arms}\n        {pattern} =>\n            {rhs},\n"),
                            bad_line,
                            if valid { target } else { "true => " },
                        ),
                        _ => (
                            format!("        {arms}\n        {pattern} => {rhs},\n"),
                            bad_line,
                            target,
                        ),
                    };
                    let source = format!("{header}fn probe(a: ro<u64>, i: usize, f: bool) -> u64 {{\n    ret match f {{\n{arms_text}    }}\n}}\n");
                    let line = line + shift;
                    assert_eq!(source.lines().nth(line - 1).unwrap().trim(), marker.trim());
                    cases.push(Case {
                        name: format!("raii={raii}/{fault:?}/valid={valid}/{layout}"),
                        source,
                        fault: (!valid).then_some(fault),
                        line,
                        target: marker,
                        functions,
                        checks,
                        snapshot,
                    });
                }
            }
        }
    }
    cases
}

pub fn recursive_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for (name, src, line, functions, bad, good) in [
        (
            "nested",
            include_str!("nested.noe"),
            11,
            3,
            include_str!("nested_bad.n2"),
            include_str!("nested_ok.n2"),
        ),
        (
            "cleanup",
            include_str!("cleanup.noe"),
            7,
            2,
            include_str!("cleanup_bad.n2"),
            include_str!("cleanup_ok.n2"),
        ),
        (
            "wrapped",
            include_str!("wrapped.noe"),
            10,
            3,
            include_str!("wrapped_bad.n2"),
            include_str!("wrapped_ok.n2"),
        ),
    ] {
        for valid in [true, false] {
            cases.push(Case {
                name: format!("{name}/valid={valid}"),
                source: if valid {
                    src.replace("a[i]", "0")
                } else {
                    src.to_owned()
                },
                fault: (!valid).then_some(Fault::Bounds),
                line,
                target: if valid { "0," } else { "a[i]," },
                functions,
                checks: 1,
                snapshot: Some(if valid { good } else { bad }),
            });
        }
    }
    cases
}
