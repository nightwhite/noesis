// Hosted-only design witness appended to the private composite lexer module.
// This prototype is intentionally fixture-specific; it is not the emitter change.
#[cfg(test)]
mod m13_scalar_match_design_probe {
    use super::{tokenize, TokKind};
    use crate::sys::frontend::{n3, n3_std_raii, FrontendErrorKind};
    use crate::sys::{parse_sys_noe, verify_sys_module};
    mod fixture {
        include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/m13_scalar_match/cases.rs"));
    }

    #[test]
    fn m13_scalar_match_private_view_probe() {
        use fixture::{cases, Fault};
        let mut canonical_text = std::collections::BTreeMap::new();
        for case in cases().into_iter().filter(|c| c.name.starts_with("raii=true/")) {
            let rewritten = n3_std_raii::desugar_n3_std_raii_with_map(&case.source).unwrap();
            let name = case.name.rsplit_once('/').unwrap().0;
            if let Some(expected) = canonical_text.get(name) {
                assert_eq!(&rewritten.text, expected);
            } else {
                println!("RAII_TEXT_BEGIN {name}\n{}RAII_TEXT_END {name}", rewritten.text);
                canonical_text.insert(name.to_owned(), rewritten.text.clone());
            }
            let (pat1, rhs1, pat2, rhs2) = match (case.name.contains("Bounds"), case.fault) {
                (true, None) => ("true", "0", "_", "0"),
                (true, Some(Fault::Bounds)) => ("true", "a[i]", "_", "0"),
                (false, None) => ("true", "1", "_", "0"),
                (false, Some(Fault::Unreachable)) => ("_", "0", "true", "1"),
                _ => unreachable!(),
            };
            let original_line = format!("    ret match f {{ {pat1} => {rhs1}, {pat2} => {rhs2} }}");
            let split_rhs1 = case.name.ends_with("/rhs") && case.name.contains("Bounds");
            let split_rhs2 = case.name.ends_with("/rhs") && case.name.contains("Unreachable");
            let second_pat_line = 10 + usize::from(case.name.ends_with("/between")) * 2 + usize::from(split_rhs1);
            // Explicit fixture coordinates, not text inference from arbitrary input.
            let fragments = [
                ("    ret match f {".to_string(), 8),
                (format!("        {pat1} =>"), 9),
                (format!("            {rhs1},"), 9 + usize::from(split_rhs1)),
                (format!("        {pat2} =>"), second_pat_line),
                (format!("            {rhs2}"), second_pat_line + usize::from(split_rhs2)),
                ("    }".to_string(), second_pat_line + usize::from(split_rhs2) + 1),
            ];
            let mut lines = Vec::new();
            let mut origins = Vec::new();
            let mut n = 0;
            for (text, origin) in rewritten.text.lines().zip(rewritten.input_lines) {
                if text == original_line {
                    n += 1;
                    lines.extend(fragments.iter().map(|(s, _)| s.clone()));
                    origins.extend(fragments.iter().map(|(_, l)| Some(*l)));
                } else {
                    lines.push(text.to_owned());
                    origins.push(origin);
                }
            }
            assert_eq!(n, 1, "fixture must contain exactly one collapsed match");
            let view = lines.join("\n") + "\n";
            let token_kinds = |text: &str| {
                tokenize(text).unwrap().into_iter().map(|t| t.kind)
                    .filter(|kind| *kind != TokKind::Nl).collect::<Vec<_>>()
            };
            assert_eq!(token_kinds(&rewritten.text), token_kinds(&view));
            // Generated runtime externs and literal helpers remain in the same
            // order. Call the normal composite + extern bridge, not a stub parser.
            assert!(!n3_std_raii::needs_std_raii_desugaring(&view));
            match case.fault {
                Some(Fault::Unreachable) => {
                    let err = n3::lower_n3_to_n2_with_map(&view).unwrap_err();
                    assert_eq!(err.kind, FrontendErrorKind::DuplicateMatchArm);
                    assert_eq!(origins[err.line.unwrap() - 1], Some(case.line));
                }
                _ => {
                    let out = n3::lower_n3_to_n2_with_map(&view).unwrap();
                    assert_eq!(&out.n2_source, case.snapshot.unwrap());
                    let module = parse_sys_noe(&out.n2_source).unwrap();
                    if let Some(Fault::Bounds) = case.fault {
                        let err = verify_sys_module(&module).unwrap_err();
                        assert!(err.to_string().contains("UNPROVEN BOUNDS"));
                        let ld = out.n2_source.lines().position(|s| s.contains(":u64 = ld ")).unwrap();
                        assert_eq!(origins[out.line_map[ld] - 1], Some(case.line));
                    } else {
                        let cert = verify_sys_module(&module).unwrap();
                        assert_eq!((cert.functions.len(), cert.total_eliminated_bounds_checks()), (case.functions, case.checks));
                    }
                }
            }
            assert_eq!(case.source.lines().nth(case.line - 1).unwrap().trim(), case.target.trim());
            println!("PRIVATE_VIEW_OK {}", case.name);
        }
    }

    #[test]
    fn m13_scalar_match_private_view_nested_and_wrapped() {
        let src = r#"!N3
fn label_len() -> i64 {
    let label = "x"
    ret label.len()
}

fn probe(a: ro<u64>, i: usize, f: bool, g: bool) -> u64 {
    ret match f {
        true => match g {
            true =>
                a[i],
            _ => 0,
        },
        _ => 0,
    }
}
"#;
        witness(
            "nested direct match",
            src,
            "    ret match f { true => match g { true => a[i], _ => 0 }, _ => 0 }",
            &[
                ("    ret match f {", 8),
                ("        true =>", 9),
                ("            match g {", 9),
                ("                true =>", 10),
                ("                    a[i],", 11),
                ("                _ =>", 12),
                ("                    0", 12),
                ("            },", 13),
                ("        _ =>", 14),
                ("            0", 14),
                ("    }", 15),
            ],
            11,
        );

        let src = r#"!N3
extern fn prior(i64) -> i64
fn probe(a: ro<u64>, i: usize, f: bool) -> u64 {
    let label = "x"
    ret match f {
        true =>
            a[i],
        _ => 0,
    }
}
"#;
        witness(
            "return snapshot with real local RAII cleanup and explicit extern",
            src,
            "    let __raii_ret_0: u64 = match f { true => a[i], _ => 0 }",
            &[
                ("    let __raii_ret_0: u64 = match f {", 5),
                ("        true =>", 6),
                ("            a[i],", 7),
                ("        _ =>", 8),
                ("            0", 8),
                ("    }", 9),
            ],
            7,
        );
        let src = r#"!N3
fn label_len() -> i64 {
    let label = "x"
    ret label.len()
}

fn probe(a: ro<u64>, i: usize, f: bool) -> u64 {
    ret 0 + match f {
        true =>
            a[i],
        _ => a[i],
    }
}
"#;
        witness(
            "arithmetic wrapper and repeated RHS spelling",
            src,
            "    ret (0 + match f { true => a[i], _ => a[i] })",
            &[
                ("    ret (0 + match f {", 8),
                ("        true =>", 9),
                ("            a[i],", 10),
                ("        _ =>", 11),
                ("            a[i]", 11),
                ("    })", 12),
            ],
            10,
        );
    }

    fn witness(label: &str, input: &str, collapsed: &str, fragments: &[(&str, usize)], expected: usize) {
        let rewritten = n3_std_raii::desugar_n3_std_raii_with_map(input).unwrap();
        let mut lines = Vec::new();
        let mut origins = Vec::new();
        let mut count = 0;
        for (text, origin) in rewritten.text.lines().zip(rewritten.input_lines) {
            if text == collapsed {
                count += 1;
                lines.extend(fragments.iter().map(|(s, _)| *s));
                origins.extend(fragments.iter().map(|(_, l)| Some(*l)));
            } else {
                lines.push(text);
                origins.push(origin);
            }
        }
        assert_eq!(count, 1, "{label}: collapsed case not found in {}", rewritten.text);
        let view = lines.join("\n") + "\n";
        let significant = |text: &str| tokenize(text).unwrap().into_iter().map(|t| t.kind)
            .filter(|t| *t != TokKind::Nl).collect::<Vec<_>>();
        assert_eq!(significant(&rewritten.text), significant(&view), "{label}");
        let before = n3::lower_n3_to_n2_with_map(input);
        let after = n3::lower_n3_to_n2_with_map(&view);
        match (before, after) {
            (Ok(before), Ok(after)) => {
                assert_eq!(before.n2_source, after.n2_source, "{label}");
                let err = verify_sys_module(&parse_sys_noe(&before.n2_source).unwrap()).unwrap_err();
                assert!(err.to_string().contains("UNPROVEN BOUNDS"), "{label}: {err}");
                let ld = after.n2_source.lines().position(|s| s.contains(":u64 = ld ")).unwrap();
                assert_eq!(origins[after.line_map[ld] - 1], Some(expected), "{label}");
                println!("PRIVATE_VIEW_NESTED_OK {label} expected={expected}");
                let positive = input.replace("a[i]", "0");
                let positive_view = view.replace("a[i]", "0");
                let a = n3::lower_n3_to_n2_with_map(&positive).unwrap();
                let b = n3::lower_n3_to_n2_with_map(&positive_view).unwrap();
                assert_eq!(a.n2_source, b.n2_source);
                let cert = verify_sys_module(&parse_sys_noe(&b.n2_source).unwrap()).unwrap();
                println!("PRIVATE_VIEW_NESTED_POSITIVE {label} {}/{}", cert.functions.len(), cert.total_eliminated_bounds_checks());
            }
            (Err(a), Err(b)) => {
                assert_eq!(a.kind, b.kind);
                assert_eq!(a.message, b.message);
                println!("PREEXISTING_REJECTION {label} {a:?}");
            }
            (a, b) => panic!("{label}: private view changed verdict {a:?} versus {b:?}"),
        }
    }
}
