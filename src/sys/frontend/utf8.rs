//! Validated UTF-8 `str` Capability & Formally Proven RFC 3629 UTF-8 Validator for `!N2`.
//!
//! Lowers the first-class `str` capability type to a zero-overhead `ro<u8>` refinement and
//! desugars UTF-8 string primitives directly into canonical, 0-`unsafe`, 0-bounds-check `!N2`:
//! - `str` -> `ro<u8>` (read-only UTF-8 byte slice capability)
//! - `str_validate %bytes -> res<usize, u32>` -> calls `__noesis_utf8_validate`, a formally
//!   proven 0-BC RFC 3629 UTF-8 validator checking 1/2/3/4-byte sequences and rejecting
//!   overlong encodings, UTF-16 surrogates (`U+D800..=U+DFFF`), code points `> U+10FFFF`,
//!   invalid continuation bytes, and truncated sequences.
//! - `str_len %s -> usize` -> `len %s`
//! - `str_byte %s %idx -> u8` -> `ld %s %idx` (statically bounds-checked by `prover.rs`)
//! - `str_is_ascii %s -> bool` -> calls SIMD-vectorized `__noesis_str_is_ascii` (`reduce_max < 128`).

use std::collections::{HashMap, HashSet};

use crate::sys::frontend::{lex_frontend_lines, parse_fn_header, FrontendError, FrontendErrorKind};

/// UTF-8 validation error: invalid leading byte (e.g. stray continuation `0x80..=0xBF`).
pub const UTF8_ERR_INVALID_LEAD: u32 = 1;
/// UTF-8 validation error: overlong encoding (`0xC0..=0xC1`, `0xE0 0x80..0x9F`, `0xF0 0x80..0x8F`).
pub const UTF8_ERR_OVERLONG: u32 = 2;
/// UTF-8 validation error: truncated multi-byte sequence at end of slice.
pub const UTF8_ERR_TRUNCATED: u32 = 3;
/// UTF-8 validation error: continuation byte outside `0x80..=0xBF`.
pub const UTF8_ERR_BAD_CONT: u32 = 4;
/// UTF-8 validation error: UTF-16 surrogate code point `U+D800..=U+DFFF` (`0xED 0xA0..0xBF`).
pub const UTF8_ERR_SURROGATE: u32 = 5;
/// UTF-8 validation error: code point above `U+10FFFF` (`0xF4 0x90..0xBF` or `0xF5..=0xFF`).
pub const UTF8_ERR_OUT_OF_RANGE: u32 = 6;

const UTF8_VALIDATE_HELPER_NAME: &str = "__noesis_utf8_validate";
const STR_IS_ASCII_HELPER_NAME: &str = "__noesis_str_is_ascii";

/// Formally proven, 0-`unsafe`, 0-bounds-check RFC 3629 UTF-8 validator written in pure `!N2`.
/// Returns `ok len(%0)` on valid UTF-8, or `err <UTF8_ERR_*>` on any RFC 3629 violation.
const UTF8_VALIDATE_FN: &str = "\
fn __noesis_utf8_validate %0:ro<u8> -> res<usize, u32>
  %1:usize = len %0
  var %2:usize = 0
  while_lt %2 %1
    %3:u8 = ld %0 %2
    %4:bool = lt %3 128
    if_cond %4
      %5:usize = add %2 1
      set %2 = %5
      continue_loop
    end
    %6:bool = lt %3 192
    if_cond %6
      %7:res<usize, u32> = err 1
      ret %7
    end
    %8:bool = lt %3 194
    if_cond %8
      %9:res<usize, u32> = err 2
      ret %9
    end
    %10:bool = lt %3 224
    if_cond %10
      %11:usize = add %2 2
      %12:bool = le %11 %1
      if_cond %12
        %13:usize = add %2 1
        %14:u8 = ld %0 %13
        %15:u8 = and %14 192
        %16:bool = eq %15 128
        if_cond %16
          set %2 = %11
          continue_loop
        end
        %17:res<usize, u32> = err 4
        ret %17
      end
      %18:res<usize, u32> = err 3
      ret %18
    end
    %19:bool = lt %3 240
    if_cond %19
      %20:usize = add %2 3
      %21:bool = le %20 %1
      if_cond %21
        %22:usize = add %2 1
        %23:u8 = ld %0 %22
        %24:usize = add %2 2
        %25:u8 = ld %0 %24
        %26:u8 = and %23 192
        %27:bool = ne %26 128
        if_cond %27
          %28:res<usize, u32> = err 4
          ret %28
        end
        %29:u8 = and %25 192
        %30:bool = ne %29 128
        if_cond %30
          %31:res<usize, u32> = err 4
          ret %31
        end
        %32:bool = eq %3 224
        if_cond %32
          %33:bool = lt %23 160
          if_cond %33
            %34:res<usize, u32> = err 2
            ret %34
          end
        end
        %35:bool = eq %3 237
        if_cond %35
          %36:bool = ge %23 160
          if_cond %36
            %37:res<usize, u32> = err 5
            ret %37
          end
        end
        set %2 = %20
        continue_loop
      end
      %38:res<usize, u32> = err 3
      ret %38
    end
    %39:bool = le %3 244
    if_cond %39
      %40:usize = add %2 4
      %41:bool = le %40 %1
      if_cond %41
        %42:usize = add %2 1
        %43:u8 = ld %0 %42
        %44:usize = add %2 2
        %45:u8 = ld %0 %44
        %46:usize = add %2 3
        %47:u8 = ld %0 %46
        %48:u8 = and %43 192
        %49:bool = ne %48 128
        if_cond %49
          %50:res<usize, u32> = err 4
          ret %50
        end
        %51:u8 = and %45 192
        %52:bool = ne %51 128
        if_cond %52
          %53:res<usize, u32> = err 4
          ret %53
        end
        %54:u8 = and %47 192
        %55:bool = ne %54 128
        if_cond %55
          %56:res<usize, u32> = err 4
          ret %56
        end
        %57:bool = eq %3 240
        if_cond %57
          %58:bool = lt %43 144
          if_cond %58
            %59:res<usize, u32> = err 2
            ret %59
          end
        end
        %60:bool = eq %3 244
        if_cond %60
          %61:bool = ge %43 144
          if_cond %61
            %62:res<usize, u32> = err 6
            ret %62
          end
        end
        set %2 = %40
        continue_loop
      end
      %63:res<usize, u32> = err 3
      ret %63
    end
    %64:res<usize, u32> = err 6
    ret %64
  end
  %65:res<usize, u32> = ok %1
  ret %65
end
";

/// Branchless SIMD-vectorizable ASCII check (`reduce_max < 128`) written in pure `!N2`.
const STR_IS_ASCII_FN: &str = "\
fn __noesis_str_is_ascii %0:ro<u8> -> bool
  %1:usize = len %0
  %2:u8 = reduce_max 0 %1 %3
    %4:u8 = ld %0 %3
    yield %4
  %5:bool = lt %2 128
  ret %5
end
";

/// Returns the canonical `!N2` source of the formally proven UTF-8 validator helper.
pub fn utf8_validator_n2_source() -> &'static str {
    UTF8_VALIDATE_FN
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RegCap {
    Str,
    RoU8,
    MutU8,
    Other(String),
}

fn classify_cap(ty: &str) -> RegCap {
    match ty.trim() {
        "str" => RegCap::Str,
        "ro<u8>" => RegCap::RoU8,
        "mut<u8>" => RegCap::MutU8,
        other => RegCap::Other(other.to_string()),
    }
}

fn is_res_usize_u32(ty: &str) -> bool {
    let Some(inner) = ty
        .trim()
        .strip_prefix("res<")
        .and_then(|s| s.strip_suffix('>'))
    else {
        return false;
    };
    let Some((ok, err)) = inner.split_once(',') else {
        return false;
    };
    ok.trim() == "usize" && err.trim() == "u32"
}

/// Lowers `str` types and `str_validate` / `str_len` / `str_byte` / `str_is_ascii` primitives
/// into canonical `!N2` IR, emitting formally proven UTF-8 helper functions on demand.
pub fn lower_utf8(src: &str) -> Result<String, FrontendError> {
    let lines = lex_frontend_lines(src);
    if lines.is_empty() || lines[0].1 != ["!N2"] {
        return Err(FrontendError::at_line(
            FrontendErrorKind::ParseError,
            lines.first().map_or(1, |x| x.0),
            "expected `!N2` header on first active line",
        ));
    }

    let mut cells: Vec<String> = Vec::new();
    let mut schemas: Vec<Vec<String>> = Vec::new();
    let mut emitted_fns: Vec<String> = Vec::new();
    let mut existing_fn_names: HashSet<String> = HashSet::new();
    let mut needs_validate = false;
    let mut needs_is_ascii = false;

    // Pre-scan function signatures to record which parameters require validated `str`.
    let mut fn_str_params: HashMap<String, Vec<bool>> = HashMap::new();
    {
        let mut scan = 1usize;
        while scan < lines.len() {
            let (lno, ref t) = lines[scan];
            if t[0] == "fn" {
                let hdr = parse_fn_header(lno, t)?;
                let mask: Vec<bool> = hdr
                    .params
                    .iter()
                    .map(|(_, ty)| ty.trim() == "str")
                    .collect();
                fn_str_params.insert(hdr.name_spec, mask);
                scan += 1;
                let mut depth = 0usize;
                while scan < lines.len() {
                    let head = lines[scan].1[0];
                    scan += 1;
                    if head == "end" {
                        if depth == 0 {
                            break;
                        }
                        depth -= 1;
                    } else if matches!(head, "for_range" | "par_for" | "while_lt" | "if_cond") {
                        depth += 1;
                    }
                }
            } else {
                scan += 1;
            }
        }
    }

    let mut pos = 1usize;
    while pos < lines.len() {
        let (line_no, ref toks) = lines[pos];
        if toks[0].starts_with('~') {
            cells.push(toks.join(" "));
            pos += 1;
        } else if toks[0] == "schema" {
            let mut slines = vec![toks.join(" ")];
            pos += 1;
            while pos < lines.len() {
                let (_, ref st) = lines[pos];
                pos += 1;
                if st[0] == "end" {
                    slines.push("end".to_string());
                    break;
                }
                slines.push(format!("  {}", st.join(" ")));
            }
            schemas.push(slines);
        } else if toks[0] == "fn" {
            let header = parse_fn_header(line_no, toks)?;
            existing_fn_names.insert(header.name_spec.clone());
            if header.ret_type.trim() == "str" {
                return Err(FrontendError::at_line(
                    FrontendErrorKind::Utf8TypeError,
                    line_no,
                    format!(
                        "function `{}` cannot return borrowed capability `str` (return `usize`, `bool`, or `res<usize, u32>` instead)",
                        header.name_spec
                    ),
                ));
            }

            let mut reg_caps: HashMap<String, RegCap> = HashMap::new();
            let mut lowered_params = Vec::with_capacity(header.params.len());
            for (r, ty) in &header.params {
                let cap = classify_cap(ty);
                let lowered_ty = if cap == RegCap::Str {
                    "ro<u8>"
                } else {
                    ty.as_str()
                };
                reg_caps.insert(r.clone(), cap);
                lowered_params.push(format!("{r}:{lowered_ty}"));
            }

            pos += 1;
            let mut depth = 0usize;
            let mut fn_out = String::new();
            let p_str = lowered_params.join(" ");
            let p_sp = if p_str.is_empty() { "" } else { " " };
            fn_out.push_str(&format!(
                "fn {}{p_sp}{p_str} -> {}\n",
                header.name_spec, header.ret_type
            ));

            while pos < lines.len() {
                let (bl, ref bt) = lines[pos];
                pos += 1;
                let head = bt[0];
                if head == "end" {
                    if depth == 0 {
                        fn_out.push_str("end\n");
                        break;
                    }
                    depth -= 1;
                    fn_out.push_str("  end\n");
                    continue;
                }
                if matches!(head, "for_range" | "par_for" | "while_lt" | "if_cond") {
                    depth += 1;
                    fn_out.push_str("  ");
                    fn_out.push_str(&bt.join(" "));
                    fn_out.push('\n');
                    continue;
                }

                // Track non-`=` binding capabilities (`col_ro`, `col_mut`, `arena_alloc`, `split_mut`).
                if matches!(head, "col_ro" | "col_mut" | "arena_alloc") && bt.len() >= 2 {
                    if let Some((r, ty)) = bt[1].split_once(':') {
                        reg_caps.insert(r.to_string(), classify_cap(ty));
                    }
                } else if head == "split_mut" && bt.len() == 6 {
                    if let Some(cap) = reg_caps.get(bt[1]).cloned() {
                        reg_caps.insert(bt[4].to_string(), cap.clone());
                        reg_caps.insert(bt[5].to_string(), cap);
                    }
                } else if head == "var" && bt.len() >= 2 {
                    if let Some((r, ty)) = bt[1].split_once(':') {
                        if ty.trim() == "str" {
                            return Err(FrontendError::at_line(
                                FrontendErrorKind::Utf8TypeError,
                                bl,
                                "`str` is an immutable slice capability and cannot be declared as `var`",
                            ));
                        }
                        reg_caps.insert(r.to_string(), classify_cap(ty));
                    }
                } else if head == "call" && bt.len() >= 2 {
                    verify_call_str_args(bl, bt[1], &bt[2..], &fn_str_params, &reg_caps)?;
                }

                // Handle `%dst:ty = str_validate / str_len / str_byte / str_is_ascii / call ...`
                if head.starts_with('%') && bt.len() >= 3 && bt[1] == "=" {
                    let (dst_reg, dst_ty) = head.split_once(':').ok_or_else(|| {
                        FrontendError::at_line(
                            FrontendErrorKind::ParseError,
                            bl,
                            format!("SSA binding `{head}` must declare `%<id>:<type>`"),
                        )
                    })?;
                    if dst_ty.trim() == "str" {
                        return Err(FrontendError::at_line(
                            FrontendErrorKind::Utf8TypeError,
                            bl,
                            "`str` cannot be constructed as an SSA value binding; pass `str` as a function capability parameter",
                        ));
                    }
                    reg_caps.insert(dst_reg.to_string(), classify_cap(dst_ty));

                    match bt[2] {
                        "call" if bt.len() >= 4 => {
                            verify_call_str_args(bl, bt[3], &bt[4..], &fn_str_params, &reg_caps)?;
                        }
                        "str_validate" => {
                            if bt.len() != 4 {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::Utf8TypeError,
                                    bl,
                                    "syntax: `%dst:res<usize, u32> = str_validate %bytes`",
                                ));
                            }
                            if !is_res_usize_u32(dst_ty) {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::Utf8TypeError,
                                    bl,
                                    format!(
                                        "`str_validate` returns `res<usize, u32>`, got `{dst_ty}`"
                                    ),
                                ));
                            }
                            let arg = bt[3];
                            match reg_caps.get(arg) {
                                Some(RegCap::RoU8 | RegCap::MutU8 | RegCap::Str) => {}
                                Some(RegCap::Other(o)) => {
                                    return Err(FrontendError::at_line(
                                        FrontendErrorKind::Utf8TypeError,
                                        bl,
                                        format!(
                                            "`str_validate` expects `ro<u8>`, `mut<u8>`, or `str`, got `{arg}` of type `{o}`"
                                        ),
                                    ));
                                }
                                None => {
                                    return Err(FrontendError::at_line(
                                        FrontendErrorKind::Utf8TypeError,
                                        bl,
                                        format!(
                                            "`str_validate` argument `{arg}` is not a defined byte slice register"
                                        ),
                                    ));
                                }
                            }
                            needs_validate = true;
                            fn_out.push_str(&format!(
                                "  {dst_reg}:res<usize, u32> = call {UTF8_VALIDATE_HELPER_NAME} {arg}\n"
                            ));
                            continue;
                        }
                        "str_len" => {
                            if bt.len() != 4 {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::Utf8TypeError,
                                    bl,
                                    "syntax: `%dst:usize = str_len %s`",
                                ));
                            }
                            if dst_ty.trim() != "usize" {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::Utf8TypeError,
                                    bl,
                                    format!("`str_len` returns `usize`, got `{dst_ty}`"),
                                ));
                            }
                            require_str_cap(bl, "str_len", bt[3], &reg_caps)?;
                            fn_out.push_str(&format!("  {dst_reg}:usize = len {}\n", bt[3]));
                            continue;
                        }
                        "str_byte" => {
                            if bt.len() != 5 {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::Utf8TypeError,
                                    bl,
                                    "syntax: `%dst:u8 = str_byte %s <idx>`",
                                ));
                            }
                            if dst_ty.trim() != "u8" {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::Utf8TypeError,
                                    bl,
                                    format!("`str_byte` returns `u8`, got `{dst_ty}`"),
                                ));
                            }
                            require_str_cap(bl, "str_byte", bt[3], &reg_caps)?;
                            fn_out.push_str(&format!("  {dst_reg}:u8 = ld {} {}\n", bt[3], bt[4]));
                            continue;
                        }
                        "str_is_ascii" => {
                            if bt.len() != 4 {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::Utf8TypeError,
                                    bl,
                                    "syntax: `%dst:bool = str_is_ascii %s`",
                                ));
                            }
                            if dst_ty.trim() != "bool" {
                                return Err(FrontendError::at_line(
                                    FrontendErrorKind::Utf8TypeError,
                                    bl,
                                    format!("`str_is_ascii` returns `bool`, got `{dst_ty}`"),
                                ));
                            }
                            require_str_cap(bl, "str_is_ascii", bt[3], &reg_caps)?;
                            needs_is_ascii = true;
                            fn_out.push_str(&format!(
                                "  {dst_reg}:bool = call {STR_IS_ASCII_HELPER_NAME} {}\n",
                                bt[3]
                            ));
                            continue;
                        }
                        _ => {}
                    }
                }

                fn_out.push_str("  ");
                fn_out.push_str(&bt.join(" "));
                fn_out.push('\n');
            }
            emitted_fns.push(fn_out);
        } else {
            return Err(FrontendError::at_line(
                FrontendErrorKind::ParseError,
                line_no,
                format!("unexpected top-level token `{}`", toks[0]),
            ));
        }
    }

    let mut out = String::new();
    out.push_str("!N2\n");
    for c in cells {
        out.push_str(&c);
        out.push('\n');
    }
    for s in schemas {
        for l in s {
            out.push_str(&l);
            out.push('\n');
        }
        out.push('\n');
    }
    if needs_validate && !existing_fn_names.contains(UTF8_VALIDATE_HELPER_NAME) {
        out.push_str(UTF8_VALIDATE_FN);
        out.push('\n');
    }
    if needs_is_ascii && !existing_fn_names.contains(STR_IS_ASCII_HELPER_NAME) {
        out.push_str(STR_IS_ASCII_FN);
        out.push('\n');
    }
    for f in emitted_fns {
        out.push_str(&f);
        out.push('\n');
    }

    Ok(out)
}

fn require_str_cap(
    line_no: usize,
    op: &str,
    arg: &str,
    reg_caps: &HashMap<String, RegCap>,
) -> Result<(), FrontendError> {
    match reg_caps.get(arg) {
        Some(RegCap::Str) => Ok(()),
        Some(RegCap::RoU8) => Err(FrontendError::at_line(
            FrontendErrorKind::Utf8TypeError,
            line_no,
            format!(
                "`{op}` requires validated `str` capability, got unvalidated `ro<u8>` register `{arg}`"
            ),
        )),
        Some(RegCap::MutU8) => Err(FrontendError::at_line(
            FrontendErrorKind::Utf8TypeError,
            line_no,
            format!(
                "`{op}` requires validated `str` capability, got `mut<u8>` register `{arg}`"
            ),
        )),
        Some(RegCap::Other(o)) => Err(FrontendError::at_line(
            FrontendErrorKind::Utf8TypeError,
            line_no,
            format!("`{op}` requires `str` capability, got `{arg}` of type `{o}`"),
        )),
        None => Err(FrontendError::at_line(
            FrontendErrorKind::Utf8TypeError,
            line_no,
            format!("`{op}` argument `{arg}` is not a defined `str` register"),
        )),
    }
}

fn verify_call_str_args(
    line_no: usize,
    callee: &str,
    args: &[&str],
    fn_str_params: &HashMap<String, Vec<bool>>,
    reg_caps: &HashMap<String, RegCap>,
) -> Result<(), FrontendError> {
    let Some(mask) = fn_str_params.get(callee) else {
        return Ok(());
    };
    for (i, (&requires_str, &arg)) in mask.iter().zip(args.iter()).enumerate() {
        if requires_str {
            require_str_cap(line_no, &format!("call {callee} arg #{i}"), arg, reg_caps)?;
        }
    }
    Ok(())
}
