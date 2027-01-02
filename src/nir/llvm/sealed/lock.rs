//! Canonical, bounded SDK manifest. The operator selection is the only trust
//! input: never load the expected BLAKE3 digest from the SDK itself.
use crate::nir::blake3_256;
use std::{io, path::PathBuf};

pub(super) const LOCK_LIMIT: usize = 64 * 1024;
pub(super) const ROLE_NAMES: [&str; 10] = [
    "clang",
    "lld",
    "crt1.o",
    "crti.o",
    "crtbeginT.o",
    "libgcc.a",
    "libgcc_eh.a",
    "libc.a",
    "crtend.o",
    "crtn.o",
];
const HEADER: &str = "noesis-sealed-llvm-v1\ntarget x86_64-pc-linux-gnu\ncpu x86-64\n";

pub(super) fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn hex32(text: &str) -> io::Result<[u8; 32]> {
    fn nibble(byte: u8) -> io::Result<u8> {
        match byte {
            b'0'..=b'9' => Ok(byte - b'0'),
            b'a'..=b'f' => Ok(byte - b'a' + 10),
            _ => Err(invalid("expected lowercase hex digest")),
        }
    }
    if text.len() != 64 {
        return Err(invalid("expected 32-byte digest"));
    }
    let mut out = [0; 32];
    for (dst, pair) in out.iter_mut().zip(text.as_bytes().chunks_exact(2)) {
        *dst = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Ok(out)
}

pub(super) struct ProfileSpec {
    pub(super) root: PathBuf,
    pin: [u8; 32],
}

impl ProfileSpec {
    pub(super) fn parse(selection: &str) -> io::Result<Self> {
        let (pin, root) = selection
            .split_once(':')
            .ok_or_else(|| invalid("missing operator pin or SDK root"))?;
        // Do not normalize a traversal or alias to an apparently safe path.
        let tail = root
            .strip_prefix('/')
            .ok_or_else(|| invalid("SDK root must be absolute"))?;
        if root.len() >= 4096
            || root.bytes().any(|b| b.is_ascii_control())
            || tail.split('/').any(|part| matches!(part, "" | "." | ".."))
        {
            return Err(invalid("expected canonical absolute SDK directory"));
        }
        Ok(Self {
            root: PathBuf::from(root),
            pin: hex32(pin)?,
        })
    }

    pub(super) fn authenticate(&self, bytes: &[u8]) -> io::Result<Vec<Row>> {
        if bytes.len() > LOCK_LIMIT {
            return Err(invalid("profile.lock exceeds size limit"));
        }
        if blake3_256(bytes) != self.pin {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "profile.lock does not match operator pin",
            ));
        }
        let text = std::str::from_utf8(bytes).map_err(|_| invalid("invalid lock encoding"))?;
        let body = text
            .strip_prefix(HEADER)
            .and_then(|s| s.strip_suffix('\n'))
            .ok_or_else(|| invalid("invalid profile.lock header or termination"))?;
        let mut lines = body.split('\n');
        let mut rows = Vec::with_capacity(ROLE_NAMES.len());
        for expected in ROLE_NAMES {
            let mut fields = lines
                .next()
                .ok_or_else(|| invalid("missing role"))?
                .split(' ');
            if fields.next() != Some("role") || fields.next() != Some(expected) {
                return Err(invalid("missing, repeated, unknown or out-of-order role"));
            }
            let decimal = fields
                .next()
                .ok_or_else(|| invalid("missing role length"))?;
            if decimal.starts_with('0') || !decimal.bytes().all(|b| b.is_ascii_digit()) {
                return Err(invalid("noncanonical role length"));
            }
            let length = decimal
                .parse::<u64>()
                .map_err(|_| invalid("invalid role length"))?;
            if fields.next() != Some("sha256") {
                return Err(invalid("expected SHA256 verity digest"));
            }
            let digest = hex32(
                fields
                    .next()
                    .ok_or_else(|| invalid("missing verity digest"))?,
            )?;
            if fields.next().is_some() {
                return Err(invalid("extra role fields"));
            }
            rows.push(Row { length, digest });
        }
        if lines.next().is_some() {
            return Err(invalid("extra profile.lock rows"));
        }
        Ok(rows)
    }
}

pub(super) struct Row {
    pub(super) length: u64,
    pub(super) digest: [u8; 32],
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::nir::{blake3_256, digest_to_hex};

    const HEX: &str = "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef";
    // Deliberately independent of the parser's code-defined inventory.
    pub(in super::super) fn fixture() -> String {
        let mut text =
            "noesis-sealed-llvm-v1\ntarget x86_64-pc-linux-gnu\ncpu x86-64\n".to_string();
        for name in [
            "clang",
            "lld",
            "crt1.o",
            "crti.o",
            "crtbeginT.o",
            "libgcc.a",
            "libgcc_eh.a",
            "libc.a",
            "crtend.o",
            "crtn.o",
        ] {
            text += &format!("role {name} 17 sha256 {HEX}\n");
        }
        text
    }
    pub(in super::super) fn pinned(bytes: &[u8], root: &str) -> ProfileSpec {
        ProfileSpec::parse(&format!("{}:{root}", digest_to_hex(&blake3_256(bytes)))).unwrap()
    }
    #[test]
    fn accepts_only_an_independently_pinned_canonical_lock() {
        let lock = fixture();
        let spec = pinned(lock.as_bytes(), "/valid/sdk");
        let rows = spec.authenticate(lock.as_bytes()).unwrap();
        assert_eq!(rows.len(), 10);
        assert_eq!(rows[2].length, 17);
        assert_eq!(rows[2].digest[..4], [0x12, 0x34, 0x56, 0x78]);
        // If pin precedence regresses, malformed content will leak through to parsing.
        let e = spec.authenticate(b"replacement").err().unwrap();
        assert_eq!(e.kind(), io::ErrorKind::PermissionDenied);
    }
    #[test]
    fn rejects_noncanonical_selections_and_unsafe_roots() {
        let canonical = format!("{HEX}:/valid/sdk");
        assert!(ProfileSpec::parse(&canonical).is_ok());
        for bad in [
            format!("{HEX}:relative"),
            format!("{HEX}:/a/../b"),
            format!("{HEX}:/a/./b"),
            format!("{HEX}:/a//b"),
            format!("{HEX}:/a/"),
            format!("{HEX}:/a\0b"),
            format!("{HEX}:/a\nb"),
            format!("{}:/a", HEX.to_uppercase()),
            format!("0{HEX}:/a"),
            format!("{}:/a", &HEX[..63]),
            format!("{HEX}/a"),
        ] {
            assert!(ProfileSpec::parse(&bad).is_err(), "{bad:?}");
        }
    }
    #[test]
    fn rejects_wrong_version_inventory_spacing_algorithm_lengths_and_extra_bytes() {
        let f = fixture();
        let mut bad = vec![
            f.replace("llvm-v1", "llvm-v2"),
            f.replace("x86_64-pc-linux-gnu", "native"),
            f.replace("x86-64", "native"),
            f.replace("role lld ", "role clang "),
            f.replace("role clang ", "role ../clang "),
            f.replace("role clang ", "role  clang "),
            f.replace("sha256", "sha512"),
            f.replace(" 17 ", " 017 "),
            f.replace(" 17 ", " +17 "),
            f.replace(" 17 ", " 0 "),
            f.replace(" 17 ", " 18446744073709551616 "),
            f.replace(HEX, &HEX.to_uppercase()),
            f.replace(HEX, &HEX[..62]),
            f.replace('\n', "\r\n"),
            f.trim_end().to_owned(),
            format!("{f}\n"),
            format!("{f}role other 17 sha256 {HEX}\n"),
            f.replace(&format!("role lld 17 sha256 {HEX}\n"), ""),
            f.replace("clang", "cláng"),
            format!("{f}{}", " ".repeat(65536)),
        ];
        let mut lines: Vec<_> = f.lines().collect();
        lines.swap(3, 4);
        bad.push(lines.join("\n") + "\n");
        for text in bad {
            assert!(pinned(text.as_bytes(), "/sdk")
                .authenticate(text.as_bytes())
                .is_err());
        }
    }
}
