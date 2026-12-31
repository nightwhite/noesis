//! Embedded ACID Persistent Key-Value Store (`noesis::data_std::kv`).
//!
//! Zero external Cargo dependencies:
//! - Append-only binary Write-Ahead Log (`NKV1`) with per-record CRC32 integrity verification
//! - Ordered in-memory `BTreeMap<Vec<u8>, Vec<u8>>` for O(log N) lookup & lexicographical prefix/range scans
//! - Deterministic crash recovery that cleanly truncates torn/corrupted WAL tails
//! - Atomic snapshot compaction (`*.tmp` + `sync_all` + atomic `rename`)

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::sec_std::compress::crc32;

const WAL_MAGIC: [u8; 4] = *b"NKV1";
const OP_PUT: u8 = 1;
const OP_DEL: u8 = 2;
const HEADER_LEN: usize = 4 + 1 + 4 + 4; // magic + op + klen + vlen = 13 bytes

/// Options controlling [`NoesisKv`] durability.
#[derive(Debug, Clone, Copy)]
pub struct KvOptions {
    /// When `true`, calls `sync_data()` after every write/batch for strict ACID durability.
    pub sync_on_write: bool,
}

impl KvOptions {
    pub const fn durable() -> Self {
        Self {
            sync_on_write: true,
        }
    }

    pub const fn fast_buffered() -> Self {
        Self {
            sync_on_write: false,
        }
    }
}

impl Default for KvOptions {
    fn default() -> Self {
        Self::durable()
    }
}

/// Recovery & storage telemetry for an opened [`NoesisKv`] instance.
#[derive(Debug, Clone, Copy, Default)]
pub struct KvStats {
    pub recovered_records: usize,
    pub truncated_tail_bytes: u64,
    pub live_keys: usize,
}

/// Embedded ACID WAL-backed persistent ordered Key-Value store.
pub struct NoesisKv {
    path: PathBuf,
    opts: KvOptions,
    wal: File,
    map: BTreeMap<Vec<u8>, Vec<u8>>,
    stats: KvStats,
}

impl NoesisKv {
    /// Opens or creates a persistent WAL database at `path`, replaying all CRC32-valid
    /// records and truncating any torn tail left by an abrupt crash.
    pub fn open(path: &Path, opts: KvOptions) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let mut map = BTreeMap::new();
        let mut recovered_records = 0usize;
        let mut truncated_tail_bytes = 0u64;

        if path.is_file() {
            let bytes = fs::read(path)?;
            let mut pos = 0usize;
            while pos + HEADER_LEN + 4 <= bytes.len() {
                if bytes[pos..pos + 4] != WAL_MAGIC {
                    break;
                }
                let op = bytes[pos + 4];
                let klen = u32::from_le_bytes(bytes[pos + 5..pos + 9].try_into().unwrap()) as usize;
                let vlen =
                    u32::from_le_bytes(bytes[pos + 9..pos + 13].try_into().unwrap()) as usize;
                let Some(rec_len) = HEADER_LEN
                    .checked_add(klen)
                    .and_then(|x| x.checked_add(vlen))
                    .and_then(|x| x.checked_add(4))
                else {
                    break;
                };
                if pos + rec_len > bytes.len() {
                    break;
                }
                let body_end = pos + HEADER_LEN + klen + vlen;
                let expected_crc =
                    u32::from_le_bytes(bytes[body_end..body_end + 4].try_into().unwrap());
                let actual_crc = crc32(&bytes[pos..body_end]);
                if actual_crc != expected_crc {
                    break;
                }
                let key = bytes[pos + HEADER_LEN..pos + HEADER_LEN + klen].to_vec();
                let val = bytes[pos + HEADER_LEN + klen..body_end].to_vec();
                match op {
                    OP_PUT => {
                        map.insert(key, val);
                    }
                    OP_DEL => {
                        map.remove(&key);
                    }
                    _ => break,
                }
                recovered_records += 1;
                pos += rec_len;
            }
            if pos < bytes.len() {
                truncated_tail_bytes = (bytes.len() - pos) as u64;
                let f = OpenOptions::new().write(true).open(path)?;
                f.set_len(pos as u64)?;
                f.sync_all()?;
            }
        }

        let wal = OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(path)?;

        let stats = KvStats {
            recovered_records,
            truncated_tail_bytes,
            live_keys: map.len(),
        };
        Ok(Self {
            path: path.to_path_buf(),
            opts,
            wal,
            map,
            stats,
        })
    }

    pub fn stats(&self) -> KvStats {
        KvStats {
            live_keys: self.map.len(),
            ..self.stats
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn get(&self, key: &[u8]) -> Option<&[u8]> {
        self.map.get(key).map(|v| v.as_slice())
    }

    pub fn put(&mut self, key: &[u8], val: &[u8]) -> io::Result<()> {
        let rec = encode_wal_record(OP_PUT, key, val);
        self.wal.write_all(&rec)?;
        if self.opts.sync_on_write {
            self.wal.sync_data()?;
        }
        self.map.insert(key.to_vec(), val.to_vec());
        Ok(())
    }

    pub fn put_batch(&mut self, entries: &[(&[u8], &[u8])]) -> io::Result<()> {
        let mut buf = Vec::new();
        for &(k, v) in entries {
            buf.extend_from_slice(&encode_wal_record(OP_PUT, k, v));
        }
        self.wal.write_all(&buf)?;
        if self.opts.sync_on_write {
            self.wal.sync_data()?;
        }
        for &(k, v) in entries {
            self.map.insert(k.to_vec(), v.to_vec());
        }
        Ok(())
    }

    pub fn delete(&mut self, key: &[u8]) -> io::Result<bool> {
        let existed = self.map.remove(key).is_some();
        let rec = encode_wal_record(OP_DEL, key, &[]);
        self.wal.write_all(&rec)?;
        if self.opts.sync_on_write {
            self.wal.sync_data()?;
        }
        Ok(existed)
    }

    /// Returns all `(key, value)` pairs whose key starts with `prefix` in lexicographical order.
    pub fn scan_prefix(&self, prefix: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
        let mut out = Vec::new();
        for (k, v) in self.map.range(prefix.to_vec()..) {
            if !k.starts_with(prefix) {
                break;
            }
            out.push((k.clone(), v.clone()));
        }
        out
    }

    /// Lists all live `(key, value)` pairs in sorted order.
    pub fn list_all(&self) -> Vec<(Vec<u8>, Vec<u8>)> {
        self.map
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// Rewrites the WAL into a minimal atomic snapshot containing only live keys.
    pub fn compact(&mut self) -> io::Result<()> {
        let tmp_path = self.path.with_extension("nkv.compact.tmp");
        {
            let mut f = File::create(&tmp_path)?;
            let mut buf = Vec::new();
            for (k, v) in &self.map {
                buf.extend_from_slice(&encode_wal_record(OP_PUT, k, v));
            }
            f.write_all(&buf)?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, &self.path)?;
        self.wal = OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(&self.path)?;
        Ok(())
    }
}

fn encode_wal_record(op: u8, key: &[u8], val: &[u8]) -> Vec<u8> {
    let mut rec = Vec::with_capacity(HEADER_LEN + key.len() + val.len() + 4);
    rec.extend_from_slice(&WAL_MAGIC);
    rec.push(op);
    rec.extend_from_slice(&(key.len() as u32).to_le_bytes());
    rec.extend_from_slice(&(val.len() as u32).to_le_bytes());
    rec.extend_from_slice(key);
    rec.extend_from_slice(val);
    let c = crc32(&rec);
    rec.extend_from_slice(&c.to_le_bytes());
    rec
}
