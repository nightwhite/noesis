//! `noesis::prod_net::tls_ffi` — Dynamic `trusted [ffi]` OpenSSL/BoringSSL Loader & TLS Stream.
//!
//! Dynamically resolves system OpenSSL / BoringSSL (`libssl.so.3`, `libssl.so.1.1`, `libssl.dylib`)
//! via POSIX `dlopen`/`dlsym` on Unix with **zero Cargo crate dependencies**, and transparently
//! falls back to Noesis's zero-`unsafe` pure-Rust RFC 8446 TLS 1.3 implementation
//! ([`crate::sec_std::tls13`]) on Windows, when `libssl` is not installed, or when pinned
//! Ed25519 server identity / explicit pure-Rust fallback is configured.
//!
//! Supported production TLS features:
//! - RFC 6066 Server Name Indication (SNI) via `SSL_set_tlsext_host_name` (`SSL_ctrl`)
//! - RFC 7301 ALPN protocol list wire encoding (`["h2", "http/1.1"]`) via `SSL_CTX_set_alpn_protos`
//! - X.509 CA chain verification enabled by default via `SSL_CTX_set_default_verify_paths`,
//!   custom CA PEM bundle injection (`X509_STORE_add_cert`), and `SSL_CTX_load_verify_locations`
//! - X.509 hostname verification enabled by default via `X509_VERIFY_PARAM_set1_host`
//! - Runtime [`TlsProvider::probe`] diagnostics & live [`TlsStream`] client/server handshakes.

use std::fmt;
use std::io::{self, Read, Write};
use std::net::TcpStream;

use crate::sec_std::tls13::{
    TlsClientConfig as PureTlsClientConfig, TlsError as PureTlsError, TlsServerIdentity,
    TlsStream as PureTlsStream, TlsTransport,
};

// =============================================================================
// 1. Error & Configuration Types
// =============================================================================

/// Errors returned by dynamic OpenSSL FFI loading, TLS configuration, or handshakes.
#[derive(Debug)]
pub enum TlsFfiError {
    /// Underlying socket I/O error.
    Io(io::Error),
    /// Pure-Rust `sec_std::tls13` fallback error.
    PureRust(PureTlsError),
    /// System OpenSSL/BoringSSL shared library is unavailable on this host.
    OpenSslUnavailable(String),
    /// Invalid TLS configuration (empty ALPN token, NUL byte in hostname, etc.).
    InvalidConfig(String),
    /// OpenSSL C API returned an error during context setup, handshake, or I/O.
    OpenSslError(String),
}

impl fmt::Display for TlsFfiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "TLS I/O error: {e}"),
            Self::PureRust(e) => write!(f, "TLS pure-Rust fallback error: {e}"),
            Self::OpenSslUnavailable(msg) => write!(f, "OpenSSL FFI unavailable: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid TLS config: {msg}"),
            Self::OpenSslError(msg) => write!(f, "OpenSSL FFI error: {msg}"),
        }
    }
}

impl std::error::Error for TlsFfiError {}

impl From<io::Error> for TlsFfiError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<PureTlsError> for TlsFfiError {
    fn from(err: PureTlsError) -> Self {
        Self::PureRust(err)
    }
}

/// X.509 certificate verification policy for outbound TLS connections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsVerifyMode {
    /// Verify the X.509 CA chain AND match the peer certificate against `sni_hostname` (default).
    VerifyPeerAndHostname,
    /// Verify the X.509 CA chain without hostname checking.
    VerifyPeerOnly,
    /// Disable peer certificate verification (ONLY for local testing; unsafe in production).
    InsecureNoVerify,
}

/// Selected TLS provider backend reported by [`TlsProvider::probe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TlsBackendKind {
    /// Dynamically loaded system OpenSSL / BoringSSL shared library.
    OpenSslFfi { library: String, version: String },
    /// Pure-Rust zero-dependency RFC 8446 TLS 1.3 fallback (`noesis::sec_std::tls13`).
    PureRustTls13Fallback,
}

/// Runtime diagnostic report describing available TLS backends and capabilities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TlsProvider {
    pub backend: TlsBackendKind,
    pub openssl_available: bool,
    pub supports_x509_ca_verify: bool,
    pub supports_sni: bool,
    pub supports_alpn: bool,
    pub probed_libraries: Vec<String>,
}

impl TlsProvider {
    /// Probes the host operating system for OpenSSL/BoringSSL via `dlopen` (Unix) or reports
    /// the pure-Rust `sec_std::tls13` fallback (Windows / hosts without `libssl`).
    pub fn probe() -> Self {
        openssl_dl::probe_provider()
    }
}

/// Production TLS client configuration supporting SNI, ALPN, X.509 CA roots, and fallback pinning.
#[derive(Debug, Clone)]
pub struct TlsConfig {
    /// RFC 6066 SNI hostname (also used for X.509 hostname verification).
    pub sni_hostname: Option<String>,
    /// RFC 7301 ALPN protocol preference list (default: `["h2", "http/1.1"]`).
    pub alpn_protocols: Vec<String>,
    /// Certificate verification mode (default: [`TlsVerifyMode::VerifyPeerAndHostname`]).
    pub verify_mode: TlsVerifyMode,
    /// Whether to load the OS/OpenSSL default CA trust store (`SSL_CTX_set_default_verify_paths`).
    pub use_system_ca_roots: bool,
    /// Optional in-memory PEM-encoded root CA certificate(s) to trust.
    pub custom_ca_pem: Option<Vec<u8>>,
    /// Optional path to a PEM CA bundle file (`SSL_CTX_load_verify_locations`).
    pub ca_file_path: Option<String>,
    /// Optional pinned Ed25519 public key for the pure-Rust `sec_std::tls13` fallback.
    pub pinned_ed25519_key: Option<[u8; 32]>,
    /// Force using the pure-Rust `sec_std::tls13` fallback even when system `libssl` is present.
    pub prefer_pure_rust_fallback: bool,
}

impl TlsConfig {
    /// Creates a hardened production [`TlsConfig`] targeting `sni_hostname` with:
    /// - ALPN `["h2", "http/1.1"]`
    /// - X.509 CA chain + hostname verification enabled by default
    /// - OS default CA trust paths enabled
    pub fn new(sni_hostname: impl Into<String>) -> Self {
        Self {
            sni_hostname: Some(sni_hostname.into()),
            alpn_protocols: vec!["h2".to_string(), "http/1.1".to_string()],
            verify_mode: TlsVerifyMode::VerifyPeerAndHostname,
            use_system_ca_roots: true,
            custom_ca_pem: None,
            ca_file_path: None,
            pinned_ed25519_key: None,
            prefer_pure_rust_fallback: false,
        }
    }

    /// Overrides the advertised ALPN protocol list (e.g. `["http/1.1"]` or `["h2", "http/1.1"]`).
    pub fn with_alpn<I, S>(mut self, protocols: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.alpn_protocols = protocols.into_iter().map(Into::into).collect();
        self
    }

    /// Overrides X.509 verification mode.
    pub fn with_verify_mode(mut self, mode: TlsVerifyMode) -> Self {
        self.verify_mode = mode;
        self
    }

    /// Configures whether OpenSSL should load default OS CA root paths.
    pub fn with_system_ca_roots(mut self, enabled: bool) -> Self {
        self.use_system_ca_roots = enabled;
        self
    }

    /// Adds one or more PEM-encoded CA certificates in memory.
    pub fn with_custom_ca_pem(mut self, pem: impl Into<Vec<u8>>) -> Self {
        self.custom_ca_pem = Some(pem.into());
        self
    }

    /// Configures a CA bundle file path for `SSL_CTX_load_verify_locations`.
    pub fn with_ca_file(mut self, path: impl Into<String>) -> Self {
        self.ca_file_path = Some(path.into());
        self
    }

    /// Pins a server Ed25519 public key for the zero-dep `sec_std::tls13` fallback.
    pub fn with_pinned_ed25519_key(mut self, key: [u8; 32]) -> Self {
        self.pinned_ed25519_key = Some(key);
        self
    }

    /// Forces the zero-dep pure-Rust `sec_std::tls13` fallback even if `libssl` is available.
    pub fn with_pure_rust_fallback(mut self, prefer: bool) -> Self {
        self.prefer_pure_rust_fallback = prefer;
        self
    }

    /// Encodes `self.alpn_protocols` into RFC 7301 length-prefixed wire format
    /// (e.g. `["h2", "http/1.1"]` -> `b"\x02h2\x08http/1.1"`).
    pub fn encode_alpn_wire(&self) -> Result<Vec<u8>, TlsFfiError> {
        encode_alpn_wire(&self.alpn_protocols)
    }
}

/// Encodes a slice of ALPN protocol identifiers into RFC 7301 length-prefixed wire bytes.
pub fn encode_alpn_wire(protocols: &[String]) -> Result<Vec<u8>, TlsFfiError> {
    let mut out = Vec::new();
    for proto in protocols {
        let bytes = proto.as_bytes();
        if bytes.is_empty() || bytes.len() > 255 {
            return Err(TlsFfiError::InvalidConfig(format!(
                "ALPN protocol length must be 1..=255 bytes, got {}",
                bytes.len()
            )));
        }
        out.push(bytes.len() as u8);
        out.extend_from_slice(bytes);
    }
    Ok(out)
}

/// Decodes RFC 7301 length-prefixed ALPN wire bytes into protocol names.
pub fn decode_alpn_wire(wire: &[u8]) -> Result<Vec<String>, TlsFfiError> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < wire.len() {
        let len = usize::from(wire[i]);
        i += 1;
        if len == 0 || i + len > wire.len() {
            return Err(TlsFfiError::InvalidConfig(
                "truncated or zero-length ALPN wire entry".to_string(),
            ));
        }
        let s = std::str::from_utf8(&wire[i..i + len])
            .map_err(|_| TlsFfiError::InvalidConfig("non-UTF-8 ALPN protocol token".to_string()))?;
        out.push(s.to_string());
        i += len;
    }
    Ok(out)
}

/// Verification report produced by [`OpenSslContext::probe_client_setup`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenSslSetupReport {
    pub library: String,
    pub version: String,
    pub verify_mode: TlsVerifyMode,
    pub default_ca_paths_loaded: bool,
    pub custom_ca_certs_loaded: usize,
    pub alpn_configured: bool,
    pub sni_configured: bool,
    pub hostname_verify_configured: bool,
}

/// RAII wrapper around a dynamically loaded OpenSSL `SSL_CTX*`.
pub struct OpenSslContext {
    inner: openssl_dl::OwnedSslCtx,
}

impl OpenSslContext {
    /// Creates a configured client `SSL_CTX` using system OpenSSL/BoringSSL.
    pub fn new_client(config: &TlsConfig) -> Result<Self, TlsFfiError> {
        let (ctx, _) = openssl_dl::create_client_ctx(config)?;
        Ok(Self { inner: ctx })
    }

    /// Creates a configured server `SSL_CTX` loading PEM certificate & private key files.
    pub fn new_server(
        cert_pem_path: &str,
        key_pem_path: &str,
        alpn_protocols: &[String],
    ) -> Result<Self, TlsFfiError> {
        let ctx = openssl_dl::create_server_ctx(cert_pem_path, key_pem_path, alpn_protocols)?;
        Ok(Self { inner: ctx })
    }

    /// Exercises a live OpenSSL `SSL_CTX_new` + `SSL_CTX_set_default_verify_paths` +
    /// `SSL_CTX_set_alpn_protos` + `SSL_new` + `SSL_set_tlsext_host_name` +
    /// `X509_VERIFY_PARAM_set1_host` configuration sequence and cleanly releases all resources.
    pub fn probe_client_setup(config: &TlsConfig) -> Result<OpenSslSetupReport, TlsFfiError> {
        openssl_dl::probe_client_setup(config)
    }
}

// =============================================================================
// 2. Pure-Rust Transport Adapter (`TcpStream` -> `sec_std::tls13::TlsTransport`)
// =============================================================================

/// Minimal [`TlsTransport`] wrapper over `std::net::TcpStream` for cross-platform
/// pure-Rust `sec_std::tls13` fallback support (including Windows).
pub struct StdTcpTransport {
    stream: TcpStream,
}

impl StdTcpTransport {
    /// Wraps a connected `std::net::TcpStream`.
    pub fn new(stream: TcpStream) -> Self {
        Self { stream }
    }
}

impl TlsTransport for StdTcpTransport {
    fn write_all_bytes(&mut self, buf: &[u8]) -> io::Result<()> {
        self.stream.write_all(buf)?;
        self.stream.flush()
    }

    fn read_some_bytes(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.stream.read(buf)
    }
}

// =============================================================================
// 3. Unified Live `TlsStream` (OpenSSL FFI or `sec_std::tls13` Fallback)
// =============================================================================

/// Live encrypted TLS stream backed either by dynamically loaded OpenSSL/BoringSSL
/// or by the zero-dependency pure-Rust `sec_std::tls13` fallback.
pub struct TlsStream {
    inner: TlsStreamInner,
}

enum TlsStreamInner {
    #[cfg(unix)]
    OpenSsl(openssl_dl::OpenSslStream),
    PureRust(Box<PureTlsStream<StdTcpTransport>>),
}

impl TlsStream {
    /// Performs a TLS client handshake over `stream` according to `config`.
    ///
    /// Uses system OpenSSL/BoringSSL via dynamic FFI when available and not overridden by
    /// `prefer_pure_rust_fallback` / `pinned_ed25519_key`; otherwise uses `sec_std::tls13`.
    pub fn connect_client(stream: TcpStream, config: &TlsConfig) -> Result<Self, TlsFfiError> {
        let use_fallback = config.prefer_pure_rust_fallback
            || config.pinned_ed25519_key.is_some()
            || !TlsProvider::probe().openssl_available;

        if !use_fallback {
            #[cfg(unix)]
            {
                let ssl_stream = openssl_dl::connect_client(stream, config)?;
                return Ok(Self {
                    inner: TlsStreamInner::OpenSsl(ssl_stream),
                });
            }
        }

        let sni = config
            .sni_hostname
            .clone()
            .unwrap_or_else(|| "localhost".to_string());
        let pure_cfg = if let Some(key) = config.pinned_ed25519_key {
            PureTlsClientConfig::pinned(sni, key)
        } else {
            PureTlsClientConfig {
                server_name: sni,
                trusted_public_keys: Vec::new(),
                verify_server_name: config.verify_mode == TlsVerifyMode::VerifyPeerAndHostname,
            }
        };
        let tls = PureTlsStream::client_handshake(StdTcpTransport::new(stream), &pure_cfg)?;
        Ok(Self {
            inner: TlsStreamInner::PureRust(Box::new(tls)),
        })
    }

    /// Performs a pure-Rust RFC 8446 TLS 1.3 server handshake using an Ed25519 identity.
    pub fn accept_server_ed25519(
        stream: TcpStream,
        identity: &TlsServerIdentity,
    ) -> Result<Self, TlsFfiError> {
        let tls = PureTlsStream::server_handshake(StdTcpTransport::new(stream), identity)?;
        Ok(Self {
            inner: TlsStreamInner::PureRust(Box::new(tls)),
        })
    }

    /// Performs a TLS server handshake via dynamically loaded OpenSSL/BoringSSL.
    pub fn accept_server_openssl(
        stream: TcpStream,
        ctx: &OpenSslContext,
    ) -> Result<Self, TlsFfiError> {
        #[cfg(unix)]
        {
            let ssl_stream = openssl_dl::accept_server(stream, &ctx.inner)?;
            Ok(Self {
                inner: TlsStreamInner::OpenSsl(ssl_stream),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = (stream, &ctx.inner);
            Err(TlsFfiError::OpenSslUnavailable(
                "dynamic OpenSSL dlopen is only supported on Unix hosts".to_string(),
            ))
        }
    }

    /// Returns the active backend identifier (`"openssl-ffi"` or `"sec_std::tls13"`).
    pub fn backend(&self) -> &'static str {
        match &self.inner {
            #[cfg(unix)]
            TlsStreamInner::OpenSsl(_) => "openssl-ffi",
            TlsStreamInner::PureRust(_) => "sec_std::tls13",
        }
    }

    /// Returns the ALPN protocol negotiated during handshake, if any.
    pub fn negotiated_alpn(&self) -> Option<&str> {
        match &self.inner {
            #[cfg(unix)]
            TlsStreamInner::OpenSsl(s) => s.negotiated_alpn.as_deref(),
            TlsStreamInner::PureRust(_) => None,
        }
    }
}

impl Read for TlsStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match &mut self.inner {
            #[cfg(unix)]
            TlsStreamInner::OpenSsl(s) => s.read(buf),
            TlsStreamInner::PureRust(s) => s
                .read_app_data(buf)
                .map_err(|e| io::Error::other(e.to_string())),
        }
    }
}

impl Write for TlsStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match &mut self.inner {
            #[cfg(unix)]
            TlsStreamInner::OpenSsl(s) => s.write(buf),
            TlsStreamInner::PureRust(s) => {
                s.write_app_data(buf)
                    .map_err(|e| io::Error::other(e.to_string()))?;
                Ok(buf.len())
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

// =============================================================================
// 4. Isolated `trusted [ffi]` Dynamic Loader (`dlopen`/`dlsym` on Unix)
// =============================================================================

#[cfg(unix)]
mod openssl_dl {
    use std::ffi::{c_char, c_int, c_long, c_uchar, c_uint, c_void, CStr, CString};
    use std::io;
    use std::net::TcpStream;
    use std::os::fd::AsRawFd;
    use std::ptr;
    use std::sync::OnceLock;

    use super::{
        OpenSslSetupReport, TlsBackendKind, TlsConfig, TlsFfiError, TlsProvider, TlsVerifyMode,
    };

    const RTLD_NOW: c_int = 2;
    const SSL_VERIFY_NONE: c_int = 0;
    const SSL_VERIFY_PEER: c_int = 1;
    const SSL_CTRL_SET_TLSEXT_HOSTNAME: c_int = 55;
    const TLSEXT_NAMETYPE_HOST_NAME: c_long = 0;
    const SSL_CTRL_SET_MIN_PROTO_VERSION: c_int = 123;
    const TLS1_2_VERSION: c_long = 0x0303;
    const SSL_FILETYPE_PEM: c_int = 1;
    const SSL_ERROR_ZERO_RETURN: c_int = 6;
    const OPENSSL_VERSION: c_int = 0;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    #[cfg(target_os = "macos")]
    const SSL_CANDIDATES: &[&str] = &[
        "libssl.3.dylib",
        "libssl.1.1.dylib",
        "libssl.dylib",
        "/opt/homebrew/opt/openssl@3/lib/libssl.3.dylib",
        "/usr/local/opt/openssl@3/lib/libssl.3.dylib",
    ];

    #[cfg(not(target_os = "macos"))]
    const SSL_CANDIDATES: &[&str] = &["libssl.so.3", "libssl.so.1.1", "libssl.so"];

    #[cfg(target_os = "macos")]
    const CRYPTO_CANDIDATES: &[&str] = &[
        "libcrypto.3.dylib",
        "libcrypto.1.1.dylib",
        "libcrypto.dylib",
        "/opt/homebrew/opt/openssl@3/lib/libcrypto.3.dylib",
        "/usr/local/opt/openssl@3/lib/libcrypto.3.dylib",
    ];

    #[cfg(not(target_os = "macos"))]
    const CRYPTO_CANDIDATES: &[&str] = &["libcrypto.so.3", "libcrypto.so.1.1", "libcrypto.so"];

    struct OpenSslApi {
        library_name: String,
        version_str: String,
        tls_client_method: unsafe extern "C" fn() -> *const c_void,
        tls_server_method: unsafe extern "C" fn() -> *const c_void,
        ssl_ctx_new: unsafe extern "C" fn(*const c_void) -> *mut c_void,
        ssl_ctx_free: unsafe extern "C" fn(*mut c_void),
        ssl_ctx_set_verify: unsafe extern "C" fn(*mut c_void, c_int, *const c_void),
        ssl_ctx_set_default_verify_paths: unsafe extern "C" fn(*mut c_void) -> c_int,
        ssl_ctx_load_verify_locations:
            unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> c_int,
        ssl_ctx_set_alpn_protos: unsafe extern "C" fn(*mut c_void, *const c_uchar, c_uint) -> c_int,
        ssl_ctx_ctrl:
            Option<unsafe extern "C" fn(*mut c_void, c_int, c_long, *mut c_void) -> c_long>,
        ssl_ctx_get_cert_store: Option<unsafe extern "C" fn(*const c_void) -> *mut c_void>,
        ssl_ctx_use_certificate_file:
            Option<unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_int>,
        ssl_ctx_use_private_key_file:
            Option<unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_int>,
        ssl_new: unsafe extern "C" fn(*mut c_void) -> *mut c_void,
        ssl_free: unsafe extern "C" fn(*mut c_void),
        ssl_set_fd: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
        ssl_connect: unsafe extern "C" fn(*mut c_void) -> c_int,
        ssl_accept: unsafe extern "C" fn(*mut c_void) -> c_int,
        ssl_read: unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int,
        ssl_write: unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> c_int,
        ssl_shutdown: unsafe extern "C" fn(*mut c_void) -> c_int,
        ssl_get_error: unsafe extern "C" fn(*const c_void, c_int) -> c_int,
        ssl_ctrl: unsafe extern "C" fn(*mut c_void, c_int, c_long, *mut c_void) -> c_long,
        ssl_get0_param: Option<unsafe extern "C" fn(*mut c_void) -> *mut c_void>,
        x509_verify_param_set1_host:
            Option<unsafe extern "C" fn(*mut c_void, *const c_char, usize) -> c_int>,
        ssl_get0_alpn_selected:
            Option<unsafe extern "C" fn(*const c_void, *mut *const c_uchar, *mut c_uint)>,
        bio_new_mem_buf: Option<unsafe extern "C" fn(*const c_void, c_int) -> *mut c_void>,
        bio_free: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
        pem_read_bio_x509: Option<
            unsafe extern "C" fn(
                *mut c_void,
                *mut *mut c_void,
                *const c_void,
                *mut c_void,
            ) -> *mut c_void,
        >,
        x509_free: Option<unsafe extern "C" fn(*mut c_void)>,
        x509_store_add_cert: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
    }

    // SAFETY: Function pointers resolved from a permanently resident `libssl`/`libcrypto`
    // shared object are thread-safe to share across threads.
    unsafe impl Send for OpenSslApi {}
    unsafe impl Sync for OpenSslApi {}

    static OPENSSL_API: OnceLock<Option<OpenSslApi>> = OnceLock::new();

    unsafe fn resolve_sym(
        ssl_handle: *mut c_void,
        crypto_handle: *mut c_void,
        name: &[u8],
    ) -> *mut c_void {
        let ptr = dlsym(ssl_handle, name.as_ptr().cast::<c_char>());
        if !ptr.is_null() || crypto_handle.is_null() {
            return ptr;
        }
        dlsym(crypto_handle, name.as_ptr().cast::<c_char>())
    }

    macro_rules! load_req {
        ($ssl:expr, $crypto:expr, $sym:literal, $ty:ty) => {{
            let raw = resolve_sym($ssl, $crypto, concat!($sym, "\0").as_bytes());
            if raw.is_null() {
                return None;
            }
            std::mem::transmute::<*mut c_void, $ty>(raw)
        }};
    }

    macro_rules! load_opt {
        ($ssl:expr, $crypto:expr, $sym:literal, $ty:ty) => {{
            let raw = resolve_sym($ssl, $crypto, concat!($sym, "\0").as_bytes());
            if raw.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*mut c_void, $ty>(raw))
            }
        }};
    }

    fn load_openssl_once() -> Option<OpenSslApi> {
        // SAFETY: All `dlopen`/`dlsym` calls use NUL-terminated C strings and check for NULL
        // before transmuting to exact OpenSSL C ABI function pointer signatures.
        unsafe {
            let mut ssl_handle = ptr::null_mut();
            let mut loaded_name = String::new();
            for &cand in SSL_CANDIDATES {
                let Ok(c_cand) = CString::new(cand) else {
                    continue;
                };
                let h = dlopen(c_cand.as_ptr(), RTLD_NOW);
                if !h.is_null() {
                    ssl_handle = h;
                    loaded_name = cand.to_string();
                    break;
                }
            }
            if ssl_handle.is_null() {
                return None;
            }

            let mut crypto_handle = ptr::null_mut();
            for &cand in CRYPTO_CANDIDATES {
                let Ok(c_cand) = CString::new(cand) else {
                    continue;
                };
                let h = dlopen(c_cand.as_ptr(), RTLD_NOW);
                if !h.is_null() {
                    crypto_handle = h;
                    break;
                }
            }

            let api_opt = (|| -> Option<OpenSslApi> {
                let tls_client_method = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "TLS_client_method",
                    unsafe extern "C" fn() -> *const c_void
                );
                let tls_server_method = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "TLS_server_method",
                    unsafe extern "C" fn() -> *const c_void
                );
                let ssl_ctx_new = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_CTX_new",
                    unsafe extern "C" fn(*const c_void) -> *mut c_void
                );
                let ssl_ctx_free = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_CTX_free",
                    unsafe extern "C" fn(*mut c_void)
                );
                let ssl_ctx_set_verify = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_CTX_set_verify",
                    unsafe extern "C" fn(*mut c_void, c_int, *const c_void)
                );
                let ssl_ctx_set_default_verify_paths = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_CTX_set_default_verify_paths",
                    unsafe extern "C" fn(*mut c_void) -> c_int
                );
                let ssl_ctx_load_verify_locations = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_CTX_load_verify_locations",
                    unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char) -> c_int
                );
                let ssl_ctx_set_alpn_protos = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_CTX_set_alpn_protos",
                    unsafe extern "C" fn(*mut c_void, *const c_uchar, c_uint) -> c_int
                );
                let ssl_new = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_new",
                    unsafe extern "C" fn(*mut c_void) -> *mut c_void
                );
                let ssl_free = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_free",
                    unsafe extern "C" fn(*mut c_void)
                );
                let ssl_set_fd = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_set_fd",
                    unsafe extern "C" fn(*mut c_void, c_int) -> c_int
                );
                let ssl_connect = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_connect",
                    unsafe extern "C" fn(*mut c_void) -> c_int
                );
                let ssl_accept = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_accept",
                    unsafe extern "C" fn(*mut c_void) -> c_int
                );
                let ssl_read = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_read",
                    unsafe extern "C" fn(*mut c_void, *mut c_void, c_int) -> c_int
                );
                let ssl_write = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_write",
                    unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> c_int
                );
                let ssl_shutdown = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_shutdown",
                    unsafe extern "C" fn(*mut c_void) -> c_int
                );
                let ssl_get_error = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_get_error",
                    unsafe extern "C" fn(*const c_void, c_int) -> c_int
                );
                let ssl_ctrl = load_req!(
                    ssl_handle,
                    crypto_handle,
                    "SSL_ctrl",
                    unsafe extern "C" fn(*mut c_void, c_int, c_long, *mut c_void) -> c_long
                );

                let openssl_version = load_opt!(
                    ssl_handle,
                    crypto_handle,
                    "OpenSSL_version",
                    unsafe extern "C" fn(c_int) -> *const c_char
                );
                let version_str = openssl_version
                    .and_then(|f| {
                        let p = f(OPENSSL_VERSION);
                        if p.is_null() {
                            None
                        } else {
                            Some(CStr::from_ptr(p).to_string_lossy().into_owned())
                        }
                    })
                    .unwrap_or_else(|| "OpenSSL/BoringSSL (version unknown)".to_string());

                Some(OpenSslApi {
                    library_name: loaded_name,
                    version_str,
                    tls_client_method,
                    tls_server_method,
                    ssl_ctx_new,
                    ssl_ctx_free,
                    ssl_ctx_set_verify,
                    ssl_ctx_set_default_verify_paths,
                    ssl_ctx_load_verify_locations,
                    ssl_ctx_set_alpn_protos,
                    ssl_ctx_ctrl: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "SSL_CTX_ctrl",
                        unsafe extern "C" fn(*mut c_void, c_int, c_long, *mut c_void) -> c_long
                    ),
                    ssl_ctx_get_cert_store: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "SSL_CTX_get_cert_store",
                        unsafe extern "C" fn(*const c_void) -> *mut c_void
                    ),
                    ssl_ctx_use_certificate_file: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "SSL_CTX_use_certificate_file",
                        unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_int
                    ),
                    ssl_ctx_use_private_key_file: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "SSL_CTX_use_PrivateKey_file",
                        unsafe extern "C" fn(*mut c_void, *const c_char, c_int) -> c_int
                    ),
                    ssl_new,
                    ssl_free,
                    ssl_set_fd,
                    ssl_connect,
                    ssl_accept,
                    ssl_read,
                    ssl_write,
                    ssl_shutdown,
                    ssl_get_error,
                    ssl_ctrl,
                    ssl_get0_param: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "SSL_get0_param",
                        unsafe extern "C" fn(*mut c_void) -> *mut c_void
                    ),
                    x509_verify_param_set1_host: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "X509_VERIFY_PARAM_set1_host",
                        unsafe extern "C" fn(*mut c_void, *const c_char, usize) -> c_int
                    ),
                    ssl_get0_alpn_selected: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "SSL_get0_alpn_selected",
                        unsafe extern "C" fn(*const c_void, *mut *const c_uchar, *mut c_uint)
                    ),
                    bio_new_mem_buf: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "BIO_new_mem_buf",
                        unsafe extern "C" fn(*const c_void, c_int) -> *mut c_void
                    ),
                    bio_free: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "BIO_free",
                        unsafe extern "C" fn(*mut c_void) -> c_int
                    ),
                    pem_read_bio_x509: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "PEM_read_bio_X509",
                        unsafe extern "C" fn(
                            *mut c_void,
                            *mut *mut c_void,
                            *const c_void,
                            *mut c_void,
                        ) -> *mut c_void
                    ),
                    x509_free: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "X509_free",
                        unsafe extern "C" fn(*mut c_void)
                    ),
                    x509_store_add_cert: load_opt!(
                        ssl_handle,
                        crypto_handle,
                        "X509_STORE_add_cert",
                        unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int
                    ),
                })
            })();

            if api_opt.is_none() {
                if !crypto_handle.is_null() {
                    let _ = dlclose(crypto_handle);
                }
                let _ = dlclose(ssl_handle);
            }
            api_opt
        }
    }

    fn get_api() -> Result<&'static OpenSslApi, TlsFfiError> {
        OPENSSL_API
            .get_or_init(load_openssl_once)
            .as_ref()
            .ok_or_else(|| {
                TlsFfiError::OpenSslUnavailable(format!(
                    "none of {:?} could be loaded with required TLS symbols",
                    SSL_CANDIDATES
                ))
            })
    }

    pub fn probe_provider() -> TlsProvider {
        let probed: Vec<String> = SSL_CANDIDATES.iter().map(|s| (*s).to_string()).collect();
        if let Ok(api) = get_api() {
            TlsProvider {
                backend: TlsBackendKind::OpenSslFfi {
                    library: api.library_name.clone(),
                    version: api.version_str.clone(),
                },
                openssl_available: true,
                supports_x509_ca_verify: true,
                supports_sni: true,
                supports_alpn: true,
                probed_libraries: probed,
            }
        } else {
            TlsProvider {
                backend: TlsBackendKind::PureRustTls13Fallback,
                openssl_available: false,
                supports_x509_ca_verify: false,
                supports_sni: true,
                supports_alpn: true,
                probed_libraries: probed,
            }
        }
    }

    pub struct OwnedSslCtx {
        api: &'static OpenSslApi,
        raw: *mut c_void,
    }

    // SAFETY: `SSL_CTX` is owned exclusively or used in read-only fashion per OpenSSL docs.
    unsafe impl Send for OwnedSslCtx {}

    impl Drop for OwnedSslCtx {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was allocated by `SSL_CTX_new` and is freed once here.
                unsafe { (self.api.ssl_ctx_free)(self.raw) };
                self.raw = ptr::null_mut();
            }
        }
    }

    struct OwnedSsl {
        api: &'static OpenSslApi,
        raw: *mut c_void,
    }

    impl Drop for OwnedSsl {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                // SAFETY: `self.raw` was allocated by `SSL_new` and is freed once here.
                unsafe { (self.api.ssl_free)(self.raw) };
                self.raw = ptr::null_mut();
            }
        }
    }

    fn load_custom_ca_pem(
        api: &OpenSslApi,
        ctx: *mut c_void,
        pem: &[u8],
    ) -> Result<usize, TlsFfiError> {
        let (
            Some(get_store),
            Some(bio_new),
            Some(bio_free),
            Some(pem_read),
            Some(x509_free),
            Some(add_cert),
        ) = (
            api.ssl_ctx_get_cert_store,
            api.bio_new_mem_buf,
            api.bio_free,
            api.pem_read_bio_x509,
            api.x509_free,
            api.x509_store_add_cert,
        )
        else {
            return Err(TlsFfiError::OpenSslError(
                "OpenSSL BIO/X509_STORE symbols unavailable for in-memory PEM CA".to_string(),
            ));
        };
        let len_i32 = c_int::try_from(pem.len())
            .map_err(|_| TlsFfiError::InvalidConfig("custom CA PEM exceeds c_int::MAX".into()))?;
        // SAFETY: `ctx` is a valid `SSL_CTX*`; `pem` stays alive for the lifetime of `bio`.
        unsafe {
            let store = get_store(ctx);
            if store.is_null() {
                return Err(TlsFfiError::OpenSslError(
                    "SSL_CTX_get_cert_store returned NULL".to_string(),
                ));
            }
            let bio = bio_new(pem.as_ptr().cast::<c_void>(), len_i32);
            if bio.is_null() {
                return Err(TlsFfiError::OpenSslError(
                    "BIO_new_mem_buf returned NULL".to_string(),
                ));
            }
            let mut count = 0usize;
            loop {
                let cert = pem_read(bio, ptr::null_mut(), ptr::null(), ptr::null_mut());
                if cert.is_null() {
                    break;
                }
                let rc = add_cert(store, cert);
                x509_free(cert);
                if rc == 1 {
                    count += 1;
                }
            }
            let _ = bio_free(bio);
            if count == 0 {
                return Err(TlsFfiError::InvalidConfig(
                    "no valid X.509 certificates parsed from custom_ca_pem".to_string(),
                ));
            }
            Ok(count)
        }
    }

    pub fn create_client_ctx(
        config: &TlsConfig,
    ) -> Result<(OwnedSslCtx, OpenSslSetupReport), TlsFfiError> {
        let api = get_api()?;
        let alpn_wire = config.encode_alpn_wire()?;

        // SAFETY: Calls verified OpenSSL C entrypoints; `OwnedSslCtx` frees `ctx` on any error.
        unsafe {
            let method = (api.tls_client_method)();
            if method.is_null() {
                return Err(TlsFfiError::OpenSslError(
                    "TLS_client_method returned NULL".to_string(),
                ));
            }
            let raw_ctx = (api.ssl_ctx_new)(method);
            if raw_ctx.is_null() {
                return Err(TlsFfiError::OpenSslError(
                    "SSL_CTX_new returned NULL".to_string(),
                ));
            }
            let owned = OwnedSslCtx { api, raw: raw_ctx };

            if let Some(ctx_ctrl) = api.ssl_ctx_ctrl {
                let _ = ctx_ctrl(
                    owned.raw,
                    SSL_CTRL_SET_MIN_PROTO_VERSION,
                    TLS1_2_VERSION,
                    ptr::null_mut(),
                );
            }

            let verify_flag = match config.verify_mode {
                TlsVerifyMode::VerifyPeerAndHostname | TlsVerifyMode::VerifyPeerOnly => {
                    SSL_VERIFY_PEER
                }
                TlsVerifyMode::InsecureNoVerify => SSL_VERIFY_NONE,
            };
            (api.ssl_ctx_set_verify)(owned.raw, verify_flag, ptr::null());

            let mut default_ca_loaded = false;
            if config.use_system_ca_roots {
                if (api.ssl_ctx_set_default_verify_paths)(owned.raw) != 1 {
                    return Err(TlsFfiError::OpenSslError(
                        "SSL_CTX_set_default_verify_paths failed".to_string(),
                    ));
                }
                default_ca_loaded = true;
            }

            if let Some(ref ca_file) = config.ca_file_path {
                let c_path = CString::new(ca_file.as_str()).map_err(|_| {
                    TlsFfiError::InvalidConfig("ca_file_path contains interior NUL".to_string())
                })?;
                if (api.ssl_ctx_load_verify_locations)(owned.raw, c_path.as_ptr(), ptr::null()) != 1
                {
                    return Err(TlsFfiError::OpenSslError(format!(
                        "SSL_CTX_load_verify_locations failed for `{ca_file}`"
                    )));
                }
            }

            let mut custom_ca_certs_loaded = 0usize;
            if let Some(ref pem) = config.custom_ca_pem {
                custom_ca_certs_loaded = load_custom_ca_pem(api, owned.raw, pem)?;
            }

            let mut alpn_configured = false;
            if !alpn_wire.is_empty() {
                let rc = (api.ssl_ctx_set_alpn_protos)(
                    owned.raw,
                    alpn_wire.as_ptr(),
                    alpn_wire.len() as c_uint,
                );
                // OpenSSL `SSL_CTX_set_alpn_protos` returns 0 on success!
                if rc != 0 {
                    return Err(TlsFfiError::OpenSslError(format!(
                        "SSL_CTX_set_alpn_protos failed with code {rc}"
                    )));
                }
                alpn_configured = true;
            }

            let report = OpenSslSetupReport {
                library: api.library_name.clone(),
                version: api.version_str.clone(),
                verify_mode: config.verify_mode,
                default_ca_paths_loaded: default_ca_loaded,
                custom_ca_certs_loaded,
                alpn_configured,
                sni_configured: false,
                hostname_verify_configured: false,
            };
            Ok((owned, report))
        }
    }

    fn configure_ssl_sni_and_host(
        api: &OpenSslApi,
        ssl: *mut c_void,
        config: &TlsConfig,
    ) -> Result<(bool, bool), TlsFfiError> {
        let Some(ref host) = config.sni_hostname else {
            return Ok((false, false));
        };
        let c_host = CString::new(host.as_str()).map_err(|_| {
            TlsFfiError::InvalidConfig("sni_hostname contains interior NUL".to_string())
        })?;
        // SAFETY: `ssl` is a valid `SSL*`; `c_host` is a NUL-terminated C string.
        unsafe {
            let sni_rc = (api.ssl_ctrl)(
                ssl,
                SSL_CTRL_SET_TLSEXT_HOSTNAME,
                TLSEXT_NAMETYPE_HOST_NAME,
                c_host.as_ptr() as *mut c_void,
            );
            if sni_rc != 1 {
                return Err(TlsFfiError::OpenSslError(format!(
                    "SSL_set_tlsext_host_name failed for `{host}` (rc={sni_rc})"
                )));
            }
            let mut host_verified = false;
            if config.verify_mode == TlsVerifyMode::VerifyPeerAndHostname {
                let (Some(get0_param), Some(set1_host)) =
                    (api.ssl_get0_param, api.x509_verify_param_set1_host)
                else {
                    return Err(TlsFfiError::OpenSslError(
                        "X509_VERIFY_PARAM_set1_host unavailable in loaded OpenSSL".to_string(),
                    ));
                };
                let param = get0_param(ssl);
                if param.is_null() {
                    return Err(TlsFfiError::OpenSslError(
                        "SSL_get0_param returned NULL".to_string(),
                    ));
                }
                let rc = set1_host(param, c_host.as_ptr(), host.len());
                if rc != 1 {
                    return Err(TlsFfiError::OpenSslError(format!(
                        "X509_VERIFY_PARAM_set1_host failed for `{host}` (rc={rc})"
                    )));
                }
                host_verified = true;
            }
            Ok((true, host_verified))
        }
    }

    pub fn probe_client_setup(config: &TlsConfig) -> Result<OpenSslSetupReport, TlsFfiError> {
        let (ctx, mut report) = create_client_ctx(config)?;
        // SAFETY: `ctx.raw` is a valid `SSL_CTX*`; `OwnedSsl` guarantees `SSL_free` before `ctx` drops.
        unsafe {
            let raw_ssl = (ctx.api.ssl_new)(ctx.raw);
            if raw_ssl.is_null() {
                return Err(TlsFfiError::OpenSslError("SSL_new returned NULL".into()));
            }
            let ssl = OwnedSsl {
                api: ctx.api,
                raw: raw_ssl,
            };
            let (sni_ok, host_ok) = configure_ssl_sni_and_host(ctx.api, ssl.raw, config)?;
            report.sni_configured = sni_ok;
            report.hostname_verify_configured = host_ok;
        }
        Ok(report)
    }

    pub fn create_server_ctx(
        cert_pem_path: &str,
        key_pem_path: &str,
        alpn_protocols: &[String],
    ) -> Result<OwnedSslCtx, TlsFfiError> {
        let api = get_api()?;
        let (Some(use_cert), Some(use_key)) = (
            api.ssl_ctx_use_certificate_file,
            api.ssl_ctx_use_private_key_file,
        ) else {
            return Err(TlsFfiError::OpenSslError(
                "SSL_CTX_use_certificate_file / PrivateKey_file unavailable".to_string(),
            ));
        };
        let c_cert = CString::new(cert_pem_path)
            .map_err(|_| TlsFfiError::InvalidConfig("cert path contains NUL".into()))?;
        let c_key = CString::new(key_pem_path)
            .map_err(|_| TlsFfiError::InvalidConfig("key path contains NUL".into()))?;
        let alpn_wire = super::encode_alpn_wire(alpn_protocols)?;

        // SAFETY: Validated C strings; `OwnedSslCtx` cleans up on early error return.
        unsafe {
            let method = (api.tls_server_method)();
            let raw_ctx = (api.ssl_ctx_new)(method);
            if raw_ctx.is_null() {
                return Err(TlsFfiError::OpenSslError(
                    "SSL_CTX_new(TLS_server_method) returned NULL".to_string(),
                ));
            }
            let owned = OwnedSslCtx { api, raw: raw_ctx };
            if use_cert(owned.raw, c_cert.as_ptr(), SSL_FILETYPE_PEM) != 1 {
                return Err(TlsFfiError::OpenSslError(format!(
                    "SSL_CTX_use_certificate_file failed for `{cert_pem_path}`"
                )));
            }
            if use_key(owned.raw, c_key.as_ptr(), SSL_FILETYPE_PEM) != 1 {
                return Err(TlsFfiError::OpenSslError(format!(
                    "SSL_CTX_use_PrivateKey_file failed for `{key_pem_path}`"
                )));
            }
            if !alpn_wire.is_empty()
                && (api.ssl_ctx_set_alpn_protos)(
                    owned.raw,
                    alpn_wire.as_ptr(),
                    alpn_wire.len() as c_uint,
                ) != 0
            {
                return Err(TlsFfiError::OpenSslError(
                    "SSL_CTX_set_alpn_protos failed on server ctx".to_string(),
                ));
            }
            Ok(owned)
        }
    }

    pub struct OpenSslStream {
        // Drop order matters: `ssl` must be shut down & freed BEFORE `_ctx` and `_tcp`.
        ssl: OwnedSsl,
        _ctx: Option<OwnedSslCtx>,
        _tcp: TcpStream,
        pub negotiated_alpn: Option<String>,
    }

    impl Drop for OpenSslStream {
        fn drop(&mut self) {
            if !self.ssl.raw.is_null() {
                // SAFETY: `_tcp` is still open while `SSL_shutdown` runs.
                unsafe {
                    let _ = (self.ssl.api.ssl_shutdown)(self.ssl.raw);
                }
            }
        }
    }

    fn read_negotiated_alpn(api: &OpenSslApi, ssl: *const c_void) -> Option<String> {
        let f = api.ssl_get0_alpn_selected?;
        let mut ptr: *const c_uchar = ptr::null();
        let mut len: c_uint = 0;
        // SAFETY: `ssl` is a handshaken `SSL*`; `ptr` points into `ssl` memory.
        unsafe {
            f(ssl, &mut ptr, &mut len);
            if ptr.is_null() || len == 0 {
                return None;
            }
            let slice = std::slice::from_raw_parts(ptr, len as usize);
            std::str::from_utf8(slice).ok().map(str::to_string)
        }
    }

    pub fn connect_client(
        tcp: TcpStream,
        config: &TlsConfig,
    ) -> Result<OpenSslStream, TlsFfiError> {
        let (ctx, _) = create_client_ctx(config)?;
        // SAFETY: `ctx.raw` is valid and owned by `ctx`; `tcp` fd stays open inside `OpenSslStream`.
        unsafe {
            let raw_ssl = (ctx.api.ssl_new)(ctx.raw);
            if raw_ssl.is_null() {
                return Err(TlsFfiError::OpenSslError("SSL_new returned NULL".into()));
            }
            let ssl = OwnedSsl {
                api: ctx.api,
                raw: raw_ssl,
            };
            let _ = configure_ssl_sni_and_host(ctx.api, ssl.raw, config)?;
            if (ctx.api.ssl_set_fd)(ssl.raw, tcp.as_raw_fd()) != 1 {
                return Err(TlsFfiError::OpenSslError("SSL_set_fd failed".into()));
            }
            let rc = (ctx.api.ssl_connect)(ssl.raw);
            if rc != 1 {
                let err_code = (ctx.api.ssl_get_error)(ssl.raw, rc);
                return Err(TlsFfiError::OpenSslError(format!(
                    "SSL_connect failed (rc={rc}, ssl_error={err_code})"
                )));
            }
            let alpn = read_negotiated_alpn(ctx.api, ssl.raw);
            Ok(OpenSslStream {
                ssl,
                _ctx: Some(ctx),
                _tcp: tcp,
                negotiated_alpn: alpn,
            })
        }
    }

    pub fn accept_server(tcp: TcpStream, ctx: &OwnedSslCtx) -> Result<OpenSslStream, TlsFfiError> {
        // SAFETY: `ctx.raw` is a valid server `SSL_CTX*`; `SSL_new` increments its internal refcount.
        unsafe {
            let raw_ssl = (ctx.api.ssl_new)(ctx.raw);
            if raw_ssl.is_null() {
                return Err(TlsFfiError::OpenSslError("SSL_new returned NULL".into()));
            }
            let ssl = OwnedSsl {
                api: ctx.api,
                raw: raw_ssl,
            };
            if (ctx.api.ssl_set_fd)(ssl.raw, tcp.as_raw_fd()) != 1 {
                return Err(TlsFfiError::OpenSslError("SSL_set_fd failed".into()));
            }
            let rc = (ctx.api.ssl_accept)(ssl.raw);
            if rc != 1 {
                let err_code = (ctx.api.ssl_get_error)(ssl.raw, rc);
                return Err(TlsFfiError::OpenSslError(format!(
                    "SSL_accept failed (rc={rc}, ssl_error={err_code})"
                )));
            }
            let alpn = read_negotiated_alpn(ctx.api, ssl.raw);
            Ok(OpenSslStream {
                ssl,
                _ctx: None,
                _tcp: tcp,
                negotiated_alpn: alpn,
            })
        }
    }

    impl OpenSslStream {
        pub fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let len = buf.len().min(c_int::MAX as usize) as c_int;
            // SAFETY: `self.ssl.raw` is a live `SSL*` and `buf` is valid for `len` bytes.
            let n = unsafe { (self.ssl.api.ssl_read)(self.ssl.raw, buf.as_mut_ptr().cast(), len) };
            if n > 0 {
                Ok(n as usize)
            } else {
                let code = unsafe { (self.ssl.api.ssl_get_error)(self.ssl.raw, n) };
                if code == SSL_ERROR_ZERO_RETURN {
                    Ok(0)
                } else {
                    Err(io::Error::other(format!(
                        "SSL_read error (rc={n}, ssl_error={code})"
                    )))
                }
            }
        }

        pub fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let len = buf.len().min(c_int::MAX as usize) as c_int;
            // SAFETY: `self.ssl.raw` is a live `SSL*` and `buf` is valid for `len` bytes.
            let n = unsafe { (self.ssl.api.ssl_write)(self.ssl.raw, buf.as_ptr().cast(), len) };
            if n > 0 {
                Ok(n as usize)
            } else {
                let code = unsafe { (self.ssl.api.ssl_get_error)(self.ssl.raw, n) };
                Err(io::Error::other(format!(
                    "SSL_write error (rc={n}, ssl_error={code})"
                )))
            }
        }
    }
}

#[cfg(not(unix))]
mod openssl_dl {
    use super::{OpenSslSetupReport, TlsBackendKind, TlsConfig, TlsFfiError, TlsProvider};

    pub struct OwnedSslCtx;

    pub fn probe_provider() -> TlsProvider {
        TlsProvider {
            backend: TlsBackendKind::PureRustTls13Fallback,
            openssl_available: false,
            supports_x509_ca_verify: false,
            supports_sni: true,
            supports_alpn: true,
            probed_libraries: Vec::new(),
        }
    }

    pub fn create_client_ctx(
        _config: &TlsConfig,
    ) -> Result<(OwnedSslCtx, OpenSslSetupReport), TlsFfiError> {
        Err(TlsFfiError::OpenSslUnavailable(
            "dynamic OpenSSL dlopen is only supported on Unix hosts; using sec_std::tls13 fallback"
                .to_string(),
        ))
    }

    pub fn create_server_ctx(
        _cert_pem_path: &str,
        _key_pem_path: &str,
        _alpn_protocols: &[String],
    ) -> Result<OwnedSslCtx, TlsFfiError> {
        Err(TlsFfiError::OpenSslUnavailable(
            "dynamic OpenSSL dlopen is only supported on Unix hosts".to_string(),
        ))
    }

    pub fn probe_client_setup(_config: &TlsConfig) -> Result<OpenSslSetupReport, TlsFfiError> {
        Err(TlsFfiError::OpenSslUnavailable(
            "dynamic OpenSSL dlopen is only supported on Unix hosts".to_string(),
        ))
    }
}
