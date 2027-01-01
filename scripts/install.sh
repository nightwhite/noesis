#!/bin/sh
# Noesis (Νόησις) — Official Cross-Platform Single-Binary Installer
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/nightwhite/noesis/main/scripts/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/nightwhite/noesis/main/scripts/install.sh | sh -s -- --version v1.0.0
#   sh scripts/install.sh --dry-run --version v1.0.0 --prefix /tmp/noesis_test_install
#
# Strictly POSIX sh (no bashisms). Zero runtime dependencies beyond standard
# POSIX utilities + curl/wget + tar/unzip + sha256sum/shasum/openssl.

set -eu

# ---------------------------------------------------------------------------
# Defaults (overridable via environment variables or CLI flags)
# ---------------------------------------------------------------------------
NOESIS_REPO="${NOESIS_REPO:-nightwhite/noesis}"
NOESIS_VERSION="${NOESIS_VERSION:-latest}"
NOESIS_PREFIX="${NOESIS_PREFIX:-${HOME:-/tmp}/.noesis}"
NOESIS_BASE_URL="${NOESIS_BASE_URL:-}"
NOESIS_DRY_RUN=0
NOESIS_VERIFY_CHECKSUM=1
NOESIS_QUIET=0
NOESIS_TMPDIR=""
NOESIS_STAGE_FILE=""

# ---------------------------------------------------------------------------
# Logging & Cleanup Helpers
# ---------------------------------------------------------------------------
log() {
    if [ "$NOESIS_QUIET" -eq 0 ]; then
        printf '%s\n' "$*"
    fi
}

info() {
    if [ "$NOESIS_QUIET" -eq 0 ]; then
        printf '[noesis-install] %s\n' "$*"
    fi
}

warn() {
    printf '[noesis-install] warning: %s\n' "$*" >&2
}

die() {
    printf '[noesis-install] error: %s\n' "$*" >&2
    exit 1
}

cleanup() {
    if [ -n "$NOESIS_STAGE_FILE" ]; then
        rm -f "$NOESIS_STAGE_FILE"
    fi
    if [ -n "${NOESIS_TMPDIR:-}" ] && [ -d "$NOESIS_TMPDIR" ]; then
        rm -rf "$NOESIS_TMPDIR"
    fi
}

trap cleanup EXIT
trap 'exit 1' INT TERM HUP

# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------
usage() {
    cat <<'EOF'
Noesis (Νόησις) Cross-Platform Single-Binary Installer

USAGE:
  install.sh [OPTIONS]

OPTIONS:
  --version <TAG>        Release version tag to install (e.g. v1.0.0, latest)
                         [default: latest, or $NOESIS_VERSION]
  --prefix <DIR>         Installation prefix; binary placed in <DIR>/bin
                         [default: $HOME/.noesis, or $NOESIS_PREFIX]
  --repo <OWNER/REPO>    GitHub repository slug [default: nightwhite/noesis]
  --dry-run              Detect platform, resolve URLs, print plan, make no changes
  --verify-checksum      Enforce SHA-256 verification against SHA256SUMS.txt [default]
  --no-verify-checksum   Skip SHA-256 checksum verification (not recommended)
  -q, --quiet            Suppress informational output
  -h, --help             Show this help text and exit

ENVIRONMENT VARIABLES:
  NOESIS_VERSION         Default version tag if --version is not given
  NOESIS_PREFIX          Default install prefix if --prefix is not given
  NOESIS_REPO            Default GitHub repo if --repo is not given
  NOESIS_BASE_URL        Override download base URL (for offline mirrors/testing)

EXAMPLES:
  curl -fsSL https://raw.githubusercontent.com/nightwhite/noesis/main/scripts/install.sh | sh
  sh scripts/install.sh --version v1.0.0 --prefix "$HOME/.local"
  sh scripts/install.sh --dry-run --version v1.0.0 --prefix /tmp/noesis_test
EOF
}

# ---------------------------------------------------------------------------
# Argument Parsing (POSIX sh)
# ---------------------------------------------------------------------------
parse_args() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --version)
                [ "$#" -ge 2 ] || die "--version requires a value (e.g. v1.0.0 or latest)"
                NOESIS_VERSION="$2"
                shift 2
                ;;
            --version=*)
                NOESIS_VERSION="${1#--version=}"
                shift 1
                ;;
            --prefix)
                [ "$#" -ge 2 ] || die "--prefix requires a directory path"
                NOESIS_PREFIX="$2"
                shift 2
                ;;
            --prefix=*)
                NOESIS_PREFIX="${1#--prefix=}"
                shift 1
                ;;
            --repo)
                [ "$#" -ge 2 ] || die "--repo requires an OWNER/REPO value"
                NOESIS_REPO="$2"
                shift 2
                ;;
            --repo=*)
                NOESIS_REPO="${1#--repo=}"
                shift 1
                ;;
            --dry-run)
                NOESIS_DRY_RUN=1
                shift 1
                ;;
            --verify-checksum)
                NOESIS_VERIFY_CHECKSUM=1
                shift 1
                ;;
            --no-verify-checksum)
                NOESIS_VERIFY_CHECKSUM=0
                shift 1
                ;;
            -q|--quiet)
                NOESIS_QUIET=1
                shift 1
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "unrecognized option: $1 (run with --help for usage)"
                ;;
        esac
    done
}

# ---------------------------------------------------------------------------
# Platform, Architecture, WSL & Git Bash Detection
# ---------------------------------------------------------------------------
detect_platform() {
    RAW_OS="$(uname -s 2>/dev/null || printf 'unknown')"
    RAW_ARCH="$(uname -m 2>/dev/null || printf 'unknown')"
    PLATFORM_ENV="native"
    IS_WINDOWS=0

    case "$RAW_OS" in
        Linux)
            OS_KIND="linux"
            if [ -r /proc/version ] && grep -qiE 'microsoft|wsl' /proc/version 2>/dev/null; then
                PLATFORM_ENV="wsl"
            fi
            ;;
        Darwin)
            OS_KIND="darwin"
            ;;
        MINGW*|MSYS*|CYGWIN*)
            OS_KIND="windows"
            PLATFORM_ENV="git-bash"
            IS_WINDOWS=1
            ;;
        *)
            die "unsupported operating system: $RAW_OS (supported: Linux, macOS, Windows Git Bash / WSL)"
            ;;
    esac

    case "$RAW_ARCH" in
        x86_64|amd64|x64)
            ARCH_KIND="x86_64"
            ;;
        aarch64|arm64)
            ARCH_KIND="aarch64"
            ;;
        *)
            die "unsupported CPU architecture: $RAW_ARCH (supported: x86_64, aarch64/arm64)"
            ;;
    esac

    case "${OS_KIND}:${ARCH_KIND}" in
        linux:x86_64)
            TARGET_TRIPLE="x86_64-unknown-linux-gnu"
            ARCHIVE_EXT="tar.gz"
            BIN_NAME="noesis"
            ;;
        linux:aarch64)
            TARGET_TRIPLE="aarch64-unknown-linux-gnu"
            ARCHIVE_EXT="tar.gz"
            BIN_NAME="noesis"
            ;;
        darwin:aarch64)
            TARGET_TRIPLE="aarch64-apple-darwin"
            ARCHIVE_EXT="tar.gz"
            BIN_NAME="noesis"
            ;;
        darwin:x86_64)
            TARGET_TRIPLE="x86_64-apple-darwin"
            ARCHIVE_EXT="tar.gz"
            BIN_NAME="noesis"
            ;;
        windows:x86_64)
            TARGET_TRIPLE="x86_64-pc-windows-msvc"
            ARCHIVE_EXT="zip"
            BIN_NAME="noesis.exe"
            ;;
        *)
            die "no prebuilt release binary for ${OS_KIND}/${ARCH_KIND}; build from source with: cargo install --git https://github.com/${NOESIS_REPO}"
            ;;
    esac
}

# ---------------------------------------------------------------------------
# Tool Detection (Downloader & SHA-256)
# ---------------------------------------------------------------------------
detect_downloader() {
    if command -v curl >/dev/null 2>&1; then
        DOWNLOADER="curl"
    elif command -v wget >/dev/null 2>&1; then
        DOWNLOADER="wget"
    else
        DOWNLOADER="none"
    fi
}

detect_sha256_tool() {
    if command -v sha256sum >/dev/null 2>&1; then
        SHA256_TOOL="sha256sum"
    elif command -v shasum >/dev/null 2>&1; then
        SHA256_TOOL="shasum"
    elif command -v openssl >/dev/null 2>&1; then
        SHA256_TOOL="openssl"
    else
        SHA256_TOOL="none"
    fi
}

download_file() {
    dl_url="$1"
    dl_dest="$2"
    case "$DOWNLOADER" in
        curl)
            curl -fsSL --retry 3 --retry-delay 1 "$dl_url" -o "$dl_dest"
            ;;
        wget)
            wget -qO "$dl_dest" "$dl_url"
            ;;
        *)
            die "neither 'curl' nor 'wget' is installed; please install one and retry"
            ;;
    esac
}

compute_sha256() {
    hash_file="$1"
    case "$SHA256_TOOL" in
        sha256sum)
            sha256sum "$hash_file" | awk '{print $1}'
            ;;
        shasum)
            shasum -a 256 "$hash_file" | awk '{print $1}'
            ;;
        openssl)
            openssl dgst -sha256 "$hash_file" | awk '{print $NF}'
            ;;
        *)
            die "SHA-256 verification requested, but none of 'sha256sum', 'shasum', or 'openssl' was found"
            ;;
    esac
}

# ---------------------------------------------------------------------------
# Version & Release Asset URL Resolution
# ---------------------------------------------------------------------------
normalize_version() {
    case "$NOESIS_VERSION" in
        latest|LATEST)
            RESOLVED_VERSION="latest"
            ;;
        v*)
            RESOLVED_VERSION="$NOESIS_VERSION"
            ;;
        *)
            RESOLVED_VERSION="v${NOESIS_VERSION}"
            ;;
    esac

    # When installing 'latest' for real (non-dry-run) and no custom base URL is set,
    # query the GitHub Releases API to obtain the concrete release tag name.
    if [ "$RESOLVED_VERSION" = "latest" ] && [ "$NOESIS_DRY_RUN" -eq 0 ] && [ -z "$NOESIS_BASE_URL" ]; then
        api_url="https://api.github.com/repos/${NOESIS_REPO}/releases/latest"
        if [ "$DOWNLOADER" = "curl" ]; then
            tag_json="$(curl -fsSL -H 'Accept: application/vnd.github+json' "$api_url" 2>/dev/null || true)"
        elif [ "$DOWNLOADER" = "wget" ]; then
            tag_json="$(wget -qO- --header='Accept: application/vnd.github+json' "$api_url" 2>/dev/null || true)"
        else
            die "neither 'curl' nor 'wget' is installed; cannot resolve latest release version"
        fi
        parsed_tag="$(printf '%s\n' "$tag_json" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
        if [ -z "$parsed_tag" ]; then
            die "could not resolve latest release tag from ${api_url}; pass --version v1.0.0 explicitly"
        fi
        RESOLVED_VERSION="$parsed_tag"
    fi

    if [ "$RESOLVED_VERSION" = "latest" ]; then
        ARCHIVE_NAME="noesis-latest-${TARGET_TRIPLE}.${ARCHIVE_EXT}"
        if [ -n "$NOESIS_BASE_URL" ]; then
            BASE_DOWNLOAD_URL="${NOESIS_BASE_URL%/}"
        else
            BASE_DOWNLOAD_URL="https://github.com/${NOESIS_REPO}/releases/latest/download"
        fi
    else
        ARCHIVE_NAME="noesis-${RESOLVED_VERSION}-${TARGET_TRIPLE}.${ARCHIVE_EXT}"
        if [ -n "$NOESIS_BASE_URL" ]; then
            BASE_DOWNLOAD_URL="${NOESIS_BASE_URL%/}"
        else
            BASE_DOWNLOAD_URL="https://github.com/${NOESIS_REPO}/releases/download/${RESOLVED_VERSION}"
        fi
    fi

    ARCHIVE_URL="${BASE_DOWNLOAD_URL}/${ARCHIVE_NAME}"
    CHECKSUM_URL="${BASE_DOWNLOAD_URL}/SHA256SUMS.txt"
    INSTALL_BIN_DIR="${NOESIS_PREFIX%/}/bin"
    INSTALL_BIN_PATH="${INSTALL_BIN_DIR}/${BIN_NAME}"
}

# ---------------------------------------------------------------------------
# Archive Extraction & Checksum Verification
# ---------------------------------------------------------------------------
verify_archive_checksum() {
    archive_path="$1"
    sums_path="$2"

    expected_hash="$(awk -v fname="$ARCHIVE_NAME" '
        {
            file = $2
            sub(/^\*/, "", file)
            sub(/^.*\//, "", file)
            if (file == fname) {
                print $1
                exit
            }
        }
    ' "$sums_path")"

    if [ -z "$expected_hash" ]; then
        die "checksum entry for '${ARCHIVE_NAME}' not found in SHA256SUMS.txt"
    fi

    actual_hash="$(compute_sha256 "$archive_path")"
    if [ "$actual_hash" != "$expected_hash" ]; then
        die "SHA-256 checksum mismatch for ${ARCHIVE_NAME}! expected=${expected_hash} actual=${actual_hash}"
    fi
    info "SHA-256 verified (${SHA256_TOOL}): ${actual_hash}"
}

extract_archive() {
    archive_path="$1"
    extract_dir="$2"

    case "$ARCHIVE_EXT" in
        tar.gz)
            command -v tar >/dev/null 2>&1 || die "'tar' is required to extract ${ARCHIVE_NAME}"
            tar -xzf "$archive_path" -C "$extract_dir"
            ;;
        zip)
            if command -v unzip >/dev/null 2>&1; then
                unzip -oq "$archive_path" -d "$extract_dir"
            elif command -v powershell.exe >/dev/null 2>&1; then
                powershell.exe -NoProfile -Command "Expand-Archive -Path '$archive_path' -DestinationPath '$extract_dir' -Force"
            else
                die "'unzip' (or PowerShell) is required to extract ${ARCHIVE_NAME}"
            fi
            ;;
        *)
            die "unsupported archive format: ${ARCHIVE_EXT}"
            ;;
    esac
}

# ---------------------------------------------------------------------------
# PATH & Post-Install Guidance
# ---------------------------------------------------------------------------
is_in_path() {
    case ":${PATH:-}:" in
        *":${INSTALL_BIN_DIR}:"*) return 0 ;;
        *) return 1 ;;
    esac
}

print_post_install_guide() {
    log ""
    log "Noesis binary location : ${INSTALL_BIN_PATH}"
    if ! is_in_path; then
        log ""
        log "Add Noesis to your PATH:"
        log "  export PATH=\"${INSTALL_BIN_DIR}:\$PATH\""
        log "  # Persist in ~/.bashrc, ~/.zshrc, or ~/.profile"
    fi
    log ""
    log "AI Coding Agent Quick-Start (Zero External Dependencies):"
    log "  1. Print built-in universal Coding Agent SKILL.md:"
    log "     noesis skills"
    log "  2. Install skills into Claude Code, Codex, Cursor & Antigravity:"
    log "     noesis skills install --agent all"
    log "  3. Start the built-in stdio JSON-RPC MCP 2024-11-05 server:"
    log "     noesis mcp"
    log "  4. Verify a kernel with 1-turn self-healing JSON diagnostics:"
    log "     noesis check kernel.noe --diag json"
}

# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
main() {
    parse_args "$@"
    detect_platform
    detect_downloader
    detect_sha256_tool
    normalize_version

    if [ "$NOESIS_DRY_RUN" -eq 1 ]; then
        info "DRY-RUN MODE (no files downloaded or modified)"
        log "  Repository       : ${NOESIS_REPO}"
        log "  Detected OS/Arch : ${OS_KIND}/${ARCH_KIND} (${RAW_OS} ${RAW_ARCH}, env=${PLATFORM_ENV})"
        log "  Target Triple    : ${TARGET_TRIPLE}"
        log "  Release Version  : ${RESOLVED_VERSION}"
        log "  Archive URL      : ${ARCHIVE_URL}"
        log "  Checksum URL     : ${CHECKSUM_URL}"
        log "  Verify SHA-256   : ${NOESIS_VERIFY_CHECKSUM} (tool=${SHA256_TOOL})"
        log "  Downloader       : ${DOWNLOADER}"
        log "  Install Prefix   : ${NOESIS_PREFIX}"
        log "  Install Binary   : ${INSTALL_BIN_PATH}"
        print_post_install_guide
        exit 0
    fi

    if [ "$DOWNLOADER" = "none" ]; then
        die "neither 'curl' nor 'wget' is installed; cannot download ${ARCHIVE_URL}"
    fi
    if [ "$NOESIS_VERIFY_CHECKSUM" -eq 1 ] && [ "$SHA256_TOOL" = "none" ]; then
        die "checksum verification is enabled, but none of 'sha256sum', 'shasum', or 'openssl' is available (pass --no-verify-checksum to bypass)"
    fi

    NOESIS_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/noesis-install.XXXXXX")"
    archive_file="${NOESIS_TMPDIR}/${ARCHIVE_NAME}"
    sums_file="${NOESIS_TMPDIR}/SHA256SUMS.txt"
    extract_dir="${NOESIS_TMPDIR}/extract"
    mkdir -p "$extract_dir"

    info "Detected ${OS_KIND}/${ARCH_KIND} (${PLATFORM_ENV}) -> ${TARGET_TRIPLE}"
    info "Downloading ${ARCHIVE_URL}"
    download_file "$ARCHIVE_URL" "$archive_file"

    if [ "$NOESIS_VERIFY_CHECKSUM" -eq 1 ]; then
        info "Downloading ${CHECKSUM_URL}"
        download_file "$CHECKSUM_URL" "$sums_file"
        verify_archive_checksum "$archive_file" "$sums_file"
    else
        warn "skipping SHA-256 checksum verification (--no-verify-checksum)"
    fi

    info "Extracting ${ARCHIVE_NAME}"
    extract_archive "$archive_file" "$extract_dir"

    found_bin=""
    if [ -f "${extract_dir}/${BIN_NAME}" ]; then
        found_bin="${extract_dir}/${BIN_NAME}"
    else
        found_bin="$(find "$extract_dir" -type f -name "$BIN_NAME" | head -n 1)"
    fi
    [ -n "$found_bin" ] || die "expected binary '${BIN_NAME}' not found inside ${ARCHIVE_NAME}"

    mkdir -p "$INSTALL_BIN_DIR"
    # Probe a private candidate on the destination filesystem. Keep a working
    # installation untouched on loader/permission errors (including noexec).
    NOESIS_STAGE_FILE="$(mktemp "${INSTALL_BIN_DIR}/.noesis-install.XXXXXX")"
    cp "$found_bin" "$NOESIS_STAGE_FILE"
    chmod 755 "$NOESIS_STAGE_FILE"
    if [ "$IS_WINDOWS" -eq 0 ]; then
        "$NOESIS_STAGE_FILE" --help >/dev/null ||
            die "Noesis ${RESOLVED_VERSION} for ${TARGET_TRIPLE} failed its --help startup check (exit $?). Not installed."
    fi
    [ ! -d "$INSTALL_BIN_PATH" ] || die "installation target is a directory: ${INSTALL_BIN_PATH}"
    mv -f "$NOESIS_STAGE_FILE" "$INSTALL_BIN_PATH"
    NOESIS_STAGE_FILE=""
    info "Successfully installed Noesis ${RESOLVED_VERSION} to ${INSTALL_BIN_PATH}"
    print_post_install_guide
}

main "$@"
