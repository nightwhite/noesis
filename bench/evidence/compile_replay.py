"""Independent compile endpoint and implementation identity checks for common replay."""
from pathlib import Path

from .validation import equal, integer, obj, sha


ENDPOINTS = {"clean": "build_wall_ns", "warm_noop": "build_wall_ns",
             "cold_edit": "artifact_verified_ns", "warm_edit": "artifact_verified_ns"}


def compile_member_errors(row, header, mode):
    """Do not award a ratio solely from the producer's primary elapsed_ns."""
    if row.get("status") != "ok":
        return []  # generic replay already preserves and rejects failed members
    errors = []
    details = obj(row.get("details"))
    wall, verified = details.get("build_wall_ns"), details.get("artifact_verified_ns")
    if not (integer(wall, 1) and integer(verified, 1) and verified >= wall):
        errors.append("invalid compile build/verified clock ordering or value")
    endpoint = ENDPOINTS.get(mode)
    if endpoint is None or not equal(row.get("elapsed_ns"), details.get(endpoint)):
        errors.append("compile elapsed_ns differs from registered endpoint")
    if header.get("kind") == "full":
        rustc = obj(obj(obj(header.get("profile")).get("tools")).get("rustc"))
        libs = obj(rustc.get("implementation_libraries"))
        if (not libs or not all(Path(p).is_absolute() and sha(d) for p, d in libs.items()) or
                not any(Path(p).name.startswith("librustc_driver") for p in libs)):
            errors.append("missing/invalid rustc implementation library fingerprints")
    return errors
