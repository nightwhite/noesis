"""Offline #141 receipt preflight. Does not execute artifacts or infer performance."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys

from .validation import equal, integer, sha, strict_json


# Exact controls from #128's integrated acceptance, not the current branch tip.
CONTROLS = {
    "reference": "f355b280d8d1e2618ce0884a8791224009fdbb82",
    "first_guard": "4cba722e5be966c783655c9f88c128a0d84ebaf2",
    "memo": "d800539daddf5578b6c53fed32465e370b8896af",
    "safe": "42710cda653d655716d7b4e22b4110b3f1a255ec",
}
PAIRS = {
    "before_guard": ("reference", "first_guard"), "after_memo": ("reference", "memo"),
    "historical": ("reference", "candidate"), "current": ("safe", "candidate"),
    "aa": ("safe", "safe"),
}
PHASES = ("first", "steady")
BLOCKS_PER_SESSION = 20
CELL_ROWS = {f"dot-{length}": None for length in (0, 4, 67)}
CELL_ROWS.update({f"q8-{rows}x{width}": rows for rows, width in
                  itertools.product((1, 8, 64, 2048), (15, 16, 64, 256))})


def require(ok, message):
    if not ok:
        raise ValueError(message)


def keys(obj, names, where):
    require(isinstance(obj, dict) and obj.keys() == set(names),
            f"{where}: missing or unexpected fields")


def check_registration(plan):
    keys(plan, ("schema", "sessions", "order_seed", "input_seed", "variants",
                "provenance", "cells", "schedule"), "plan")
    require(plan["schema"] == "simd-plan-v1", "unknown plan schema")
    sessions = plan["sessions"]
    require(isinstance(sessions, list) and len(sessions) == 2 and
            all(isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", s)
                for s in sessions) and sessions[0] != sessions[1],
            "two distinct session IDs required")
    for k in ("input_seed", "order_seed"):
        require(integer(plan[k]), f"invalid {k}")
    provenance = plan["provenance"]
    keys(provenance, ("driver", "fixtures", "oracle", "profile", "build", "commands",
                      "reload"), "provenance")
    require(all(sha(v) for v in provenance.values()), "invalid provenance digest")

    variants = plan["variants"]
    keys(variants, (*CONTROLS, "candidate"), "control variants")
    for role, variant in variants.items():
        keys(variant, ("revision", "dot", "q8"), f"{role} artifact")
        rev = variant["revision"]
        require(sha(rev, 40) and (role not in CONTROLS or rev == CONTROLS[role]),
                f"{role}: invalid source revision or wrong control")
        require(sha(variant["dot"]) and sha(variant["q8"]),
                f"{role}: two distinct per-kernel artifact digests required")

    dot = {v["dot"] for v in variants.values()}
    require(dot.isdisjoint(v["q8"] for v in variants.values()),
            "artifact reused across different kernels")

    cells = plan["cells"]
    keys(cells, CELL_ROWS, "cell matrix")
    for cell, spec in cells.items():
        keys(spec, ("input", "expected", "calls"), cell)
        require(sha(spec["input"]) and sha(spec["expected"]), f"{cell}: invalid fixture digest")
        keys(spec["calls"], PHASES, "calls")
        require(all(integer(n, 1) for n in spec["calls"].values()), f"{cell}: invalid calls")

    expected = {f"{s}/{p}/{c}/{name}/{b}" for s, p, c, name, b in itertools.product(
        sessions, PHASES, CELL_ROWS, PAIRS, range(BLOCKS_PER_SESSION))}
    orders = Counter()
    schedule = plan["schedule"]
    require(isinstance(schedule, list) and len(schedule) == len(expected), "incomplete schedule")
    for pair in schedule:
        keys(pair, ("id", "first"), "schedule")
        pid, first = pair["id"], pair["first"]
        require(isinstance(pid, str) and pid in expected, "unexpected or duplicate schedule ID")
        expected.remove(pid)
        require(first in ("left", "right"), f"{pid}: unknown scheduled first side")
        orders[pid.rsplit("/", 1)[0], first] += 1
    require(all(n == BLOCKS_PER_SESSION // 2 for n in orders.values()),
            "unbalanced schedule; each session/phase/cell/comparison needs 10 of each order")


def check_controls(controls, variants):
    # Do not ask an unsafe historical binary to run on a feature-ineligible guest.
    keys(controls, ("safe", "candidate"), "correctness controls")
    for role, kernels in controls.items():
        keys(kernels, ("dot", "q8"), f"{role} controls")
        for kernel, record in kernels.items():
            label = f"{role}/{kernel} control"
            native = "native_vector_witness" if kernel == "dot" else "native_output"
            keys(record, ("artifact", "log_sha256", native, "guests"), label)
            require(equal(record["artifact"], variants[role][kernel]), f"{label}: wrong artifact")
            require(sha(record["log_sha256"]), f"{label}: invalid log_sha256")
            require(record[native] is True, f"{label}: {native} not true")
            guests = record["guests"]
            keys(guests, ("Haswell", "Haswell,-xsave", "qemu64"), f"{label}: guests")
            for guest, result in guests.items():
                keys(result, ("no_library", "scalar_output"), f"{label}/{guest}")
                for k in result:
                    require(result[k] is True, f"{label}/{guest}: {k} not true")


def aliases(variants):
    result = {}
    for kernel in ("dot", "q8"):
        groups = defaultdict(list)
        for name in sorted(variants):
            groups[variants[name][kernel]].append(name)
        result[kernel] = [roles for roles in groups.values() if len(roles) > 1]
    return result


def check_pair(raw, pair, plan, selected):
    pid = pair["id"]
    keys(raw, ("id", "observations"), pid)
    require(equal(raw["id"], pid), f"{pid}: unexpected pair id (missing, duplicated, or out of order)")
    obs = raw["observations"]
    require(isinstance(obs, list) and len(obs) == 2, f"{pid}: expected two observations")
    _, phase, cell, comparison, _ = pid.split("/")
    spec = plan["cells"][cell]
    n = spec["calls"][phase]
    row_count = CELL_ROWS[cell]
    total_rows = None if row_count is None else n * row_count
    sides = ("left", "right") if pair["first"] == "left" else ("right", "left")
    elapsed = {}
    for side, member in zip(sides, obs):
        role = PAIRS[comparison][0 if side == "left" else 1]
        variant = plan["variants"][role]
        wanted = {"id": pid, "side": side, "role": role, "revision": variant["revision"],
                  "artifact": variant[cell.split("-")[0]], "input": spec["input"],
                  "output": spec["expected"], "validated_elements": total_rows or n,
                  "unit": "wall_ns", "calls": n, "rows": total_rows}
        keys(member, (*wanted, "elapsed"), f"{pid}/{side}")
        for key, value in wanted.items():
            require(equal(member[key], value), f"{pid}/{side}: {key} differs from registration")
        require(integer(member["elapsed"], 1), f"{pid}/{side}: invalid elapsed wall ns")
        elapsed[side] = member["elapsed"]

    if selected:
        delta = elapsed["right"] - elapsed["left"]
        return {"id": pid, "left_role": PAIRS[comparison][0], "right_role": PAIRS[comparison][1],
                "right_minus_left_ns_per_call": str(Fraction(delta, n)),
                "right_minus_left_ns_per_row": None if total_rows is None else
                str(Fraction(delta, total_rows))}


def preflight(plan_file, pin, raw_file, show_pair=None):
    data = plan_file.read_bytes()
    require(sha(pin) and hashlib.sha256(data).hexdigest() == pin, "external plan digest mismatch")
    plan = strict_json(data.decode("utf-8"))
    check_registration(plan)
    selected = None
    raw_hash = hashlib.sha256()
    with raw_file.open("rb") as stream:
        def read_line():
            line = stream.readline()
            raw_hash.update(line)
            return line.decode("utf-8")

        header = strict_json(read_line())
        keys(header, ("schema", "plan_sha256", "provenance", "controls"), "receipt header")
        require(header["schema"] == "simd-raw-v1", "unknown receipt schema")
        require(equal(header["plan_sha256"], pin), "receipt plan digest mismatch")
        require(equal(header["provenance"], plan["provenance"]), "receipt provenance mismatch")
        check_controls(header["controls"], plan["variants"])
        for pair in plan["schedule"]:
            line = read_line()
            require(line, f"missing pair: {pair['id']}")
            example = check_pair(strict_json(line), pair, plan, pair["id"] == show_pair)
            if example is not None:
                selected = example
        require(not read_line(), "extra receipt after registered schedule")
    require(show_pair is None or selected is not None, "unknown --show-pair id")
    return {"status": "structurally_consistent_only", "performance_verdict": None,
            "host_eligibility": None, "plan_sha256": pin, "raw_sha256": raw_hash.hexdigest(),
            "phase_cells": len(CELL_ROWS) * len(PHASES),
            "paired_receipts": len(plan["schedule"]), "artifact_aliases": aliases(plan["variants"]),
            "pair": selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True, help="independently pinned registration digest")
    parser.add_argument("--raw", type=Path, required=True, help="ordered receipt journal (JSON Lines)")
    parser.add_argument("--show-pair", help="include exact normalization for one registered pair ID")
    args = parser.parse_args()
    try:
        result = preflight(args.plan, args.plan_sha256, args.raw, args.show_pair)
    except (OSError, ValueError, RecursionError) as e:
        parser.exit(1, f"invalid SIMD evidence: {e}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
