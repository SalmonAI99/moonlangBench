#!/usr/bin/env python3
"""Validate lightweight registry entries; never execute submitted scripts.

Tier-0 verification belongs in the submission repo (and gates registration).
A registry copy alone cannot prove that remote artifacts reproduce its scores.
"""
import json
import math
import re
import sys
from datetime import date
from pathlib import Path

import yaml
from programbench.submission import benchmark_instances

REGISTRY = Path(__file__).resolve().parent.parent / "submissions"


def check_entry(entry: Path) -> list[str]:
    errors = []
    try:
        pointer = yaml.safe_load((entry / "pointer.yaml").read_text())
        manifest = yaml.safe_load((entry / "submission.yaml").read_text())
        scores = json.loads((entry / "_stats/score.json").read_text())
        if not isinstance(pointer, dict) or not isinstance(manifest, dict):
            return ["pointer.yaml and submission.yaml must be mappings"]
        if pointer.get("submission_id") != entry.name:
            errors.append("pointer submission_id must match directory")
        if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/?", str(pointer.get("source", ""))):
            errors.append("source must be a public HTTPS GitHub repository URL")
        if not re.fullmatch(r"[0-9a-fA-F]{40}", str(pointer.get("commit", ""))):
            errors.append("commit must be a full immutable SHA, not a branch/tag")
        system = manifest.get("system") or {}
        for field in ("model", "provider", "agent"):
            if not isinstance(system.get(field), str) or system[field].strip() in ("", "TODO"):
                errors.append(f"system.{field} must be filled in")
        for field in ("is_os_model", "is_os_scaffold"):
            if type(system.get(field)) is not bool:
                errors.append(f"system.{field} must be boolean")
        if system.get("release_date"):
            value = str(system["release_date"])
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                errors.append("release_date must be YYYY-MM-DD")
            else:
                date.fromisoformat(value)
        if not isinstance(scores, dict) or not scores:
            return errors + ["score.json must be a nonempty per-instance test map"]
        known = benchmark_instances()
        for iid, tests in scores.items():
            if iid not in known:
                errors.append(f"unknown benchmark instance: {iid}")
            if not isinstance(tests, dict) or any(type(v) is not bool for v in tests.values()):
                errors.append(f"{iid}: scores must be {{branch/test: boolean}}, not numeric scores")
        for path in (entry / "_stats").glob("*.json"):
            values = json.loads(path.read_text())
            if not isinstance(values, dict):
                errors.append(f"{path.name}: must be a per-instance map")
                continue
            if set(values) - set(scores):
                errors.append(f"{path.name}: contains unscored instance IDs")
            if path.stem in ("cost", "calls", "tokens"):
                for value in values.values():
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        errors.append(f"{path.name}: stats must be finite nonnegative numbers")
                        break
        allowed = {"pointer.yaml", "submission.yaml", "_stats"}
        if any(p.name not in allowed for p in entry.iterdir()):
            errors.append("registry entries may contain only pointer.yaml, submission.yaml and _stats/")
        if any(not p.is_file() or p.suffix != ".json" for p in (entry / "_stats").iterdir()):
            errors.append("_stats/ may contain only JSON stat files")
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
        errors.append(f"invalid entry: {exc}")
    return errors


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else REGISTRY
    if not root.is_dir():
        raise SystemExit(f"Registry directory missing: {root}")
    entries = [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith('.')]
    problems = {p.name: errs for p in entries if (errs := check_entry(p))}
    for name, errors in problems.items():
        for error in errors:
            print(f"::error::{name}: {error}")
    if problems:
        raise SystemExit(f"{len(problems)} invalid submissions")
    print(f"OK: {len(entries)} valid registry entries")


if __name__ == "__main__":
    main()
