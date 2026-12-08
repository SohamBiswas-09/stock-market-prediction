#!/usr/bin/env python3
"""Project-local Gravitas verification runner for SMP.

Reads project-declared validators from .gravitas/config.json, executes them,
writes a fresh evidence record, and emits strict VERDICT: PASS / FAIL.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / ".gravitas" / "config.json"


def run_validator(validator: dict) -> dict:
    cmd = validator["command"]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    return {
        "id": validator["id"],
        "kind": validator["kind"],
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gravitas project verification runner")
    parser.add_argument("--session", default="mtech-baseline", help="Gravitas session name for evidence ledger")
    parser.add_argument("--only", help="Run a single validator by id")
    args = parser.parse_args()

    if not CONFIG_PATH.is_file():
        print("VERDICT: FAIL -- missing .gravitas/config.json")
        return 1

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    validators = cfg.get("validators", [])
    if args.only:
        validators = [v for v in validators if v["id"] == args.only]
    if not validators:
        print("VERDICT: FAIL -- no matching validators declared in .gravitas/config.json")
        return 1

    results = []
    all_passed = True
    for v in validators:
        print(f"[GRAVITAS] Running validator: {v['id']} ({' '.join(v['command'])})")
        res = run_validator(v)
        results.append(res)
        if res["stdout"].strip():
            print(res["stdout"].strip())
        if res["stderr"].strip():
            print(res["stderr"].strip(), file=sys.stderr)
        print(f"[GRAVITAS] {v['id']}: {res['status']}\n" + "-" * 60)
        if res["status"] != "PASS":
            all_passed = False

    # Persist fresh evidence ledger
    session_dir = ROOT / ".gravitas" / "sessions" / args.session
    session_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = session_dir / "evidence.json"
    evidence_payload = {
        "session": args.session,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "verdict": "PASS" if all_passed else "FAIL",
        "validators": [
            {k: v for k, v in r.items() if k not in ("stdout", "stderr")}
            for r in results
        ],
    }
    evidence_path.write_text(json.dumps(evidence_payload, indent=2), encoding="utf-8")

    if all_passed:
        print("VERDICT: PASS")
        return 0
    failed = [r["id"] for r in results if r["status"] != "PASS"]
    print(f"VERDICT: FAIL -- failed validators: {', '.join(failed)}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
