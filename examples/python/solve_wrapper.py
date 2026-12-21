#!/usr/bin/env python3
"""Minimal Python wrapper invoking the native Rust `hanzo-gen solve` subcommand.

Demonstrates how Python harnesses and eval pipelines can delegate lean parallel
hypothesis branching, Stage 0 oracle validation, local verification, instant
early-cancel, and counterexample repair to the native Rust `hanzo-gen` binary.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def run_native_gen_solve(
    problem_text: str,
    public_tests: list[dict[str, Any]],
    *,
    gen_bin: str = "hanzo-gen",
    base_url: str = "http://127.0.0.1:36900",
    model: str = "default",
    parallel: int = 4,
    max_rounds: int = 4,
    oracle: bool = True,
    lean: bool = True,
    func_name: str | None = None,
    starter_code: str | None = None,
    timeout_secs: int = 150,
    tle_ms: int = 1500,
) -> tuple[str, dict[str, Any]]:
    """Invoke native Rust `hanzo-gen solve` and return `(solution_code, report_dict)`."""
    with tempfile.TemporaryDirectory(prefix="hanzo_gen_solve_py_") as td:
        root = Path(td)
        prob_path = root / "problem.md"
        tests_path = root / "public_tests.json"
        out_path = root / "solution.py"
        report_path = root / "report.json"

        prob_path.write_text(problem_text, encoding="utf-8")
        tests_path.write_text(json.dumps(public_tests), encoding="utf-8")

        cmd = [
            gen_bin,
            "solve",
            "--problem",
            str(prob_path),
            "--public-tests",
            str(tests_path),
            "--output",
            str(out_path),
            "--report-json",
            str(report_path),
            "--parallel",
            str(parallel),
            "--max-rounds",
            str(max_rounds),
            "--lean",
            "true" if lean else "false",
            "--base-url",
            base_url,
            "--model",
            model,
            "--timeout-secs",
            str(timeout_secs),
            "--tle-ms",
            str(tle_ms),
        ]
        if oracle:
            cmd.append("--oracle")
        if func_name:
            cmd.extend(["--func-name", func_name, "--test-type", "functional"])
        if starter_code:
            starter_path = root / "starter.py"
            starter_path.write_text(starter_code, encoding="utf-8")
            cmd.extend(["--starter-code", str(starter_path)])

        subprocess.run(cmd, check=False, timeout=timeout_secs + 120)
        code = out_path.read_text(encoding="utf-8") if out_path.is_file() else ""
        report = (
            json.loads(report_path.read_text(encoding="utf-8"))
            if report_path.is_file()
            else {"error": "missing_report"}
        )
        return code, report


if __name__ == "__main__":
    code, rep = run_native_gen_solve(
        "Read two space-separated integers a and b from stdin and print a + b.",
        [{"input": "2 3\n", "output": "5\n"}],
        oracle=False,
        parallel=2,
        timeout_secs=30,
    )
    print(json.dumps({"code_len": len(code), "report": rep}, indent=2))
