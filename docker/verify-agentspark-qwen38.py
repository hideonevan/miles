#!/usr/bin/env python3
"""Record M0 imports and provenance; does not execute training or GPU kernels."""

import argparse
import importlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/root/miles"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    lock = json.loads((Path(__file__).parent / "agentspark-source-lock.json").read_text())
    report = {"python": sys.version, "repo": str(repo), "sources": {}, "packages": {}, "imports": {}}
    failures = []

    for name, path in {
        "miles": repo,
        "megatron": Path("/root/Megatron-LM"),
        "sglang": Path("/sgl-workspace/sglang"),
    }.items():
        result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
        head = result.stdout.strip()
        entry = {"path": str(path), "head": head, "expected_baseline": lock[name]}
        if name == "miles" and result.returncode == 0:
            check = subprocess.run(
                ["git", "-C", str(path), "merge-base", "--is-ancestor", lock[name], "HEAD"],
                capture_output=True,
                text=True,
            )
            matches = check.returncode == 0
        else:
            matches = result.returncode == 0 and head == lock[name]
        entry["matches"] = matches
        report["sources"][name] = entry
        if not matches:
            failures.append(f"source mismatch: {name}")

    sys.path[:0] = [str(repo), "/root/Megatron-LM", "/sgl-workspace/sglang/python"]
    for name in (
        "torch",
        "transformers",
        "triton",
        "transformer-engine",
        "mbridge",
        "sglang",
        "flash-qla",
        "tilelang",
        "apache-tvm-ffi",
        "ray",
    ):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
            failures.append(f"missing package: {name}")

    for name in (
        "miles",
        "torch",
        "transformer_engine.pytorch",
        "mbridge",
        "sglang",
        "flash_qla",
        "megatron.core.transformer.transformer_block",
        "miles_plugins.mbridge.qwen3_8_next",
        "miles_plugins.models.qwen3_8_next.model_provider",
        "sglang.srt.parser.template_detection",
        "miles.rollout.session.server",
    ):
        try:
            module = importlib.import_module(name)
            report["imports"][name] = {"ok": True, "file": getattr(module, "__file__", None)}
            if name == "miles":
                paths = [Path(p).resolve() for p in module.__path__]
                if not paths or any(not p.is_relative_to(repo) for p in paths):
                    raise RuntimeError(f"miles resolves outside requested repository: {paths}")
            if name == "sglang.srt.parser.template_detection":
                if not callable(getattr(module, "detect_inline_system_support", None)):
                    raise RuntimeError("SGLang is missing detect_inline_system_support")
            if name == "megatron.core.transformer.transformer_block":
                if "hc_head_contraction" not in module.TransformerBlockSubmodules.__dataclass_fields__:
                    raise RuntimeError("Megatron is missing hc_head_contraction")
        except Exception as exc:
            report["imports"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            failures.append(f"import/interface: {name}")

    check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    report["pip_check"] = {
        "returncode": check.returncode,
        "stdout": check.stdout,
        "stderr": check.stderr,
        "known_review_item": lock["package_compatibility_pending"][0],
    }
    if check.returncode:
        failures.append("pip check requires review (including known FlashQLA/ffi metadata conflict)")
    report["failures"] = failures
    report["status"] = "needs_review" if failures else "imports_passed_gpu_validation_pending"
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload)
    print(payload, end="")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
