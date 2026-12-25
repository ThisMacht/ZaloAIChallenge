"""Prepare matched, label-free DataMate type-intent GPU experiment configs.

This script only writes JSON configurations on CPU. The resulting runs use
scripts/research_benchmark.py on Marimo Molab (GPU required).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

MODES = ("sql_compact", "typed_sql_audit", "typed_sql")


def make_configs(
    screen_path: Path,
    *,
    model: str,
    revision: str,
    limit: int | None = None,
    max_tokens: int = 640,
    batch_size: int = 4,
    thinking: bool = False,
    modes: tuple[str, ...] = MODES,
    backend: str = "hf",
) -> dict[str, dict]:
    if not model.strip() or not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
        raise ValueError("Model name and a pinned, 40-hex-character checkpoint revision are required")
    if max_tokens <= 0 or batch_size <= 0:
        raise ValueError("max_tokens and batch_size must be positive")
    content = screen_path.read_bytes()
    screen = json.loads(content)
    if screen.get("protocol") != "development16_calibration8_industry_holdout6_v1":
        raise ValueError("Expected the frozen development screen protocol")
    if screen.get("count") != len(screen.get("questions", [])):
        raise ValueError("Screen count must match the question inventory")
    records = screen["questions"]
    if limit is not None:
        if not 1 <= limit <= len(records):
            raise ValueError("limit must fall within the screen question count")
        records = records[:limit]
    ids = [q["id"] for q in records]
    if len(ids) != len(set(ids)) or any(not re.fullmatch(r"q_[a-f0-9]+", qid) for qid in ids):
        raise ValueError("Question IDs must be unique and use the normal experiment format")
    manifest_sha = hashlib.sha256(content).hexdigest()
    result = {}
    for mode in modes:
        result[mode] = {
            "name": f"type-intent-{len(ids)}-{mode}",
            "mode": mode,
            "model": model,
            "revision": revision.lower(),
            "question_ids": ids,
            "selection": screen["selection"],
            "screen_manifest_sha256": manifest_sha,
            "screen_count": screen["count"],
            "smoke_subset_only": len(ids) != screen["count"],
            "batch_size": batch_size,
            "max_tokens": max_tokens,
            "context_tokens": 32768,
            "repair": True,
            "thinking": thinking,
            "backend": backend,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=Path("docs/research/screen_320.json"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True, help="Pinned model commit SHA (40 hex chars)")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="Technical smoke subset only; omit for full 320")
    parser.add_argument("--max-tokens", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--modes", nargs="+", default=list(MODES), help="Any research_benchmark.py mode, e.g. dual")
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    args = parser.parse_args()
    configs = make_configs(
        args.screen,
        model=args.model,
        revision=args.revision,
        limit=args.limit,
        max_tokens=args.max_tokens,
        batch_size=args.batch_size,
        thinking=args.thinking,
        modes=tuple(args.modes),
        backend=args.backend,
    )
    paths = {mode: args.out_dir / f"{mode}.json" for mode in configs}
    existing = [str(p) for p in paths.values() if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to overwrite existing experiment configs: {existing}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mode, path in paths.items():
        path.write_text(json.dumps(configs[mode], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{mode}: {path}")


if __name__ == "__main__":
    main()
