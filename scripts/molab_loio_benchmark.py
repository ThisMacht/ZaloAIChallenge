"""Phase 2.2 Molab Blackwell (`RTX Pro 6000`, 96GB `sm_120`) LOIO Candidate Stack Benchmark.

Uses `HFTransformersChatBackend` (PyTorch SDPA / cuDNN FlashAttention `bf16`, `batch_size=8`,
length-sorted batching + early code-fence stopping) inside isolated child subprocesses so models
run cleanly on 4-vCPU `sm_120` containers without `vllm` JIT-compilation stalls.
"""


def _run_molab_benchmark() -> None:
    import hashlib
    import json
    import os
    from pathlib import Path
    import shutil
    import signal
    import subprocess
    import sys
    import tarfile
    import textwrap

    import dotenv
    import torch

    dotenv.load_dotenv(".env", override=False)

    dev_name = torch.cuda.get_device_name(0)
    cc = list(torch.cuda.get_device_capability(0))
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"[gpu] {dev_name} | capability={cc} | vram_gb={vram_gb}", flush=True)

    shutil.rmtree("/tmp/dm_site_packages", ignore_errors=True)
    site_dir = Path("/tmp/dm_pkgs_notorch")
    if not (site_dir / ".installed_ok").exists():
        site_dir.mkdir(parents=True, exist_ok=True)
        uv_bin = shutil.which("uv")
        base_pkgs = [
            "transformers>=4.51.3",
            "duckdb>=1.2.0",
            "python-calamine>=0.3.1",
            "openpyxl>=3.1.5",
            "psutil",
            "python-dotenv>=1.0.1",
        ]
        nodeps_pkgs = ["accelerate>=1.3.0", "peft>=0.14.0"]
        if uv_bin:
            subprocess.run(
                [uv_bin, "pip", "install", "--python", sys.executable, "--target", str(site_dir), "-q", *base_pkgs],
                check=True,
            )
            subprocess.run(
                [
                    uv_bin,
                    "pip",
                    "install",
                    "--python",
                    sys.executable,
                    "--target",
                    str(site_dir),
                    "--no-deps",
                    "-q",
                    *nodeps_pkgs,
                ],
                check=True,
            )
        else:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--target", str(site_dir), "-q", *base_pkgs], check=True
            )
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--target", str(site_dir), "--no-deps", "-q", *nodeps_pkgs],
                check=True,
            )
        (site_dir / ".installed_ok").write_text("ok", encoding="utf-8")
    if str(site_dir) not in sys.path:
        sys.path.insert(0, str(site_dir))

    work_dir = Path("/tmp/datamate_ws_v2")
    requested_pack = os.environ.get("DATAMATE_PACK_PATH")
    candidates = [Path(requested_pack)] if requested_pack else [Path("molab_pack_v2.tar"), *Path(".").glob("**/molab_pack_v2.tar")]
    pack_candidates = [p for p in candidates if p.is_file()]
    if pack_candidates:
        pack_path = pack_candidates[0]
        pack_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()
        sha_marker = work_dir / ".unpacked_sha256"
        if not sha_marker.exists() or sha_marker.read_text().strip() != pack_sha:
            work_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(pack_path, "r:*") as tf:
                tf.extractall(work_dir)
            sha_marker.write_text(pack_sha)
            print(f"[preflight] Unpacked {pack_path} ({pack_path.stat().st_size:,} bytes)", flush=True)
    elif not (work_dir / "dataset" / "train" / "questions.jsonl").exists():
        raise FileNotFoundError("molab_pack_v2.tar not found in workspace or /tmp/datamate_ws_v2")

    src_path = str((work_dir / "src").resolve())
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    os.environ["PYTHONPATH"] = f"{site_dir}:{src_path}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")

    from datamate.splits import get_experiment_split, get_loio_folds, select_development_benchmark
    from datamate.provenance import inference_source_fingerprint

    train_dir = work_dir / "dataset" / "train"
    biz_to_fold = {b: f.fold_id for f in get_loio_folds() for b in f.val_businesses}
    qs = [json.loads(ln) for ln in (train_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ans_by_id = {
        obj["id"]: obj
        for obj in (
            json.loads(ln) for ln in (train_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
        )
    }

    policy = get_experiment_split()
    eval_qs = select_development_benchmark(qs, ans_by_id, per_fold=12)

    bench_split = Path("/tmp/datamate_loio_bench_split_v4")
    bench_split.mkdir(parents=True, exist_ok=True)
    for fname in ("rulebook.md", "calendar.csv", "businesses"):
        src_item = train_dir / fname
        dst = bench_split / fname
        if src_item.exists() and not dst.exists():
            dst.symlink_to(src_item.resolve())
    (bench_split / "questions.jsonl").write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in eval_qs) + "\n",
        encoding="utf-8",
    )

    child_code = textwrap.dedent(
        """
        from dataclasses import asdict
        import json
        import os
        from pathlib import Path
        import sys
        import time

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        work_dir = Path("/tmp/datamate_ws_v2")
        sys.path.insert(0, "/tmp/dm_pkgs_notorch")
        sys.path.insert(0, str((work_dir / "src").resolve()))

        from datamate.agent.hf_backend import DualHFTransformersBackend, HFTransformersChatBackend
        from datamate.agent.orchestrator import DualPathOrchestrator
        from datamate.calibration import PAAbstentionCalibrator
        from datamate.eval_pa import evaluate_predictions
        from datamate.splits import get_loio_folds

        st = json.loads(sys.argv[1])
        bench_split = Path(sys.argv[2])
        out_json_path = Path(sys.argv[3])
        train_dir = work_dir / "dataset" / "train"

        eval_qs = [json.loads(ln) for ln in (bench_split / "questions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        eval_qids = {q["id"] for q in eval_qs}
        all_refs = [json.loads(ln) for ln in (train_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        eval_refs = [r for r in all_refs if r["id"] in eval_qids]
        gold_by_id = {r["id"]: r for r in eval_refs}
        biz_to_fold = {b: f.fold_id for f in get_loio_folds() for b in f.val_businesses}

        t0 = time.perf_counter()
        if st["kind"] == "dual":
            p_llm = HFTransformersChatBackend(st["primary"], batch_size=8, enable_thinking=False)
            s_llm = HFTransformersChatBackend(st["secondary"], batch_size=8, enable_thinking=False)
            backend = DualHFTransformersBackend(primary=p_llm, secondary=s_llm)
        else:
            backend = HFTransformersChatBackend(st["primary"], batch_size=8, enable_thinking=False)
        load_s = time.perf_counter() - t0
        print(f"  [{st['name']}] loaded weights in {load_s:.1f}s; running {len(eval_qs)} development questions...", flush=True)

        t_inf = time.perf_counter()
        cal = PAAbstentionCalibrator()
        orch = DualPathOrchestrator(
            backend=backend,
            calibrator=cal,
            sandbox_workers=6,
            max_gen_tokens=st["max_gen_tokens"],
        )
        traces = orch.run_split(
            split_dir=bench_split,
            output_submission_path=Path(f"/tmp/bench_{st['name']}.jsonl"),
            logs_dir=Path(f"/tmp/bench_{st['name']}_logs"),
            cache_db_dir="/tmp/datamate_bench_duckdb_v4",
        )
        orch.close()
        backend.close()
        elapsed_s = time.perf_counter() - t_inf

        preds_map = {tr.question_id: tr.final_record for tr in traces}
        rep = evaluate_predictions(preds_map, eval_refs)

        cal_oof = PAAbstentionCalibrator()
        cal_rep = cal_oof.fit_oof_loio([asdict(t) for t in traces], gold_by_id, biz_to_fold)

        consensus_cnt = sum(1 for tr in traces if tr.consensus_status.startswith("consensus_sql_pandas"))
        row = {
            "stack": st["name"],
            "params_b": st["params_b"],
            "questions": rep.total,
            "correct": rep.correct,
            "abstain": rep.abstain,
            "wrong": rep.wrong,
            "pa_score": round(rep.pa_score, 4),
            "accuracy": round(rep.correct / max(1, rep.total), 4),
            "attempted_accuracy": round(rep.correct / max(1, rep.correct + rep.wrong), 4),
            "traces_dir": f"/tmp/bench_{st['name']}_logs",
            "raw_pa_no_abstain": round(cal_rep.raw_pa_no_abstain, 4),
            "oof_calibrated_pa": round(cal_rep.oof_calibrated_pa, 4),
            "optimal_tau": cal_rep.optimal_threshold,
            "sql_pandas_consensus_rate": round(consensus_cnt / max(1, rep.total), 4),
            "by_type": rep.by_type,
            "load_seconds": round(load_s, 2),
            "elapsed_seconds": round(elapsed_s, 2),
            "sec_per_question": round(elapsed_s / max(1, rep.total), 2),
        }
        out_json_path.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        """
    )
    def _wrap_child_main(src: str) -> str:
        body = textwrap.indent(textwrap.dedent(src).lstrip("\n"), "    ")
        return f"def _child_main() -> None:\n{body}\n\nif __name__ == '__main__':\n    _child_main()\n"

    child_py = Path("/tmp/_eval_single_stack_v5.py")
    child_py.write_text(_wrap_child_main(child_code), encoding="utf-8")

    stacks = [
        {
            "name": "qwen3_14b_nothink",
            "kind": "single",
            "primary": "Qwen/Qwen3-14B",
            "params_b": 14.77,
            "max_gen_tokens": 640,
        },
        {
            "name": "qwen25_coder_14b",
            "kind": "single",
            "primary": "Qwen/Qwen2.5-Coder-14B-Instruct",
            "params_b": 14.77,
            "max_gen_tokens": 640,
        },
        {
            "name": "qwen3_8b_plus_4b_dual",
            "kind": "dual",
            "primary": "Qwen/Qwen3-8B",
            "secondary": "Qwen/Qwen3-4B",
            "params_b": 12.21,
            "max_gen_tokens": 640,
        },
    ]

    candidate_names = [stack["name"] for stack in stacks]
    requested = os.environ.get("DATAMATE_BENCHMARK_STACKS", "").strip()
    if requested:
        names = [name.strip() for name in requested.split(",") if name.strip()]
        if not names or set(names) - set(candidate_names):
            raise ValueError(f"Unknown benchmark stacks: {names}")
        stacks = [stack for stack in stacks if stack["name"] in names]

    results_summary: list[dict] = []
    for st in stacks:
        print(f"\n=== Benchmarking {st['name']} ({st['params_b']}B <= 15.0B) ===", flush=True)
        res_file = Path(f"/tmp/res_v4_{st['name']}.json")
        res_file.unlink(missing_ok=True)
        proc = subprocess.run(
            [sys.executable, str(child_py), json.dumps(st), str(bench_split), str(res_file)],
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not res_file.exists():
            print(f"[stack warning] {st['name']} rc={proc.returncode}", flush=True)
            results_summary.append(
                {
                    "stack": st["name"],
                    "params_b": st["params_b"],
                    "error": f"rc={proc.returncode}",
                    "pa_score": -1.0,
                    "oof_calibrated_pa": -1.0,
                    "elapsed_seconds": 999999.0,
                }
            )
            continue
        row = json.loads(res_file.read_text(encoding="utf-8"))
        results_summary.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    results_summary.sort(key=lambda r: (-r["oof_calibrated_pa"], -r["pa_score"], r["elapsed_seconds"]))
    if results_summary[0]["pa_score"] <= -0.99:
        raise RuntimeError(f"All candidate stacks failed in LOIO benchmark: {results_summary}")
    payload = {
        "gpu": dev_name,
        "capability": cc,
        "vram_gb": vram_gb,
        "winner": results_summary[0]["stack"],
        "evaluation_protocol": policy.protocol,
        "inference_source_sha256": inference_source_fingerprint(),
        "evaluated_stacks": [stack["name"] for stack in stacks],
        "selection_complete": len(stacks) == len(candidate_names),
        "development_businesses": list(policy.development_businesses),
        "stacks": results_summary,
    }
    out_json = Path("loio_benchmark_results.json")
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("__MOLAB_ARTIFACT__ " + json.dumps({"name": "loio_benchmark", "path": str(out_json), "value": payload}), flush=True)


if __name__ == "__main__":
    _run_molab_benchmark()
