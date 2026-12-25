"""Command-line entrypoint for DataMate offline inference, evaluation, and synthetic data generation."""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any, Callable

from datamate.agent.orchestrator import DualPathOrchestrator
from datamate.calibration.abstention import PAAbstentionCalibrator, adapter_fingerprint
from datamate.eval_pa import evaluate_jsonl_files
from datamate.provenance import require_current_inference_source


def _parse_lora_map(lora_dir: str | None) -> dict[str, str] | None:
    if not lora_dir:
        return None
    root = Path(lora_dir)
    if not root.exists():
        return None
    if (root / "adapter_config.json").exists():
        return {"sql": str(root), "pandas": str(root), "auditor": str(root)}
    mapping: dict[str, str] = {}
    for role in ("sql", "pandas", "auditor"):
        cand = root / role
        if (cand / "adapter_config.json").exists():
            mapping[role] = str(cand)
    return mapping or None


def _load_prediction_calibrator(path: str | None, lora_dir: str | None, threshold: float) -> PAAbstentionCalibrator:
    if not path or not Path(path).exists():
        return PAAbstentionCalibrator(threshold=threshold)
    calibrator = PAAbstentionCalibrator.load_json(path)
    expected = calibrator.provenance.get("adapter_sha256")
    if not expected or calibrator.provenance.get("source") != "fresh_final_adapter_reserved_calibration":
        raise ValueError("Calibrator lacks final-adapter provenance; regenerate final-model calibration")
    require_current_inference_source(calibrator.provenance)
    adapters = _parse_lora_map(lora_dir)
    if not adapters or not adapters.get("sql") or adapter_fingerprint(adapters["sql"]) != expected:
        raise ValueError("Calibrator belongs to a different adapter; regenerate final-model calibration")
    return calibrator


def _build_inference_backend(
    *,
    backend_kind: str,
    primary_model: str,
    auditor_model: str,
    lora_dir: str | None,
    tp_size: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    disable_thinking: bool,
    hf_batch_size: int = 8,
    model_revision: str | None = None,
    seed: int = 42,
    temperature: float = 0.0,
) -> Any:
    lora_map = _parse_lora_map(lora_dir)
    use_hf = backend_kind == "hf"
    if backend_kind == "auto":
        try:
            import vllm  # noqa: F401
        except Exception:
            use_hf = True

    if use_hf:
        from datamate.agent.hf_backend import DualHFTransformersBackend, HFTransformersChatBackend

        primary_lora = lora_map.get("sql") if lora_map else None
        if auditor_model:
            p_llm = HFTransformersChatBackend(
                primary_model,
                lora_path=primary_lora,
                batch_size=hf_batch_size,
                enable_thinking=not disable_thinking,
                max_context_tokens=max_model_len,
            )
            s_llm = HFTransformersChatBackend(
                auditor_model,
                batch_size=hf_batch_size,
                enable_thinking=not disable_thinking,
                max_context_tokens=max_model_len,
            )
            return DualHFTransformersBackend(primary=p_llm, secondary=s_llm)
        return HFTransformersChatBackend(
            primary_model,
            revision=model_revision,
            lora_path=primary_lora,
            batch_size=hf_batch_size,
            enable_thinking=not disable_thinking,
            max_context_tokens=max_model_len,
        )

    from datamate.agent.vllm_backend import DualModelVLLMBackend, VLLMChatBackend

    if auditor_model:
        primary = VLLMChatBackend(
            model_name_or_path=primary_model,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=0.44,
            max_model_len=max_model_len,
            lora_adapters=lora_map,
            enable_thinking=not disable_thinking,
        )
        auditor = VLLMChatBackend(
            model_name_or_path=auditor_model,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=0.44,
            max_model_len=max_model_len,
            enable_thinking=not disable_thinking,
        )
        return DualModelVLLMBackend(primary_backend=primary, secondary_backend=auditor)
    return VLLMChatBackend(
        model_name_or_path=primary_model,
        revision=model_revision,
        seed=seed,
        temperature=temperature,
        tensor_parallel_size=tp_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        lora_adapters=lora_map,
        enable_thinking=not disable_thinking,
    )


def _worker_shard_run(args_dict: dict[str, Any]) -> str:
    """Data-parallel worker pinned to a single GPU (e.g. GPU 0 or GPU 1 on 2x RTX 5090)."""
    gpu_id = args_dict["gpu_id"]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args_dict.get("gpu_device", gpu_id))

    backend = _build_inference_backend(
        backend_kind=args_dict["backend"],
        primary_model=args_dict["primary_model"],
        auditor_model=args_dict["auditor_model"],
        lora_dir=args_dict.get("lora_dir"),
        tp_size=1,
        gpu_memory_utilization=args_dict["gpu_memory_utilization"],
        max_model_len=args_dict["max_model_len"],
        disable_thinking=args_dict["disable_thinking"],
        hf_batch_size=args_dict["hf_batch_size"],
        model_revision=args_dict.get('model_revision'),
        seed=args_dict.get('seed',42),
        temperature=args_dict.get('temperature',0.0),
    )

    orch = None
    try:
        orch = _prediction_orchestrator(backend,args_dict)
        shard_out = Path(args_dict["shard_submission_path"])
        orch.run_split(
            split_dir=args_dict["data_dir"],
            output_submission_path=shard_out,
            logs_dir=args_dict["logs_dir"],
            cache_db_dir=Path(args_dict["cache_db_dir"]) / f"gpu_{gpu_id}",
            filter_business_ids=set(args_dict["business_ids"]),
            filter_question_ids=set(args_dict["question_ids"]),
            on_trace=lambda trace: _append_submission_record(
                args_dict["final_submission_path"], trace.final_record
            ),
            **({'semantic_views_enabled':False,'semantic_views_scope':'order_lines'}
               if args_dict.get('inference_manifest') else {}),
        )
        return str(shard_out)
    finally:
        if orch is not None:
            orch.close()
        if hasattr(backend, "close"):
            backend.close()


def _append_submission_record(path: str | Path, record: dict[str, Any]) -> None:
    """Publish one complete answer directly to the scored file across GPU workers."""
    import fcntl

    payload = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    with Path(path).open("ab", buffering=0) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            stream.write(payload)
            os.fsync(stream.fileno())
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _run_gpu_shards(
    specs: list[dict[str, Any]],
    worker: Callable[[dict[str, Any]], Any] = _worker_shard_run,
) -> None:
    """Use non-daemon processes so each GPU worker may spawn sandbox/vLLM children."""
    ctx = mp.get_context("spawn")
    processes: list[Any] = []
    try:
        for spec in specs:
            proc = ctx.Process(target=worker, args=(spec,), daemon=False)
            proc.start()
            processes.append(proc)
        for proc in processes:
            proc.join()
        failed = [proc.exitcode for proc in processes if proc.exitcode != 0]
        if failed:
            raise RuntimeError(f"GPU shards failed with exit codes {failed}; completed answers are preserved.")
    finally:
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join()


def _order_completed_submission(path: Path, questions: list[dict[str, Any]]) -> None:
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # Preserve all complete answers even after an interrupted write.
        if isinstance(record, dict) and isinstance(record.get("id"), str):
            records[record["id"]] = record
    tmp_path = path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as stream:
        for question in questions:
            record = records.get(question["id"], {"id": question["id"], "type": "abstain"})
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp_path.replace(path)


def _prediction_orchestrator(backend, settings):
    manifest=settings.get('inference_manifest')
    if manifest:
        from datamate.deployment import make_orchestrator
        return make_orchestrator(backend,manifest,collect_traces=settings.get('collect_traces',False))
    calibrator=_load_prediction_calibrator(settings.get('calibrator_json'),settings.get('lora_dir'),settings['abstain_threshold'])
    return DualPathOrchestrator(backend=backend,abstain_threshold=settings['abstain_threshold'],calibrator=calibrator,
        sandbox_workers=settings['sandbox_workers'],max_gen_tokens=settings['max_gen_tokens'])


def _record_final_runtime(args,backend,result_dir):
    if not getattr(args,'inference_manifest',None):
        return
    from datamate.deployment import load_manifest,inference_hash,sha
    from datamate.provenance import inference_source_fingerprint
    import importlib.metadata
    import platform
    import subprocess
    m=load_manifest(args.inference_manifest,calibrated=not args.collect_traces)
    cfg=backend.cfg;expected=m['inference']
    if (cfg.seed!=expected['seed'] or cfg.temperature!=expected['temperature']
            or cfg.max_model_len!=expected['context_tokens'] or cfg.enable_thinking!=expected['thinking']
            or cfg.tensor_parallel_size!=expected['tensor_parallel_size'] or cfg.dtype!=expected['dtype']
            or cfg.gpu_memory_utilization!=expected['gpu_memory_utilization']
            or cfg.enable_prefix_caching!=expected['enable_prefix_caching']):
        raise ValueError('Loaded backend differs from final manifest')
    if args.collect_traces:
        backend.generation_evidence_dir=result_dir/'native_calls'
    report=dict(inference_manifest_sha256=inference_hash(m),inference_source_sha256=inference_source_fingerprint(),
        collect_traces=args.collect_traces,python=platform.python_version(),
        packages={k:importlib.metadata.version(k) for k in m['runtime']['packages']},
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version,memory.total','--format=csv,noheader'],text=True),
        settings=expected,labels_read=0)
    if args.collect_traces:
        data=Path(args.data_dir)
        files=[data/'questions.jsonl',data/'rulebook.md',data/'calendar.csv']
        files.extend(p for p in (data/'data').rglob('*') if p.is_file())
        report['input_sha256']={p.relative_to(data).as_posix():sha(p) for p in files}
    (result_dir/'inference_runtime.json').write_text(json.dumps(report,indent=2)+'\n')


def _apply_final_manifest(args):
    path=getattr(args,'inference_manifest',None)
    if not path:
        return
    if any((Path(args.data_dir)/'businesses').glob('*/compiled_meta.json')):
        raise ValueError('Final single-path deployment requires raw input files')
    from datamate.deployment import asset_path,load_manifest,verify_runtime
    m=load_manifest(path,calibrated=not args.collect_traces,verify_assets=True)
    verify_runtime(m)
    cfg=m['inference'];root=Path(path).parent
    expected=dict(backend=cfg['backend'],primary_model=str(asset_path(root,m['model']['path'])),
        auditor_model='',lora_dir='',max_gen_tokens=cfg['max_tokens'],max_model_len=cfg['context_tokens'],
        sandbox_workers=cfg['sandbox_workers'],disable_thinking=not cfg['thinking'],no_data_parallel=True,
        num_gpus=cfg['tensor_parallel_size'],gpu_memory_utilization=cfg['gpu_memory_utilization'])
    for name,value in expected.items():
        if getattr(args,name)!=value:
            raise ValueError('CLI override differs from final manifest: '+name)
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','').strip()
    if visible:
        available=len([d for d in visible.split(',') if d.strip() and d.strip()!='-1'])
    else:
        import subprocess
        probe=subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True,check=True)
        available=sum(line.startswith('GPU ') for line in probe.stdout.splitlines())
    if available<cfg['tensor_parallel_size']:
        raise ValueError(f"Final profile requires {cfg['tensor_parallel_size']} GPUs; {available} visible")
    args.model_revision=m['model']['revision'];args.seed=cfg['seed'];args.temperature=cfg['temperature']


def cmd_predict(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    _apply_final_manifest(args)
    if getattr(args,'inference_manifest',None) and args.collect_traces and (Path(args.data_dir)/'answers.jsonl').exists():
        raise ValueError('Trace collection requires a label-free staged cohort')
    data_dir = Path(args.data_dir)
    result_dir = Path(args.result_dir)
    if getattr(args,'inference_manifest',None) and result_dir.exists() and any(result_dir.iterdir()):
        # The scorer mounts /result; a stale file must not abort the official run.
        print('[warn] result directory is not empty; outputs will be overwritten', flush=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = result_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    final_sub = result_dir / "submission.jsonl"
    final_sub.write_text("", encoding="utf-8")

    with (data_dir / "questions.jsonl").open("r", encoding="utf-8") as f:
        all_qs = [json.loads(line) for line in f if line.strip()]
    if args.limit_questions is not None:
        all_qs = all_qs[: args.limit_questions]

    # Count questions per business so 2x RTX 5090 shards balance total workload cleanly
    biz_counts: dict[str, int] = {}
    for q in all_qs:
        b = q["business_id"]
        biz_counts[b] = biz_counts.get(b, 0) + 1

    # Detect visible GPUs without initializing CUDA in parent process (keeps fork/spawn clean)
    num_gpus = args.num_gpus
    if num_gpus <= 0:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            num_gpus = len([x for x in vis.split(",") if x.strip()])
        else:
            try:
                import subprocess

                res = subprocess.run(
                    ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5, check=False
                )
                lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("GPU ")]
                num_gpus = max(1, len(lines))
            except Exception:
                num_gpus = 1

    sorted_biz = sorted(biz_counts.keys(), key=lambda b: (-biz_counts[b], b))

    if num_gpus >= 2 and len(sorted_biz) >= 2 and not args.no_data_parallel:
        # Greedy LPT load-balancing across GPUs (e.g. 2x RTX 5090 -> ~2x wall-clock speedup for tie-breaker!)
        n_workers = min(num_gpus, len(sorted_biz))
        buckets: list[list[str]] = [[] for _ in range(n_workers)]
        loads = [0] * n_workers
        for b in sorted_biz:
            idx = min(range(n_workers), key=lambda i: loads[i])
            buckets[idx].append(b)
            loads[idx] += biz_counts[b]

        shard_specs = []
        visible_devices = [item.strip() for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]
        for g_idx in range(n_workers):
            shard_specs.append(
                {
                    "gpu_id": g_idx,
                    "gpu_device": visible_devices[g_idx] if visible_devices else str(g_idx),
                    "business_ids": buckets[g_idx],
                    "question_ids": [q["id"] for q in all_qs if q["business_id"] in buckets[g_idx]],
                    "data_dir": str(data_dir),
                    "logs_dir": str(logs_dir),
                    "cache_db_dir": args.cache_db_dir,
                    "shard_submission_path": str(result_dir / f".shard_{g_idx}.jsonl"),
                    "final_submission_path": str(final_sub),
                    "backend": args.backend,
                    "hf_batch_size": args.hf_batch_size,
                    "primary_model": args.primary_model,
                    "auditor_model": args.auditor_model,
                    "lora_dir": args.lora_dir,
                    "calibrator_json": args.calibrator_json,
                    "abstain_threshold": args.abstain_threshold,
                    "gpu_memory_utilization": args.gpu_memory_utilization,
                    "max_model_len": args.max_model_len,
                    "max_gen_tokens": args.max_gen_tokens,
                    "sandbox_workers": args.sandbox_workers,
                    "disable_thinking": args.disable_thinking,
                    "inference_manifest": getattr(args,'inference_manifest',None),
                    "collect_traces": getattr(args,'collect_traces',False),
                    "model_revision": getattr(args,'model_revision',None),
                    "seed": getattr(args,'seed',42),
                    "temperature": getattr(args,'temperature',0.0),
                }
            )

        try:
            _run_gpu_shards(shard_specs)
        finally:
            _order_completed_submission(final_sub, all_qs)
    else:
        tp_size = max(1, num_gpus) if args.no_data_parallel else 1
        backend = _build_inference_backend(
            backend_kind=args.backend,
            primary_model=args.primary_model,
            auditor_model=args.auditor_model,
            lora_dir=args.lora_dir,
            tp_size=tp_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            disable_thinking=args.disable_thinking,
            hf_batch_size=args.hf_batch_size,
            model_revision=getattr(args,'model_revision',None),
            seed=getattr(args,'seed',42),
            temperature=getattr(args,'temperature',0.0),
        )
        orch = None
        try:
            _record_final_runtime(args,backend,result_dir)
            orch = _prediction_orchestrator(backend,vars(args))
            orch.run_split(
                split_dir=data_dir,
                output_submission_path=final_sub,
                logs_dir=logs_dir,
                cache_db_dir=args.cache_db_dir,
                limit_questions=args.limit_questions,
                **({'semantic_views_enabled':False,'semantic_views_scope':'order_lines'}
                   if getattr(args,'inference_manifest',None) else {}),
            )
        finally:
            if orch is not None:
                orch.close()
            if hasattr(backend, "close"):
                backend.close()

    elapsed = time.perf_counter() - t0
    if getattr(args,'inference_manifest',None):
        from datamate.deployment import sha
        runtime_path=result_dir/'inference_runtime.json'
        runtime=json.loads(runtime_path.read_text())
        runtime.update(completed=True,questions=len(all_qs),elapsed_seconds=elapsed,
            submission_sha256=sha(final_sub),trace_sha256={q['id']:sha(logs_dir/(q['id']+'.json')) for q in all_qs})
        if args.collect_traces:
            runtime['native_sha256']={p.name:sha(p) for p in (result_dir/'native_calls').glob('*.json')}
        runtime_path.write_text(json.dumps(runtime,indent=2)+'\n')
    print(
        json.dumps(
            {
                "status": "ok",
                "questions": len(all_qs),
                "businesses": len(biz_counts),
                "submission_path": str(final_sub),
                "logs_dir": str(logs_dir),
                "elapsed_seconds": round(elapsed, 2),
            },
            ensure_ascii=False,
        )
    )


def cmd_eval(args: argparse.Namespace) -> None:
    report = evaluate_jsonl_files(args.pred, args.gold)
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))


def cmd_build_synth(args: argparse.Namespace) -> None:
    from datamate.synth import build_synth_corpus

    path = build_synth_corpus(
        output_dir=args.out_dir,
        calendar_csv_path=args.calendar_csv,
        num_businesses=args.num_businesses,
        base_seed=args.seed,
    )
    n_lines = sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())
    print(json.dumps({"corpus_path": str(path), "verified_trajectories": n_lines}, ensure_ascii=False))


def build_arg_parser() -> argparse.ArgumentParser:
    manifest_path = Path(os.environ.get("DATAMATE_DEPLOYMENT_JSON", "/opt/models/deployment.json"))
    deployment = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    frozen=None
    if deployment.get('schema')=='datamate_deployment_v1':
        from datamate.deployment import load_manifest
        frozen=load_manifest(manifest_path,calibrated=False)
    elif deployment.get('schema'):
        raise ValueError('Unknown deployment manifest schema')

    def model_default(key: str, fallback: str) -> str:
        if key not in deployment:
            return fallback
        return str(manifest_path.parent / deployment[key]) if deployment[key] else ""

    p = argparse.ArgumentParser(prog="datamate", description="Zalo AI Challenge 2026 — DataMate Agent CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_pred = sub.add_parser("predict", help="Run offline DataMate inference on /data -> /result")
    p_pred.add_argument("--data-dir", default="/data", help="Read-only input split directory")
    p_pred.add_argument("--result-dir", default="/result", help="Writable output directory")
    p_pred.add_argument(
        "--backend",
        choices=("auto", "vllm", "hf"),
        default=os.environ.get("DATAMATE_BACKEND", "auto"),
        help="Inference backend ('auto' uses vLLM if importable, else HF SDPA)",
    )
    p_pred.add_argument("--hf-batch-size", type=int, default=8)
    p_pred.add_argument("--primary-model", default=os.environ.get("DATAMATE_PRIMARY_MODEL", model_default("primary_model", "/opt/models/primary")))
    p_pred.add_argument("--auditor-model", default=os.environ.get("DATAMATE_AUDITOR_MODEL", model_default("auditor_model", "")))
    p_pred.add_argument("--lora-dir", default=os.environ.get("DATAMATE_LORA_DIR", model_default("lora_dir", "/opt/models/lora")))
    p_pred.add_argument(
        "--calibrator-json", default=os.environ.get("DATAMATE_CALIBRATOR_JSON", model_default("calibrator_json", "/opt/models/calibrator.json"))
    )
    p_pred.add_argument("--abstain-threshold", type=float, default=0.52)
    p_pred.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p_pred.add_argument("--max-model-len", type=int, default=deployment.get("max_model_len", 16384))
    p_pred.add_argument("--max-gen-tokens", type=int, default=deployment.get("max_gen_tokens", 2048))
    p_pred.add_argument("--sandbox-workers", type=int, default=6)
    p_pred.add_argument("--num-gpus", type=int, default=0, help="0 = auto-detect visible GPUs")
    p_pred.add_argument("--no-data-parallel", action="store_true", default=deployment.get("no_data_parallel", False))
    p_pred.add_argument("--data-parallel", dest="no_data_parallel", action="store_false")
    p_pred.add_argument("--disable-thinking", action="store_true", default=deployment.get("disable_thinking", False))
    p_pred.add_argument("--enable-thinking", dest="disable_thinking", action="store_false")
    p_pred.add_argument("--limit-questions", type=int, default=None)
    p_pred.add_argument("--cache-db-dir", default="/tmp/datamate_duckdb_cache")
    p_pred.set_defaults(func=cmd_predict)
    p_pred.set_defaults(inference_manifest=str(manifest_path) if frozen else None)
    p_pred.add_argument('--collect-traces',action='store_true',
                        help='Explicit uncalibrated research collection; never the private deployment default')
    if frozen:
        from datamate.deployment import asset_path
        cfg=frozen['inference']
        p_pred.set_defaults(backend=cfg['backend'],primary_model=str(asset_path(manifest_path.parent,frozen['model']['path'])),
            auditor_model='',lora_dir='',calibrator_json='',max_gen_tokens=cfg['max_tokens'],max_model_len=cfg['context_tokens'],
            sandbox_workers=cfg['sandbox_workers'],num_gpus=cfg['tensor_parallel_size'],no_data_parallel=True,
            disable_thinking=not cfg['thinking'],gpu_memory_utilization=cfg['gpu_memory_utilization'])

    p_eval = sub.add_parser("eval", help="Score submission.jsonl against answers.jsonl using official PA")
    p_eval.add_argument("--pred", required=True)
    p_eval.add_argument("--gold", required=True)
    p_eval.set_defaults(func=cmd_eval)

    p_syn = sub.add_parser("build-synth", help="Generate execution-verified DataMate-Synth corpus")
    p_syn.add_argument("--out-dir", default="outputs/synth_corpus")
    p_syn.add_argument("--calendar-csv", default="dataset/train/calendar.csv")
    p_syn.add_argument("--num-businesses", type=int, default=30)
    p_syn.add_argument("--seed", type=int, default=20261102)
    p_syn.set_defaults(func=cmd_build_synth)

    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
