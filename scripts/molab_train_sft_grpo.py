"""Phase 3.2 + Phase 4 + Round 1 Public Test Pipeline on Molab Blackwell (`96 GB VRAM`, `sm_120`).

Engineered for marimo cell safety (zero top-level identifiers) and 100% memory hygiene:
  - Child Process 1: Harvests execution-verified SQL/Pandas/Auditor trajectories on 16 development shops.
  - Child Process 2: Completion-masked `bf16` LoRA SFT (`r=32, alpha=64`, `labels=-100` on prompt prefix so
    100% of gradient trains code synthesis conditioned on dynamic rulebooks!) + Execution-Verified Online GRPO
    refinement using our exact official `PA` (`+1 / 0 / -1`) sandbox reward.
  - Child Process 3: Generates fresh final-adapter traces on 8 reserved calibration shops, fits an OOF
    LOIO `PAAbstentionCalibrator`, and evaluates both frozen base and fine-tuned stacks on
    Held-Out Fold 4 (`600` Qs), runs all `1,000` Round 1 `public_test` questions + determinism re-run audit,
    and exports `public_test_submission.jsonl` + `calibrator.json` (+ private HF LoRA upload when `HF_TOKEN` is set).
"""


def _validate_harvest_artifact(path, development_businesses):
    import json
    from pathlib import Path

    path = Path(path)
    if not path.is_file():
        raise RuntimeError("Harvest exited without producing its trace artifact; training was not started")
    traces = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(traces, list) or not traces:
        raise RuntimeError("Harvest produced no development traces; training was not started")
    if {trace["business_id"] for trace in traces} != set(development_businesses):
        raise RuntimeError("Harvest must cover exactly the development businesses")
    ids = [trace["question_id"] for trace in traces]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Harvest contains duplicate question IDs")


def _run_molab_train_pipeline() -> None:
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

    ds_dir = work_dir / "dataset"

    from datamate.splits import get_experiment_split
    from datamate.provenance import require_current_inference_source

    policy = get_experiment_split()
    # Reject legacy winners that consulted the final holdout or calibration labels.
    base_model_id = os.environ.get("DATAMATE_BASE_MODEL", "")
    secondary_model_id = ""
    bench_json = Path("loio_benchmark_results.json")
    if not base_model_id and bench_json.exists():
        bdata = json.loads(bench_json.read_text(encoding="utf-8"))
        if bdata.get("evaluation_protocol") != policy.protocol:
            raise ValueError("Benchmark uses an obsolete evaluation split; rerun the development-only benchmark")
        require_current_inference_source(bdata)
        if not bdata.get("selection_complete"):
            raise ValueError("Candidate comparison is incomplete; finish model selection before training")
        w = bdata.get("winner", "")
        if w == "qwen25_coder_14b":
            base_model_id = "Qwen/Qwen2.5-Coder-14B-Instruct"
        elif w == "qwen3_8b_plus_4b_dual":
            base_model_id = "Qwen/Qwen3-8B"
            secondary_model_id = "Qwen/Qwen3-4B"
        else:
            base_model_id = "Qwen/Qwen3-14B"
    if not base_model_id:
        base_model_id = "Qwen/Qwen3-14B"
    print(
        f"[config] Selected primary={base_model_id} | secondary={secondary_model_id or 'None (unified 3-role LoRA)'}",
        flush=True,
    )

    # Generate 60-business unseen-domain + counterfactual `DataMate-Synth` corpus (`798` QA items)
    from datamate.synth import build_synth_corpus
    from datamate.synth.domain_generator import synth_corpus_fingerprint

    synth_dir = work_dir / "outputs" / "synth_corpus"
    synth_jsonl = synth_dir / "verified_trajectories.jsonl"
    synth_meta_path = synth_dir / "corpus_meta.json"
    synth_meta = json.loads(synth_meta_path.read_text()) if synth_meta_path.exists() else {}
    expected_synth = synth_corpus_fingerprint(ds_dir / "train" / "calendar.csv", 60, 20261102)
    if not synth_jsonl.exists() or synth_meta.get("fingerprint") != expected_synth:
        shutil.rmtree(synth_dir, ignore_errors=True)
        print("[step 1] Generating 60-business DataMate-Synth unseen-domain + counterfactual corpus...", flush=True)
        build_synth_corpus(synth_dir, ds_dir / "train" / "calendar.csv", num_businesses=60, base_seed=20261102)

    def _wrap_child_main(src: str) -> str:
        body = textwrap.indent(textwrap.dedent(src).lstrip("\n"), "    ")
        return f"def _child_main() -> None:\n{body}\n\nif __name__ == '__main__':\n    _child_main()\n"

    # -------------------------------------------------------------------------
    # Child Process 1: Development-only trajectory harvest
    # -------------------------------------------------------------------------
    step1_py = Path("/tmp/_dm_step1_harvest.py")
    step1_py.write_text(
        _wrap_child_main(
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
            from datamate.splits import get_experiment_split

            primary_id = sys.argv[1]
            secondary_id = sys.argv[2]
            train_dir = work_dir / "dataset" / "train"
            db_cache = Path("/tmp/datamate_duckdb_cache")

            policy = get_experiment_split()
            train_folds_biz = set(policy.development_businesses)

            all_refs = [json.loads(ln) for ln in (train_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            all_qs = [json.loads(ln) for ln in (train_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            ans_by_id = {r["id"]: r for r in all_refs}

            if secondary_id:
                p_llm = HFTransformersChatBackend(primary_id, batch_size=8, enable_thinking=False)
                s_llm = HFTransformersChatBackend(secondary_id, batch_size=8, enable_thinking=False)
                backend = DualHFTransformersBackend(primary=p_llm, secondary=s_llm)
            else:
                backend = HFTransformersChatBackend(primary_id, batch_size=8, enable_thinking=False)

            orch = DualPathOrchestrator(backend=backend, calibrator=PAAbstentionCalibrator(), sandbox_workers=8, max_gen_tokens=640)
            # Calibration shops and the final industry remain untouched.
            by_b: dict[str, list[dict]] = {}
            for q in all_qs:
                if q["business_id"] in train_folds_biz:
                    by_b.setdefault(q["business_id"], []).append(q)

            harvest_qs: list[dict] = []
            for b in sorted(by_b):
                by_t: dict[str, list[dict]] = {}
                for q in sorted(by_b[b], key=lambda x: x["id"]):
                    by_t.setdefault(ans_by_id[q["id"]]["type"], []).append(q)
                picked: list[dict] = []
                tkeys = sorted(by_t.keys())
                r_idx = 0
                while len(picked) < 30 and any(r_idx < len(by_t[tk]) for tk in tkeys):
                    for tk in tkeys:
                        if r_idx < len(by_t[tk]) and len(picked) < 30:
                            picked.append(by_t[tk][r_idx])
                    r_idx += 1
                harvest_qs.extend(picked)

            h_split = Path("/tmp/datamate_harvest_split_v3")
            h_split.mkdir(parents=True, exist_ok=True)
            for fn in ("rulebook.md", "calendar.csv", "businesses", "data"):
                src_i = train_dir / fn
                dst = h_split / fn
                if src_i.exists() and not dst.exists():
                    dst.symlink_to(src_i.resolve())
            (h_split / "questions.jsonl").write_text("\\n".join(json.dumps(q, ensure_ascii=False) for q in harvest_qs) + "\\n", encoding="utf-8")

            t_h = time.perf_counter()
            h_traces = orch.run_split(split_dir=h_split, output_submission_path="/tmp/harvest_sub.jsonl",
                                     logs_dir="/tmp/datamate_harvest_logs", cache_db_dir=db_cache)
            print(f"  [step1] Harvested {len(h_traces)} development traces in {time.perf_counter() - t_h:.1f}s", flush=True)
            orch.close()
            backend.close()

            destination = Path("/tmp/step1_harvest_traces.json")
            temporary = destination.with_suffix(".json.tmp")
            temporary.write_text(json.dumps([asdict(t) for t in h_traces], ensure_ascii=False, allow_nan=False), encoding="utf-8")
            temporary.replace(destination)
            """
        ),
        encoding="utf-8",
    )
    print("[step 2] Harvesting development-only verified trajectories...", flush=True)
    harvest_artifact = Path("/tmp/step1_harvest_traces.json")
    harvest_artifact.unlink(missing_ok=True)
    subprocess.run([sys.executable, str(step1_py), base_model_id, secondary_model_id], check=True)
    _validate_harvest_artifact(harvest_artifact, policy.development_businesses)

    # -------------------------------------------------------------------------
    # Child Process 2: Completion-Masked `bf16` LoRA SFT + Execution-Verified GRPO
    # -------------------------------------------------------------------------
    step2_py = Path("/tmp/_dm_step2_train.py")
    step2_py.write_text(
        _wrap_child_main(
            """
            import json
            import os
            from pathlib import Path
            import random
            import sys
            import torch
            from torch.utils.data import Dataset as TorchDataset
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

            work_dir = Path("/tmp/datamate_ws_v2")
            sys.path.insert(0, "/tmp/dm_pkgs_notorch")
            sys.path.insert(0, str((work_dir / "src").resolve()))

            from datamate.agent.executor import PersistentSandboxPool, extract_python_code
            from datamate.agent.prompts import build_auditor_prompt, build_question_prompt, build_shared_prefix_content
            from datamate.compiler import compile_business
            from datamate.eval_pa import score_single_prediction
            from datamate.rt.calendar_tool import SolarLunarCalendar
            from datamate.splits import get_experiment_split

            primary_id = sys.argv[1]
            train_dir = work_dir / "dataset" / "train"
            synth_dir = work_dir / "outputs" / "synth_corpus"
            synth_jsonl = synth_dir / "verified_trajectories.jsonl"
            db_cache = Path("/tmp/datamate_duckdb_cache")

            harvested = json.loads(Path("/tmp/step1_harvest_traces.json").read_text(encoding="utf-8"))
            if not {tr["business_id"] for tr in harvested} <= set(get_experiment_split().development_businesses):
                raise ValueError("Training harvest contains reserved calibration or holdout businesses")
            gold_by_id = {
                r["id"]: r
                for r in (json.loads(ln) for ln in (train_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
            }

            sft_convs: list[tuple[list[dict], str]] = []
            for ln in synth_jsonl.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                s = json.loads(ln)
                sft_convs.append(([{"role": "system", "content": s["sql_system_prefix"]}, {"role": "user", "content": s["user_prompt"]}], s["gold_sql_response"]))
                sft_convs.append(([{"role": "system", "content": s["pandas_system_prefix"]}, {"role": "user", "content": s["user_prompt"]}], s["gold_pandas_response"]))
                if s.get("auditor_user_prompt") and s.get("gold_auditor_response"):
                    sft_convs.append(([{"role": "system", "content": s["auditor_system_prefix"]}, {"role": "user", "content": s["auditor_user_prompt"]}], s["gold_auditor_response"]))

            rulebook_txt = (train_dir / "rulebook.md").read_text(encoding="utf-8")
            cal = SolarLunarCalendar.from_csv(train_dir / "calendar.csv")
            dossier_cache: dict[str, tuple[str, str | None, str | None]] = {}

            real_verified_cnt = 0
            for tr in harvested:
                qid = tr["question_id"]
                gold = gold_by_id[qid]
                biz_id = tr["business_id"]
                if biz_id not in dossier_cache:
                    packed_m = train_dir / "businesses" / biz_id / "compiled_meta.json"
                    if packed_m.exists():
                        mobj = json.loads(packed_m.read_text(encoding="utf-8"))
                        dossier_cache[biz_id] = (mobj["dossier_markdown"], mobj["global_min_date"], mobj["global_max_date"])
                    else:
                        cb, _ = compile_business(train_dir / "data" / biz_id, db_path=db_cache / f"{biz_id}.duckdb", calendar_csv_path=train_dir / "calendar.csv")
                        dossier_cache[biz_id] = (cb.dossier_markdown, cb.global_min_date, cb.global_max_date)
                dossier_md, gmin, gmax = dossier_cache[biz_id]
                u_p = build_question_prompt({"id": qid, "business_id": biz_id, "as_of_date": tr["as_of_date"], "question": tr["question"]}, calendar=cal, rulebook_text=rulebook_txt, global_min_date=gmin, global_max_date=gmax)

                sql_ok = tr.get("sql_record") is not None and score_single_prediction(tr["sql_record"], gold)[0] == 1
                pd_ok = tr.get("pandas_record") is not None and score_single_prediction(tr["pandas_record"], gold)[0] == 1

                if sql_ok and tr.get("sql_code"):
                    sft_convs.append(([{"role": "system", "content": build_shared_prefix_content(rulebook_txt, dossier_md, "sql")}, {"role": "user", "content": u_p}], f"```python\\n{tr['sql_code'].strip()}\\n```"))
                    real_verified_cnt += 1
                if pd_ok and tr.get("pandas_code"):
                    sft_convs.append(([{"role": "system", "content": build_shared_prefix_content(rulebook_txt, dossier_md, "pandas")}, {"role": "user", "content": u_p}], f"```python\\n{tr['pandas_code'].strip()}\\n```"))
                    real_verified_cnt += 1
                if sql_ok != pd_ok and tr.get("sql_code") and tr.get("pandas_code"):
                    win_c = tr["sql_code"].strip() if sql_ok else tr["pandas_code"].strip()
                    oa = json.dumps(tr["sql_record"], ensure_ascii=False) if tr.get("sql_record") else f"ERROR: {tr.get('sql_error')}"
                    ob = json.dumps(tr["pandas_record"], ensure_ascii=False) if tr.get("pandas_record") else f"ERROR: {tr.get('pandas_error')}"
                    aud_u = build_auditor_prompt(u_p, tr["sql_code"], oa, tr["pandas_code"], ob)
                    sft_convs.append(([{"role": "system", "content": build_shared_prefix_content(rulebook_txt, dossier_md, "auditor")}, {"role": "user", "content": aud_u}], f"```python\\n{win_c}\\n```"))
                    real_verified_cnt += 1

            rng = random.Random(20261102)
            rng.shuffle(sft_convs)
            print(f"[sft] Total verified samples={len(sft_convs)} (real_folds_0_3={real_verified_cnt})", flush=True)

            tokenizer = AutoTokenizer.from_pretrained(primary_id, trust_remote_code=True)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token

            def _render_prompt_str(msgs: list[dict]) -> str:
                try:
                    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

            max_seq_len = 16384
            encoded_items: list[tuple[list[int], list[int]]] = []
            skipped_context = 0
            for prompt_msgs, assistant_txt in sft_convs:
                p_ids = tokenizer(_render_prompt_str(prompt_msgs), add_special_tokens=False)["input_ids"]
                c_ids = tokenizer(assistant_txt + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
                if len(p_ids) + len(c_ids) > max_seq_len:
                    skipped_context += 1
                    continue  # Preserve the complete rulebook and question in every training example.
                inp = p_ids + c_ids
                lbl = ([-100] * len(p_ids)) + c_ids
                encoded_items.append((inp, lbl))
            if not encoded_items:
                raise ValueError("No complete training examples fit the context budget")
            print(f"[sft] Complete examples={len(encoded_items)}; over-budget examples skipped={skipped_context}", flush=True)

            class CompletionMaskedDataset(TorchDataset):
                def __init__(self, items):
                    self.items = items
                def __len__(self):
                    return len(self.items)
                def __getitem__(self, idx):
                    inp, lbl = self.items[idx]
                    return {"input_ids": inp, "labels": lbl}

            def collate_completion(batch):
                max_l = max(len(x["input_ids"]) for x in batch)
                pad_id = tokenizer.pad_token_id
                inps, attn, lbls = [], [], []
                for x in batch:
                    pad_n = max_l - len(x["input_ids"])
                    inps.append(x["input_ids"] + [pad_id] * pad_n)
                    attn.append([1] * len(x["input_ids"]) + [0] * pad_n)
                    lbls.append(x["labels"] + [-100] * pad_n)
                return {
                    "input_ids": torch.tensor(inps, dtype=torch.long),
                    "attention_mask": torch.tensor(attn, dtype=torch.long),
                    "labels": torch.tensor(lbls, dtype=torch.long),
                }

            model = AutoModelForCausalLM.from_pretrained(
                primary_id,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                device_map={"": 0},
                attn_implementation="sdpa",
                trust_remote_code=True,
            )
            model.enable_input_require_grads()
            peft_cfg = LoraConfig(
                r=32,
                lora_alpha=64,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            model = get_peft_model(model, peft_cfg)
            model.print_trainable_parameters()

            targs = TrainingArguments(
                output_dir="/tmp/datamate_sft_ckpt",
                num_train_epochs=1.0,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=16,
                learning_rate=1.0e-4,
                lr_scheduler_type="cosine",
                warmup_steps=10,
                bf16=True,
                gradient_checkpointing=True,
                logging_steps=25,
                save_strategy="no",
                report_to="none",
                seed=42,
            )
            trainer = Trainer(
                model=model,
                args=targs,
                train_dataset=CompletionMaskedDataset(encoded_items),
                data_collator=collate_completion,
            )
            trainer.train()

            # Online Execution-Verified GRPO Policy-Gradient Polish (24 group updates x G=4 rollouts = 96 sandbox executions!)
            hard_samples = []
            for ln in synth_jsonl.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                s = json.loads(ln)
                if s["rulebook_variant"].startswith("cf_") or s["answer_obj"]["type"] in ("table", "unanswerable", "percent"):
                    hard_samples.append(s)
            rng.shuffle(hard_samples)
            hard_samples = hard_samples[:24]

            pool = PersistentSandboxPool(max_workers=4)
            opt_grpo = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-5)
            model.eval()
            grpo_improved_groups = 0
            try:
                for step_i, s in enumerate(hard_samples):
                    p_str = _render_prompt_str([{"role": "system", "content": s["sql_system_prefix"]}, {"role": "user", "content": s["user_prompt"]}])
                    if len(tokenizer.encode(p_str, add_special_tokens=False)) + 512 > max_seq_len:
                        continue
                    p_tok = tokenizer(p_str, return_tensors="pt", truncation=False, add_special_tokens=False).to("cuda")
                    p_len = p_tok["input_ids"].shape[1]

                    with torch.no_grad():
                        gen_ids = model.generate(
                            **p_tok,
                            max_new_tokens=512,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.95,
                            num_return_sequences=4,
                            pad_token_id=tokenizer.pad_token_id,
                            use_cache=True,
                        )
                    db_p = synth_dir / "businesses" / s["business_id"] / f"{s['business_id']}.duckdb"
                    rewards = []
                    for g_i in range(4):
                        seq = gen_ids[g_i]
                        c_slice = seq[p_len:]
                        txt = tokenizer.decode(c_slice, skip_special_tokens=True)
                        out = pool.execute(extract_python_code(txt), db_p, s["sample_id"], s["question_obj"]["as_of_date"], timeout_s=6.0)
                        if not out.ok or out.record is None:
                            rewards.append(-0.6)
                        else:
                            sc, _ = score_single_prediction(out.record, s["answer_obj"])
                            rewards.append(1.0 if sc == 1 else (0.0 if sc == 0 else -1.0))

                    std_r = float(torch.tensor(rewards).std().item())
                    if std_r < 1e-4:
                        continue
                    grpo_improved_groups += 1
                    mean_r = sum(rewards) / 4.0
                    advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

                    model.train()
                    opt_grpo.zero_grad()
                    for g_i in range(4):
                        full_seq = gen_ids[g_i].unsqueeze(0)
                        attn_m = (full_seq != tokenizer.pad_token_id).long()
                        labels_g = full_seq.clone()
                        labels_g[:, :p_len] = -100
                        labels_g[full_seq == tokenizer.pad_token_id] = -100
                        loss_nll = model(input_ids=full_seq, attention_mask=attn_m, labels=labels_g).loss
                        weighted = loss_nll * float(advs[g_i]) * 0.25
                        weighted.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_grpo.step()
                    model.eval()
            finally:
                pool.close()
            print(f"[grpo] Completed 24 execution-verified sandbox rollout groups ({grpo_improved_groups} non-zero advantage updates)", flush=True)

            final_lora = Path("/tmp/datamate_final_lora")
            final_lora.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(final_lora))
            tokenizer.save_pretrained(str(final_lora))
            """
        ),
        encoding="utf-8",
    )
    print("[step 3] Running completion-masked bf16 LoRA SFT + Execution-Verified GRPO...", flush=True)
    subprocess.run([sys.executable, str(step2_py), base_model_id], check=True)

    # -------------------------------------------------------------------------
    # Child Process 3: Fresh final-model calibration, final holdout, then public test
    # -------------------------------------------------------------------------
    step3_py = Path("/tmp/_dm_step3_eval_and_pub.py")
    step3_py.write_text(
        _wrap_child_main(
            """
            import base64
            from dataclasses import asdict
            import gzip
            import hashlib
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
            from datamate.calibration.abstention import adapter_fingerprint, fit_deployment_calibrator
            from datamate.eval_pa import evaluate_predictions
            from datamate.splits import get_experiment_split, get_loio_folds
            from datamate.provenance import inference_source_fingerprint

            primary_id = sys.argv[1]
            secondary_id = sys.argv[2]
            train_dir = work_dir / "dataset" / "train"
            pub_dir = work_dir / "dataset" / "public_test"
            lora_dir = Path("/tmp/datamate_final_lora")
            lora_str = str(lora_dir)

            biz_to_fold = {b: f.fold_id for f in get_loio_folds() for b in f.val_businesses}
            policy = get_experiment_split()
            fold4_biz = set(policy.holdout_businesses)
            all_refs = [json.loads(ln) for ln in (train_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            all_qs = [json.loads(ln) for ln in (train_dir / "questions.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            fold4_qids = {q["id"] for q in all_qs if q["business_id"] in fold4_biz}
            fold4_refs = [r for r in all_refs if r["id"] in fold4_qids]

            if secondary_id:
                p_llm = HFTransformersChatBackend(
                    primary_id,
                    lora_path=lora_str,
                    batch_size=8,
                    enable_thinking=False,
                )
                s_llm = HFTransformersChatBackend(
                    secondary_id,
                    batch_size=8,
                    enable_thinking=False,
                )
                backend = DualHFTransformersBackend(primary=p_llm, secondary=s_llm)
            else:
                backend = HFTransformersChatBackend(
                    primary_id,
                    lora_path=lora_str,
                    batch_size=8,
                    enable_thinking=False,
                )

            # Generate fresh, ungated traces with the final adapter on reserved shops.
            cal_orch = DualPathOrchestrator(backend=backend, abstain_threshold=0.0, sandbox_workers=8, max_gen_tokens=640)
            try:
                cal_traces = cal_orch.run_split(
                    split_dir=train_dir,
                    output_submission_path="/tmp/final_model_calibration_sub.jsonl",
                    cache_db_dir="/tmp/datamate_calibration_duckdb",
                    filter_business_ids=set(policy.calibration_businesses),
                )
            finally:
                cal_orch.close()
            calibration_traces = [asdict(trace) for trace in cal_traces]
            Path("/tmp/final_model_calibration_traces.json").write_text(
                json.dumps(calibration_traces, ensure_ascii=False), encoding="utf-8"
            )
            calibrator, cal_report = fit_deployment_calibrator(
                calibration_traces, {r["id"]: r for r in all_refs}, biz_to_fold,
                calibration_business_ids=set(policy.calibration_businesses),
                provenance={
                    "evaluation_protocol": policy.protocol,
                    "primary_model": primary_id,
                    "secondary_model": secondary_id or None,
                    "adapter_sha256": adapter_fingerprint(lora_dir),
                    "source": "fresh_final_adapter_reserved_calibration",
                    "inference_source_sha256": inference_source_fingerprint(),
                },
            )
            calibrator.save_json(lora_dir / "calibrator.json")
            orch = DualPathOrchestrator(backend=backend, calibrator=calibrator, sandbox_workers=8, max_gen_tokens=640)

            t_f4 = time.perf_counter()
            fold4_ft_traces = orch.run_split(
                split_dir=train_dir,
                output_submission_path="/tmp/fold4_ft_sub.jsonl",
                cache_db_dir="/tmp/datamate_duckdb_cache",
                filter_business_ids=fold4_biz,
            )
            fold4_ft_rep = evaluate_predictions({t.question_id: t.final_record for t in fold4_ft_traces}, fold4_refs)
            print(f"  [step4] Fold 4 Fine-Tuned+Calibrated (600 Qs) done in {time.perf_counter() - t_f4:.1f}s | PA={fold4_ft_rep.pa_score:.4f}", flush=True)

            t_pub = time.perf_counter()
            pub_sub = Path("/tmp/public_test_submission.jsonl")
            pub_traces = orch.run_split(
                split_dir=pub_dir,
                output_submission_path=pub_sub,
                logs_dir="/tmp/public_test_logs",
                cache_db_dir="/tmp/datamate_pub_duckdb",
            )
            pub_elapsed = time.perf_counter() - t_pub
            print(f"  [step4] Public Test (1,000 Qs) done in {pub_elapsed:.1f}s", flush=True)

            det_traces = orch.run_split(
                split_dir=pub_dir,
                output_submission_path="/tmp/public_test_det_check.jsonl",
                cache_db_dir="/tmp/datamate_pub_duckdb",
                filter_business_ids={pub_traces[0].business_id},
            )
            orch.close()
            backend.close()

            orig_dev1 = {t.question_id: t.final_record for t in pub_traces if t.business_id == pub_traces[0].business_id}
            rerun_dev1 = {t.question_id: t.final_record for t in det_traces}
            det_exact = sum(1 for k, v in rerun_dev1.items() if orig_dev1.get(k) == v)

            hf_repo_uploaded = None
            if os.environ.get("HF_TOKEN"):
                from huggingface_hub import HfApi
                api = HfApi(token=os.environ["HF_TOKEN"])
                owner = api.whoami()["name"]
                repo_id = f"{owner}/zalo2026-datamate-lora"
                api.create_repo(repo_id=repo_id, private=True, exist_ok=True)
                api.upload_folder(
                    folder_path=lora_str,
                    repo_id=repo_id,
                    commit_message="Upload execution-verified SFT+GRPO LoRA + LOIO PA calibrator",
                )
                hf_repo_uploaded = repo_id

            # Both model selection and calibration are frozen before consulting the
            # final holdout. Baseline results cannot influence any fitted artifact.
            if secondary_id:
                base_backend = DualHFTransformersBackend(
                    primary=HFTransformersChatBackend(primary_id, batch_size=8, enable_thinking=False),
                    secondary=HFTransformersChatBackend(secondary_id, batch_size=8, enable_thinking=False),
                )
            else:
                base_backend = HFTransformersChatBackend(primary_id, batch_size=8, enable_thinking=False)
            base_orch = DualPathOrchestrator(backend=base_backend, calibrator=PAAbstentionCalibrator(), sandbox_workers=8, max_gen_tokens=640)
            try:
                base_traces = base_orch.run_split(
                    split_dir=train_dir, output_submission_path="/tmp/fold4_base_sub.jsonl",
                    cache_db_dir="/tmp/datamate_base_holdout_duckdb", filter_business_ids=fold4_biz,
                )
                base_report = evaluate_predictions({t.question_id: t.final_record for t in base_traces}, fold4_refs)
            finally:
                base_orch.close()
                base_backend.close()
            fold4_base_info = {
                "pa_score": round(base_report.pa_score, 4), "correct": base_report.correct,
                "wrong": base_report.wrong, "abstain": base_report.abstain, "by_type": base_report.by_type,
            }
            sub_raw = pub_sub.read_bytes()
            payload = {
                "primary_model": primary_id,
                "evaluation_protocol": policy.protocol,
                "inference_source_sha256": inference_source_fingerprint(),
                "development_businesses": list(policy.development_businesses),
                "calibration_businesses": list(policy.calibration_businesses),
                "holdout_businesses": list(policy.holdout_businesses),
                "secondary_model": secondary_id or None,
                "fold4_base_pa": fold4_base_info["pa_score"],
                "fold4_ft_pa": round(fold4_ft_rep.pa_score, 4),
                "fold4_pa_gain": round(fold4_ft_rep.pa_score - fold4_base_info["pa_score"], 4),
                "fold4_base_detail": fold4_base_info,
                "fold4_ft_detail": {
                    "correct": fold4_ft_rep.correct,
                    "wrong": fold4_ft_rep.wrong,
                    "abstain": fold4_ft_rep.abstain,
                    "by_type": fold4_ft_rep.by_type,
                },
                "calibrator_report": asdict(cal_report),
                "calibrator_dict": calibrator.to_dict(),
                "public_test_questions": len(pub_traces),
                "public_test_elapsed_seconds": round(pub_elapsed, 2),
                "public_test_consensus_rate": round(
                    sum(1 for t in pub_traces if t.consensus_status.startswith("consensus_sql_pandas")) / max(1, len(pub_traces)),
                    4,
                ),
                "determinism_dev001_exact_matches": f"{det_exact}/{len(rerun_dev1)}",
                "hf_private_repo": hf_repo_uploaded,
                "public_test_submission_sha256": hashlib.sha256(sub_raw).hexdigest(),
                "public_test_submission_gz_b64": base64.b64encode(gzip.compress(sub_raw, compresslevel=9)).decode("ascii"),
            }
            Path("pipeline_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            """
        ),
        encoding="utf-8",
    )
    print("[step 4] Evaluating Fine-Tuned stack on Fold 4 + running 1,000 Public Test questions...", flush=True)
    subprocess.run([sys.executable, str(step3_py), base_model_id, secondary_model_id], check=True)

    final_payload = json.loads(Path("pipeline_results.json").read_text(encoding="utf-8"))
    print("__MOLAB_ARTIFACT__ " + json.dumps({"name": "pipeline_results", "path": "pipeline_results.json", "value": final_payload}), flush=True)


if __name__ == "__main__":
    _run_molab_train_pipeline()
