"""Batched Dual-Path (SQL + Pandas) + Adversarial Auditor Orchestrator with PA Abstention Gate."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Protocol

from datamate.agent.executor import ExecutionOutcome, PersistentSandboxPool, answers_equivalent, extract_python_code
from datamate.agent.prompts import (
    build_auditor_prompt,
    build_question_prompt,
    build_repair_prompt,
    build_shared_prefix_content,
)
from datamate.calibration.abstention import PAAbstentionCalibrator
from datamate.compiler import CompiledBusiness, compile_business
from datamate.rt.calendar_tool import SolarLunarCalendar


class BatchChatBackend(Protocol):
    """Protocol for deterministic batched chat generation (vLLM, multi-LoRA, dual-model, or test mock)."""

    def generate_batch(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        role: str = "default",
        max_tokens: int = 2048,
    ) -> list[str]: ...


@dataclass
class QuestionTrace:
    question_id: str
    business_id: str
    as_of_date: str
    question: str
    consensus_status: str
    confidence: float
    final_record: dict[str, Any]
    sql_code: str
    sql_record: dict[str, Any] | None
    sql_error: str | None
    pandas_code: str
    pandas_record: dict[str, Any] | None
    pandas_error: str | None
    auditor_code: str | None = None
    auditor_record: dict[str, Any] | None = None
    auditor_error: str | None = None
    elapsed_ms: float = 0.0
    sql_attempts: list[dict[str, Any]] = field(default_factory=list)
    pandas_attempts: list[dict[str, Any]] = field(default_factory=list)
    auditor_attempts: list[dict[str, Any]] = field(default_factory=list)
    retrieval_evidence: dict[str, Any] | None = None
    task_contract: dict[str, Any] | None = None
    planning_attempts: list[dict[str, Any]] = field(default_factory=list)


def log_progress(phase: str, questions: list[Any]) -> None:
    """Print the questions entering the current step. The line stays visible during generation."""
    ids = []
    for item in questions:
        ids.append(item["id"] if isinstance(item, dict) else str(item))
    print(f"[datamate] {phase} {','.join(ids)}", file=sys.stderr, flush=True)


def _outcome_summary(out: ExecutionOutcome) -> str:
    if out.ok and out.record is not None:
        return json.dumps(out.record, ensure_ascii=False)
    err_first_lines = " | ".join((out.error or "Unknown error").strip().splitlines()[-3:])
    return f"ERROR: {err_first_lines}"


def _attempt_record(raw_output: str, outcome: ExecutionOutcome, metadata: Any) -> dict[str, Any]:
    return {"raw_output": raw_output, "code": outcome.code, "record": outcome.record,
            "error": outcome.error, "stdout": outcome.stdout, "generation": metadata}


class DualPathOrchestrator:
    """Runs prefix-cached batched SQL + Pandas synthesis, 1-turn execution repair,
    Adversarial Auditor reconciliation, and PA-optimal abstention gating.
    """

    def __init__(
        self,
        backend: BatchChatBackend,
        *,
        abstain_threshold: float = 0.50,
        calibrator: PAAbstentionCalibrator | None = None,
        sandbox_workers: int = 6,
        script_timeout_s: float = 10.0,
        max_gen_tokens: int = 2048,
        enable_self_repair: bool = True,
        require_consensus: bool = True,
    ) -> None:
        self.backend = backend
        self.require_consensus = require_consensus
        self.abstain_threshold = abstain_threshold
        self.calibrator = calibrator
        self.script_timeout_s = script_timeout_s
        self.max_gen_tokens = max_gen_tokens
        self.enable_self_repair = enable_self_repair
        self.pool = PersistentSandboxPool(max_workers=sandbox_workers)

    def close(self) -> None:
        self.pool.close()

    def extract_code(self,raw_output):
        return extract_python_code(raw_output)

    def repair_prompt(self,failed_code,error):
        return build_repair_prompt(failed_code,error)

    def validate_outcome(self,outcome,question):
        return outcome

    def _run_wave_with_optional_repair(
        self,
        sys_prefix: str,
        user_prompts: list[str],
        questions: list[dict[str, Any]],
        db_path: Path,
        role: str,
    ) -> list[ExecutionOutcome]:
        convs = [
            [{"role": "system", "content": sys_prefix}, {"role": "user", "content": up}]
            for up in user_prompts
        ]
        log_progress(f"{role} generate", questions)
        raw_outputs = self.backend.generate_batch(convs, role=role, max_tokens=self.max_gen_tokens)
        if len(raw_outputs)!=len(questions):
            raise ValueError('Backend output count differs from the submitted questions')
        generation_metadata = getattr(self.backend, "last_generation_metadata", None)
        outcomes: list[ExecutionOutcome] = []
        failed_indices: list[int] = []

        for idx, (raw_txt, q) in enumerate(zip(raw_outputs, questions)):
            log_progress(f"{role} execute", [q])
            code = self.extract_code(raw_txt)
            out = self.pool.execute(
                code=code,
                db_path=db_path,
                question_id=q["id"],
                as_of_date=q["as_of_date"],
                timeout_s=self.script_timeout_s,
            )
            out = self.validate_outcome(out,q)
            metadata = generation_metadata[idx] if generation_metadata and idx < len(generation_metadata) else None
            out.attempts = [_attempt_record(raw_txt, out, metadata)]
            outcomes.append(out)
            if not out.ok:
                failed_indices.append(idx)

        if self.enable_self_repair and failed_indices:
            repair_convs: list[list[dict[str, str]]] = []
            for idx in failed_indices:
                prev_out = outcomes[idx]
                repair_convs.append(
                    [
                        *convs[idx],
                        {"role": "assistant", "content": raw_outputs[idx]},
                        {"role": "user", "content": self.repair_prompt(prev_out.code, prev_out.error or "")},
                    ]
                )
            log_progress(f"{role} repair", [questions[i] for i in failed_indices])
            repaired_outputs = self.backend.generate_batch(
                repair_convs, role=role, max_tokens=self.max_gen_tokens
            )
            if len(repaired_outputs)!=len(failed_indices):
                raise ValueError('Backend repair count differs from failed candidates')
            repair_metadata = getattr(self.backend, "last_generation_metadata", None)
            for repair_index, (idx, rep_txt) in enumerate(zip(failed_indices, repaired_outputs)):
                q = questions[idx]
                code2 = self.extract_code(rep_txt)
                earlier_attempts = outcomes[idx].attempts
                outcomes[idx] = self.pool.execute(
                    code=code2,
                    db_path=db_path,
                    question_id=q["id"],
                    as_of_date=q["as_of_date"],
                    timeout_s=self.script_timeout_s,
                )
                outcomes[idx] = self.validate_outcome(outcomes[idx],q)
                metadata = repair_metadata[repair_index] if repair_metadata and repair_index < len(repair_metadata) else None
                outcomes[idx].attempts = [*earlier_attempts, _attempt_record(rep_txt, outcomes[idx], metadata)]

        return outcomes

    def solve_business_questions(
        self,
        compiled_biz: CompiledBusiness,
        rulebook_text: str,
        calendar: SolarLunarCalendar | None,
        questions: list[dict[str, Any]],
    ) -> list[QuestionTrace]:
        if not questions:
            return []
        if compiled_biz.db_path is None:
            raise ValueError("CompiledBusiness must have a persistent `db_path` for worker-pool read-only access.")

        t_start = time.perf_counter()
        db_path = compiled_biz.db_path

        q_prompts = [
            build_question_prompt(
                q,
                calendar=calendar,
                rulebook_text=rulebook_text, global_min_date=compiled_biz.global_min_date,
                global_max_date=compiled_biz.global_max_date,
            )
            for q in questions
        ]

        sys_sql = build_shared_prefix_content(rulebook_text, compiled_biz.dossier_markdown, mode="sql")
        sys_pd = build_shared_prefix_content(rulebook_text, compiled_biz.dossier_markdown, mode="pandas")

        out_sql = self._run_wave_with_optional_repair(sys_sql, q_prompts, questions, db_path, role="sql")
        out_pd = self._run_wave_with_optional_repair(sys_pd, q_prompts, questions, db_path, role="pandas")

        # Identify questions needing Path C (Adversarial Auditor)
        audit_indices: list[int] = []
        for idx in range(len(questions)):
            oa, ob = out_sql[idx], out_pd[idx]
            if oa.ok and ob.ok and answers_equivalent(oa.record, ob.record):
                continue
            if oa.ok or ob.ok:
                audit_indices.append(idx)
            else:
                # Both failed even after repair -> give Auditor one clean shot seeing both failures
                audit_indices.append(idx)

        audit_outcomes: dict[int, ExecutionOutcome] = {}
        if audit_indices and not self.require_consensus:
            sys_aud = build_shared_prefix_content(rulebook_text, compiled_biz.dossier_markdown, mode="auditor")
            aud_prompts = [
                build_auditor_prompt(
                    question_prompt=q_prompts[i],
                    code_a=out_sql[i].code,
                    outcome_a=_outcome_summary(out_sql[i]),
                    code_b=out_pd[i].code,
                    outcome_b=_outcome_summary(out_pd[i]),
                )
                for i in audit_indices
            ]
            aud_qs = [questions[i] for i in audit_indices]
            aud_list = self._run_wave_with_optional_repair(
                sys_aud, aud_prompts, aud_qs, db_path, role="auditor"
            )
            for i, ao in zip(audit_indices, aud_list):
                audit_outcomes[i] = ao

        per_q_ms = ((time.perf_counter() - t_start) * 1000.0) / max(1, len(questions))
        traces: list[QuestionTrace] = []

        for idx, q in enumerate(questions):
            qid = q["id"]
            oa, ob = out_sql[idx], out_pd[idx]
            oc = audit_outcomes.get(idx)

            chosen_rec: dict[str, Any] = {"id": qid, "type": "abstain"}
            status = "all_failed"
            conf = 0.0

            if oa.ok and ob.ok and answers_equivalent(oa.record, ob.record):
                assert oa.record is not None
                chosen_rec = oa.record
                # Unanswerable consensus is slightly more delicate on unseen rules -> 0.88 vs 0.96
                conf = 0.88 if chosen_rec["type"] == "unanswerable" else 0.96
                status = "consensus_sql_pandas"
            elif oc is not None and oc.ok and oc.record is not None:
                if oa.ok and answers_equivalent(oc.record, oa.record):
                    chosen_rec = oc.record
                    conf = 0.86
                    status = "majority_auditor_sql"
                elif ob.ok and answers_equivalent(oc.record, ob.record):
                    chosen_rec = oc.record
                    conf = 0.86
                    status = "majority_auditor_pandas"
                else:
                    chosen_rec = oc.record
                    conf = 0.62 if (oa.ok and ob.ok) else 0.68
                    status = "auditor_override"
            elif oa.ok and oa.record is not None:
                chosen_rec = oa.record
                conf = 0.56
                status = "single_survivor_sql"
            elif ob.ok and ob.record is not None:
                chosen_rec = ob.record
                conf = 0.55
                status = "single_survivor_pandas"

            # Optional OOF-fitted PA Calibrator overrides heuristic confidence with 17-dim reliability score
            eff_threshold = self.abstain_threshold
            if self.calibrator is not None and chosen_rec["type"] != "abstain":
                raw_tr_dict = {
                    "consensus_status": status,
                    "final_record": chosen_rec,
                    "sql_code": oa.code,
                    "sql_record": oa.record,
                    "sql_error": oa.error,
                    "pandas_code": ob.code,
                    "pandas_record": ob.record,
                    "pandas_error": ob.error,
                    "auditor_code": oc.code if oc else None,
                    "auditor_record": oc.record if oc else None,
                    "auditor_error": oc.error if oc else None,
                }
                conf = round(self.calibrator.predict_prob(raw_tr_dict), 4)
                eff_threshold = self.calibrator.threshold

            # On the 610-question screen every non-consensus status and every predicted
            # `unanswerable` had negative net PA; gold `unanswerable` is ~2% of train.
            # ponytail: blanket unanswerable abstain; allow it back once a period parser can prove no coverage.
            if self.require_consensus and chosen_rec["type"] != "abstain" and (
                    status != "consensus_sql_pandas" or chosen_rec["type"] == "unanswerable"):
                chosen_rec = {"id": qid, "type": "abstain"}
                status = f"{status}__policy_abstain"
            # Apply Penalized Accuracy EV gate: submit iff P(correct) > eff_threshold
            elif chosen_rec["type"] != "abstain" and conf <= eff_threshold:
                chosen_rec = {"id": qid, "type": "abstain"}
                status = f"{status}__gated_abstain"

            traces.append(
                QuestionTrace(
                    question_id=qid,
                    business_id=q["business_id"],
                    as_of_date=q["as_of_date"],
                    question=q["question"],
                    consensus_status=status,
                    confidence=conf,
                    final_record=chosen_rec,
                    sql_code=oa.code,
                    sql_record=oa.record,
                    sql_error=oa.error,
                    pandas_code=ob.code,
                    pandas_record=ob.record,
                    pandas_error=ob.error,
                    auditor_code=oc.code if oc else None,
                    auditor_record=oc.record if oc else None,
                    auditor_error=oc.error if oc else None,
                    elapsed_ms=per_q_ms,
                    sql_attempts=oa.attempts,
                    pandas_attempts=ob.attempts,
                    auditor_attempts=oc.attempts if oc else [],
                )
            )
        return traces

    def run_split(
        self,
        split_dir: str | Path,
        output_submission_path: str | Path,
        *,
        logs_dir: str | Path | None = None,
        cache_db_dir: str | Path | None = None,
        filter_business_ids: set[str] | None = None,
        filter_question_ids: set[str] | None = None,
        limit_questions: int | None = None,
        on_trace: Callable[[QuestionTrace], None] | None = None,
        semantic_views_enabled: bool | None = None,
        semantic_views_scope: str = "all",
    ) -> list[QuestionTrace]:
        """End-to-end execution over a `/data` split directory (`rulebook.md`, `calendar.csv`, `questions.jsonl`, `data/`)."""
        sdir = Path(split_dir)
        rulebook_text = (sdir / "rulebook.md").read_text(encoding="utf-8")
        cal_path = sdir / "calendar.csv"
        calendar = SolarLunarCalendar.from_csv(cal_path) if cal_path.exists() else None

        with (sdir / "questions.jsonl").open("r", encoding="utf-8") as f:
            all_qs = [json.loads(line) for line in f if line.strip()]

        if filter_business_ids is not None:
            all_qs = [q for q in all_qs if q["business_id"] in filter_business_ids]
        if filter_question_ids is not None:
            all_qs = [q for q in all_qs if q["id"] in filter_question_ids]
        if limit_questions is not None:
            all_qs = all_qs[:limit_questions]

        by_biz: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for q in all_qs:
            by_biz[q["business_id"]].append(q)

        db_root = Path(cache_db_dir) if cache_db_dir is not None else Path("/tmp/datamate_duckdb_cache")
        db_root.mkdir(parents=True, exist_ok=True)

        out_path = Path(output_submission_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Clear any stale output before starting incremental business-by-business flushes (Rule 8 safety)
        out_path.write_text("", encoding="utf-8")

        ldir = Path(logs_dir) if logs_dir is not None else None
        if ldir is not None:
            ldir.mkdir(parents=True, exist_ok=True)

        traces_by_id: dict[str, QuestionTrace] = {}
        for biz_id in sorted(by_biz.keys()):
            log_progress(f"business {biz_id}", by_biz[biz_id])
            db_file = db_root / f"{biz_id}.duckdb"
            packed_meta = sdir / "businesses" / biz_id / "compiled_meta.json"
            if packed_meta.exists():
                if semantic_views_enabled is not None or semantic_views_scope != "all":
                    raise ValueError("P4 ablation requires raw inputs, not precompiled packs")
                from datamate.compiler.bundle_cache import hydrate_business_from_pack

                cb = hydrate_business_from_pack(sdir, biz_id, db_file)
            else:
                biz_dir = sdir / "data" / biz_id
                cb, _ = compile_business(
                    biz_dir,
                    db_path=db_file,
                    calendar_csv_path=cal_path if cal_path.exists() else None,
                    keep_connection=False,
                    **({"semantic_views_enabled": semantic_views_enabled}
                       if semantic_views_enabled is not None else {}),
                    **({"semantic_views_scope": semantic_views_scope}
                       if semantic_views_scope != "all" else {}),
                )
            b_traces = self.solve_business_questions(
                compiled_biz=cb,
                rulebook_text=rulebook_text,
                calendar=calendar,
                questions=by_biz[biz_id],
            )
            with out_path.open("a", encoding="utf-8") as f_inc:
                for tr in b_traces:
                    traces_by_id[tr.question_id] = tr
                    f_inc.write(json.dumps(tr.final_record, ensure_ascii=False) + "\n")
                    if ldir is not None:
                        # Required ZAC log fields; thinking is disabled, so no reasoning text exists.
                        required = dict(id=tr.question_id, answer=tr.final_record,
                                        elapsed_ms=max(0, int(round(tr.elapsed_ms))), thinking=None,
                                        code=tr.sql_code or None, output=tr.sql_record or tr.sql_error)
                        try:
                            log_payload = {**asdict(tr), **required, "final_answer": tr.final_record}
                            log_bytes = json.dumps(log_payload, ensure_ascii=False, allow_nan=False, indent=2).encode()
                        except (TypeError, ValueError, OverflowError, RecursionError) as error:
                            # Preserve valid predictions even when optional metadata cannot be encoded.
                            required.update(output=tr.final_record, log_error=str(error))
                            log_bytes = json.dumps(required, allow_nan=False).encode()
                        (ldir / f"{tr.question_id}.json").write_bytes(log_bytes)
                    if on_trace is not None:
                        on_trace(tr)
                f_inc.flush()
            log_progress(f"business {biz_id} done {len(traces_by_id)}/{len(all_qs)}", by_biz[biz_id])

        # Atomically rewrite submission.jsonl in exact original questions.jsonl order
        ordered_traces = [traces_by_id[q["id"]] for q in all_qs]
        tmp_path = out_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as fout:
            for tr in ordered_traces:
                fout.write(json.dumps(tr.final_record, ensure_ascii=False) + "\n")
        tmp_path.replace(out_path)

        return ordered_traces
