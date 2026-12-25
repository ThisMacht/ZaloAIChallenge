"""Verify the frozen P4 pair and score only its exposed development labels (CPU)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.collect_research_evidence import verify_and_extract
from scripts.eval_report import compare, load_run, score_run
from datamate.eval_pa import score_single_prediction
from datamate.provenance import inference_source_fingerprint
from datamate.splits import get_experiment_split


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_gold(path, wanted):
    """Require a leading root ID before decoding; reject other field orders."""
    gold = {}
    with Path(path).open("rb") as stream:
        for raw in stream:
            match = re.match(rb'^\s*\{\s*"id"\s*:\s*"([^"\\]+)"', raw)
            if raw.strip() and not match:
                raise ValueError("Reference row must start with a leading root id")
            if match and match.group(1).decode("ascii") in wanted:
                row = json.loads(raw)
                if row["id"] in gold:
                    raise ValueError("Duplicate selected reference")
                gold[row["id"]] = row
    if set(gold) != wanted:
        raise ValueError("Missing selected references")
    return gold


def bucket(rows):
    counts = Counter(r["score"] for r in rows)
    return {"n": len(rows), "correct": counts[1], "wrong": counts[-1],
            "abstain": counts[0], "score_sum": counts[1] - counts[-1],
            "pa": (counts[1] - counts[-1]) / len(rows)}


def install_evidence(data, destination):
    # Reuse the archive validator; an existing evidence file must match byte for byte.
    with tempfile.TemporaryDirectory(prefix="p4_collect_") as temporary:
        source = Path(temporary) / "verified"
        manifest = verify_and_extract(data, hashlib.sha256(data).hexdigest(), source)
        for name in [*manifest["files"], "manifest.json"]:
            target = destination / name
            if target.exists():
                if target.read_bytes() != (source / name).read_bytes():
                    raise ValueError("Existing evidence differs: " + str(target))
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / name, target)
        return manifest


def execution_stats(traces, gold):
    attempts = [a for t in traces.values() for role in ("sql", "pandas", "auditor", "planning")
                for a in t.get(role + "_attempts", [])]
    generations = [a for a in attempts if a.get("generation")]
    if any(a["generation"]["max_new_tokens"] != 640 for a in generations):
        raise ValueError("Generation budget differs")
    meta = [a["generation"] for a in generations]
    repairs = [(qid, t["task_contract"]["semantic_repair_v1"])
               for qid, t in traces.items()
               if t.get("task_contract", {}).get("semantic_repair_v1", {}).get("attempted")]
    promoted = [(qid, r) for qid, r in repairs if r["promoted"]]
    changes = Counter(
        f'{score_single_prediction(r["original_record"], gold[qid])[0]}->'
        f'{score_single_prediction(traces[qid]["final_record"], gold[qid])[0]}'
        for qid, r in promoted)
    errors = Counter()
    for trace in traces.values():
        error = trace.get("sql_error") or ""
        if error:
            matches = re.findall(r"(?:^|\n)([\w.]+(?:Error|Exception)):", error)
            errors[matches[-1] if matches else "other"] += 1
    return {
        "execution_attempts": len(attempts), "generated_sequences": len(generations),
        "initial_sequences": len(traces),
        "execution_repair_sequences": sum(len([a for a in t["sql_attempts"]
            if a.get("generation") and not a.get("phase")]) - 1 for t in traces.values()),
        "deterministic_closed_day_executions": sum(a.get("phase") == "closed_day_v1" for a in attempts),
        "semantic_repair_sequences": len(repairs), "semantic_promotions": len(promoted),
        "promotion_score_transitions": dict(changes),
        "generated_tokens": sum(m["tokens_generated"] for m in meta),
        "prompt_tokens_summed_over_sequences": sum(m["prompt_tokens"] for m in meta),
        "token_limit_sequences": sum(m["hit_token_limit"] for m in meta),
        "attempts_with_error": sum(bool(a.get("error")) for a in attempts),
        "final_error_classes": dict(errors),
        "final_code_text_mentions": {name: sum(name in (t.get("sql_code") or "") for t in traces.values())
            for name in ("v_order_lines", "base_qty", "base_unit_price", "line_amount__vnd", "order_date__date")},
        "batch_backend_call_count": None,
        "timing_limit": "Trace elapsed_ms is a business-batch amortization, not request latency; remote compiler-only timing and direct backend API calls are not instrumented.",
    }


def analyze(archive_path):
    archive_path = Path(archive_path).resolve()
    receipt_path = (ROOT / "docs/research/p4_screen610_handoff_manifest.json")
    if not receipt_path.is_file():
        raise FileNotFoundError("Historical P4 files were removed; see docs/research/P4.md and revision 3eefea0 for replay")
    receipt = json.loads(receipt_path.read_text())
    sidecar = archive_path.with_name(archive_path.name + ".sha256")
    digest = sha(archive_path)
    if sidecar.read_text().split() != [digest, archive_path.name]:
        raise ValueError("Archive checksum differs from downloaded sidecar")
    if sha(ROOT / receipt["bundle"]) != receipt["sha256"]:
        raise ValueError("Frozen input bundle differs")
    received = ROOT / "outputs/p4_screen610_received" / digest[:12]
    expected = {"handoff.json", "manifest.json", "preflight.json", "pair.log",
                "outputs/control/evidence.tar.gz", "outputs/treatment/evidence.tar.gz"}
    with tarfile.open(archive_path, "r:gz") as source:
        members = source.getmembers()
        if (len(members) != len(expected) or {m.name for m in members} != expected
                or not all(m.isfile() for m in members)
                or sum(m.size for m in members) > 64 * 1024 * 1024):
            raise ValueError("Invalid outer result inventory")
        payloads = {m.name: source.extractfile(m).read() for m in members}
    with tarfile.open(ROOT / receipt["bundle"], "r:gz") as source:
        for name in ("handoff.json", "manifest.json"):
            if payloads[name] != source.extractfile(name).read():
                raise ValueError("Returned input provenance differs")
        frozen_configs = [json.loads(source.extractfile(name).read()) for name in receipt["configs"]]
    input_handoff = json.loads(payloads["handoff.json"])
    if input_handoff["question_ids"] != receipt["question_ids"]:
        raise ValueError("Receipt membership differs from the frozen input")
    for name, data in payloads.items():
        target = received / name
        if target.exists() and target.read_bytes() != data:
            raise ValueError("Existing outer evidence differs")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    qualification_path = (ROOT / "docs/research/p4_renderer_qualification.json")
    qualification = json.loads(qualification_path.read_text())
    if sha(qualification_path) != input_handoff["qualification_report_sha256"]:
        raise ValueError("Qualification snapshot differs from the frozen input")
    supported = {b for b, v in qualification["businesses"].items() if v["treatment"]["views"]}
    questions = {q["id"]: q for q in map(json.loads, (ROOT / "dataset/train/questions.jsonl").read_text().splitlines())}
    ids = receipt["question_ids"]
    wanted = set(ids)
    if (len(ids) != 610 or len(wanted) != 610
            or any(questions[q]["business_id"] not in get_experiment_split().development_businesses for q in ids)):
        raise ValueError("Only the approved development screen may be scored")
    if [qid for qid in questions if qid in wanted] != ids:
        raise ValueError("Question source order differs")
    gold = selected_gold(ROOT / "dataset/train/answers.jsonl", wanted)
    rows, traces, predictions, summaries, runtimes, evidence = {}, {}, {}, {}, {}, {}
    for index, arm in enumerate(("control", "treatment")):
        raw = payloads[f"outputs/{arm}/evidence.tar.gz"]
        manifest = install_evidence(raw, received / arm)
        evidence[arm] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                         "covered_files": len(manifest["files"])}
        config = json.loads((received / arm / "config.json").read_text())
        if (config != frozen_configs[index]
                or config != json.loads((ROOT / receipt["configs"][index]).read_text())):
            raise ValueError("Returned configuration differs from approved configuration")
        progress = json.loads((received / arm / "progress.json").read_text())
        if progress != {"state": "complete", "completed": 610, "questions": 610}:
            raise ValueError("Incomplete arm")
        predictions[arm], traces[arm] = load_run(received / arm)
        raw_records = (received / arm / "submission.jsonl").read_text().splitlines()
        if len(raw_records) != 610 or list(predictions[arm]) != ids or set(traces[arm]) != wanted:
            raise ValueError("Submission/trace membership or order differs")
        for qid, trace in traces[arm].items():
            if trace["final_record"] != predictions[arm][qid] or trace["question_id"] != qid:
                raise ValueError("Trace/submission mismatch")
            if any(trace[k] != questions[qid][k] for k in ("business_id", "question", "as_of_date")):
                raise ValueError("Trace question metadata differs")
        rows[arm] = score_run(predictions[arm], traces[arm], questions, gold)
        summaries[arm] = json.loads((received / arm / "summary.json").read_text())
        runtimes[arm] = json.loads((received / arm / "runtime.json").read_text())
        if summaries[arm]["runtime"] != runtimes[arm] or summaries[arm]["question_ids"] != ids:
            raise ValueError("Summary provenance differs")
        if any(runtimes[arm][key] != config[key] for key in ("model", "revision", "backend")):
            raise ValueError("Runtime model differs from the approved configuration")
    if runtimes["control"] != runtimes["treatment"]:
        raise ValueError("Arms have different runtimes")
    runtime = runtimes["control"]
    if any(runtime["packages"][key].split("+")[0] != version
           for key, version in input_handoff["reference_runtime_packages"].items()):
        raise ValueError("Runtime package versions differ from the frozen pins")
    if (runtime["inference_source_sha256"] != qualification["provenance"]["source_sha256"]
            or runtime["inference_source_sha256"] != inference_source_fingerprint()
            or runtime["parameters"] > 15_000_000_000
            or not runtime["shared_engine"] or runtime["vllm_batch_invariant"] != "1"):
        raise ValueError("Source, parameter or shared-engine constraint differs")
    config_pair = [json.loads((received / a / "config.json").read_text()) for a in rows]
    differences = [k for k in config_pair[0] if config_pair[0][k] != config_pair[1][k]]
    if set(differences) != {"name", "semantic_views_enabled"}:
        raise ValueError("Ablation is not isolated")
    log = payloads["pair.log"].decode()
    engines = re.findall(r"\(EngineCore pid=(\d+)\).*Initializing a V1 LLM engine", log)
    if len(engines) != 1:
        raise ValueError("Expected one engine initialization")

    paired = compare(rows["treatment"], rows["control"], {q: questions[q]["business_id"] for q in ids})
    grouped = {}
    for field in ("business", "industry", "category", "gold_type"):
        grouped[field] = {}
        for name in sorted({r[field] for r in rows["control"]}):
            subset = {a: [r for r in rr if r[field] == name] for a, rr in rows.items()}
            stats = {a: bucket(rr) for a, rr in subset.items()}
            grouped[field][name] = {**stats, "delta_pa": stats["treatment"]["pa"] - stats["control"]["pa"]}
    scopes = {}
    for name, membership in (("view_supported", supported), ("raw_fallback", set(receipt["businesses"]) - supported)):
        selected = [i for i in ids if questions[i]["business_id"] in membership]
        stats = {a: bucket([r for r in rr if r["id"] in set(selected)]) for a, rr in rows.items()}
        changes = {
            field: [i for i in selected if traces["control"][i].get(field) != traces["treatment"][i].get(field)]
            for field in ("final_record", "sql_code", "retrieval_evidence")}
        for field in ("raw_output", "generation"):
            changes[field] = [i for i in selected if
                [a.get(field) for a in traces["control"][i]["sql_attempts"]] !=
                [a.get(field) for a in traces["treatment"][i]["sql_attempts"]]]
        outcomes = {a: {r["id"]: r["score"] for r in rr} for a, rr in rows.items()}
        changes["score"] = [i for i in selected if outcomes["control"][i] != outcomes["treatment"][i]]
        scopes[name] = {**stats, "businesses": sorted(membership), "changes": changes,
                       "delta_pa": stats["treatment"]["pa"] - stats["control"]["pa"]}
    execution = {a: execution_stats(ts, gold) for a, ts in traces.items()}
    for arm in rows:
        if summaries[arm]["generation_attempts"] != execution[arm]["execution_attempts"]:
            raise ValueError("Summary attempt counter differs from traces")
    analysis_output = received / "analysis"
    analysis_output.mkdir(exist_ok=True)
    ledger = analysis_output / "p4_screen610_transitions.csv"
    by_id = {a: {r["id"]: r for r in rr} for a, rr in rows.items()}
    ledger_rows = []
    for qid in ids:
        item = {"question_id": qid, "business_id": questions[qid]["business_id"],
                "question": questions[qid]["question"], "category": by_id["control"][qid]["category"],
                "scope": "view_supported" if questions[qid]["business_id"] in supported else "raw_fallback",
                "reference_type": gold[qid]["type"]}
        for arm in rows:
            item[arm + "_score"] = by_id[arm][qid]["score"]
            item[arm + "_prediction"] = json.dumps(predictions[arm][qid], ensure_ascii=False, sort_keys=True)
            item[arm + "_mentions_view"] = bool(re.search(r"\bv_order_lines\b", traces[arm][qid].get("sql_code") or ""))
        item["delta_score"] = item["treatment_score"] - item["control_score"]
        item["transition"] = f'{item["control_score"]}->{item["treatment_score"]}'
        ledger_rows.append(item)
    with ledger.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ledger_rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(ledger_rows)
    elapsed = {a: summaries[a]["elapsed_seconds"] for a in rows}
    touched = scopes["view_supported"]["changes"]["final_record"]
    gates = {"positive_delta_pa": paired["right_minus_left_pa"] > 0,
             "cluster_ci_lower_at_least_minus_001": paired["business_cluster_percentile_interval_95"][0] >= -0.01,
             "no_large_category_regression": not paired["regressed_categories"],
             "minimum_changed_questions_and_businesses": len(touched) >= 10 and len({questions[i]["business_id"] for i in touched}) >= 3,
             "slowdown_at_most_20_percent": elapsed["treatment"] <= 1.2 * elapsed["control"]}
    result = {
        "decision": "REJECT" if paired["verdict"] == "reject" else "REVIEW_REQUIRED",
        "decision_scope": "This frozen order_lines treatment on the exposed development screen; no inference/production behavior changed.",
        "outer_archive": {"path": str(archive_path.relative_to(ROOT)), "bytes": archive_path.stat().st_size, "sha256": digest},
        "downloaded_checksum_sidecar": str(sidecar.relative_to(ROOT)), "inner_evidence": evidence,
        "received_root": str(received.relative_to(ROOT)), "runtime": runtime, "engine_pids": engines,
        "config_difference_keys": differences, "overall": {a: bucket(rr) for a, rr in rows.items()},
        "paired": paired, "screen_gates": gates, "by": grouped, "scope": scopes,
        "execution": execution, "arm_elapsed_seconds": elapsed,
        "elapsed_ratio_treatment_control": elapsed["treatment"] / elapsed["control"],
        "local_cpu_qualification_timing_reused": {
            a: {"compile_seconds": sum(b[a]["compile_seconds"] for b in qualification["businesses"].values()),
                "view_construction_seconds": sum(b[a]["view_construction_seconds"] for b in qualification["businesses"].values())}
            for a in rows},
        "label_scope": {"decoded_reference_records": len(gold), "question_ids": ids,
                        "outside_cohort_reference_payloads_decoded": 0,
                        "subset_sha256": hashlib.sha256(json.dumps([gold[i] for i in ids], ensure_ascii=False, sort_keys=True).encode()).hexdigest()},
        "limitations": ["Screen610 is exposed development data, not independent confirmation.",
                        "CI crosses zero; REJECT follows the preregistered screen gate, not proof of population-level harm.",
                        "Actual request p50/p95, direct backend batch calls and remote compiler-only time are unavailable.",
                        "Summary generation_attempts includes deterministic closed-day executions; use generated_sequences for LLM output counts.",
                        "Fixed-order single pair, 16 businesses, one 96-GB GPU; offline Docker, two-5090 performance and six-hour private workload are unverified."],
    }
    provenance = [archive_path, sidecar, receipt_path, qualification_path, ROOT / receipt["bundle"],
                  ROOT / receipt["launcher"], ledger, Path(__file__), ROOT / "scripts/eval_report.py",
                  ROOT / "scripts/compare_research_runs.py", ROOT / "scripts/collect_research_evidence.py",
                  ROOT / "src/datamate/eval_pa.py", ROOT / "dataset/train/rulebook.md"]
    provenance += [p for a in rows for p in (received / a).rglob("*") if p.is_file() and p.name != "preliminary_scoring.json"]
    provenance += [received / name for name in expected]
    diagnostic = (ROOT / "docs/research/p4_screen610_diagnostics.json")
    if diagnostic.exists():
        generator = received / "cpu_diagnostics.py"
        result["cpu_diagnostics"] = {"report": str(diagnostic.relative_to(ROOT)),
                                     "generator": str(generator.relative_to(ROOT))}
        provenance += [diagnostic, generator]
    result["sha256_by_path"] = {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(provenance))}
    output = analysis_output / "p4_screen610_results.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    result = analyze(parser.parse_args().archive)
    print(json.dumps({k: result[k] for k in ("decision", "overall", "paired", "screen_gates")}, indent=2))
