"""Extract, SHA256-verify, and schema-validate `outputs/public_test_submission.jsonl` + `calibrator.json` from a Molab run manifest."""

from __future__ import annotations

import base64
from datetime import date
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

from datamate.eval_pa import VALID_TYPES, score_single_prediction
from datamate.calibration.abstention import FEATURE_NAMES, PAAbstentionCalibrator
from datamate.rt import format_submission_record
from datamate.splits import get_experiment_split
from datamate.provenance import require_current_inference_source

REPO_ROOT = Path(__file__).resolve().parents[1]


def unpack_and_verify(manifest_path: str | Path) -> dict[str, object]:
    mdata = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not all(mdata.get(field) is True for field in ("success", "execution_verified", "gpu_verified")):
        raise ValueError("Pipeline execution and GPU completion must be verified before importing artifacts")
    artifacts = mdata.get("artifacts") or []
    pipe_art = next((a for a in artifacts if a.get("name") == "pipeline_results"), None)
    if pipe_art is None:
        raise ValueError(f"No `pipeline_results` artifact found in {manifest_path}")

    val = pipe_art["value"]
    if val.get("evaluation_protocol") != get_experiment_split().protocol:
        raise ValueError("Pipeline uses an obsolete evaluation protocol")
    require_current_inference_source(val)
    raw_sub = gzip.decompress(base64.b64decode(val["public_test_submission_gz_b64"], validate=True))
    got_sha = hashlib.sha256(raw_sub).hexdigest()
    exp_sha = val["public_test_submission_sha256"]
    if got_sha != exp_sha:
        raise ValueError(f"SHA256 mismatch on public_test_submission.jsonl: {got_sha} != {exp_sha}")

    cal_dict = val.get("calibrator_dict")
    provenance = (cal_dict or {}).get("provenance", {})
    if not provenance.get("adapter_sha256") or provenance.get("source") != "fresh_final_adapter_reserved_calibration":
        raise ValueError("Final-adapter calibration provenance is required")
    require_current_inference_source(provenance)
    if provenance.get("primary_model") != val.get("primary_model") or provenance.get("secondary_model") != val.get("secondary_model"):
        raise ValueError("Calibration and pipeline model stacks differ")
    if cal_dict.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("Calibration feature schema differs from the current runtime")
    calibrator = PAAbstentionCalibrator(weights=cal_dict["weights"], threshold=cal_dict["threshold"])
    if not 0 <= calibrator.threshold <= 1 or not all(math.isfinite(weight) for weight in calibrator.weights):
        raise ValueError("Calibration contains invalid numeric parameters")

    # Strict schema & ID audit against `dataset/public_test/questions.jsonl`
    pub_qs = [
        json.loads(ln)
        for ln in (REPO_ROOT / "dataset" / "public_test" / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    sub_lines = [json.loads(ln) for ln in raw_sub.decode("utf-8").splitlines() if ln.strip()]
    if len(sub_lines) != len(pub_qs):
        raise ValueError(f"Line count mismatch: {len(sub_lines)} != {len(pub_qs)}")

    type_counts: dict[str, int] = {}
    for q_exp, rec in zip(pub_qs, sub_lines):
        if not isinstance(rec, dict):
            raise ValueError("Submission records must be JSON objects")
        if rec.get("id") != q_exp["id"]:
            raise ValueError(f"Order/ID mismatch: {rec.get('id')} != {q_exp['id']}")
        t = rec.get("type")
        if not isinstance(t, str) or t not in VALID_TYPES:
            raise ValueError(f"Unknown answer type on {rec['id']}: {t!r}")
        type_counts[t] = type_counts.get(t, 0) + 1
        if "reason" in rec and not isinstance(rec["reason"], str):
            raise ValueError(f"Non-string reason on {rec['id']}")
        if t not in {"abstain", "unanswerable"}:
            try:
                format_submission_record(rec["id"], t, rec.get("answer"))
                valid = "answer" in rec and score_single_prediction(rec, rec)[0] == 1
            except (TypeError, ValueError, KeyError, IndexError, ArithmeticError):
                valid = False
            if not valid:
                raise ValueError(f"Invalid {t} answer on {rec['id']}")
        if t == "date":
            answer = rec["answer"]
            try:
                parsed = date.fromisoformat(answer + "-01" if len(answer) == 7 else answer)
                if parsed.isoformat() != (answer + "-01" if len(answer) == 7 else answer):
                    raise ValueError("Non-ISO date")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid date on {rec['id']}") from exc

    # Validation finishes before any existing deliverable is replaced.
    out_sub = REPO_ROOT / "outputs" / "public_test_submission.jsonl"
    out_sub.parent.mkdir(parents=True, exist_ok=True)
    for destination, raw in [
        (out_sub, raw_sub),
        (out_sub.with_name("calibrator.json"), json.dumps(cal_dict, indent=2, ensure_ascii=False, allow_nan=False).encode()),
        (out_sub.with_name("pipeline_results.json"), json.dumps({k: v for k, v in val.items()
         if k != "public_test_submission_gz_b64"}, indent=2, ensure_ascii=False, allow_nan=False).encode()),
    ]:
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_bytes(raw)
        temporary.replace(destination)

    summary = {
        "submission_path": str(out_sub),
        "sha256": got_sha,
        "total_questions": len(sub_lines),
        "type_distribution": type_counts,
        "fold4_base_pa": val.get("fold4_base_pa"),
        "fold4_ft_pa": val.get("fold4_ft_pa"),
        "fold4_pa_gain": val.get("fold4_pa_gain"),
        "public_test_elapsed_seconds": val.get("public_test_elapsed_seconds"),
        "determinism_dev001": val.get("determinism_dev001_exact_matches"),
    }
    return summary


if __name__ == "__main__":
    print(json.dumps(unpack_and_verify(sys.argv[1]), indent=2, ensure_ascii=False))
