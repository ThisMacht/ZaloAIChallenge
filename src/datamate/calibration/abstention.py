"""Out-of-Fold Leave-One-Industry-Out (LOIO) Calibrator for Penalized Accuracy (`+1 / 0 / -1`).

Under Penalized Accuracy:
  - Correct answer: +1
  - Abstain (`{"id": ..., "type": "abstain"}`): 0
  - Wrong answer: -1

Expected value of answering with calibrated correctness probability `p` is `2p - 1`.
Submitting is strictly positive-EV iff `p > tau` (Bayes threshold `0.50`, tuned with a
conservative OOF LOIO margin `tau in [0.50, 0.65]` to guard against unseen industry shift).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from datamate.eval_pa import score_single_prediction

FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "st_consensus_sql_pandas",
    "st_majority_auditor_sql",
    "st_majority_auditor_pandas",
    "st_auditor_override_both_ok",
    "st_auditor_override_partial",
    "st_single_survivor",
    "type_number_or_pct",
    "type_boolean_or_date",
    "type_string",
    "type_list",
    "type_table",
    "type_unanswerable",
    "complexity_log_items",
    "is_zero_numeric",
    "used_hygiene_primitives",
    "any_path_errored",
)

# Principled log-odds prior weights before LOIO empirical fitting (calibrated so:
# - SQL+Pandas consensus on shadow-column query -> p ~ 0.96
# - 2-of-3 Auditor+SQL/Pandas majority -> p ~ 0.86
# - Auditor override when SQL & Pandas both ran & disagreed -> p ~ 0.56 (谨慎 on large tables/zeros)
# - Single survivor -> p ~ 0.53 (abstains if zero-trap or unhygienic raw query!))
_DEFAULT_WEIGHTS: tuple[float, ...] = (
    0.0,    # bias
    2.65,   # st_consensus_sql_pandas
    1.55,   # st_majority_auditor_sql
    1.50,   # st_majority_auditor_pandas
    0.15,   # st_auditor_override_both_ok
    0.45,   # st_auditor_override_partial
    0.05,   # st_single_survivor
    0.20,   # type_number_or_pct
    0.35,   # type_boolean_or_date
    0.05,   # type_string
    -0.15,  # type_list
    -0.25,  # type_table
    -0.20,  # type_unanswerable
    -0.12,  # complexity_log_items
    -0.35,  # is_zero_numeric (guards false-0 vs unanswerable!)
    0.35,   # used_hygiene_primitives (`__vnd`, `__date`, `__order_status`, `rt.`)
    -0.20,  # any_path_errored
)


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _winning_code_and_record(trace: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    st = str(trace.get("consensus_status", "")).split("__")[0]
    if st == "consensus_sql_pandas":
        return str(trace.get("sql_code") or ""), trace.get("sql_record")
    if st in ("majority_auditor_sql", "majority_auditor_pandas", "auditor_override"):
        return str(trace.get("auditor_code") or ""), trace.get("auditor_record")
    if st == "single_survivor_sql":
        return str(trace.get("sql_code") or ""), trace.get("sql_record")
    if st == "single_survivor_pandas":
        return str(trace.get("pandas_code") or ""), trace.get("pandas_record")
    return "", None


def extract_trace_features(trace: dict[str, Any]) -> list[float]:
    """Extract deterministic 17-dim reliability feature vector from a `QuestionTrace` dict."""
    base_st = str(trace.get("consensus_status", "")).split("__")[0]
    sql_ok = trace.get("sql_record") is not None and trace.get("sql_error") is None
    pd_ok = trace.get("pandas_record") is not None and trace.get("pandas_error") is None

    win_code, win_rec = _winning_code_and_record(trace)
    if win_rec is None:
        win_rec = trace.get("final_record") or {}
    rtype = str(win_rec.get("type", "abstain"))
    ans = win_rec.get("answer")

    # Structural output size (log1p of list length or table cell count)
    item_count = 1
    if rtype == "list" and isinstance(ans, list):
        item_count = max(1, len(ans))
    elif rtype == "table" and isinstance(ans, dict):
        rows = ans.get("rows") or []
        cols = ans.get("columns") or []
        item_count = max(1, len(rows) * max(1, len(cols)))

    is_zero_num = (
        1.0
        if rtype in ("number", "percent")
        and isinstance(ans, (int, float))
        and not isinstance(ans, bool)
        and abs(float(ans)) < 1e-12
        else 0.0
    )

    used_hygiene = (
        1.0
        if any(tok in win_code for tok in ("__vnd", "__date", "__ts", "__qty", "__order_status", "rt.", "_calendar"))
        else 0.0
    )
    any_err = 1.0 if (not sql_ok or not pd_ok) else 0.0

    return [
        1.0,  # bias
        1.0 if base_st == "consensus_sql_pandas" else 0.0,
        1.0 if base_st == "majority_auditor_sql" else 0.0,
        1.0 if base_st == "majority_auditor_pandas" else 0.0,
        1.0 if (base_st == "auditor_override" and sql_ok and pd_ok) else 0.0,
        1.0 if (base_st == "auditor_override" and not (sql_ok and pd_ok)) else 0.0,
        1.0 if base_st in ("single_survivor_sql", "single_survivor_pandas") else 0.0,
        1.0 if rtype in ("number", "percent") else 0.0,
        1.0 if rtype in ("boolean", "date") else 0.0,
        1.0 if rtype == "string" else 0.0,
        1.0 if rtype == "list" else 0.0,
        1.0 if rtype == "table" else 0.0,
        1.0 if rtype == "unanswerable" else 0.0,
        math.log1p(item_count),
        is_zero_num,
        used_hygiene,
        any_err,
    ]


@dataclass
class CalibrationReport:
    num_questions: int
    raw_pa_no_abstain: float
    oof_calibrated_pa: float
    pa_gain: float
    optimal_threshold: float
    oof_abstain_rate: float
    oof_wrong_before: int
    oof_wrong_after: int


def _fit_ridge_logistic(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    prior_w: np.ndarray,
    l2_reg: float = 2.0,
    max_iter: int = 60,
) -> np.ndarray:
    """MAP L2-regularized logistic regression shrunk toward `prior_w` via Newton-IRLS."""
    w = prior_w.copy().astype(np.float64)
    n_dim = x_mat.shape[1]
    reg_eye = np.eye(n_dim, dtype=np.float64) * l2_reg
    reg_eye[0, 0] = 0.25  # lighter regularization on intercept

    for _ in range(max_iter):
        logits = np.clip(x_mat @ w, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        r_diag = np.maximum(probs * (1.0 - probs), 1e-6)
        grad = x_mat.T @ (probs - y_vec) + reg_eye @ (w - prior_w)
        hess = (x_mat.T * r_diag) @ x_mat + reg_eye
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return w


class PAAbstentionCalibrator:
    """Calibrated `P(correct | trace)` estimator and PA-maximizing selective abstention gate."""

    def __init__(
        self,
        weights: list[float] | tuple[float, ...] = _DEFAULT_WEIGHTS,
        threshold: float = 0.52,
        l2_reg: float = 2.0,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        if len(weights) != len(FEATURE_NAMES):
            raise ValueError(f"Expected {len(FEATURE_NAMES)} weights, got {len(weights)}")
        self.weights = [float(v) for v in weights]
        self.threshold = float(threshold)
        self.l2_reg = float(l2_reg)
        self.provenance = dict(provenance or {})

    def predict_prob(self, trace: dict[str, Any]) -> float:
        base_st = str(trace.get("consensus_status", "")).split("__")[0]
        if base_st == "all_failed":
            return 0.0
        _, win_rec = _winning_code_and_record(trace)
        if win_rec is None or win_rec.get("type") == "abstain":
            return 0.0
        feats = extract_trace_features(trace)
        logit = sum(w * f for w, f in zip(self.weights, feats))
        return _sigmoid(logit)

    def should_abstain(self, trace: dict[str, Any]) -> bool:
        return self.predict_prob(trace) <= self.threshold

    def fit_oof_loio(
        self,
        traces: list[dict[str, Any]],
        gold_by_id: dict[str, dict[str, Any]],
        biz_to_fold: dict[str, int],
    ) -> CalibrationReport:
        """Fit out-of-fold MAP logistic regression across 5 LOIO folds and tune `threshold` directly on OOF PA."""
        prior_w = np.array(_DEFAULT_WEIGHTS, dtype=np.float64)

        valid_indices: list[int] = []
        x_rows: list[list[float]] = []
        y_vals: list[float] = []
        folds: list[int] = []
        raw_scores: list[int] = []

        for idx, tr in enumerate(traces):
            qid = tr["question_id"]
            gold = gold_by_id[qid]
            _, cand_rec = _winning_code_and_record(tr)
            if cand_rec is None or cand_rec.get("type") == "abstain":
                raw_scores.append(0)
                continue
            sc, _ = score_single_prediction(cand_rec, gold)
            raw_scores.append(sc)
            valid_indices.append(idx)
            x_rows.append(extract_trace_features(tr))
            y_vals.append(1.0 if sc == 1 else 0.0)
            folds.append(int(biz_to_fold.get(tr["business_id"], 0)))

        n_total = max(1, len(traces))
        raw_pa = sum(raw_scores) / n_total
        raw_wrong = sum(1 for s in raw_scores if s == -1)

        if len(valid_indices) < 10 or len(set(folds)) < 2:
            return CalibrationReport(
                num_questions=len(traces),
                raw_pa_no_abstain=round(raw_pa, 6),
                oof_calibrated_pa=round(raw_pa, 6),
                pa_gain=0.0,
                optimal_threshold=self.threshold,
                oof_abstain_rate=0.0,
                oof_wrong_before=raw_wrong,
                oof_wrong_after=raw_wrong,
            )

        x_mat = np.array(x_rows, dtype=np.float64)
        y_vec = np.array(y_vals, dtype=np.float64)
        fold_arr = np.array(folds, dtype=np.int64)
        oof_probs = np.zeros(len(valid_indices), dtype=np.float64)

        for f_id in sorted(set(folds)):
            tr_mask = fold_arr != f_id
            va_mask = fold_arr == f_id
            if not np.any(tr_mask) or not np.any(va_mask):
                continue
            w_fold = _fit_ridge_logistic(x_mat[tr_mask], y_vec[tr_mask], prior_w, l2_reg=self.l2_reg)
            logits_va = np.clip(x_mat[va_mask] @ w_fold, -30.0, 30.0)
            oof_probs[va_mask] = 1.0 / (1.0 + np.exp(-logits_va))

        # Grid search threshold tau in [0.46, 0.72] maximizing exact OOF Penalized Accuracy
        # Tie-break toward conservative safety margin 0.52!
        best_tau = 0.52
        best_pa = -1e9
        cand_scores_valid = [raw_scores[i] for i in valid_indices]
        n_always_abstain = len(traces) - len(valid_indices)

        for step in range(46, 73):
            tau = step / 100.0
            gated_sum = sum(sc if p > tau else 0 for sc, p in zip(cand_scores_valid, oof_probs))
            pa_tau = gated_sum / n_total
            if pa_tau > best_pa + 1e-9 or (
                abs(pa_tau - best_pa) <= 1e-9 and abs(tau - 0.52) < abs(best_tau - 0.52)
            ):
                best_pa = pa_tau
                best_tau = tau

        oof_abstain_cnt = n_always_abstain + sum(1 for p in oof_probs if p <= best_tau)
        oof_wrong_after = sum(1 for sc, p in zip(cand_scores_valid, oof_probs) if p > best_tau and sc == -1)

        # Fit final deployment weights on full valid matrix shrunk toward prior_w
        final_w = _fit_ridge_logistic(x_mat, y_vec, prior_w, l2_reg=self.l2_reg)
        self.weights = [round(float(v), 6) for v in final_w]
        self.threshold = round(float(best_tau), 4)

        return CalibrationReport(
            num_questions=len(traces),
            raw_pa_no_abstain=round(raw_pa, 6),
            oof_calibrated_pa=round(best_pa, 6),
            pa_gain=round(best_pa - raw_pa, 6),
            optimal_threshold=self.threshold,
            oof_abstain_rate=round(oof_abstain_cnt / n_total, 6),
            oof_wrong_before=raw_wrong,
            oof_wrong_after=oof_wrong_after,
        )

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> PAAbstentionCalibrator:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            weights=payload["weights"],
            threshold=payload["threshold"],
            l2_reg=payload.get("l2_reg", 2.0),
            provenance=payload.get("provenance"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(FEATURE_NAMES),
            "weights": self.weights,
            "threshold": self.threshold,
            "l2_reg": self.l2_reg,
            "report_ready": True,
            "provenance": self.provenance,
        }


def fit_deployment_calibrator(
    traces: list[dict[str, Any]],
    gold_by_id: dict[str, dict[str, Any]],
    biz_to_fold: dict[str, int],
    *,
    calibration_business_ids: set[str],
    provenance: dict[str, Any],
) -> tuple[PAAbstentionCalibrator, CalibrationReport]:
    """Fit only fresh final-adapter traces on reserved calibration businesses."""
    observed = {trace["business_id"] for trace in traces}
    if observed != calibration_business_ids:
        raise ValueError("Calibration traces must cover exactly the reserved calibration businesses")
    valid = [trace for trace in traces
             if (record := _winning_code_and_record(trace)[1]) is not None and record.get("type") != "abstain"]
    if len(valid) < 10 or len({biz_to_fold[trace["business_id"]] for trace in valid}) < 2:
        raise ValueError("Final-model calibration requires at least 10 candidate answers across two industries")
    calibrator = PAAbstentionCalibrator(provenance={**provenance, "trace_count": len(traces)})
    report = calibrator.fit_oof_loio(traces, gold_by_id, biz_to_fold)
    return calibrator, report


def adapter_fingerprint(directory: str | Path) -> str:
    """Identify the adapter used to generate calibration traces, independent of its path."""
    root = Path(directory)
    files = sorted(root.glob("adapter_model.*"))
    if not files or not (root / "adapter_config.json").is_file():
        raise ValueError(f"Adapter configuration or weights missing in {root}")
    digest = hashlib.sha256()
    for path in [root / "adapter_config.json", *files]:
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()
