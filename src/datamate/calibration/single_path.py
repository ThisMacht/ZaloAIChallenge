"""Reserved-data calibration for the final single-SQL controller."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from datamate.calibration.abstention import _fit_ridge_logistic, _sigmoid
from datamate.eval_pa import score_single_prediction

FEATURE_NAMES = ('bias', 'type_numeric', 'type_string', 'type_list_or_table',
                 'type_unanswerable', 'log_items', 'zero_numeric', 'execution_repair',
                 'semantic_flag_count', 'semantic_promoted')


def features(trace):
    record = trace['final_record']; kind = record['type']; answer = record.get('answer')
    items = len(answer) if kind == 'list' and isinstance(answer, list) else (
        len(answer.get('rows', []))*len(answer.get('columns', []))
        if kind == 'table' and isinstance(answer, dict) else 1)
    contract = trace.get('task_contract') or {}
    findings = contract.get('semantic_audit_v1', {}).get('findings', [])
    return [1., float(kind in ('number', 'percent')), float(kind == 'string'),
        float(kind in ('list', 'table')), float(kind == 'unanswerable'), math.log1p(items),
        float(kind in ('number', 'percent') and type(answer) in (int, float) and answer == 0),
        float(sum(a.get('phase') is None for a in trace.get('sql_attempts', [])) > 1),
        float(min(5, len(findings))),
        float(bool(contract.get('semantic_repair_v1', {}).get('promoted')))]


class SinglePathCalibrator:
    def __init__(self, weights, *, enabled=True, provenance=None):
        if len(weights) != len(FEATURE_NAMES) or any(
                type(w) not in (int, float) or not math.isfinite(w) for w in weights):
            raise ValueError('Invalid single-path calibration weights')
        if type(enabled) is not bool:
            raise ValueError('Calibration enabled must be boolean')
        self.weights = list(weights)
        self.enabled = enabled
        self.provenance = dict(provenance or {})
        self.threshold = .5

    def probability(self, trace):
        if trace['final_record']['type'] == 'abstain':
            return 0.
        return _sigmoid(sum(w*x for w, x in zip(self.weights, features(trace))))

    def apply(self, trace):
        """Retain the raw candidate in the trace; never turn an abstention into an answer."""
        from dataclasses import asdict
        if (trace.task_contract or {}).get('calibration_v1'):
            raise ValueError('Trace already calibrated')
        raw = trace.final_record
        probability = self.probability(asdict(trace))
        abstain = self.enabled and raw['type'] != 'abstain' and probability <= self.threshold
        trace.task_contract = {**(trace.task_contract or {}), 'calibration_v1': {
            'raw_record': raw, 'probability': probability, 'threshold': self.threshold,
            'enabled': self.enabled, 'abstained': abstain,
            'inference_manifest_sha256': self.provenance.get('inference_manifest_sha256')}}
        if abstain:
            trace.final_record = {'id': trace.question_id, 'type': 'abstain'}
        return trace

    def save(self, path):
        Path(path).write_text(json.dumps(dict(schema='single_path_calibration_v1',
            feature_names=list(FEATURE_NAMES), weights=self.weights, threshold=self.threshold,
            enabled=self.enabled, provenance=self.provenance), indent=2)+'\n')

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text())
        if (set(obj) != {'schema', 'feature_names', 'weights', 'threshold', 'enabled', 'provenance'}
                or obj['schema'] != 'single_path_calibration_v1'
                or obj['feature_names'] != list(FEATURE_NAMES) or type(obj['threshold']) not in (int, float)
                or obj['threshold'] != .5):
            raise ValueError('Single-path calibration schema/threshold differs')
        return cls(obj['weights'], enabled=obj['enabled'], provenance=obj['provenance'])


def fit_reserved(traces, gold, business_to_industry, calibration_businesses, provenance):
    """Frozen features, zero prior/L2=2, industry-held-out probabilities, fixed Bayes threshold."""
    ids = [t['question_id'] for t in traces]
    if (len(ids) != len(set(ids)) or set(ids) != set(gold)
            or {t['business_id'] for t in traces} != set(calibration_businesses)):
        raise ValueError('Calibration requires exactly the reserved traces and labels')
    raw = np.array([score_single_prediction(t['final_record'], gold[t['question_id']])[0] for t in traces])
    indices = [i for i, t in enumerate(traces) if t['final_record']['type'] != 'abstain']
    groups = np.array([business_to_industry[traces[i]['business_id']] for i in indices])
    if len(indices) < 10 or len(set(groups)) < 2:
        raise ValueError('Insufficient answered calibration traces across industries')
    x = np.array([features(traces[i]) for i in indices]); y = (raw[indices] == 1).astype(float)
    prior = np.zeros(len(FEATURE_NAMES)); probabilities = np.zeros(len(indices))
    for group in sorted(set(groups)):
        train, validation = groups != group, groups == group
        weights = _fit_ridge_logistic(x[train], y[train], prior, l2_reg=2.)
        probabilities[validation] = 1/(1+np.exp(-np.clip(x[validation] @ weights, -30, 30)))
    gated = raw.copy()
    for i, p in zip(indices, probabilities):
        if p <= .5:
            gated[i] = 0
    enabled = int(gated.sum()) > int(raw.sum())
    weights = _fit_ridge_logistic(x, y, prior, l2_reg=2.)
    calibrator = SinglePathCalibrator([float(w) for w in weights], enabled=enabled,
        provenance={**provenance, 'trace_count': len(traces), 'source': 'fresh_final_single_path_reserved_calibration'})
    report = dict(questions=len(traces), industries=len(set(groups)), answered=len(indices),
        raw_pa=float(raw.mean()), oof_pa=float(gated.mean()), oof_delta_pa=float((gated-raw).mean()),
        false_abstentions=int(((raw == 1) & (gated == 0)).sum()),
        wrong_to_abstain=int(((raw == -1) & (gated == 0)).sum()), enabled=enabled,
        threshold=.5, threshold_search=False,
        transitions={f'{a}->{b}': int(((raw == a) & (gated == b)).sum()) for a in (1,-1,0) for b in (1,-1,0)},
        limitation='OOF on reserved calibration only; final all-data fit has no independent accuracy estimate.')
    return calibrator, report
