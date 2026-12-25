"""Research-only native-three P3 paths with conservative typed majority voting."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from datetime import date
from decimal import Decimal, InvalidOperation
import re
import time

from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator
from datamate.eval_pa import is_json_number, normalize_eval_string, round_half_up


def _scalar_key(value):
    if isinstance(value, bool):
        return ('boolean', value)
    if is_json_number(value):
        return ('number', Decimal(str(value)))
    if isinstance(value, str):
        return ('string', normalize_eval_string(value))
    return None


def typed_vote_key(record, question_id):
    """No gold aliases or pairwise scorer fallback: equality must be transitive."""
    if (not isinstance(record, dict) or record.get('id') != question_id
            or ('reason' in record and not isinstance(record['reason'], str))):
        return None
    kind, value = record.get('type'), record.get('answer')
    if kind == 'unanswerable':
        return (kind,)
    if kind == 'abstain':
        return None
    if kind == 'percent' and is_json_number(value):
        try:
            return (kind, round_half_up(value, 2))
        except InvalidOperation:
            return None
    if kind == 'date' and isinstance(value, str):
        if not re.fullmatch(r'\d{4}-\d{2}(-\d{2})?', value):
            return None
        try:
            date.fromisoformat(value + '-01' if len(value) == 7 else value)
        except ValueError:
            return None
        return (kind, value)
    if kind in ('number', 'boolean', 'string'):
        key = _scalar_key(value)
        return key if key is not None and key[0] == kind else None
    if kind == 'list' and isinstance(value, list):
        keys = tuple(_scalar_key(cell) for cell in value)
        return (kind, keys) if None not in keys else None
    if kind == 'table' and isinstance(value, dict):
        columns, rows = value.get('columns'), value.get('rows')
        if (not isinstance(columns, list) or not columns or not isinstance(rows, list)
                or any(not isinstance(c, str) for c in columns)):
            return None
        columns = tuple(normalize_eval_string(c) for c in columns)
        if not all(columns) or len(set(columns)) != len(columns):
            return None
        keys = []
        for row in rows:
            if not isinstance(row, list) or len(row) != len(columns):
                return None
            cells = tuple(_scalar_key(cell) for cell in row)
            if None in cells:
                return None
            keys.append(cells)
        # Ordered names avoid merging swapped positional values against unknown gold.
        return (kind, columns, frozenset(Counter(keys).items()))
    return None


def vote_three(candidates, question_id):
    if len(candidates) != 3 or [c['candidate_index'] for c in candidates] != [0, 1, 2]:
        raise ValueError('Voting requires exactly three ordered paths, including failures')
    groups = {}
    for candidate in candidates:
        key = typed_vote_key(candidate.get('record'), question_id) if candidate['execution_ok'] else None
        if key is not None:
            groups.setdefault(key, []).append(candidate['candidate_index'])
    winning = next((indices for indices in groups.values() if len(indices) >= 2), [])
    selected = winning[0] if winning else None
    record = (deepcopy(candidates[selected]['record']) if selected is not None
              else dict(id=question_id, type='abstain'))
    return record, dict(selected_index=selected, quorum=2, denominator=3,
                        groups=list(groups.values()), winning_indices=winning)


def trace_attempts(trace):
    """Count all three paths once; the top-level representative is a duplicate."""
    contract = getattr(trace, 'task_contract', None) or {}
    candidates = contract.get('self_consistency_v1', {}).get('candidates')
    if candidates is None:
        return [attempt for role in ('sql', 'pandas', 'auditor', 'planning')
                for attempt in getattr(trace, role + '_attempts')]
    records = candidates
    return [attempt for record in records for role in ('sql', 'pandas', 'auditor', 'planning')
            for attempt in record[role + '_attempts']]


class _PathBackend:
    def __init__(self, backend, state, index):
        self.backend, self.state, self.index = backend, state, index
        self.initial = True

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def generate_batch(self, conversations, *, role, max_tokens):
        if self.initial:
            self.initial = False
            signature = (conversations, role, max_tokens)
            if self.index == 0:
                self.state['signature'] = deepcopy(signature)
                self.state['outputs'] = self.backend.generate_candidates_batch(
                    conversations, role=role, max_tokens=max_tokens)
                self.state['metadata'] = deepcopy(self.backend.last_candidate_metadata)
            elif signature != self.state['signature']:
                raise ValueError('P3 initial prompts/order/budget differ across paths')
            self.last_generation_metadata = deepcopy(self.state['metadata'][self.index])
            return list(self.state['outputs'][self.index])
        outputs = self.backend.generate_batch(conversations, role=role, max_tokens=max_tokens)
        self.last_generation_metadata = deepcopy(self.backend.last_generation_metadata)
        return outputs


class SelfConsistencyOrchestrator(GuardedValuesTimeOfDayOrchestrator):
    """One shared sandbox pool; each complete business path retains P3 repair caps."""

    def solve_business_questions(self, compiled_biz, rulebook_text, calendar, questions):
        if not questions:
            return []
        backend = self.backend
        seed, temperature = backend.cfg.seed, backend.cfg.temperature
        if (type(seed) is not int or seed not in (0, 1009) or temperature != 0.3
                or backend.cfg.enable_thinking or self.max_gen_tokens != 640
                or not self.enable_self_repair or self.calibrator is not None
                or self.max_semantic_repairs_per_business != 16):
            raise ValueError('k3 requires frozen P3 settings, parent seed 0/1009 and temperature .3')
        started, state, paths = time.perf_counter(), {}, []
        try:
            for index in range(3):
                backend.cfg.seed = seed + index
                self.backend = _PathBackend(backend, state, index)
                paths.append(deepcopy(super().solve_business_questions(
                    compiled_biz, rulebook_text, calendar, questions)))
        finally:
            self.backend = backend
            backend.cfg.seed, backend.cfg.temperature = seed, temperature
        expected = [q['id'] for q in questions]
        if any([t.question_id for t in path] != expected for path in paths):
            raise ValueError('P3 paths returned different question IDs/order')
        traces = []
        for offset, question in enumerate(questions):
            candidates = [dict(candidate_index=index, execution_ok=t.sql_error is None,
                               record=t.final_record) for index, t in enumerate(path[offset] for path in paths)]
            record, vote = vote_three(candidates, question['id'])
            representative = vote['selected_index'] if vote['selected_index'] is not None else 0
            trace = deepcopy(paths[representative][offset])
            trace.final_record = record
            trace.confidence = 0.0
            trace.consensus_status = 'k3_typed_quorum' if vote['winning_indices'] else 'k3_no_quorum'
            trace.task_contract = dict(trace.task_contract or {})
            trace.task_contract['self_consistency_v1'] = dict(
                **vote, parent_seed=seed, temperature=temperature,
                candidates=[asdict(path[offset]) for path in paths],
                diagnostic_path0_fallback=(record if vote['winning_indices'] else paths[0][offset].final_record),
                diagnostic_is_gate=False)
            traces.append(trace)
        elapsed = (time.perf_counter() - started) * 1000 / len(traces)
        for trace in traces:
            trace.elapsed_ms = elapsed
        return traces
