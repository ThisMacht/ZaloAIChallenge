"""Bounded, cross-business example retrieval; examples never supply target answers."""

from __future__ import annotations

from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re

from datamate.agent.question_categories import categorize, normalize
from datamate.agent.context import prepare_chat_prompts
from datamate.agent.graph_path import GuardedValuesTimeOfDayOrchestrator


def similarity(left: str, right: str) -> float:
    a, b = (set(re.findall(r'\w+', normalize(text))) for text in (left, right))
    return len(a & b) / len(a | b) if a or b else 1.0


def near_duplicate(left: str, right: str) -> bool:
    return (similarity(left, right) >= .8
            or SequenceMatcher(None, normalize(left), normalize(right), autojunk=False).ratio() >= .85)


def load_bank(path: str | Path, expected_sha256: str) -> dict:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('Example bank checksum differs')
    bank = json.loads(raw)
    if (set(bank) != {'schema', 'rulebook_sha256', 'provenance', 'examples'}
            or bank['schema'] != 'p6_bounded_examples_v1' or len(bank['examples']) > 610):
        raise ValueError('Unsupported example bank')
    allowed = {'example_id', 'source_question_id', 'source_business_id', 'question',
               'as_of_date', 'category', 'source_schema', 'code'}
    ids = set()
    for e in bank['examples']:
        if (set(e) != allowed or e['example_id'] in ids or not e['source_schema']
                or not e['code'] or len(e['code']) > 3000
                or e['category'] != categorize(e['question'])
                or any('<|' in e[k] or '```' in e[k] for k in ('question', 'code'))):
            raise ValueError('Invalid, duplicated or unsafe example')
        ids.add(e['example_id'])
    return bank


def retrieve_examples(bank: dict, question: dict, rulebook_text: str) -> list[dict]:
    if hashlib.sha256(rulebook_text.encode()).hexdigest() != bank['rulebook_sha256']:
        return []
    eligible = [e for e in bank['examples']
                if e['source_business_id'] != question['business_id']
                and e['source_question_id'] != question['id']
                and e['category'] == categorize(question['question'])
                and not near_duplicate(e['question'], question['question'])
                and similarity(e['question'], question['question']) >= .15]
    eligible.sort(key=lambda e: (-similarity(e['question'], question['question']), e['example_id']))
    return eligible[:2]


def render_examples(examples: list[dict]) -> str:
    if not examples:
        return ''
    payload = [{k: e[k] for k in ('question', 'as_of_date', 'source_schema', 'code')} for e in examples]
    return ('\n\n## Worked examples from other businesses (illustrations only)\n'
            'These examples use their OWN schema and dates. They contain no answer to the current question. '
            'The current RULEBOOK, question and current business schema take precedence. '
            'Do not copy their table/column names, dates, values or eligibility filters without '
            'checking the current data and rules. Generate code for the CURRENT question.\n'
            + json.dumps(payload, ensure_ascii=False))


class GuardedExamplesOrchestrator(GuardedValuesTimeOfDayOrchestrator):
    """P3 k1 with opt-in examples; existing repair/vote policies are unchanged."""

    def __init__(self, *args, example_bank: str | Path, example_bank_sha256: str, **kwargs):
        self.example_bank = load_bank(example_bank, example_bank_sha256)
        self.example_bank_sha256 = example_bank_sha256
        super().__init__(*args, **kwargs)

    def solve_business_questions(self, compiled_biz, rulebook_text, calendar, questions):
        self._example_rulebook = rulebook_text
        self._example_evidence = {}
        traces = super().solve_business_questions(compiled_biz, rulebook_text, calendar, questions)
        for trace in traces:
            trace.task_contract = {**(trace.task_contract or {}),
                                   'examples_v1': self._example_evidence[trace.question_id]}
        return traces

    def select_examples(self, compiled_biz, question):
        return retrieve_examples(self.example_bank, question, self._example_rulebook)

    def augment_question_prompt(self, compiled_biz, question, prompt):
        base = super().augment_question_prompt(compiled_biz, question, prompt)
        selected = self.select_examples(compiled_biz, question)
        retrieved = len(selected)
        while selected:
            candidate = base + render_examples(selected)
            accepted, _ = prepare_chat_prompts(self.backend.tokenizer, [[
                {'role': 'system', 'content': self.build_prefix(compiled_biz, self._example_rulebook)},
                {'role': 'user', 'content': candidate}]],
                input_budget=self.backend.cfg.max_model_len - self.max_gen_tokens,
                enable_thinking=self.backend.cfg.enable_thinking)
            if accepted:
                break
            selected.pop()
        self._example_evidence[question['id']] = dict(
            bank_sha256=self.example_bank_sha256, retrieved=retrieved,
            dropped_for_context=retrieved-len(selected),
            example_ids=[e['example_id'] for e in selected],
            source_businesses=[e['source_business_id'] for e in selected],
            source_questions=[e['source_question_id'] for e in selected])
        return base + render_examples(selected)


# ---------------------------------------------------------------------------
# P6 v2: rule-row applicability plus schema/answer-shape compatibility.
# Research only; opt-in through the *_examples_v2 controller.

_RULE_HEADERS = {'Luật', 'Cách nói', 'Cách ghi', 'type', 'Từ'}


def rule_rows(rulebook_text: str) -> dict[str, str]:
    """Map '<section>|<rule name>' to a digest of that table row's normalized text."""
    rows, section = {}, ''
    for line in rulebook_text.splitlines():
        if line.startswith('## '):
            section = line[3:].split('.', 1)[0].strip()
        elif line.startswith('### '):
            section = section.split('/', 1)[0] + '/' + line[4:].strip()
        elif line.startswith('| ') and not line.startswith('|---'):
            name = line.split('|')[1].replace('*', '').strip()
            if name and name not in _RULE_HEADERS:
                rows[section + '|' + name] = hashlib.sha256(' '.join(line.split()).encode()).hexdigest()
    return rows


# The export omits the private rule-row catalog. Use the full comparison fallback.
CATEGORY_RULES: dict[str, list[str]] = {}


def rules_applicable(category: str, source: dict[str, str], target: dict[str, str]) -> bool:
    deps = CATEGORY_RULES.get(category)
    if deps is None:
        return source == target
    return all(k in source and source[k] == target.get(k) for k in deps)


_SHAPE_NOUN = r'(?:khách|khach|mặt hàng|mat hang|món|mon|sản phẩm|san pham|sp|hàng|hang)'


def answer_shape(text: str) -> tuple[int, bool]:
    """(requested list size, asks for a count of entities) from the question wording only."""
    s = normalize(text)
    m = re.search(r'top\s*(\d+)|(\d+)\s*' + normalize(_SHAPE_NOUN), s)
    size = int(m.group(1) or m.group(2)) if m else 1
    counts = bool(re.search(r'(bao nhieu|bnhiu|bn|nhieu|may|dem)\s*' + normalize(_SHAPE_NOUN) + r'\b', s))
    return size, counts


def unsafe_conversion(code: str) -> bool:
    """Uses a unit-conversion table without matching the sold unit to the conversion unit."""
    return (bool(re.search(r'quy_doi|danh_muc', code))
            and not re.search(r'"(?:Đơn vị quy đổi|ĐV nhập)"\s*=|=\s*(?:\w+\.)?"(?:Đơn vị quy đổi|ĐV nhập)"', code))


def retrieve_examples_v2(bank: dict, question: dict, target_rules: dict[str, str],
                         source_rules: dict[str, str], target_has_continuation: bool) -> list[dict]:
    category, shape = categorize(question['question']), answer_shape(question['question'])
    eligible = [e for e in bank['examples']
                if e['source_business_id'] != question['business_id']
                and e['source_question_id'] != question['id']
                and e['category'] == category
                and not near_duplicate(e['question'], question['question'])
                and similarity(e['question'], question['question']) >= .15
                and rules_applicable(e['category'], source_rules, target_rules)
                and answer_shape(e['question']) == shape
                and (not target_has_continuation or '__ffill' in e['code'])
                and not unsafe_conversion(e['code'])]
    eligible.sort(key=lambda e: (-similarity(e['question'], question['question']), e['example_id']))
    return eligible[:2]


def has_continuation(compiled_biz) -> bool:
    return any(c.endswith('__ffill') for t in compiled_biz.tables for c in t.shadow_columns)


class GuardedExamplesV2Orchestrator(GuardedExamplesOrchestrator):
    """v1 retrieval plus rule-row applicability and schema/answer-shape compatibility."""

    def __init__(self, *args, example_source_rulebook: str | Path, example_source_rulebook_sha256: str, **kwargs):
        raw = Path(example_source_rulebook).read_bytes()
        if hashlib.sha256(raw).hexdigest() != example_source_rulebook_sha256:
            raise ValueError('Example source rulebook checksum differs')
        super().__init__(*args, **kwargs)
        if example_source_rulebook_sha256 != self.example_bank['rulebook_sha256']:
            raise ValueError('Example source rulebook is not the bank rulebook')
        self._source_rules = rule_rows(raw.decode())

    def select_examples(self, compiled_biz, question):
        return retrieve_examples_v2(self.example_bank, question, rule_rows(self._example_rulebook),
                                    self._source_rules, has_continuation(compiled_biz))
