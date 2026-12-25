"""Durable native-call evidence, written before any response validation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time


def _atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def native_generate(llm, prompts, params, *, evidence_path: Path | None = None, **kwargs):
    """Do not turn malformed responses or generation exceptions into successful runs."""
    if evidence_path is None:
        return llm.generate(prompts, sampling_params=params, use_tqdm=False, **kwargs)
    evidence = dict(status='started', validation='not_performed',
                    sampling={k: getattr(params, k) for k in ('n', 'temperature', 'top_p', 'seed', 'max_tokens')},
                    prompts=prompts, requested_sequences=len(prompts) * params.n)
    if evidence_path is not None:
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        # A restarted run must use a new evidence directory, never erase an earlier call.
        with evidence_path.open('x') as stream:
            json.dump(evidence, stream)
            stream.flush()
            os.fsync(stream.fileno())
    started = time.perf_counter()
    try:
        outputs = llm.generate(prompts, sampling_params=params, use_tqdm=False, **kwargs)
    except BaseException as exc:
        if evidence_path is not None:
            evidence.update(status='generation_failed', elapsed_seconds=time.perf_counter() - started,
                            error_type=type(exc).__name__, error=str(exc))
            _atomic_json(evidence_path, evidence)
        raise
    if evidence_path is not None:
        # Snapshot native fields before callers check indices, order, tokens or cardinality.
        evidence.update(status='returned', elapsed_seconds=time.perf_counter() - started)
        try:
            evidence['outputs'] = [dict(prompt=getattr(out, 'prompt', None),
                                      prompt_token_ids=list(getattr(out, 'prompt_token_ids', None) or []),
                                      candidates=[dict(index=getattr(c, 'index', None),
                                                       text=getattr(c, 'text', None),
                                                       token_ids=list(getattr(c, 'token_ids', None) or []),
                                                       finish_reason=getattr(c, 'finish_reason', None),
                                                       stop_reason=getattr(c, 'stop_reason', None))
                                                  for c in getattr(out, 'outputs', [])])
                                      for out in outputs]
        except (AttributeError, TypeError, ValueError) as exc:
            evidence.update(raw_response_repr=repr(outputs), snapshot_error=str(exc))
        _atomic_json(evidence_path, evidence)
    return outputs
