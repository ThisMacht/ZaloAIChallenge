"""Fast sandboxed code extractor, read-only DuckDB execution pool, and answer equivalence checker."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, TimeoutError as FuturesTimeoutError
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import signal
import time
import traceback
from typing import Any
import unicodedata

import duckdb
import numpy as np
import pandas as pd

from datamate.eval_pa import score_single_prediction
import datamate.rt as rt

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```\w*\s*\n(.*?)```", re.DOTALL)


def final_response_text(llm_text: str) -> str | None:
    """Keep final content while refusing incomplete Qwen or Gemma reasoning."""
    cleaned = _THINK_BLOCK_RE.sub("", llm_text)
    if "<think>" in cleaned.lower():
        return None
    # Gemma 4 closes its thought channel with <channel|>; a code fence
    # inside a still-open channel must never become an executable answer.
    cleaned = re.sub(r"<\|channel>thought\s*.*?<channel\|>", "", cleaned, flags=re.DOTALL)
    if "<|channel>thought" in cleaned:
        return None
    return cleaned


def extract_python_code(llm_text: str) -> str | None:
    """Strip completed reasoning and extract the final Python code block."""
    if not llm_text:
        return None
    cleaned = final_response_text(llm_text)
    if cleaned is None:
        return None

    py_blocks = _PY_FENCE_RE.findall(cleaned)
    if py_blocks:
        return py_blocks[-1].strip()
    any_blocks = _ANY_FENCE_RE.findall(cleaned)
    if any_blocks:
        return any_blocks[-1].strip()
    if "RESULT" in cleaned and ("con." in cleaned or "{" in cleaned):
        return cleaned.strip()
    return None


@dataclass
class ExecutionOutcome:
    ok: bool
    record: dict[str, Any] | None
    stdout: str
    error: str | None
    elapsed_ms: float
    code: str
    attempts: list[dict[str, Any]] = field(default_factory=list)


class _ObservedConnection:
    """Track swallowed SQL failures while preserving the connection's query API."""

    def __init__(self,connection,state=None):
        self.connection=connection
        self.state=state if state is not None else {'last_error':None}

    @property
    def last_error(self):return self.state['last_error']

    @last_error.setter
    def last_error(self,value):self.state['last_error']=value

    def cursor(self):return _ObservedConnection(self.connection.cursor(),self.state)

    def __enter__(self):
        self.connection.__enter__()
        return self

    def __exit__(self,*args):return self.connection.__exit__(*args)

    def execute(self,*args,**kwargs):
        try:
            result=self.connection.execute(*args,**kwargs)
        except Exception as exc:
            self.last_error=str(exc)
            raise
        self.last_error=None
        return self if result is self.connection else result

    def sql(self,*args,**kwargs):
        try:
            result=self.connection.sql(*args,**kwargs)
        except Exception as exc:
            self.last_error=str(exc)
            raise
        self.last_error=None
        return result

    def __getattr__(self,name):return getattr(self.connection,name)


def _run_script_in_worker(
    code: str,
    db_path_str: str,
    question_id: str,
    as_of_iso: str,
) -> ExecutionOutcome:
    t0 = time.perf_counter()
    buf = io.StringIO()
    con: duckdb.DuckDBPyConnection | None = None
    try:
        con = duckdb.connect(db_path_str, read_only=True)
        observed_con = _ObservedConnection(con)
        as_of_dt = date.fromisoformat(as_of_iso[:10])

        def _safe_print(*args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("file", buf)
            print(*args, **kwargs)

        env: dict[str, Any] = {
            "__builtins__": __builtins__,
            "print": _safe_print,
            "con": observed_con,
            "pd": pd,
            "np": np,
            "math": math,
            "re": re,
            "unicodedata": unicodedata,
            "date": date,
            "datetime": datetime,
            "timedelta": timedelta,
            "Decimal": Decimal,
            "rt": rt,
            "AS_OF_DATE": as_of_dt,
            "QUESTION_ID": question_id,
        }
        try:
            exec(compile(code, "<datamate_candidate>", "exec"), env, env)  # noqa: S102
        except SystemExit as exc:
            # Generated scripts often use exit() after assigning an early answer.
            # It must never propagate through Future.result() into the controller.
            if exc.code not in (None, 0):
                raise RuntimeError(f"Candidate exited with code {exc.code!r}") from exc

        if env.get('con') is not observed_con:
            raise RuntimeError('The script replaced the provided database connection. Use the prewired con; '
                               'do not call duckdb.connect() or rebind con. A new empty database is not the business data.')
        if "RESULT" not in env:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ExecutionOutcome(
                ok=False,
                record=None,
                stdout=buf.getvalue()[:2000],
                error="Script finished without setting global variable `RESULT = {'type': ..., 'answer': ...}`.",
                elapsed_ms=elapsed,
                code=code,
            )

        raw_res = env["RESULT"]
        if observed_con.last_error:
            raise RuntimeError('The last database query failed, but the script swallowed the error and emitted an answer. '
                               'Investigate or repair the query; this is not proof of unanswerability.\n'+observed_con.last_error)
        if not isinstance(raw_res, dict) or "type" not in raw_res:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ExecutionOutcome(
                ok=False,
                record=None,
                stdout=buf.getvalue()[:2000],
                error=f"`RESULT` must be a dict containing key `'type'`, got {raw_res!r}",
                elapsed_ms=elapsed,
                code=code,
            )

        formatted = rt.format_submission_record(
            question_id=question_id,
            ans_type=str(raw_res["type"]),
            answer=raw_res.get("answer"),
            reason=raw_res.get("reason"),
        )
        # Reject invalid results inside the repair boundary, before logging or batch writes.
        json.dumps(formatted, ensure_ascii=False, allow_nan=False).encode("utf-8")
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ExecutionOutcome(
            ok=True,
            record=formatted,
            stdout=buf.getvalue()[:2000],
            error=None,
            elapsed_ms=elapsed,
            code=code,
        )
    except BaseException:
        elapsed = (time.perf_counter() - t0) * 1000.0
        tb = traceback.format_exc(limit=6)
        return ExecutionOutcome(
            ok=False,
            record=None,
            stdout=buf.getvalue()[:2000],
            error=tb,
            elapsed_ms=elapsed,
            code=code,
        )
    finally:
        if con is not None:
            try:
                con.close()
            except Exception:
                pass


def _init_sandbox_worker() -> None:
    # A worker and any subprocesses launched by generated code share a killable group.
    if os.name == "posix":
        os.setsid()


class PersistentSandboxPool:
    """Persistent process pool for fast (<20ms) isolated read-only DuckDB script execution with hard timeouts."""

    def __init__(self, max_workers: int = 4) -> None:
        self.max_workers = max_workers
        self._ctx = mp.get_context("spawn")
        self._pool = self._new_pool()

    def _new_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=self.max_workers, mp_context=self._ctx, initializer=_init_sandbox_worker
        )

    def _stop_pool(self) -> None:
        # Python 3.11 has no public terminate_workers API. Snapshot process handles
        # before shutdown clears them, then reap every worker before replacing it.
        processes = list((getattr(self._pool, "_processes", None) or {}).values())
        groups: list[int] = []
        for proc in processes:
            try:
                if os.name == "posix" and os.getpgid(proc.pid) == proc.pid:
                    groups.append(proc.pid)
                    os.killpg(proc.pid, signal.SIGTERM)
                elif proc.is_alive():
                    proc.terminate()
            except ProcessLookupError:
                pass
        for proc in processes:
            proc.join(timeout=0.2)
        for gid in groups:
            try:
                os.killpg(gid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for proc in processes:
            if proc.is_alive():
                proc.kill()
            proc.join()
        self._pool.shutdown(wait=True, cancel_futures=True)

    def _reset_pool(self) -> None:
        self._stop_pool()
        self._pool = self._new_pool()

    def execute(
        self,
        code: str | None,
        db_path: str | Path,
        question_id: str,
        as_of_date: str,
        timeout_s: float = 10.0,
    ) -> ExecutionOutcome:
        if not code:
            return ExecutionOutcome(
                ok=False,
                record=None,
                stdout="",
                error="No executable ```python ... ``` code block found in model output.",
                elapsed_ms=0.0,
                code="",
            )
        try:
            fut = self._pool.submit(
                _run_script_in_worker, code, str(Path(db_path).resolve()), question_id, as_of_date
            )
            return fut.result(timeout=timeout_s)
        except FuturesTimeoutError:
            self._reset_pool()
            return ExecutionOutcome(
                ok=False,
                record=None,
                stdout="",
                error=f"Execution timed out after {timeout_s:.1f}s (infinite loop or cartesian join).",
                elapsed_ms=timeout_s * 1000.0,
                code=code,
            )
        except BrokenProcessPool as exc:
            self._reset_pool()
            return ExecutionOutcome(False, None, "", f"Sandbox worker exited: {exc}", 0.0, code)

    def close(self) -> None:
        try:
            self._stop_pool()
        except Exception:
            pass


def answers_equivalent(rec_a: dict[str, Any] | None, rec_b: dict[str, Any] | None) -> bool:
    """Return True iff two formatted candidate records are equivalent under official PA scoring."""
    if rec_a is None or rec_b is None:
        return False
    ta, tb = rec_a.get("type"), rec_b.get("type")
    if ta != tb or ta in (None, "abstain"):
        return False
    if ta == "unanswerable":
        return True
    ref_like = {"id": rec_b["id"], "type": tb, "answer": rec_b.get("answer"), "alias": []}
    sc, _ = score_single_prediction(rec_a, ref_like)
    return sc == 1
