#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "playwright",
#     "python-dotenv",
# ]
# ///
"""Run Python code and notebooks in a Molab marimo session.

The runner deliberately treats Molab as a browser-controlled remote runtime.
It reports a successful run only when it observes a completed execution and no
visible runtime error. GPU attachment is a resource-selection step; callers
can request the built-in forward/backward preflight with --verify-gpu when they
need proof that the remote Torch/CUDA stack can execute on the selected GPU.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
from datetime import datetime, timezone
import hashlib
import io
import inspect
import json
import logging
import os
import re
import shlex
import sys
import textwrap
import time
import tokenize
import urllib.parse
import urllib.request
import uuid
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

try:
    import fcntl
except ImportError:  # pragma: no cover - Molab runs on Linux
    fcntl = None  # type: ignore[assignment]

from playwright.async_api import (
    BrowserContext,
    Error as PlaywrightError,
    Frame,
    Page,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)


logger = logging.getLogger("molab_runner")

RUNNER_ROOT = Path.home() / ".local" / "share" / "molab-runner"
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE_DIR = RUNNER_ROOT / "state" / "browser-profile"
DEFAULT_RUN_DIR = WORKSPACE_ROOT / "outputs" / "molab_runs"
DEFAULT_SCREENSHOT_DIR = WORKSPACE_ROOT / "outputs" / "molab_screenshots"

DEFAULT_REMOTE_MAX_BYTES = 10 * 1024 * 1024
DEFAULT_MAX_CODE_CHARS = 2_000_000
GPU_PREFLIGHT_MARKER = "__MOLAB_GPU_PREFLIGHT_OK__"
EXECUTION_MARKER = "__MOLAB_EXECUTION_OK__"
ARTIFACT_MARKER = "__MOLAB_ARTIFACT__"
GPU_ALIASES = {
    "blackwell": "RTX Pro 6000",
    "rtx pro 6000": "RTX Pro 6000",
}
UI_ACTION_TEXT = re.compile(
    r"(?m)^[ \t]*(?:Inline AI Fix|Launch debugger|Get help|Copy|Clear)[ \t]*(?:\r?\n|$)",
    re.IGNORECASE,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class MolabConfig:
    """Configuration for a Molab run."""

    profile_dir: str = str(DEFAULT_PROFILE_DIR)
    # Kept for compatibility with callers that constructed MolabConfig before
    # authentication moved to the persistent Chromium profile.
    auth_state: str = str(RUNNER_ROOT / "state" / "molab_auth.json")
    executable_path: str = "/usr/bin/chromium"
    headless: bool = True
    gpu: str = "blackwell"
    timeout: int = 120
    screenshot_path: str | None = None
    capture_screenshot: bool = True
    base_url: str = "https://molab.marimo.io"
    verbose: bool = False
    verify_gpu: bool = False
    navigation_timeout_ms: int = 60_000
    compute_timeout_ms: int = 45_000
    iframe_timeout_ms: int = 60_000
    poll_interval_ms: int = 500
    settle_ms: int = 800
    remote_max_bytes: int = DEFAULT_REMOTE_MAX_BYTES
    max_code_chars: int = DEFAULT_MAX_CODE_CHARS
    # An observer deadline must not kill a valuable cloud job by default.
    cancel_on_timeout: bool = False
    run_dir: str | None = None
    run_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    store_source_snapshot: bool = False
    capture_environment: bool = False
    reconnects_run_id: str | None = None
    reconnect_marker: str | None = None
    expected_execution_source_sha256: str | None = None
    preserve_existing_session: bool = False
    dataset_files: list["LocalDataset"] = field(default_factory=list)
    dataset_upload_timeout: int = 300
    append_code_cell: bool = False
    add_connection: bool = False
    connection_timeout: int = 900
    secret_env_file: str | None = None
    secret_key: str = "HF_TOKEN"
    observation_ready_timeout: int = 20


@dataclass(frozen=True)
class LocalDataset:
    """A local file staged through Molab's persistent Files browser."""

    path: Path
    name: str
    size_bytes: int
    sha256: str

    def manifest_entry(self) -> dict[str, Any]:
        """Return safe metadata without exposing the local source path."""

        return {
            "name": self.name,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "remote_path": self.name,
        }


def prepare_dataset_files(paths: list[str] | tuple[str, ...]) -> list[LocalDataset]:
    """Validate and fingerprint local files for direct upload into Molab."""

    prepared: list[LocalDataset] = []
    names: dict[str, Path] = {}
    for raw_path in paths:
        try:
            path = Path(raw_path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"Dataset path is unavailable: {raw_path}") from exc
        if path.is_dir():
            raise ValueError(
                f"Dataset path is a directory: {path}. Pass individual files with "
                "--dataset; directory upload is not supported by Molab's file picker."
            )
        if not path.is_file():
            raise ValueError(f"Dataset path is not a regular file: {path}")
        name = path.name
        folded_name = name.casefold()
        if folded_name in names:
            raise ValueError(
                "Dataset files must have unique names in the Molab notebook root: "
                f"{names[folded_name].name!r} and {name!r}."
            )
        names[folded_name] = path
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as dataset_file:
            for chunk in iter(lambda: dataset_file.read(1024 * 1024), b""):
                digest.update(chunk)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError(f"Dataset changed while it was being prepared: {name}")
        prepared.append(
            LocalDataset(
                path=path,
                name=name,
                size_bytes=after.st_size,
                sha256=digest.hexdigest(),
            )
        )
    return prepared


@dataclass
class ExecutionResult:
    """Structured execution result returned by the CLI and Python API."""

    success: bool
    status: str
    stdout: str
    output: str
    error: str | None
    elapsed_time: str | None
    screenshot_path: str | None
    session_url: str | None
    gpu_info: str | None
    timed_out: bool = False
    execution_started: bool = False
    execution_verified: bool | None = None
    gpu_verified: bool | None = None
    warnings: list[str] = field(default_factory=list)
    run_id: str | None = None
    source_sha256: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    events_path: str | None = None
    manifest_path: str | None = None
    status_path: str | None = None
    run_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    source_snapshot_path: str | None = None
    source_url: str | None = None
    stale_cells_remaining: int | None = None
    reconnects_run_id: str | None = None
    reconnect_execution_marker: str | None = None
    observed_execution_source_sha256: str | None = None
    injected_source_sha256: str | None = None
    dataset_uploads: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def print_summary(self) -> None:
        print("\n" + "=" * 60)
        status_symbol = "✓" if self.success else "✗"
        print(f"[{status_symbol}] Status: {self.status.upper()}")
        if self.gpu_info:
            print(f"Compute: {self.gpu_info}")
        if self.gpu_verified is not None:
            print(f"GPU preflight: {'passed' if self.gpu_verified else 'failed'}")
        if self.elapsed_time:
            print(f"Execution Time: {self.elapsed_time}")
        if self.session_url:
            print(f"Session URL: {self.session_url}")
        if self.run_id:
            print(f"Run ID: {self.run_id}")
        if self.reconnects_run_id:
            print(f"Reconnected from run: {self.reconnects_run_id}")
        if self.source_snapshot_path:
            print(f"Source snapshot: {self.source_snapshot_path}")
        if self.events_path:
            print(f"Events: {self.events_path}")
        if self.manifest_path:
            print(f"Manifest: {self.manifest_path}")
        if self.status_path:
            print(f"Status: {self.status_path}")
        if self.dataset_uploads:
            names = ", ".join(item["name"] for item in self.dataset_uploads)
            print(f"Datasets uploaded: {names}")
        if self.screenshot_path:
            print(f"Screenshot: {self.screenshot_path}")
        if self.stdout:
            print("\n--- Console Output ---")
            print(self.stdout.strip())
        if self.output:
            print("\n--- Cell Output ---")
            print(self.output.strip())
        if self.error:
            print("\n--- Error ---")
            print(self.error.strip())
        if self.warnings:
            print("\n--- Warnings ---")
            for warning in self.warnings:
                print(f"- {warning}")
        print("=" * 60 + "\n")


@dataclass(frozen=True)
class ExecutionWait:
    """Observation returned by the DOM execution poller."""

    completed: bool
    timed_out: bool
    execution_started: bool
    observed_change: bool
    terminal_snapshot: _DOMSnapshot | None = None
    terminal_source_sha256: str | None = None


@dataclass(frozen=True)
class ReconnectTarget:
    """Saved Molab session details needed to observe a prior run again."""

    session_url: str
    execution_marker: str | None
    execution_source_sha256: str | None = None


@dataclass(frozen=True)
class _DOMSnapshot:
    running_count: int
    console: str
    output: str
    error: str
    elapsed: str
    stale_count: int = 0
    source_sha256: str | None = None


def compact_stream_event(event: dict[str, Any]) -> dict[str, Any]:
    """Bound terminal output, keeping the complete redacted evidence on disk.

    API callbacks and JSONL files remain lossless. Only CLI stdout is compact;
    cumulative DOM text and giant embedded subprocess commands must not crowd
    out later progress/terminal evidence in an agent's output budget.
    """
    def bounded(value: Any) -> Any:
        if isinstance(value, str) and len(value) > 4000:
            return {"tail": value[-4000:], "chars": len(value),
                    "sha256": hashlib.sha256(value.encode()).hexdigest(),
                    "truncated": True}
        if isinstance(value, dict):
            return {k: bounded(v) for k, v in value.items() if k not in {
                "full_text", "stdout", "output", "value", "console", "raw_output"}}
        if isinstance(value, list):
            if len(value) > 20:
                return {"items": [bounded(x) for x in value[:20]], "count": len(value), "truncated": True}
            return [bounded(x) for x in value]
        return value

    result = bounded(event)
    result["stream_format"] = "compact_v1"
    if isinstance(event.get("full_text"), str):
        result["full_text_chars"] = len(event["full_text"])
        # DOM stdout/stderr blocks can insert new progress before a long old
        # package log. A tail alone can then hide every new native phase.
        # These are saved rows, never independent process/terminal evidence.
        if event.get("event") == "log":
            phases = phase_summaries(event["full_text"])
            if phases:
                result["saved_phase_summaries"] = dict(list(phases.items())[-20:])
                result["saved_phase_type_count"] = len(phases)
                result["saved_phase_scope"] = "saved_rows_not_process_liveness_or_completion_proof"
    return result


def classify_observation(snapshot: _DOMSnapshot, marker: str | None,
                         connection_state: str) -> str:
    """A saved stale view is not proof of a stopped process or a live kernel."""
    if connection_state in {"connecting", "disconnected", "unavailable", "unknown", "read_only_preview"}:
        return "connection_unverified"
    if snapshot.error:
        return "visible_error"
    marker_seen = marker and (_has_exact_execution_marker(snapshot.console, marker)
                              or _has_exact_execution_marker(snapshot.output, marker))
    if snapshot.running_count:
        return "running_reported"
    if marker_seen and snapshot.stale_count == 0:
        return "terminal_evidence_seen"
    if snapshot.stale_count:
        return "stale_view_not_process_status"
    return "idle_without_terminal_evidence"


def phase_summaries(console: str) -> dict[str, dict[str, Any]]:
    """Last saved row per phase, not a claim of merged-stream chronology."""
    keys = {"arm", "view", "seed", "epoch", "queries", "total_queries", "remaining_updates",
            "elapsed_seconds", "seconds", "loss", "encoded", "total", "batch", "batches",
            "items", "total_items", "catalog_items", "optimizer_updates", "remaining_epoch_updates"}
    phases = {}
    for line in console.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("phase"), str) and len(row["phase"]) <= 100:
            phases[row["phase"]] = {k: v for k, v in row.items() if k in keys
                                   and type(v) in (str, int, float, bool) and len(str(v)) <= 100}
    return phases


class ProfileLock:
    """Prevent two Chromium instances from sharing one authenticated profile."""

    def __init__(self, profile_dir: str):
        digest = hashlib.sha256(
            os.path.abspath(os.path.expanduser(profile_dir)).encode("utf-8")
        ).hexdigest()[:20]
        self.path = RUNNER_ROOT / "state" / "locks" / f"molab_runner_{digest}.lock"
        self._fd: int | None = None

    def acquire(self) -> None:
        if fcntl is None:
            logger.warning("Profile locking is unavailable on this platform.")
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(self._fd)
            self._fd = None
            raise RuntimeError(
                "Another Molab runner is already using this Chromium profile. "
                "Use one --status-run per owned run in a single observer, or wait "
                "for the current observer to exit. Do not copy a live profile."
            ) from exc

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            if fcntl is not None:
                with suppress(OSError):
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            with suppress(OSError):
                os.close(self._fd)
            self._fd = None


def _chromium_process_uses_profile(profile_dir: str) -> bool:
    """Return whether an existing Chromium process references profile_dir."""

    proc_root = Path("/proc")
    normalized = os.path.realpath(os.path.expanduser(profile_dir))
    if not proc_root.exists():
        return False
    for cmdline_path in proc_root.glob("[0-9]*/cmdline"):
        try:
            parts = cmdline_path.read_bytes().split(b"\0")
        except (OSError, ValueError):
            continue
        text_parts = [part.decode("utf-8", "ignore") for part in parts if part]
        if not text_parts:
            continue
        executable = text_parts[0].lower()
        if "chrom" not in executable and not any(
            "chrom" in part.lower() for part in text_parts[:3]
        ):
            continue
        if any(normalized in os.path.realpath(part) for part in text_parts):
            return True
    return False


def clean_stale_singleton_locks(profile_dir: str) -> None:
    """Remove stale Chromium singleton links only when the profile is idle."""

    profile_path = Path(profile_dir).expanduser()
    if not profile_path.exists():
        return
    if _chromium_process_uses_profile(str(profile_path)):
        logger.warning(
            "A Chromium process is using the profile; preserving singleton locks."
        )
        return
    for filename in ("SingletonLock", "SingletonCookie", "SingletonSocket"):
        lock_path = profile_path / filename
        if not (lock_path.exists() or lock_path.is_symlink()):
            continue
        try:
            lock_path.unlink(missing_ok=True)
            logger.debug("Removed stale Chromium lock: %s", lock_path)
        except OSError as exc:
            logger.warning("Could not remove %s: %s", lock_path, exc)


def convert_github_url_to_raw(url: str) -> str:
    """Convert a GitHub blob URL to its raw file URL."""

    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        return url
    if parsed.hostname not in {"github.com", "www.github.com"}:
        return url
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 5 or parts[2] != "blob":
        return url
    owner, repo, _blob, branch = parts[:4]
    path = "/".join(parts[4:])
    raw_path = f"/{owner}/{repo}/{branch}/{path}"
    return urllib.parse.urlunsplit(
        ("https", "raw.githubusercontent.com", raw_path, parsed.query, "")
    )


def convert_github_url_to_molab_preview(
    url: str,
    base_url: str = "https://molab.marimo.io",
) -> str | None:
    """Map a GitHub blob URL to Molab's repository-aware preview route."""

    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.hostname not in {"github.com", "www.github.com"}:
        return None
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 5 or parts[2] != "blob":
        return None
    # Keep the original encoded path. Molab resolves the GitHub source itself,
    # so the query and fragment from GitHub's web UI are not needed here.
    path = "/".join(parts)
    return f"{base_url.rstrip('/')}/github/{path}"


def _is_molab_github_preview(url: str | None) -> bool:
    if not url:
        return False
    parsed = urllib.parse.urlsplit(url)
    return (
        parsed.hostname in {"molab.marimo.io", "www.molab.marimo.io"}
        and parsed.path.startswith("/github/")
    )


def validate_session_url(url: str) -> str:
    """Validate an explicit Molab notebook target without accepting tokens."""

    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname not in {"molab.marimo.io", "www.molab.marimo.io"}
        or parsed.username is not None or parsed.password is not None
        or parsed.netloc not in {"molab.marimo.io", "www.molab.marimo.io"}
        or not re.fullmatch(r"/notebooks/nb_[A-Za-z0-9_-]+/?", parsed.path)
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "--session-url must be a clean https://molab.marimo.io/notebooks/... "
            "URL without query strings or fragments."
        )
    return url


def fetch_remote_code(
    url: str,
    *,
    max_bytes: int = DEFAULT_REMOTE_MAX_BYTES,
    timeout_seconds: int = 30,
) -> str:
    """Fetch a bounded UTF-8 source file from an HTTP(S) URL."""

    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Remote input must use an http:// or https:// URL.")
    raw_url = convert_github_url_to_raw(url)
    logger.info("Fetching remote source from %s", raw_url)
    request = urllib.request.Request(
        raw_url,
        headers={"User-Agent": "molab-runner/1.1 (Linux; x86_64)"},
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        content_length = response.headers.get("Content-Length")
        try:
            declared_size = int(content_length) if content_length else None
        except ValueError:
            declared_size = None
        if declared_size is not None and declared_size > max_bytes:
            raise ValueError(
                f"Remote source is larger than the {max_bytes:,}-byte limit."
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = response.read(min(64 * 1024, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"Remote source is larger than the {max_bytes:,}-byte limit."
                )
            chunks.append(chunk)
    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Remote source is not valid UTF-8 text.") from exc


def _shell_magic_statement(command: str, indent: str = "") -> list[str]:
    return [
        f"{indent}import subprocess as _molab_subprocess",
        f"{indent}_molab_subprocess.run({command!r}, shell=True, check=True)",
    ]


def _string_line_numbers(source: str) -> set[int]:
    """Find source lines occupied by Python string tokens.

    Jupyter magic syntax is line-oriented. Masking candidate magic lines before
    tokenizing preserves triple-quoted string boundaries while preventing the
    invalid shell syntax from stopping tokenization.
    """

    lines = source.splitlines(keepends=True)
    masked: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            newline = "\n" if line.endswith("\n") else ""
            masked.append(" " * (len(line) - len(newline)) + newline)
        else:
            masked.append(line)
    string_lines: set[int] = set()
    try:
        tokens = tokenize.generate_tokens(io.StringIO("".join(masked)).readline)
        for token in tokens:
            if token.type == tokenize.STRING:
                string_lines.update(range(token.start[0], token.end[0] + 1))
    except (tokenize.TokenError, IndentationError):
        return string_lines
    return string_lines


def transform_ipython_cell(source: str, cell_number: int = 1) -> str:
    """Make common Jupyter magics executable in the remote Python cell.

    Shell commands and pip magics are translated to subprocess calls. Display
    and timing magics are removed while preserving their Python expression.
    Unknown magics fail during input resolution so they cannot silently change
    notebook behavior.
    """

    lines = source.splitlines()
    if not lines:
        return ""
    string_lines = _string_line_numbers(source)

    first = lines[0].lstrip()
    if first.startswith("%%") and 1 not in string_lines:
        directive = first[2:].split(None, 1)[0].lower()
        body = "\n".join(lines[1:])
        if directive in {"bash", "sh", "shell"}:
            return "\n".join(
                [
                    "import subprocess as _molab_subprocess",
                    (
                        "_molab_subprocess.run("
                        f"{body!r}, shell=True, check=True, executable='/bin/bash')"
                    ),
                ]
            )
        if directive in {"capture", "time", "timeit", "python"}:
            lines = lines[1:]
        else:
            raise ValueError(
                f"Unsupported Jupyter cell magic %%{directive} in code cell "
                f"{cell_number}; convert it to Python first."
            )

    transformed: list[str] = []
    removable_magics = {
        "autoreload",
        "autocall",
        "automagic",
        "config",
        "history",
        "load_ext",
        "logstart",
        "logstate",
        "logstop",
        "matplotlib",
        "pylab",
        "precision",
        "reset",
        "timeit",
        "unload_ext",
        "who",
        "whos",
        "xmode",
    }

    for line_number, line in enumerate(lines, start=1):
        if line_number in string_lines:
            transformed.append(line)
            continue
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if stripped.startswith("!"):
            transformed.extend(_shell_magic_statement(stripped[1:], indent))
            continue
        if not stripped.startswith("%"):
            transformed.append(line)
            continue

        magic_text = stripped[1:].strip()
        magic_parts = magic_text.split(None, 1)
        name = magic_parts[0] if magic_parts else ""
        arguments = magic_parts[1] if len(magic_parts) > 1 else ""
        name = name.lower()
        arguments = arguments.strip()
        if name == "time":
            if arguments:
                transformed.append(indent + arguments)
            else:
                transformed.append(indent + f"# Removed empty %{name} magic")
        elif name == "timeit":
            transformed.append(indent + f"# Removed IPython magic: %{magic_text}")
        elif name == "pip":
            pip_args = shlex.split(arguments)
            transformed.extend(
                [
                    indent + "import subprocess as _molab_subprocess, sys as _molab_sys",
                    indent
                    + (
                        "_molab_subprocess.run("
                        f"[_molab_sys.executable, '-m', 'pip', *{pip_args!r}], "
                        "check=True)"
                    ),
                ]
            )
        elif name == "conda":
            conda_args = shlex.split(arguments)
            transformed.extend(
                [
                    indent + "import subprocess as _molab_subprocess",
                    indent
                    + f"_molab_subprocess.run(['conda', *{conda_args!r}], check=True)",
                ]
            )
        elif name in removable_magics:
            transformed.append(indent + f"# Removed IPython magic: %{magic_text}")
        else:
            raise ValueError(
                f"Unsupported Jupyter line magic %{name} in code cell "
                f"{cell_number}; convert it to Python first."
            )
    return "\n".join(transformed)


def extract_ipynb_cells(content: str) -> str:
    """Extract code cells from a Jupyter notebook and translate common magics."""

    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        logger.debug("Input is not valid notebook JSON; treating it as Python.")
        return content
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
        return content

    chunks: list[str] = []
    for index, cell in enumerate(data["cells"], start=1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        if isinstance(source, list):
            source_text = "".join(str(part) for part in source)
        elif isinstance(source, str):
            source_text = source
        else:
            raise ValueError(f"Notebook code cell {index} has an invalid source.")
        transformed = transform_ipython_cell(source_text, index)
        if transformed.strip():
            chunks.append(f"# --- Jupyter code cell {index} ---\n{transformed}")
    return "\n\n".join(chunks)


def _is_app_cell_decorator(decorator: ast.expr) -> bool:
    if isinstance(decorator, ast.Attribute):
        return decorator.attr == "cell"
    if isinstance(decorator, ast.Name):
        return decorator.id == "cell"
    if isinstance(decorator, ast.Call):
        return _is_app_cell_decorator(decorator.func)
    return False


def extract_marimo_notebook_cells(content: str) -> str:
    """Flatten top-level marimo app cells into executable Python source."""

    if "marimo.App" not in content or "@app.cell" not in content:
        return content
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError) as exc:
        logger.warning("Could not parse marimo source: %s", exc)
        return content

    source_lines = content.splitlines()
    cell_chunks: list[str] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any(_is_app_cell_decorator(dec) for dec in node.decorator_list):
            continue
        statements = list(node.body)
        if statements and isinstance(statements[-1], ast.Return):
            statements.pop()
        if not statements:
            continue
        first_line = statements[0].lineno
        last_line = statements[-1].end_lineno or first_line
        raw_lines = source_lines[first_line - 1 : last_line]
        body = textwrap.dedent("\n".join(raw_lines))
        cell_chunks.append(
            f"# --- marimo code cell {len(cell_chunks) + 1} ---\n"
            + transform_ipython_cell(body, len(cell_chunks) + 1)
        )

    if not cell_chunks:
        return content
    prefix: list[str] = []
    if "import marimo as mo" in content:
        prefix.append("import marimo as mo")
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            segment = ast.get_source_segment(content, node)
            if segment and segment not in prefix:
                prefix.append(segment)
    return "\n\n".join(prefix + cell_chunks)


def _ensure_code_size(code: str, max_code_chars: int) -> str:
    if len(code) > max_code_chars:
        raise ValueError(
            f"Input source is {len(code):,} characters; the limit is "
            f"{max_code_chars:,}."
        )
    return code


def _ensure_executable_code(code: str, source_label: str) -> str:
    if not code.strip():
        raise ValueError(f"{source_label} contains no executable Python code.")
    return code


def _insert_prelude_after_future_imports(code: str, prelude: str) -> str:
    """Insert runner code after a module docstring and future imports."""

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return prelude + "\n\n" + code

    insertion_line = 0
    for node in tree.body:
        if (
            isinstance(node, ast.Expr)
            and insertion_line == 0
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            insertion_line = node.end_lineno or insertion_line
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            insertion_line = node.end_lineno or insertion_line
            continue
        break

    if insertion_line == 0:
        return prelude + "\n\n" + code
    lines = code.splitlines()
    return (
        "\n".join(lines[:insertion_line])
        + "\n\n"
        + prelude
        + "\n\n"
        + "\n".join(lines[insertion_line:])
    )


def _has_exact_execution_marker(text: str, marker: str) -> bool:
    """Only a standalone output line is completion, never quoted/source text."""
    return re.search(r"(?m)^\s*" + re.escape(marker) + r"\s*$", text) is not None


def _append_execution_marker(
    code: str,
    marker: str,
    *,
    trailing_code: str = "",
) -> str:
    """Append optional finalization code and a marker, preserving final output."""

    suffix = f'print("{marker}")'
    trailer = "\n\n".join(part for part in (trailing_code.strip(), suffix) if part)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code.rstrip() + "\n\n" + trailer
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        return code.rstrip() + "\n\n" + trailer

    expression = tree.body[-1]
    lines = code.splitlines()
    line_index = expression.lineno - 1
    line = lines[line_index]
    start_column = expression.col_offset
    end_column = expression.end_col_offset
    if line[:start_column].strip() or line[end_column:].strip():
        return code.rstrip() + "\n\n" + trailer
    expression_source = ast.get_source_segment(code, expression)
    if not expression_source:
        return code.rstrip() + "\n\n" + trailer
    # Every appended marimo cell owns its top-level names. Reusing one capture
    # variable across runs creates a multiple-definition dependency collision.
    capture_name = "_molab_last_output_" + hashlib.sha256(marker.encode()).hexdigest()[:16]
    replacement_parts = [f"{capture_name} = ({expression_source})"]
    if trailing_code.strip():
        replacement_parts.append(trailing_code.strip())
    replacement_parts.extend((suffix, capture_name))
    replacement = "\n".join(replacement_parts)
    rebuilt = lines[:line_index] + replacement.splitlines() + lines[expression.end_lineno :]
    return "\n".join(rebuilt)


def _extract_artifacts(text: str) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Parse one-line JSON artifact announcements from console text."""

    artifacts: list[dict[str, Any]] = []
    warnings: list[str] = []
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if not line.strip().startswith(ARTIFACT_MARKER):
            cleaned_lines.append(line)
            continue
        payload = line.strip()[len(ARTIFACT_MARKER) :].strip()
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            warnings.append("Ignored an invalid Molab artifact announcement.")
            continue
        if not isinstance(value, dict):
            warnings.append("Ignored a non-object Molab artifact announcement.")
            continue
        artifacts.append(value)
    return "\n".join(cleaned_lines).strip(), artifacts, warnings


def resolve_input_code(
    input_source: str | None = None,
    file_path: str | None = None,
    code_str: str | None = None,
    url: str | None = None,
    *,
    remote_max_bytes: int = DEFAULT_REMOTE_MAX_BYTES,
    max_code_chars: int = DEFAULT_MAX_CODE_CHARS,
    github_preview: bool = False,
) -> tuple[str, str | None]:
    """Resolve local code, remote code, or an existing Molab session URL."""

    if github_preview and code_str is not None:
        raise ValueError("--github-preview requires a GitHub notebook URL.")

    if code_str is not None:
        return _ensure_code_size(
            _ensure_executable_code(code_str, "--code"), max_code_chars
        ), None

    candidate = url or file_path or input_source
    if not candidate:
        raise ValueError(
            "No input code provided. Specify --file, --code, --url, or a positional argument."
        )

    if github_preview:
        preview_url = convert_github_url_to_molab_preview(candidate)
        if preview_url is None:
            raise ValueError(
                "--github-preview requires a GitHub blob URL like "
                "https://github.com/owner/repo/blob/main/notebook.py."
            )
        return "", preview_url

    if candidate.startswith(("http://", "https://")):
        parsed = urllib.parse.urlsplit(candidate)
        hostname = (parsed.hostname or "").lower()
        if hostname == "molab.marimo.io":
            return "", candidate
        raw_content = fetch_remote_code(candidate, max_bytes=remote_max_bytes)
        if parsed.path.lower().endswith(".ipynb") or '"cells"' in raw_content[:1000]:
            code = extract_ipynb_cells(raw_content)
        else:
            code = extract_marimo_notebook_cells(raw_content)
        return _ensure_code_size(
            _ensure_executable_code(code, "Remote source"), max_code_chars
        ), None

    looks_like_code = (
        "\n" in candidate
        or re.search(
            r"^\s*(?:import\s|from\s|print\s*\(|def\s|class\s|"
            r"(?:if|for|while)\s|[A-Za-z_]\w*\s*=)",
            candidate,
        )
        is not None
    )
    try:
        path = Path(candidate).expanduser().resolve()
    except OSError:
        if looks_like_code:
            return _ensure_code_size(candidate, max_code_chars), None
        raise
    if not path.exists():
        if looks_like_code:
            return _ensure_code_size(candidate, max_code_chars), None
        raise FileNotFoundError(f"Input file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Input path is not a regular file: {path}")
    if path.stat().st_size > remote_max_bytes:
        raise ValueError(
            f"Input file is larger than the {remote_max_bytes:,}-byte limit."
        )

    logger.info("Reading code from %s", path)
    raw_content = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".ipynb":
        code = extract_ipynb_cells(raw_content)
    else:
        code = extract_marimo_notebook_cells(raw_content)
    return _ensure_code_size(
        _ensure_executable_code(code, f"Input file {path}"), max_code_chars
    ), None


def _failure_result(status: str, error: str) -> ExecutionResult:
    return ExecutionResult(
        success=False,
        status=status,
        stdout="",
        output="",
        error=error,
        elapsed_time=None,
        screenshot_path=None,
        session_url=None,
        gpu_info=None,
    )


class MolabRunner:
    """Automate a single headless Molab session."""

    def __init__(
        self,
        config: MolabConfig | None = None,
        event_callback: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
    ):
        self.config = config or MolabConfig()
        self._event_callback = event_callback
        self._profile_lock: ProfileLock | None = None
        self.active_session_url: str | None = None
        self.source_mode: str | None = None
        self.run_id: str | None = None
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.source_sha256: str | None = None
        self.source_url: str | None = None
        self.source_snapshot_path: str | None = None
        self.events_path: str | None = None
        self.manifest_path: str | None = None
        self.status_path: str | None = None
        self.run_name = self.config.run_name
        self.metadata = dict(self.config.metadata)
        self.last_result: ExecutionResult | None = None
        self._events_handle: Any = None
        self._started_monotonic: float | None = None
        self.injected_source_sha256: str | None = None
        # Values never enter the public config, source, metadata or run records.
        self._protected_secret_value: str | None = None
        logging.basicConfig(
            level=logging.DEBUG if self.config.verbose else logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

    def _prepare_requested_secret(self, code: str) -> None:
        """Read exactly one selected dotenv key; never upload the local file."""

        if not self.config.secret_env_file:
            return
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.config.secret_key):
            raise ValueError("Invalid protected environment variable name.")
        from dotenv import dotenv_values

        path = Path(self.config.secret_env_file).expanduser()
        if not path.is_file():
            raise ValueError("The requested local dotenv file is unavailable.")
        value = dotenv_values(path, interpolate=False).get(self.config.secret_key)
        if not value or "\n" in value or "\r" in value:
            raise ValueError("The requested dotenv key must contain a single nonempty line.")
        self._protected_secret_value = value
        if value in code:
            raise ValueError("Refusing source containing the requested credential.")

    def _redact(self, value: Any) -> Any:
        if isinstance(value, str):
            if self._protected_secret_value:
                value = value.replace(self._protected_secret_value, "[REDACTED_SECRET]")
            # Temporary sandbox access credentials can be in the URL path.
            return re.sub(r"https://[^\s/\"'<>]*molab\.run/[^\s\"'<>]+",
                          "[REDACTED_SANDBOX_URL]", value)
        if isinstance(value, dict):
            return {self._redact(k): self._redact(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._redact(item) for item in value]
        return value

    def _begin_run(self, code: str) -> None:
        self._prepare_requested_secret(code)
        self.run_id = uuid.uuid4().hex
        self.active_session_url = None
        self.source_mode = None
        self.started_at = _utc_now()
        self._started_monotonic = time.monotonic()
        self.injected_source_sha256 = None
        self.finished_at = None
        self.source_sha256 = (
            hashlib.sha256(code.encode("utf-8")).hexdigest()
            if code.strip()
            else None
        )
        self.source_url = None
        self.source_snapshot_path = None
        self.last_result = None
        self.events_path = None
        self.manifest_path = None
        self.status_path = None
        try:
            json.dumps(self.metadata, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Run metadata must be JSON serializable.") from exc
        if self.config.store_source_snapshot:
            if not self.config.run_dir:
                raise ValueError(
                    "Source snapshots require a run directory; set run_dir or use --run-dir."
                )
            if not code.strip():
                raise ValueError(
                    "Source snapshots require executable source; existing-session runs have none."
                )
        if self.config.run_dir:
            run_dir = Path(self.config.run_dir).expanduser()
            run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.events_path = str(run_dir / f"run_{self.run_id}.jsonl")
            self.manifest_path = str(run_dir / f"run_{self.run_id}.json")
            self.status_path = str(run_dir / f"run_{self.run_id}.status.json")
            if self.config.store_source_snapshot:
                snapshot_path = run_dir / f"run_{self.run_id}.source.py"
                snapshot_fd = os.open(
                    snapshot_path,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                )
                try:
                    with os.fdopen(snapshot_fd, "wb") as snapshot:
                        snapshot_fd = -1
                        snapshot.write(code.encode("utf-8"))
                        snapshot.flush()
                        os.fsync(snapshot.fileno())
                except Exception:
                    if snapshot_fd >= 0:
                        with suppress(OSError):
                            os.close(snapshot_fd)
                    with suppress(OSError):
                        os.unlink(snapshot_path)
                    raise
                self.source_snapshot_path = str(snapshot_path)
            event_fd: int | None = None
            try:
                event_fd = os.open(
                    self.events_path,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                )
                self._events_handle = os.fdopen(
                    event_fd,
                    "w",
                    encoding="utf-8",
                    buffering=1,
                )
                event_fd = None
            except Exception:
                if event_fd is not None:
                    with suppress(OSError):
                        os.close(event_fd)
                with suppress(OSError):
                    os.unlink(self.events_path)
                if self.source_snapshot_path:
                    with suppress(OSError):
                        os.unlink(self.source_snapshot_path)
                    self.source_snapshot_path = None
                raise

    async def _emit(self, event: str, **fields: Any) -> None:
        payload: dict[str, Any] = {
            "event": event,
            "run_id": self.run_id,
            "timestamp": _utc_now(),
            "observer_elapsed_seconds": (round(time.monotonic() - self._started_monotonic, 3)
                                         if self._started_monotonic is not None else None),
            **fields,
        }
        payload = self._redact(payload)
        if self._events_handle is not None:
            try:
                json.dump(payload, self._events_handle, ensure_ascii=False)
                self._events_handle.write("\n")
                self._events_handle.flush()
            except (OSError, TypeError, ValueError) as exc:
                logger.warning("Could not persist run event: %s", exc)
        if self.status_path is not None:
            temporary_status = f"{self.status_path}.tmp"
            try:
                status_payload = dict(payload)
                if self.active_session_url:
                    status_payload["session_url"] = self.active_session_url
                if self.source_mode:
                    status_payload["source_mode"] = self.source_mode
                if self.config.reconnects_run_id:
                    status_payload["reconnects_run_id"] = (
                        self.config.reconnects_run_id
                    )
                if self.config.reconnect_marker:
                    status_payload["reconnect_execution_marker"] = (
                        self.config.reconnect_marker
                    )
                elif self.source_sha256:
                    status_payload["execution_marker"] = (
                        f"{EXECUTION_MARKER}:{self.run_id}"
                    )
                status_fd = os.open(
                    temporary_status,
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                    0o600,
                )
                with os.fdopen(status_fd, "w", encoding="utf-8") as status:
                    json.dump(status_payload, status, ensure_ascii=False)
                    status.write("\n")
                    status.flush()
                    os.fsync(status.fileno())
                os.replace(temporary_status, self.status_path)
            except (OSError, TypeError, ValueError) as exc:
                with suppress(OSError):
                    os.unlink(temporary_status)
                logger.warning("Could not update run status: %s", exc)
        callback = self._event_callback
        if callback is None:
            return
        try:
            outcome = callback(payload)
            if inspect.isawaitable(outcome):
                await outcome
        except BrokenPipeError:
            self._event_callback = None
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Run event callback failed: %s", exc)

    def _decorate_result(self, result: ExecutionResult) -> ExecutionResult:
        result = ExecutionResult(**self._redact(result.to_dict()))
        self.finished_at = _utc_now()
        result.run_id = self.run_id
        result.source_sha256 = self.source_sha256
        result.injected_source_sha256 = self.injected_source_sha256
        result.source_url = self.source_url
        result.source_snapshot_path = self.source_snapshot_path
        result.started_at = self.started_at
        result.finished_at = self.finished_at
        result.events_path = self.events_path
        result.manifest_path = self.manifest_path
        result.status_path = self.status_path
        result.run_name = self.run_name
        result.metadata = dict(self.metadata)
        result.reconnects_run_id = self.config.reconnects_run_id
        result.reconnect_execution_marker = self.config.reconnect_marker
        result.dataset_uploads = [
            item.manifest_entry() for item in self.config.dataset_files
        ]
        self.last_result = result
        if self.manifest_path:
            try:
                manifest_fd = os.open(
                    self.manifest_path,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                )
                with os.fdopen(manifest_fd, "w", encoding="utf-8") as manifest:
                    manifest.write(result.to_json() + "\n")
            except (OSError, TypeError, ValueError) as exc:
                result.warnings.append(f"Run manifest write failed: {exc}")
        return result

    def _close_event_file(self) -> None:
        if self._events_handle is not None:
            with suppress(OSError):
                self._events_handle.close()
            self._events_handle = None

    def _release_profile_lock(self) -> None:
        if self._profile_lock is not None:
            self._profile_lock.release()
            self._profile_lock = None

    async def _launch_browser(self, p: Any) -> BrowserContext:
        """Launch Chromium after reserving the persistent profile."""

        profile_dir = Path(self.config.profile_dir).expanduser()
        profile_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._profile_lock = ProfileLock(str(profile_dir))
        self._profile_lock.acquire()
        clean_stale_singleton_locks(str(profile_dir))

        args = [
            "--no-sandbox",
            "--disable-setuid-sandbox",
            "--disable-dev-shm-usage",
            "--disable-blink-features=AutomationControlled",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows",
        ]
        logger.info(
            "Launching Chromium (headless=%s) with profile %s",
            self.config.headless,
            profile_dir,
        )
        try:
            return await p.chromium.launch_persistent_context(
                user_data_dir=str(profile_dir),
                executable_path=self.config.executable_path,
                headless=self.config.headless,
                viewport={"width": 1440, "height": 900},
                args=args,
            )
        except Exception:
            self._release_profile_lock()
            raise

    def _gpu_target_name(self) -> str | None:
        choice = self.config.gpu.strip()
        if not choice or choice.lower() == "none":
            return None
        return GPU_ALIASES.get(choice.lower(), choice)

    async def _attach_gpu(self, page: Page) -> str:
        """Attach the requested Molab compute option and verify its UI state."""

        target_name = self._gpu_target_name()
        if target_name is None:
            logger.info("GPU selection is disabled; using CPU compute.")
            return "CPU Only (requested)"

        compute_btn = page.get_by_role(
            "button", name=re.compile("configure compute", re.IGNORECASE)
        )
        if await compute_btn.count() == 0:
            compute_btn = page.locator('button[aria-label^="Configure compute"]')
        await compute_btn.first.wait_for(
            state="visible", timeout=self.config.compute_timeout_ms
        )
        current_text = (await compute_btn.first.inner_text()).strip()
        logger.info("Current compute resources: %s", current_text)
        if target_name.casefold() in current_text.casefold():
            return current_text

        logger.info("Selecting Molab compute option %s.", target_name)
        await compute_btn.first.click()
        dialog = page.locator('[role="dialog"]').last
        await dialog.wait_for(
            state="visible", timeout=min(self.config.compute_timeout_ms, 15_000)
        )
        combobox = dialog.locator('[role="combobox"]').first
        await combobox.wait_for(state="visible", timeout=10_000)
        await combobox.click()
        option = page.get_by_role(
            "option", name=re.compile(re.escape(target_name), re.IGNORECASE)
        )
        if await option.count() == 0:
            option = page.locator(
                '[role="option"], [data-radix-collection-item]'
            ).filter(has_text=re.compile(re.escape(target_name), re.IGNORECASE))
        await option.first.wait_for(state="visible", timeout=10_000)
        await option.first.click()

        save_button = dialog.get_by_role(
            "button", name=re.compile("save\\s+and\\s+restart", re.IGNORECASE)
        )
        if await save_button.count() == 0:
            save_button = page.locator(
                'button:has-text("Save and restart")'
            ).last
        await save_button.first.wait_for(state="visible", timeout=10_000)
        await save_button.first.click()
        with suppress(Exception):
            await page.keyboard.press("Escape")

        deadline = time.monotonic() + self.config.compute_timeout_ms / 1000
        last_text = current_text
        while time.monotonic() < deadline:
            await page.wait_for_timeout(1000)
            last_text = (await compute_btn.first.inner_text()).strip()
            if target_name.casefold() in last_text.casefold():
                logger.info("Compute option attached: %s", last_text)
                return last_text
        raise TimeoutError(
            f"Molab did not report compute option {target_name!r} within "
            f"{self.config.compute_timeout_ms / 1000:.0f}s; last state: {last_text!r}"
        )

    async def _get_editor_frame(
        self,
        page: Page,
        *,
        require_editable: bool = False,
        expected_marker: str | None = None,
    ) -> Frame:
        """Wait for the sandbox; do not mistake its loading preview for an editor.

        Observer-only reconnects may read a source-complete preview. A loading
        preview missing the owned marker is not authoritative notebook state.
        Source insertion, file
        uploads and connection setup must wait for a live editable CodeMirror.
        """

        selectors = [
            'iframe[src*="sb.molab.run"]',
            'iframe[src*="molab.run"]',
        ]
        deadline = time.monotonic() + self.config.iframe_timeout_ms / 1000
        last_error = None
        while time.monotonic() < deadline:
            for selector in selectors:
                candidate = page.locator(selector).first
                if await candidate.count() == 0:
                    continue
                try:
                    remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
                    await candidate.wait_for(state="attached", timeout=min(2000, remaining_ms))
                    handle = await candidate.element_handle()
                    if handle is None:
                        continue
                    frame = await handle.content_frame()
                    if frame is None or frame.is_detached():
                        continue
                    # GPU attachment can replace the sandbox after the outer
                    # compute button already reports the new resource. Never
                    # retain a stale Frame while waiting for the replacement.
                    await frame.wait_for_selector(".cm-content", timeout=min(2500, remaining_ms))
                    await page.wait_for_timeout(1500)
                    if not frame.is_detached() and await frame.locator(".cm-content").first.is_visible():
                        if require_editable:
                            editable = await frame.locator(".cm-content").first.evaluate(
                                "element => element.isContentEditable"
                            )
                            if not editable or await frame.locator('[data-testid="run-button"]').count() == 0:
                                last_error = "Notebook preview is visible; live editable session is not ready"
                                continue
                            if not await self._write_frame_is_live(frame):
                                last_error = "Editable preview has no verified live native notebook session"
                                continue
                        if expected_marker is not None:
                            matches = await self._marker_editors(frame, expected_marker)
                            if len(matches) > 1:
                                raise RuntimeError(
                                    "Owned execution marker occurs in multiple cells; refuse ambiguous observation."
                                )
                            if not matches:
                                last_error = "Owned execution source is not ready in the current notebook frame"
                                continue
                        return frame
                except PlaywrightError as exc:
                    transient = isinstance(exc, PlaywrightTimeoutError) or any(
                        text in str(exc).lower() for text in (
                            "frame was detached", "element is not attached",
                            "execution context was destroyed", "frame has been detached",
                        )
                    )
                    if not transient:
                        raise
                    # Browser exceptions can contain a credential-bearing
                    # sandbox URL. Retain the category, not that URL.
                    last_error = type(exc).__name__
                    continue
            await page.wait_for_timeout(500)
        kind = "live editable session" if require_editable else "stable notebook frame"
        raise TimeoutError(f"Timed out waiting for a Molab {kind}; last state: {last_error}")

    async def _write_frame_is_live(self, frame: Frame) -> bool:
        """Editable DOM controls alone do not admit writes into a loading frame.

        A Connecting preview can accept a local CodeMirror transaction before
        its sandbox remounts, losing that acknowledged source. Read-only
        observation deliberately does not require this live-write condition.
        Native reachability still does not prove CUDA or successful execution.
        """
        if await self._read_connection_state(frame) != "no_connection_warning":
            return False
        native = await self._read_native_sessions(frame)
        return (native.get("http_status") == 200
                and native.get("inventory_verified") is True
                and type(native.get("session_count")) is int
                and native["session_count"] > 0)

    async def _upload_datasets(self, frame: Frame, page: Page) -> None:
        """Upload local files through Molab's Files sidebar for retention."""

        datasets = self.config.dataset_files
        if not datasets:
            return
        if len(datasets) > 1:
            # Sending every part in one chooser selection can exceed the same
            # request-size limit as the original archive. Confirm one file at a
            # time, and preserve the complete run manifest even on failure.
            try:
                for dataset in datasets:
                    self.config.dataset_files = [dataset]
                    await self._upload_datasets(frame, page)
            finally:
                self.config.dataset_files = datasets
            return

        files_sidebar = frame.locator(
            '[data-testid="chrome-sidebar"] [role="option"][data-key="files"]'
        )
        if await files_sidebar.count() == 0:
            raise RuntimeError("Molab's Files sidebar control was not found.")

        files_section = frame.locator(
            'button[aria-controls][data-orientation="vertical"]'
        ).filter(has_text=re.compile(r"^\s*FILES\s*$", re.IGNORECASE))
        upload_button = frame.locator(
            '[data-testid="file-explorer-upload-button"]'
        )
        if await files_section.count() == 0 or not await files_section.last.is_visible():
            await files_sidebar.focus()
            await files_sidebar.press("Enter")
        await files_section.last.wait_for(state="visible", timeout=15_000)
        if await files_section.last.get_attribute("data-state") == "closed":
            await files_section.last.evaluate("element => element.click()")

        deadline = time.monotonic() + min(
            30, max(5, self.config.iframe_timeout_ms / 1000)
        )
        while time.monotonic() < deadline:
            if await upload_button.count() > 0 or await frame.locator(
                'input[type="file"][multiple]'
            ).count() > 0:
                break
            await page.wait_for_timeout(250)
        else:
            raise TimeoutError("Molab's Files upload control did not appear.")

        async def listing(*, wait_for_ready=False):
            # Ordinary edit-authorized Files API; keep sandbox URLs/headers out
            # of Python and logs. Visible body text may omit valid file rows.
            ready_deadline = time.monotonic() + min(30, self.config.iframe_timeout_ms / 1000)
            while True:
                try:
                    response = await frame.evaluate("""async () => {
                    const r = await fetch('/api/files/list_files', {
                        method: 'POST', credentials: 'same-origin',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({})
                    });
                    return {status: r.status, data: r.ok ? await r.json() : null};
                    }""")
                except Exception as error:
                    raise RuntimeError("Native Files metadata unavailable: " + type(error).__name__) from None
                valid = (response.get("status") == 200 and isinstance(response.get("data"), dict)
                    and isinstance(response["data"].get("root"), str)
                    and response["data"]["root"].startswith("/")
                    and isinstance(response["data"].get("files"), list))
                if valid:
                    return response["data"]
                # GPU attachment can expose an editable placeholder before its
                # Files service is ready. A live probe saw 404 -> 200 in 2 s.
                # Never retry an authorization rejection or send any upload
                # until the directory is verified.
                if (wait_for_ready and response.get("status") in (404, 502, 503, 504)
                        and time.monotonic() < ready_deadline):
                    await page.wait_for_timeout(500)
                    continue
                raise RuntimeError("Native Files metadata did not establish the upload directory; HTTP "
                                   + str(response.get("status")))

        before = await listing(wait_for_ready=True)
        upload_root = before["root"].rstrip("/")
        expected_paths = {item.name: upload_root + "/" + item.name for item in datasets}
        if any(row.get("path") in expected_paths.values() for row in before["files"]):
            raise FileExistsError("Refuse overwriting an existing Files-browser input; reuse it explicitly")

        manifest = [item.manifest_entry() for item in datasets]
        failed_uploads: list[dict[str, Any]] = []

        def observe_upload_response(response: Any) -> None:
            path = urllib.parse.urlsplit(response.url).path
            if (response.request.method in ("POST", "PUT") and response.status >= 400
                    and re.search(r"(?:files|upload)", path, re.IGNORECASE)):
                failed_uploads.append({"path": path, "status": response.status})

        page.on("response", observe_upload_response)
        await self._emit(
            "dataset_upload_started",
            dataset_count=len(manifest),
            datasets=manifest,
        )

        # Prefer the browser's own chooser event so the upload-button wiring
        # selects the file-browser input, not a file widget in notebook code.
        uploaded_by_chooser = False
        if await upload_button.count() > 0 and await upload_button.first.is_visible():
            try:
                async with page.expect_file_chooser(timeout=5_000) as chooser_info:
                    await upload_button.first.click(timeout=5_000)
                chooser = await chooser_info.value
                await chooser.set_files([str(item.path) for item in datasets])
                uploaded_by_chooser = True
            except (PlaywrightError, PlaywrightTimeoutError):
                logger.debug(
                    "Molab upload button did not open a file chooser; "
                    "using its hidden multiple-file input."
                )

        if not uploaded_by_chooser:
            file_inputs = frame.locator('input[type="file"][multiple]')
            if await file_inputs.count() != 1:
                raise RuntimeError(
                    "Could not identify Molab's multiple-file upload input "
                    "without risking a notebook file widget."
                )
            await file_inputs.first.set_input_files(
                [str(item.path) for item in datasets]
            )

        expected_names = {item.name for item in datasets}
        selection = await frame.locator('input[type="file"]').evaluate_all("""elements => elements.map(e => ({
            accept:e.accept, multiple:e.multiple,
            files:[...e.files].map(f=>({name:f.name,size:f.size}))
        }))""")
        await self._emit("dataset_upload_selection", inputs=selection)
        confirmed: set[str] = set()
        upload_deadline = time.monotonic() + self.config.dataset_upload_timeout
        while time.monotonic() < upload_deadline:
            if failed_uploads:
                page.remove_listener("response", observe_upload_response)
                raise RuntimeError(f"Native file upload was rejected: {failed_uploads}")
            metadata = await listing()
            if metadata["root"].rstrip("/") != upload_root:
                raise RuntimeError("Files-browser upload directory changed during confirmation")
            newly_confirmed = set()
            for item in datasets:
                rows = [row for row in metadata["files"] if row.get("path") == expected_paths[item.name]]
                if (len(rows) == 1 and rows[0].get("name") == item.name
                        and rows[0].get("isDirectory") is False
                        and type(rows[0].get("size")) is int and rows[0]["size"] == item.size_bytes):
                    newly_confirmed.add(item.name)
            for name in sorted(newly_confirmed - confirmed):
                dataset = next(item for item in datasets if item.name == name)
                await self._emit("dataset_uploaded", **dataset.manifest_entry(),
                                 confirmation="native Files exact path/name/size; not remote hash verification")
            confirmed.update(newly_confirmed)
            if confirmed == expected_names:
                page.remove_listener("response", observe_upload_response)
                return
            await page.wait_for_timeout(self.config.poll_interval_ms)

        missing = sorted(expected_names - confirmed)
        page.remove_listener("response", observe_upload_response)
        if self.config.capture_screenshot and not self.config.secret_env_file:
            screenshot = Path(self.config.screenshot_path or str(DEFAULT_SCREENSHOT_DIR / f"upload_failure_{time.time_ns()}.png"))
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(screenshot))
            await self._emit("dataset_upload_screenshot", path=str(screenshot))
        raise TimeoutError(
            "Molab native Files metadata did not confirm exact path/name/size "
            f"before the upload timeout: {', '.join(missing)}. Do not re-upload blindly."
        )

    async def _open_protected_secrets_panel(self, frame: Frame) -> None:
        """A mounted Secrets tab is not proof that its developer panel is open."""

        heading = frame.get_by_role("columnheader", name="Environment Variable", exact=True)
        # Inactive panes can keep visible-sized table nodes inside an inert
        # container. Conversely, clicking an already active tab can hide it.
        # Only reuse the table when it is both visible and natively interactive.
        if (await heading.count() and await heading.first.is_visible()
                and await heading.first.evaluate("element => !element.closest('[inert]')")):
            return
        secrets = frame.locator('[role="option"][data-key="secrets"]')
        footer = frame.locator('[data-testid="footer-panel"]')
        if await secrets.count() == 0 or not await secrets.first.is_visible():
            await footer.click()
        await secrets.first.wait_for(state="visible", timeout=10000)
        panel_open = await secrets.first.evaluate("""element => {
            const panel = element.closest('[data-testid="panel"]');
            return panel ? panel.getBoundingClientRect().height > 0 : null;
        }""")
        if panel_open is None:
            raise RuntimeError("Native Secrets developer-panel container is unverified.")
        if not panel_open:
            # Molab leaves tab rectangles visible inside a zero-height clipped
            # panel. Expand it before asking Playwright to click that tab.
            await footer.click()
            await secrets.first.wait_for(state="visible", timeout=10000)
        await secrets.first.click(timeout=10000)
        await heading.wait_for(state="visible", timeout=10000)
        if not await heading.first.evaluate("element => !element.closest('[inert]')"):
            # The draggable native listbox can consume pointer activation
            # without selecting its pane. Use its normal keyboard selection;
            # the interactive-table and protected-dialog guards still apply.
            await secrets.first.focus()
            await secrets.first.press("Enter")
            await heading.wait_for(state="visible", timeout=10000)
        if not await heading.first.evaluate("element => !element.closest('[inert]')"):
            raise RuntimeError("Native Secrets table is still in an inactive inert pane.")

    async def _configure_requested_secret(self, frame: Frame, page: Page) -> None:
        """Use Molab's password field and protected .env provider, not code."""

        if not self._protected_secret_value:
            return
        stage = "opening_secrets_panel"
        try:
            await self._open_protected_secrets_panel(frame)
            heading = frame.get_by_role("columnheader", name="Environment Variable", exact=True)
            stage = "opening_password_dialog"
            panel = heading.locator('xpath=ancestor::div[contains(@class,"flex-col")][1]')
            add = panel.locator('button:has(svg.lucide-plus)')
            if await add.count() != 1:
                raise RuntimeError("The protected secret-add control is ambiguous.")
            dialog = frame.get_by_role("dialog").filter(
                has=frame.get_by_role("heading", name="Add Secret", exact=True))
            # This native control opens on pointer activation; focus/Enter can
            # leave it inert. Let Playwright verify click actionability rather
            # than bypassing overlays or the protected UI. The editable frame
            # can precede the control's hydrated handler. Retry ONLY opening a
            # still-absent dialog, never credential fills or save operations.
            for attempt in range(3):
                if await dialog.is_visible():
                    break
                stage = "activating_secret_add"
                await add.click(timeout=10000)
                stage = "waiting_for_password_dialog"
                try:
                    await dialog.wait_for(state="visible", timeout=2000)
                    break
                except PlaywrightTimeoutError:
                    if attempt == 2:
                        raise
            await dialog.wait_for(state="visible", timeout=10000)
            location = (await dialog.get_by_role("combobox").inner_text()).strip()
            password = dialog.get_by_label("Value", exact=True)
            if location != ".env" or await password.get_attribute("type") != "password":
                raise RuntimeError("Protected .env/password credential UI was not verified.")
            stage = "saving_selected_key"
            await dialog.get_by_label("Key", exact=True).fill(self.config.secret_key)
            await password.fill(self._protected_secret_value)
            await dialog.get_by_role("button", name="Add Secret", exact=True).click()
            await dialog.wait_for(state="hidden", timeout=15000)
            stage = "confirming_secret_save"
            # The keys table may lag until dotenv is loaded into the current
            # kernel. The native success toast confirms the save response.
            await frame.get_by_text("Secret created", exact=True).last.wait_for(
                state="visible", timeout=10000)
            await self._emit("protected_secret_configured", key=self.config.secret_key,
                             provider=".env", credential_values_printed=False,
                             runtime_authentication_verified=False)
            # Close the developer panel before any code execution or observation.
            await frame.locator('[data-testid="footer-panel"]').click()
        except Exception as exc:
            # Playwright fill errors may quote the supplied value. Do not expose
            # its raw message or capture a screenshot of a still-open dialog.
            raise RuntimeError(f"Protected Molab secret setup failed at {stage} ({type(exc).__name__}).") from None

    async def _show_connection_wizard(self, frame: Frame, page: Page) -> Any:
        """Open the native provider selector without reading credential values."""

        variables = frame.locator(
            '[data-testid="chrome-sidebar"] [role="option"][data-key="variables"]'
        )
        if await variables.count():
            await variables.focus()
            await variables.press("Enter")
            add_catalog = frame.get_by_role(
                "button", name=re.compile(r"add.*(?:database|catalog)", re.IGNORECASE)
            )
            if await add_catalog.count() == 0:
                add_catalog = frame.get_by_title(re.compile(r"add.*(?:database|catalog)", re.IGNORECASE))
            with suppress(PlaywrightTimeoutError):
                await add_catalog.last.wait_for(state="visible", timeout=2000)
            if await add_catalog.count() and await add_catalog.last.is_visible():
                await add_catalog.last.click()
                dialog = frame.locator('[role="dialog"]').filter(
                    has_text=re.compile("Add Connection", re.IGNORECASE)
                ).last
                await dialog.wait_for(state="visible", timeout=15_000)
                return dialog

        files_sidebar = frame.locator(
            '[data-testid="chrome-sidebar"] [role="option"][data-key="files"]'
        )
        if await files_sidebar.count() == 0:
            raise RuntimeError("Molab's Files sidebar control was not found.")
        remote_section = frame.locator(
            'button[aria-controls][data-orientation="vertical"]'
        ).filter(has_text=re.compile(r"^\s*REMOTE STORAGE\s*$", re.IGNORECASE))
        if await remote_section.count() == 0 or not await remote_section.last.is_visible():
            await files_sidebar.focus()
            await files_sidebar.press("Enter")
        # Sidebar changes render asynchronously; count()==0 immediately after
        # Enter is not evidence that the panel is unavailable.
        await remote_section.last.wait_for(state="visible", timeout=15_000)
        if await remote_section.last.get_attribute("data-state") == "closed":
            await remote_section.last.evaluate("element => element.click()")

        add_button = frame.locator("button").filter(
            has_text=re.compile(r"^\s*Add remote storage\s*$", re.IGNORECASE)
        )
        await add_button.last.wait_for(state="visible", timeout=15_000)
        await add_button.last.evaluate("element => element.click()")
        dialog = frame.locator('[role="dialog"]').filter(
            has_text=re.compile("Add Connection", re.IGNORECASE)
        )
        await dialog.last.wait_for(state="visible", timeout=15_000)
        return dialog.last

    async def _open_connection_wizard(self, frame: Frame, page: Page) -> None:
        """Wait for a person to configure native UI credentials or OAuth."""

        if self.config.headless:
            raise ValueError(
                "--add-connection requires --no-headless so you can complete "
                "provider credentials or OAuth directly in Molab."
            )
        dialog = await self._show_connection_wizard(frame, page)
        await self._emit("connection_setup_open", session_url=page.url)
        await self._emit(
            "connection_setup_waiting",
            timeout_seconds=self.config.connection_timeout,
        )

        deadline = time.monotonic() + self.config.connection_timeout
        while time.monotonic() < deadline:
            if await dialog.count() == 0 or not await dialog.last.is_visible():
                await self._emit("connection_setup_closed", session_url=page.url)
                return
            await page.wait_for_timeout(500)

        raise TimeoutError(
            "Molab's Add Connection dialog is still open. Complete the provider "
            "setup in the browser or close the dialog and retry."
        )

    async def _create_code_cell(self, frame: Frame, page: Page) -> None:
        """Create a new Python cell without overwriting an existing notebook."""

        code_cells = frame.locator(".cm-content")
        initial_count = await code_cells.count()
        if initial_count == 0:
            raise RuntimeError("Cannot append code because the notebook has no editor cell.")

        await code_cells.last.scroll_into_view_if_needed()
        await code_cells.last.focus()
        # Hover controls belong to the cell wrapper, not the potentially very
        # tall/virtualized CodeMirror content. Target its visible top-left area
        # and scope the below-cell button to the same cell.
        cell = code_cells.last.locator(
            'xpath=ancestor::div[contains(concat(" ",normalize-space(@class)," ")," marimo-cell ")][1]'
        )
        create_button = cell.locator('[data-testid="create-cell-button"]').last
        # The live sandbox can remount the last cell after focus. A pointer
        # already inside that replacement does not reliably trigger its native
        # mouse-enter controls. Re-enter before clicking; never activate a
        # hidden control or retry a click that might already have added a cell.
        for attempt in range(3):
            await page.mouse.move(0, 0)
            await cell.hover(position={"x": 4, "y": 4}, timeout=2500)
            try:
                await create_button.wait_for(state="visible", timeout=2500)
                # A virtualized/error cell can be tens of thousands of pixels
                # tall. Activating its off-screen bottom control directly lets
                # Playwright's automatic scrolling dismiss the hover controls.
                # Scroll the already-visible native button into the viewport
                # first; this does not activate it or bypass click actionability.
                await create_button.evaluate(
                    'element => element.scrollIntoView({block:"center",inline:"nearest"})'
                )
                await create_button.wait_for(state="visible", timeout=2500)
                box = await create_button.bounding_box()
                if box is None:
                    raise PlaywrightTimeoutError("Append control has no visible rectangle")
                # Enter the now-onscreen control before re-reading its geometry:
                # React can replace the hovered node during pointer movement.
                await page.mouse.move(box["x"] + box["width"] / 2,
                                      box["y"] + box["height"] / 2)
                box = await create_button.bounding_box()
                if box is None or not await create_button.evaluate("""element => {
                    const r=element.getBoundingClientRect(), s=getComputedStyle(element);
                    const hit=document.elementFromPoint(r.x+r.width/2,r.y+r.height/2);
                    return !element.disabled && !element.closest('[inert]') &&
                        s.display!=='none' && s.visibility==='visible' && Number(s.opacity)>0 &&
                        r.width>0 && r.height>0 && (hit===element || element.contains(hit));
                }"""):
                    raise PlaywrightTimeoutError("Append control is hidden or intercepted")
                # A pointer click must also be unobstructed in every enclosing
                # frame. Never bypass an outer overlay or use a JS/forced click.
                parent = frame
                while parent.parent_frame is not None:
                    iframe = await parent.frame_element()
                    outer_box = await iframe.bounding_box()
                    if outer_box is None or not await iframe.evaluate("""(element, offset) => {
                        const r=element.getBoundingClientRect();
                        const hit=document.elementFromPoint(r.x+offset.x,r.y+offset.y);
                        return hit===element || element.contains(hit);
                    }""", {"x": box["x"] + box["width"] / 2 - outer_box["x"],
                           "y": box["y"] + box["height"] / 2 - outer_box["y"]}):
                        raise PlaywrightTimeoutError("An outer overlay intercepts the append control")
                    parent = parent.parent_frame
                break
            except PlaywrightTimeoutError:
                if attempt == 2:
                    raise
        # Locator.click would auto-scroll a second time and can unmount this
        # native hover control. The scoped visibility/hit tests above establish
        # actionability; activate once at that point, with no retry after a click.
        await page.mouse.click(box["x"] + box["width"] / 2,
                               box["y"] + box["height"] / 2)

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            python_button = frame.locator("button").filter(
                has_text=re.compile(r"^\s*PYTHON\s*$", re.IGNORECASE)
            )
            if await python_button.count() > 0 and await python_button.last.is_visible():
                # The type picker itself mounts a CodeMirror preview. Its
                # editor is not the new notebook cell: choose Python before
                # accepting an increased editor count.
                await python_button.last.click()
                # Empty Python cells retain the type choices until typing starts.
                # Let the newly selected editor finish mounting before insertion.
                await page.wait_for_timeout(500)
            if await code_cells.count() > initial_count:
                return
            await page.wait_for_timeout(250)

        raise TimeoutError("Molab did not create a new Python cell in the session.")

    async def _insert_code(
        self,
        frame: Frame,
        page: Page,
        code: str,
        *,
        last_cell: bool = False,
    ) -> None:
        logger.info("Injecting %d characters into the Molab editor.", len(code))
        cm = frame.locator(".cm-content").last if last_cell else frame.locator(".cm-content").first
        await cm.wait_for(state="visible", timeout=15_000)
        applied = await cm.evaluate(
            "(element, source) => { const view = element.cmTile?.view || element.cmView?.view; "
            "if (!view?.dispatch || view.state.readOnly || !element.isContentEditable) return false; "
            "view.dispatch({changes:{from:0,to:view.state.doc.length,insert:source}}); "
            "view.focus(); return view.state.doc.toString() === source; }",
            code,
        )
        if not applied:
            await cm.click()
            await cm.press("Control+A")
            await cm.press("Backspace")
            await cm.fill(code)
        # A native editor can remount after its transaction. Wait for an exact
        # acknowledgement without blindly applying the edit a second time.
        for _ in range(8):
            await page.wait_for_timeout(500)
            acknowledged = await cm.evaluate(
                "(element, source) => { const view = element.cmTile?.view || element.cmView?.view; "
                "return view?.state?.doc ? view.state.doc.toString() === source : element.innerText === source; }",
                code,
            )
            if acknowledged:
                return
            # New-cell insertion can append another empty editor. Reacquire the
            # exact native source instead of treating a changing .last as ownership.
            matches = await frame.locator(".marimo-cell .cm-content").evaluate_all(
                "(elements, source) => elements.map((e,i) => {const v=e.cmTile?.view || e.cmView?.view; "
                "return {index:i,chars:v?.state?.doc?.length ?? -1,match:v?.state?.doc?.toString()===source};})", code,
            )
            if sum(item["match"] for item in matches) == 1:
                return
        raise RuntimeError(
            "Molab editor did not acknowledge the requested source; refuse to execute stale code. "
            f"Native editor metadata: {matches}; initial_dispatch_applied={applied}"
        )

    async def _execute_cell(self, frame: Frame, *, last_cell: bool = False, expected_marker: str | None = None) -> None:
        logger.info("Executing Molab cell with Control+Enter.")
        if expected_marker:
            matches = await self._marker_editors(frame, expected_marker)
            if len(matches) != 1:
                raise RuntimeError("Cannot uniquely locate the acknowledged source before execution")
            cm = matches[0]
        else:
            cm = frame.locator(".cm-content").last if last_cell else frame.locator(".cm-content").first
        await cm.focus()
        await cm.press("Control+Enter")

    async def _run_stale_cells(self, frame: Frame, page: Page) -> _DOMSnapshot:
        """Wait for the kernel and trigger marimo's global Run action."""

        run_button = frame.locator('[data-testid="run-button"]').last
        deadline = time.monotonic() + self.config.compute_timeout_ms / 1000
        while time.monotonic() < deadline:
            count = await run_button.count()
            if count > 0:
                button = run_button.first
                if await button.is_visible() and await button.is_enabled():
                    baseline = await self._snapshot(frame)
                    await button.click()
                    await self._emit("notebook_run_requested", action="run_stale")
                    return baseline
            await page.wait_for_timeout(500)
        raise TimeoutError(
            "Molab's global Run button did not become enabled after waiting "
            f"{self.config.compute_timeout_ms / 1000:.0f}s for the notebook kernel."
        )

    @staticmethod
    async def _all_text(locator: Any) -> str:
        texts: list[str] = []
        with suppress(Exception):
            count = await locator.count()
            for index in range(count):
                with suppress(Exception):
                    text = (await locator.nth(index).inner_text()).strip()
                    if text and text not in texts:
                        texts.append(text)
        return "\n\n".join(texts)

    @staticmethod
    def _clean_console_text(text: str) -> str:
        return UI_ACTION_TEXT.sub("", text).strip()

    @staticmethod
    async def _marker_editors(frame: Frame, expected_marker: str) -> list[Any]:
        """Read full native buffers; never substitute a different cell's output."""
        editors = frame.locator(".cm-content")
        matches = []
        for index in range(await editors.count()):
            editor = editors.nth(index)
            owns_marker = await editor.evaluate(
                "(e, marker) => { const view=e.cmTile?.view || e.cmView?.view; "
                "return (view?.state?.doc?.toString() || e.innerText).includes(marker); }",
                expected_marker,
            )
            if owns_marker:
                matches.append(editor)
        return matches

    async def _owned_execution_root(self, frame: Frame, expected_marker: str) -> Any:
        """Reacquire only missing owned source during a preview/live transition.

        Readiness and snapshots are separate browser operations. The source may
        disappear between them; absence is not permission to read another cell.
        Duplicate markers still fail immediately. No execution or compute change.
        """
        deadline = time.monotonic() + self.config.iframe_timeout_ms / 1000
        for attempt in range(3):
            matches = await self._marker_editors(frame, expected_marker)
            if len(matches) == 1:
                return matches[0].locator(
                    'xpath=ancestor::div[contains(concat(" ",normalize-space(@class)," ")," marimo-cell ")][1]'
                )
            remaining = deadline - time.monotonic()
            if matches or attempt == 2 or remaining <= 0:
                raise RuntimeError(
                    "Cannot uniquely locate the owned execution-marker cell "
                    f"({len(matches)} matching source buffers); do not interpret other notebook outputs."
                )
            frame = await asyncio.wait_for(
                self._get_editor_frame(frame.page, expected_marker=expected_marker),
                timeout=remaining,
            )
        raise RuntimeError("Owned source reacquisition exhausted without a snapshot")

    async def _snapshot(self, frame: Frame, *, expected_marker: str | None = None) -> _DOMSnapshot:
        root = frame
        if expected_marker is not None:
            root = await self._owned_execution_root(frame, expected_marker)
            # Read source and its output in one synchronous DOM transaction.
            # Separate locator awaits can straddle preview hydration and lose
            # the only historical completion output before it is retained.
            raw = await root.evaluate(r"""(root, marker) => {
                const sourceOf = e => {
                    const view = e.cmTile?.view || e.cmView?.view;
                    return view?.state?.doc?.toString() || e.innerText;
                };
                const owned = Array.from(root.querySelectorAll('.cm-content'))
                    .filter(e => sourceOf(e).includes(marker));
                if (owned.length !== 1) throw new Error('Owned source changed during atomic snapshot');
                const text = selector => [...new Set(Array.from(root.querySelectorAll(selector))
                    .map(e => e.innerText.trim()).filter(Boolean))].join('\n\n');
                return {source: sourceOf(owned[0]),
                    console: text('.console-output-area'), output: text('.output-area'),
                    error: text('[role="alert"], div.border-destructive, .marimo-error'),
                    elapsed: text('.elapsed-time'),
                    running_count: root.querySelectorAll(
                        '.running, .cell-status-queued, [data-testid*="running"]').length,
                    stale_count: root.querySelectorAll(
                        '[data-testid="cell-status"].cell-status-stale').length};
            }""", expected_marker)
            if not isinstance(raw.get("source"), str) or expected_marker not in raw["source"]:
                raise RuntimeError("Unreadable owned source in atomic snapshot")
            source_hash = hashlib.sha256(raw["source"].encode("utf-8")).hexdigest()
            expected_hash = self.config.expected_execution_source_sha256 or self.injected_source_sha256
            if expected_hash is not None and source_hash != expected_hash:
                raise RuntimeError("Owned source differs during atomic snapshot")
            return _DOMSnapshot(
                running_count=raw["running_count"],
                console=self._clean_console_text(raw["console"]),
                output=raw["output"], error=raw["error"], elapsed=raw["elapsed"],
                stale_count=raw["stale_count"], source_sha256=source_hash,
            )
        console = self._clean_console_text(
            await self._all_text(root.locator(".console-output-area"))
        )
        output = await self._all_text(root.locator(".output-area"))
        error = await self._all_text(
            root.locator(
                '[role="alert"], div.border-destructive, .marimo-error'
            )
        )
        elapsed = await self._all_text(root.locator(".elapsed-time"))
        running_count = await root.locator(
            ".running, .cell-status-queued, [data-testid*='running']"
        ).count()
        return _DOMSnapshot(
            running_count=running_count,
            console=console,
            output=output,
            error=error,
            elapsed=elapsed,
            stale_count=await root.locator(
                '[data-testid="cell-status"].cell-status-stale'
            ).count(),
        )

    @staticmethod
    def _text_delta(previous: str, current: str) -> str:
        if current.startswith(previous):
            return current[len(previous) :].strip()
        return current

    async def _remember_durable_session_url(self, page: Page) -> None:
        # Molab may replace /new through client-side navigation after startup.
        # Persist the owned URL during observation, not just at final extraction.
        try:
            durable = validate_session_url(page.url)
        except ValueError:
            return
        if durable != self.active_session_url:
            self.active_session_url = durable
            await self._emit("session_identified", url=durable)

    async def _read_owned_source_sha256(self, frame: Frame, marker: str) -> str:
        editors = await self._marker_editors(frame, marker)
        if len(editors) != 1:
            raise RuntimeError("Owned execution source is missing or duplicated at evidence capture")
        source = await editors[0].evaluate(
            "e => { const view=e.cmTile?.view || e.cmView?.view; "
            "return view?.state?.doc?.toString() || e.innerText; }")
        if not isinstance(source, str) or marker not in source:
            raise RuntimeError("Owned execution source is unreadable at evidence capture")
        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    @staticmethod
    async def _auth_readiness(page: Page) -> str:
        # A source-complete preview can render before browser authentication
        # hydrates. Do not accept `Clerk is undefined` as `authentication ready`.
        with suppress(PlaywrightTimeoutError):
            await page.wait_for_function("Boolean(window.Clerk?.loaded)", timeout=5000)
        flags = await page.evaluate("""() => ({
            loaded: Boolean(window.Clerk?.loaded),
            signedIn: Boolean(window.Clerk?.user)
        })""")
        return ("signed_in" if flags.get("signedIn") else "signed_out") if flags.get("loaded") else "unknown"

    @staticmethod
    async def _read_connection_state(frame: Frame) -> str:
        # Read native status only; do not open a kernel menu, start a runtime,
        # click reconnect or use an editable-session wait just to get status.
        signals = await frame.evaluate("""() => {
            const visible = e => e.getClientRects().length > 0;
            const text = Array.from(document.querySelectorAll(
                '[role="status"], [data-testid="backend-status"]'))
                .filter(visible).map(e => [e.innerText, e.getAttribute('title'),
                    e.getAttribute('aria-label')].filter(Boolean).join(' ')).join(' ');
            const editors = Array.from(document.querySelectorAll('.cm-content')).filter(visible);
            const hasEditor = editors.length > 0;
            const hasKernelControl = Array.from(document.querySelectorAll(
                '[data-testid="backend-status"], [data-testid="run-button"]')).some(visible);
            return {connecting: /connecting|reconnecting/i.test(text),
                disconnected: /disconnected|not connected|connection lost|kernel disconnected/i.test(text),
                unavailable: /kernel unavailable|runtime unavailable|session ended/i.test(text),
                nativeUI: hasEditor && hasKernelControl,
                editable: editors.some(e => e.isContentEditable)};
        }""")
        if signals.get("disconnected"):
            return "disconnected"
        if signals.get("connecting"):
            return "connecting"
        if signals.get("unavailable"):
            return "unavailable"
        # Absence of a warning is not independent process/network liveness proof.
        if not signals.get("nativeUI"):
            return "unknown"
        return "no_connection_warning" if signals.get("editable") else "read_only_preview"

    @staticmethod
    async def _read_native_sessions(frame: Frame) -> dict[str, Any]:
        """Official agent-discovery GET; never execute scratchpad/kernel code.

        Server reachability and its session inventory are additional evidence,
        not proof that a particular training subprocess is alive. Session IDs
        are intentionally not persisted: marimo renames them on reconnect.
        """
        return await frame.evaluate("""async () => {
            const ctrl = new AbortController();
            const timer = setTimeout(() => ctrl.abort(), 2000);
            try {
                const r = await fetch('/api/sessions', {
                    method: 'GET', credentials: 'same-origin', signal: ctrl.signal});
                if (!r.ok) return {http_status:r.status, inventory_verified:false};
                const data = await r.json();
                const valid = data !== null && typeof data === 'object' && !Array.isArray(data)
                    && Object.values(data).every(v => v && typeof v.filename==='string'
                        && typeof v.path==='string');
                return {http_status:r.status, inventory_verified:valid,
                    session_count:valid ? Object.keys(data).length : null};
            } catch (e) { return {inventory_verified:false, error_type:e.name}; }
            finally { clearTimeout(timer); }
        }""")

    async def _observe_target(self, page: Page, run_id: str,
                              target: ReconnectTarget) -> dict[str, Any]:
        started = time.monotonic()
        row: dict[str, Any] = {
            "observed_run_id": run_id, "session_url": target.session_url,
            "timestamp": _utc_now(), "read_only": True,
            "code_submitted": False, "compute_changed": False,
            "kernel_action_requested": False, "process_liveness_verified": False,
            "expected_execution_marker": target.execution_marker,
            "expected_execution_source_sha256": target.execution_source_sha256,
        }
        try:
            async def read_snapshot():
                if page.url != target.session_url:
                    await page.goto(target.session_url, wait_until="domcontentloaded",
                                    timeout=self.config.navigation_timeout_ms)
                auth = await self._auth_readiness(page)
                frame = await self._get_editor_frame(
                    page, require_editable=False, expected_marker=target.execution_marker)
                connection = await self._read_connection_state(frame)
                snapshot = await self._snapshot(frame, expected_marker=target.execution_marker)
                digest = (await self._read_owned_source_sha256(frame, target.execution_marker)
                          if target.execution_marker else None)
                native_sessions = await self._read_native_sessions(frame)
                return auth, connection, snapshot, digest, native_sessions

            # Bound the entire operation, including navigation, remount recovery,
            # DOM reads and source hashing, not only initial iframe readiness.
            auth, connection, snapshot, digest, native_sessions = await asyncio.wait_for(
                read_snapshot(), timeout=self.config.observation_ready_timeout)
            state = classify_observation(snapshot, target.execution_marker, connection)
            source_matches = (digest == target.execution_source_sha256
                              if target.execution_source_sha256 else None)
            if source_matches is False:
                state = "source_mismatch"
            marker_seen = bool(target.execution_marker and (
                _has_exact_execution_marker(snapshot.console, target.execution_marker)
                or _has_exact_execution_marker(snapshot.output, target.execution_marker)))
            _, console_artifacts, _ = _extract_artifacts(snapshot.console)
            _, output_artifacts, _ = _extract_artifacts(snapshot.output)
            row.update({
                "source_owned": target.execution_marker is not None,
                "authentication_state": auth,
                "native_server_sessions": native_sessions,
                "observed_execution_source_sha256": digest,
                "source_matches_saved_submission": source_matches,
                "connection_state": connection, "execution_state": state,
                "running_cells": snapshot.running_count, "stale_cells": snapshot.stale_count,
                "completion_marker_seen": marker_seen,
                "terminal_evidence_verified": state == "terminal_evidence_seen",
                "visible_error": snapshot.error or None, "console": snapshot.console,
                "raw_output": snapshot.output, "artifacts": console_artifacts + output_artifacts,
                "phase_summaries": phase_summaries(snapshot.console),
                "phase_summaries_are_saved_output_not_liveness_proof": True,
            })
        except (TimeoutError, asyncio.TimeoutError, PlaywrightError, RuntimeError) as exc:
            # Source absence, duplicate ownership, a disconnected preview or
            # navigation failure do not authorize restarting a cloud process.
            row.update({"source_owned": False, "connection_state": "unknown",
                        "execution_state": "observation_unavailable",
                        "terminal_evidence_verified": False,
                        "observation_error_type": type(exc).__name__,
                        "observation_error": self._redact(str(exc)) or
                            "Bounded status read expired; remote process state is unknown."})
        row["timestamp"] = _utc_now()
        row["observation_seconds"] = round(time.monotonic() - started, 3)
        return row

    async def observe_runs(self, targets: dict[str, ReconnectTarget], *,
                           watch_seconds: int = 0, interval_seconds: int = 30) -> dict[str, Any]:
        """Inspect multiple owned runs in one browser; never execute remote code.

        A point-in-time read returns without waiting for training to finish.
        Optional bounded watching keeps one profile/context and reads both arms,
        avoiding serial long-lived reconnect observers and browser restarts.
        """
        if not targets or len(targets) > 8:
            raise ValueError("Observe between one and eight saved runs at a time.")
        if watch_seconds < 0 or interval_seconds <= 0 or self.config.observation_ready_timeout <= 0:
            raise ValueError("Invalid observation bounds.")
        if (self.config.verify_gpu or self.config.secret_env_file or self.config.dataset_files
                or self.config.add_connection or self.config.capture_environment
                or self.config.store_source_snapshot):
            raise ValueError("Read-only observations cannot configure, upload or execute anything.")
        for target in targets.values():
            validate_session_url(target.session_url)
            if not target.execution_marker:
                raise ValueError("Read-only status requires a saved owned execution marker; refuse unscoped outputs.")
        self._begin_run("")
        self.source_mode = "read_only_observation"
        latest: dict[str, dict[str, Any]] = {}
        await self._emit("run_started", source_mode=self.source_mode,
                         observed_run_ids=list(targets), run_name=self.run_name,
                         events_path=self.events_path, status_path=self.status_path)
        try:
            async with async_playwright() as playwright:
                context = await self._launch_browser(playwright)
                try:
                    # One native profile owner; independent tabs, not competing
                    # Chromium processes or copies of authentication profiles.
                    pages = {url: await context.new_page()
                             for url in dict.fromkeys(t.session_url for t in targets.values())}
                    deadline = time.monotonic() + watch_seconds
                    while True:
                        for run_id, target in targets.items():
                            row = await self._observe_target(pages[target.session_url], run_id, target)
                            latest[run_id] = row
                            await self._emit("run_observation", **row)
                        if watch_seconds == 0 or time.monotonic() >= deadline:
                            break
                        await asyncio.sleep(min(interval_seconds, max(0, deadline - time.monotonic())))
                        if time.monotonic() >= deadline:
                            break
                finally:
                    await context.close()
            result = {"success": all(r.get("source_owned") and
                        r.get("source_matches_saved_submission") is not False for r in latest.values()),
                      "status": "observed", "run_id": self.run_id,
                      "source_mode": self.source_mode, "observations": latest,
                      "events_path": self.events_path, "status_path": self.status_path,
                      "manifest_path": self.manifest_path,
                      "finished_at": _utc_now(), "remote_actions_requested": False}
            result = self._redact(result)
            if self.manifest_path:
                fd = os.open(self.manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(result, stream, ensure_ascii=False)
                    stream.write("\n")
            await self._emit("run_finished", success=result["success"], status="observed", result=result)
            return result
        except (KeyboardInterrupt, asyncio.CancelledError):
            await self._emit("run_interrupted", success=False, status="interrupted",
                             remote_actions_requested=False)
            raise
        except Exception as exc:  # noqa: BLE001
            message = self._redact(str(exc))
            await self._emit("run_failed", success=False, status="observation_error",
                             error=message, remote_actions_requested=False)
            raise RuntimeError(message) from None
        finally:
            self._release_profile_lock()
            self._close_event_file()

    async def _interrupt_execution(self, frame: Frame, page: Page) -> bool:
        """Ask the marimo UI to stop a timed-out cell when possible."""

        selectors = [
            '[data-testid="interrupt-button"]',
            'button[aria-label*="interrupt" i]',
            'button[title*="interrupt" i]',
            'button[aria-label*="stop" i]',
            'button[title*="stop" i]',
        ]
        for root in (frame, page):
            for selector in selectors:
                locator = root.locator(selector).first
                with suppress(Exception):
                    if await locator.count() > 0 and await locator.is_visible():
                        await locator.click(timeout=2000)
                        await self._emit(
                            "execution_cancel_requested", source=selector
                        )
                        return True
        return False

    async def _wait_for_execution(
        self,
        frame: Frame,
        page: Page,
        timeout_seconds: int,
        *,
        baseline: _DOMSnapshot | None = None,
        require_change: bool = True,
        require_stale_cells_settled: bool = False,
        expected_marker: str | None = None,
    ) -> ExecutionWait:
        """Wait for a post-trigger DOM change and an idle transition.

        Existing output is treated as stale when direct code was injected. A run
        that never produces an observable state change is reported as a timeout
        instead of being marked successful.
        """

        if timeout_seconds <= 0:
            raise ValueError("Execution timeout must be greater than zero.")
        owned_reconnect = bool(
            expected_marker and not require_change and not require_stale_cells_settled
            and self.config.reconnects_run_id
            and self.config.reconnect_marker == expected_marker
            and self.config.expected_execution_source_sha256)
        initial = baseline or await self._snapshot(frame, expected_marker=expected_marker)
        if owned_reconnect:
            initial_source = initial.source_sha256 or await self._read_owned_source_sha256(frame, expected_marker)
            if initial_source != self.config.expected_execution_source_sha256:
                raise RuntimeError("Owned source differs before terminal observation")
        initial_terminal = initial if (owned_reconnect and not initial.running_count
            and not initial.error and (_has_exact_execution_marker(initial.console, expected_marker)
                                      or _has_exact_execution_marker(initial.output, expected_marker))) else None
        start = time.monotonic()
        saw_running = initial.running_count > 0
        observed_change = False
        last_signature: tuple[str, str, str, str, int] | None = None
        stable_polls = 0
        last_console = initial.console
        last_output = initial.output
        last_error = initial.error
        last_running = initial.running_count > 0
        last_snapshot = initial
        last_event_at = start
        execution_event_sent = False
        marker_event_sent = False

        await page.wait_for_timeout(min(1000, max(1, self.config.settle_ms)))
        while time.monotonic() - start < timeout_seconds:
            await self._remember_durable_session_url(page)
            snapshot = await self._snapshot(frame, expected_marker=expected_marker)
            last_snapshot = snapshot
            now = time.monotonic()
            if snapshot.console != last_console:
                await self._emit(
                    "log",
                    stream="stdout",
                    text=self._text_delta(last_console, snapshot.console),
                    full_text=snapshot.console,
                )
                last_console = snapshot.console
            if snapshot.output != last_output:
                await self._emit(
                    "log",
                    stream="output",
                    text=self._text_delta(last_output, snapshot.output),
                    full_text=snapshot.output,
                )
                last_output = snapshot.output
            if snapshot.error != last_error:
                await self._emit(
                    "log",
                    stream="error",
                    text=self._text_delta(last_error, snapshot.error),
                    full_text=snapshot.error,
                )
                last_error = snapshot.error
            running = snapshot.running_count > 0
            if running != last_running or now - last_event_at >= 5:
                await self._emit(
                    "progress",
                    running=running,
                    elapsed_seconds=round(now - start, 2),
                    output_chars=len(snapshot.console),
                    stale_cells=snapshot.stale_count,
                )
                last_running = running
                last_event_at = now
            changed = (
                snapshot.console != initial.console
                or snapshot.output != initial.output
                or snapshot.error != initial.error
                or snapshot.elapsed != initial.elapsed
            )
            observed_change = observed_change or changed
            if snapshot.running_count > 0:
                saw_running = True
                initial_terminal = None
                stable_polls = 0
            else:
                signature = (
                    snapshot.console,
                    snapshot.output,
                    snapshot.error,
                    snapshot.elapsed,
                    snapshot.running_count,
                )
                if signature == last_signature:
                    stable_polls += 1
                else:
                    stable_polls = 0
                last_signature = signature

            if (saw_running or changed) and not execution_event_sent:
                await self._emit(
                    "execution_started",
                    observed_running=saw_running,
                    observed_change=changed,
                )
                execution_event_sent = True

            if snapshot.error and (not require_change or changed or saw_running):
                await page.wait_for_timeout(self.config.settle_ms)
                await self._emit(
                    "execution_error",
                    error=snapshot.error,
                    elapsed_seconds=round(now - start, 2),
                )
                return ExecutionWait(
                    completed=True,
                    timed_out=False,
                    execution_started=saw_running or changed,
                    observed_change=observed_change,
                )

            marker_seen = expected_marker is None or (
                _has_exact_execution_marker(snapshot.console, expected_marker)
                or _has_exact_execution_marker(snapshot.output, expected_marker)
            )
            if expected_marker and marker_seen and not marker_event_sent:
                # Retain observed evidence immediately, before another DOM
                # transition can replace it. This is not yet idle admission.
                await self._emit("completion_marker_seen", expected_marker=expected_marker,
                                 full_text=snapshot.console + "\n" + snapshot.output,
                                 running_cells=snapshot.running_count,
                                 stale_cells=snapshot.stale_count,
                                 injected_source_sha256=self.injected_source_sha256)
                marker_event_sent = True
            terminal_candidate = snapshot if marker_seen else initial_terminal
            if (owned_reconnect and terminal_candidate is not None
                    and not snapshot.running_count):
                # A read-only preview may expose completed output, then erase
                # it during hydration. Bind that historical evidence to the
                # acknowledged source and two subsequent idle/error-free reads.
                # This never certifies a current GPU lease or submits code.
                source_before = await self._read_owned_source_sha256(frame, expected_marker)
                if source_before != self.config.expected_execution_source_sha256:
                    raise RuntimeError("Owned source differs before retaining terminal output")
                if not marker_event_sent:
                    await self._emit("completion_marker_seen", expected_marker=expected_marker,
                                     full_text=terminal_candidate.console + "\n" + terminal_candidate.output,
                                     running_cells=terminal_candidate.running_count,
                                     stale_cells=terminal_candidate.stale_count,
                                     injected_source_sha256=self.injected_source_sha256)
                    marker_event_sent = True
                await page.wait_for_timeout(self.config.settle_ms)
                after = await self._snapshot(frame, expected_marker=expected_marker)
                await page.wait_for_timeout(max(50, self.config.poll_interval_ms))
                final = await self._snapshot(frame, expected_marker=expected_marker)
                source_after = await self._read_owned_source_sha256(frame, expected_marker)
                if source_after != source_before:
                    raise RuntimeError("Owned source changed while retaining terminal output")
                if after.error or final.error:
                    raise RuntimeError("Visible error appeared while retaining terminal output")
                if not after.running_count and not final.running_count:
                    await self._emit("terminal_snapshot_retained",
                                     expected_marker=expected_marker,
                                     observed_execution_source_sha256=source_after,
                                     historical_completion_only=True,
                                     runtime_liveness_or_GPU_lease_verified=False)
                    await self._emit("execution_settled",
                                     elapsed_seconds=round(time.monotonic() - start, 2),
                                     stale_cells=final.stale_count)
                    return ExecutionWait(
                        completed=True, timed_out=False,
                        execution_started=saw_running or observed_change,
                        observed_change=observed_change,
                        terminal_snapshot=terminal_candidate,
                        terminal_source_sha256=source_after,
                    )
                initial_terminal = None
            if (
                marker_seen
                and not snapshot.running_count
                and (
                    not require_stale_cells_settled or snapshot.stale_count == 0
                )
                and (
                    (saw_running and stable_polls >= 1)
                    or (observed_change and stable_polls >= 2)
                    or (not require_change and stable_polls >= 2)
                )
            ):
                await page.wait_for_timeout(self.config.settle_ms)
                await self._emit(
                    "execution_settled",
                    elapsed_seconds=round(time.monotonic() - start, 2),
                    stale_cells=snapshot.stale_count,
                )
                return ExecutionWait(
                    completed=True,
                    timed_out=False,
                    execution_started=saw_running or observed_change,
                    observed_change=observed_change,
                )

            await page.wait_for_timeout(max(50, self.config.poll_interval_ms))

        logger.warning("Execution did not settle within %ss.", timeout_seconds)
        cancel_requested = False
        if self.config.cancel_on_timeout:
            cancel_requested = await self._interrupt_execution(frame, page)
        await self._emit(
            "execution_timeout",
            timeout_seconds=timeout_seconds,
            cancel_requested=cancel_requested,
            stale_cells=last_snapshot.stale_count,
        )
        return ExecutionWait(
            completed=False,
            timed_out=True,
            execution_started=saw_running or observed_change,
            observed_change=observed_change,
        )

    def _gpu_preflight_code(self) -> str:
        return f"""
import torch as _molab_torch
if not _molab_torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable in the Molab runtime")
_molab_device = _molab_torch.device("cuda")
_molab_x = _molab_torch.randn((2, 2), device=_molab_device, requires_grad=True)
_molab_loss = (_molab_x @ _molab_x).sum()
_molab_loss.backward()
_molab_torch.cuda.synchronize()
print(
    "{GPU_PREFLIGHT_MARKER} "
    f"name={{_molab_torch.cuda.get_device_name(0)}} "
    f"capability={{_molab_torch.cuda.get_device_capability(0)}} "
    f"torch={{_molab_torch.__version__}} "
    f"cuda={{_molab_torch.version.cuda}}"
)
""".strip()

    def _with_gpu_preflight(self, code: str) -> str:
        """Insert the preflight after a module docstring and future imports."""

        return _insert_prelude_after_future_imports(
            code,
            self._gpu_preflight_code(),
        )

    def _runtime_environment_code(self) -> str:
        """Build a machine-readable report of the pre-run Python environment."""

        return f"""
import importlib.metadata as _molab_metadata
import json as _molab_json
import platform as _molab_platform
import sys as _molab_sys

_molab_packages = []
_molab_packages_skipped = 0
for _molab_distribution in _molab_metadata.distributions():
    try:
        _molab_name = _molab_distribution.metadata.get("Name")
        _molab_version = _molab_distribution.version
    except Exception:
        _molab_packages_skipped += 1
        continue
    if _molab_name:
        _molab_packages.append(f"{{_molab_name}}=={{_molab_version}}")
_molab_packages.sort(key=str.casefold)
print(
    {ARTIFACT_MARKER!r} + " " + _molab_json.dumps(
        {{
            "name": "runtime_environment",
            "value": {{
                "capture_stage": "before_user_code",
                "python": _molab_sys.version,
                "implementation": _molab_sys.implementation.name,
                "platform": _molab_platform.platform(),
                "packages": _molab_packages,
                "package_scan_skipped": _molab_packages_skipped,
            }},
        }},
        sort_keys=True,
    )
)
""".strip()

    def _with_environment_capture(self, code: str) -> str:
        """Insert the optional pre-run environment report into the code cell."""

        return _insert_prelude_after_future_imports(
            code,
            self._runtime_environment_code(),
        )

    async def _extract_results(
        self,
        frame: Frame,
        page: Page,
        session_url: str,
        gpu_info: str,
        wait_result: ExecutionWait,
        timeout_seconds: int,
        *,
        expect_execution_marker: bool = False,
        expected_marker: str | None = None,
        warnings: list[str] | None = None,
    ) -> ExecutionResult:
        snapshot = await self._snapshot(frame, expected_marker=expected_marker if expect_execution_marker else None)
        observed_source_sha256 = None
        if expect_execution_marker and expected_marker:
            observed_source_sha256 = await self._read_owned_source_sha256(frame, expected_marker)
            if (self.injected_source_sha256 is not None
                    and observed_source_sha256 != self.injected_source_sha256):
                raise RuntimeError("Owned source changed after submission; refuse terminal admission")
            if (self.config.expected_execution_source_sha256 is not None
                    and observed_source_sha256 != self.config.expected_execution_source_sha256):
                raise RuntimeError("Owned source differs from the saved submission; refuse terminal admission")
        if wait_result.terminal_snapshot is not None:
            retained = wait_result.terminal_snapshot
            if not (expect_execution_marker and isinstance(expected_marker, str)
                    and bool(expected_marker)
                    and wait_result.completed and not wait_result.timed_out
                    and self.config.reconnects_run_id
                    and self.config.reconnect_marker == expected_marker
                    and observed_source_sha256 == wait_result.terminal_source_sha256
                    == self.config.expected_execution_source_sha256
                    and not snapshot.running_count and not snapshot.error
                    and not retained.running_count and not retained.error
                    and (_has_exact_execution_marker(retained.console, expected_marker)
                         or _has_exact_execution_marker(retained.output, expected_marker))):
                raise RuntimeError("Retained terminal output no longer has matching owned idle source")
            snapshot = _DOMSnapshot(
                running_count=0, console=retained.console, output=retained.output,
                error="", elapsed=retained.elapsed, stale_count=snapshot.stale_count,
            )
            warnings = list(warnings or []) + [
                ("Terminal output retained across read-only page hydration; historical completion only, "
                 "not current runtime liveness or GPU lease verification.")
            ]
        if expect_execution_marker:
            # A finished observer may see no output change. Preserve its actual
            # terminal snapshot before display cleanup without claiming startup.
            await self._emit(
                "execution_evidence", expected_marker=expected_marker,
                full_text=snapshot.console + "\n" + snapshot.output,
                observed_execution_source_sha256=observed_source_sha256,
            )
        console_text = snapshot.console
        output_text = snapshot.output
        console_text, console_artifacts, artifact_warnings = _extract_artifacts(
            console_text
        )
        output_text, output_artifacts, output_artifact_warnings = _extract_artifacts(
            output_text
        )
        artifacts = console_artifacts + output_artifacts
        result_warnings = list(warnings or [])
        result_warnings.extend(artifact_warnings)
        result_warnings.extend(output_artifact_warnings)
        error_text = snapshot.error or None
        if error_text is None and "Traceback (most recent call last)" in console_text:
            error_text = console_text
        gpu_verified = (
            GPU_PREFLIGHT_MARKER in console_text
            or GPU_PREFLIGHT_MARKER in output_text
        )
        marker = expected_marker or EXECUTION_MARKER
        execution_verified = (_has_exact_execution_marker(console_text, marker)
                              or _has_exact_execution_marker(output_text, marker))
        if execution_verified:
            console_text = re.sub(
                rf"(?m)^\s*{re.escape(marker)}\s*$\n?",
                "",
                console_text,
            ).strip()
            output_text = re.sub(
                rf"(?m)^\s*{re.escape(marker)}\s*$\n?",
                "",
                output_text,
            ).strip()
        if expect_execution_marker and not execution_verified and error_text is None:
            error_text = (
                "The completion marker was not observed; execution cannot be "
                "confirmed from the remote editor."
            )
        if self.config.verify_gpu and not gpu_verified and error_text is None:
            error_text = (
                "GPU preflight did not emit its completion marker; "
                "the selected GPU runtime is unverified."
            )
        if wait_result.timed_out:
            timeout_message = (
                "Execution timed out after "
                f"{timeout_seconds}s without a confirmed idle transition."
            )
            error_text = (
                f"{error_text}\n{timeout_message}" if error_text else timeout_message
            )

        screenshot_path = None
        if self.config.capture_screenshot and not self.config.secret_env_file:
            screenshot_path = self.config.screenshot_path
            if screenshot_path is None:
                screenshot_path = str(DEFAULT_SCREENSHOT_DIR / f"molab_run_{time.time_ns()}.png")
            try:
                Path(screenshot_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
                await page.screenshot(path=screenshot_path)
            except Exception as exc:  # noqa: BLE001
                result_warnings.append(f"Screenshot capture failed: {type(exc).__name__}")
                screenshot_path = None

        if wait_result.timed_out:
            status = "timeout"
        elif error_text:
            status = "error"
        else:
            status = "success"
        return ExecutionResult(
            success=status == "success",
            status=status,
            stdout=console_text,
            output=output_text,
            error=error_text,
            elapsed_time=snapshot.elapsed or None,
            screenshot_path=screenshot_path,
            session_url=session_url,
            gpu_info=gpu_info,
            timed_out=wait_result.timed_out,
            execution_started=wait_result.execution_started,
            execution_verified=execution_verified if expect_execution_marker else None,
            # An owned reconnect may retain the original CUDA proof without
            # injecting another probe into a valuable running notebook.
            gpu_verified=gpu_verified if (self.config.verify_gpu or
                (self.config.reconnects_run_id and gpu_verified)) else None,
            warnings=result_warnings,
            artifacts=artifacts,
            stale_cells_remaining=snapshot.stale_count,
            observed_execution_source_sha256=observed_source_sha256,
        )

    async def run(
        self,
        code: str = "",
        session_url: str | None = None,
    ) -> ExecutionResult:
        """Run code or an existing Molab session and return a structured result."""

        self._begin_run(code)
        self.source_url = session_url
        self.active_session_url = session_url
        native_github_preview = _is_molab_github_preview(session_url)
        if native_github_preview:
            self.source_mode = "molab_github_preview"
        await self._emit(
            "run_started",
            code_chars=len(code),
            source_sha256=self.source_sha256,
            source_url=self.source_url,
            source_snapshot_path=self.source_snapshot_path,
            capture_environment=self.config.capture_environment,
            session_url=session_url,
            source_mode=("molab_github_preview" if native_github_preview else None),
            reconnects_run_id=self.config.reconnects_run_id,
            reconnect_execution_marker=self.config.reconnect_marker,
            add_connection=self.config.add_connection,
            run_name=self.run_name,
            metadata=self.metadata,
            dataset_uploads=[
                item.manifest_entry() for item in self.config.dataset_files
            ],
            events_path=self.events_path,
            manifest_path=self.manifest_path,
            status_path=self.status_path,
        )
        try:
            if self.config.timeout <= 0:
                raise ValueError("Execution timeout must be greater than zero.")
            if self.config.dataset_upload_timeout <= 0:
                raise ValueError("Dataset upload timeout must be greater than zero.")
            if self.config.connection_timeout <= 0:
                raise ValueError("Connection setup timeout must be greater than zero.")
            if (self.config.verify_gpu and self._gpu_target_name() is None
                    and not (session_url and self.config.preserve_existing_session)):
                raise ValueError("--verify-gpu requires a GPU selection.")
            if self.config.verify_gpu and not code.strip():
                raise ValueError(
                    "--verify-gpu requires direct code or a source that resolves to code; "
                    "an existing session URL cannot be preflighted safely."
                )
            if self.config.capture_environment and not code.strip():
                raise ValueError(
                    "--capture-environment requires executable source; "
                    "an existing session URL cannot be captured safely."
                )
            if not code.strip() and session_url is None:
                raise ValueError(
                    "MolabRunner.run requires code or an existing session_url."
                )
            code = _ensure_code_size(code, self.config.max_code_chars)
            run_code = code
            if self.config.capture_environment:
                run_code = self._with_environment_capture(run_code)
            if self.config.verify_gpu:
                run_code = self._with_gpu_preflight(run_code)
            execution_marker = f"{EXECUTION_MARKER}:{self.run_id}"
            if run_code.strip():
                run_code = _append_execution_marker(run_code, execution_marker)
            _ensure_code_size(run_code, self.config.max_code_chars)
            target_url = session_url or f"{self.config.base_url}/new"
            context: BrowserContext | None = None
            warnings: list[str] = []
            if native_github_preview:
                warnings.append(
                    "Native GitHub preview execution has no injected runner "
                    "completion marker; success requires an observed run, no "
                    "remaining stale cells, settled execution, and no visible error."
                )
            if self.config.reconnects_run_id and not self.config.reconnect_marker:
                warnings.append(
                    "The original run has no runner completion marker. The result "
                    "reflects the current notebook state and cannot be tied to a "
                    "specific execution with certainty."
                )

            async with async_playwright() as playwright:
                try:
                    await self._emit("browser_starting", headless=self.config.headless)
                    context = await self._launch_browser(playwright)
                    page = (
                        context.pages[0]
                        if context.pages
                        else await context.new_page()
                    )
                    logger.info("Navigating to %s", target_url)
                    await self._emit("navigation_started", url=target_url)
                    await page.goto(
                        target_url,
                        wait_until="domcontentloaded",
                        timeout=self.config.navigation_timeout_ms,
                    )
                    self.active_session_url = page.url
                    with suppress(Exception):
                        # Source-complete previews are not authenticated/live
                        # session readiness. The write path also requires the
                        # existing native editable-editor checks below.
                        await self._auth_readiness(page)
                    await self._emit("session_ready", url=page.url)

                    run_it_now = page.get_by_role(
                        "button", name=re.compile("run it now", re.IGNORECASE)
                    )
                    if (
                        not self.config.preserve_existing_session
                        and await run_it_now.count() > 0
                    ):
                        logger.info("Starting the Molab notebook.")
                        await run_it_now.first.click()
                        await page.wait_for_timeout(2000)
                        self.active_session_url = page.url
                        await self._emit("notebook_started", url=page.url)

                    if self.config.preserve_existing_session:
                        gpu_info = "Existing session (compute selection unchanged)"
                        logger.info(
                            "Reattaching without changing the existing compute resource."
                        )
                    else:
                        gpu_info = await self._attach_gpu(page)
                    await self._emit("compute_ready", gpu_info=gpu_info)
                    require_editable = bool(run_code.strip() or self.config.dataset_files
                                            or self.config.add_connection or self.config.secret_env_file)
                    frame = await self._get_editor_frame(
                        page,
                        require_editable=require_editable,
                        expected_marker=(
                            self.config.reconnect_marker if not run_code.strip() else None
                        ),
                    )
                    await self._emit("editor_ready")
                    await self._configure_requested_secret(frame, page)
                    await self._upload_datasets(frame, page)
                    if self.config.add_connection:
                        await self._open_connection_wizard(frame, page)
                        frame = await self._get_editor_frame(page, require_editable=True)

                    # The same timeout applies to injected runs and native
                    # session URLs so --stream can watch a long notebook.
                    execution_timeout = self.config.timeout

                    if run_code.strip():
                        await self._emit(
                            "code_submitting",
                            code_chars=len(run_code),
                            verify_gpu=self.config.verify_gpu,
                        )
                        baseline = await self._snapshot(frame)
                        if self.config.append_code_cell:
                            await self._create_code_cell(frame, page)
                        await self._insert_code(
                            frame,
                            page,
                            run_code,
                            last_cell=self.config.append_code_cell,
                        )
                        self.injected_source_sha256 = hashlib.sha256(run_code.encode("utf-8")).hexdigest()
                        observed_hash = await self._read_owned_source_sha256(frame, execution_marker)
                        if observed_hash != self.injected_source_sha256:
                            raise RuntimeError("Native source differs before submission; refuse execution")
                        await self._emit("code_acknowledged", execution_marker=execution_marker,
                                         injected_source_sha256=self.injected_source_sha256,
                                         observed_execution_source_sha256=observed_hash)
                        baseline = await self._snapshot(frame, expected_marker=execution_marker)
                        await self._execute_cell(
                            frame,
                            last_cell=self.config.append_code_cell,
                            expected_marker=execution_marker,
                        )
                        await self._emit("execution_triggered")
                        wait_result = await self._wait_for_execution(
                            frame,
                            page,
                            execution_timeout,
                            baseline=baseline,
                            require_change=True,
                            expected_marker=execution_marker,
                        )
                    else:
                        logger.info("Waiting for the existing notebook to settle.")
                        await self._emit("notebook_settle_wait")
                        if (
                            native_github_preview
                            and not self.config.preserve_existing_session
                        ):
                            logger.info(
                                "Waiting for the kernel, then running stale cells."
                            )
                            await self._emit("notebook_run_wait")
                            baseline = await self._run_stale_cells(frame, page)
                        else:
                            baseline = None
                        wait_result = await self._wait_for_execution(
                            frame,
                            page,
                            execution_timeout,
                            baseline=baseline,
                            require_change=(
                                native_github_preview
                                and not self.config.preserve_existing_session
                            ),
                            require_stale_cells_settled=(
                                native_github_preview
                                and not self.config.preserve_existing_session
                            ),
                            expected_marker=self.config.reconnect_marker,
                        )

                    self.active_session_url = page.url
                    result = await self._extract_results(
                        frame,
                        page,
                        page.url,
                        gpu_info,
                        wait_result,
                        execution_timeout,
                        expect_execution_marker=(
                            bool(run_code.strip())
                            or self.config.reconnect_marker is not None
                        ),
                        expected_marker=(
                            execution_marker
                            if run_code.strip()
                            else self.config.reconnect_marker
                        ),
                        warnings=warnings,
                    )
                    result = self._decorate_result(result)
                    await self._emit(
                        "run_finished",
                        success=result.success,
                        status=result.status,
                        result=result.to_dict(),
                    )
                    return result
                finally:
                    if context is not None:
                        logger.info("Closing Chromium context.")
                        with suppress(Exception):
                            await context.close()
                    self._release_profile_lock()
        except (KeyboardInterrupt, asyncio.CancelledError):
            message = "Execution interrupted by the caller."
            failure = self._decorate_result(
                _failure_result("interrupted", message)
            )
            with suppress(Exception):
                await self._emit(
                    "run_interrupted",
                    success=False,
                    status=failure.status,
                    error=message,
                    result=failure.to_dict(),
                )
            raise
        except Exception as exc:  # noqa: BLE001
            message = self._redact(str(exc))
            failure = self._decorate_result(
                _failure_result("launcher_error", message)
            )
            await self._emit(
                "run_failed",
                success=False,
                status=failure.status,
                error=message,
                result=failure.to_dict(),
            )
            raise RuntimeError(message) from None
        finally:
            self._close_event_file()


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def inspect_run(
    run_id: str,
    run_dir: str,
    *,
    follow: bool = False,
    follow_timeout: int = 3600,
) -> int:
    """Print a run's latest state, or follow its append-only event log."""

    if not re.fullmatch(r"[0-9a-fA-F]{32}", run_id):
        print(
            "Run ID must be a 32-character hexadecimal identifier.",
            file=sys.stderr,
        )
        return 2
    run_id = run_id.lower()
    directory = Path(run_dir).expanduser()
    events_path = directory / f"run_{run_id}.jsonl"
    manifest_path = directory / f"run_{run_id}.json"
    status_path = directory / f"run_{run_id}.status.json"

    def read_json(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Run record is not a JSON object: {path}")
        return payload

    terminal_events = {"run_finished", "run_failed", "run_interrupted"}
    try:
        if not any(
            path.is_file() for path in (events_path, manifest_path, status_path)
        ):
            print(
                f"No local run records found for {run_id} in {directory}.",
                file=sys.stderr,
            )
            return 1

        if follow:
            if not events_path.is_file():
                print(f"Run event log not found: {events_path}", file=sys.stderr)
                return 1
            follow_started = time.monotonic()
            with events_path.open("r", encoding="utf-8") as events:
                while True:
                    if time.monotonic() - follow_started >= follow_timeout:
                        print(
                            f"Stopped following after {follow_timeout}s without a terminal event.",
                            file=sys.stderr,
                        )
                        return 124
                    line_start = events.tell()
                    line = events.readline()
                    if line and not line.endswith("\n"):
                        events.seek(line_start)
                        time.sleep(0.25)
                        continue
                    if line:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if (
                            isinstance(event, dict)
                            and event.get("event") in terminal_events
                        ):
                            final = read_json(manifest_path) or event
                            return 0 if final.get("success") is True else 1
                        continue

                    status = read_json(status_path)
                    manifest = read_json(manifest_path)
                    if (
                        (status and status.get("event") in terminal_events)
                        or (manifest and manifest.get("finished_at"))
                    ):
                        final = manifest or status or {}
                        return 0 if final.get("success") is True else 1
                    time.sleep(0.25)

        status = read_json(status_path)
        manifest = read_json(manifest_path)
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "status": status,
                    "manifest": manifest,
                    "events_path": str(events_path) if events_path.exists() else None,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1


def load_reconnect_target(run_id: str, run_dir: str) -> ReconnectTarget:
    """Resolve a saved Molab URL and completion marker from a local run."""

    if not re.fullmatch(r"[0-9a-fA-F]{32}", run_id):
        raise ValueError("Run ID must be a 32-character hexadecimal identifier.")
    normalized_id = run_id.lower()
    directory = Path(run_dir).expanduser()

    def read_object(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            logger.warning("Ignoring incomplete run record %s: %s", path, exc)
            return None
        except (OSError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not read {path}: {exc}") from exc
        if not isinstance(value, dict):
            raise TypeError(f"Run record is not a JSON object: {path}")
        return value

    def read_record(target_id: str) -> dict[str, Any] | None:
        events_path = directory / f"run_{target_id}.jsonl"
        manifest_path = directory / f"run_{target_id}.json"
        status_path = directory / f"run_{target_id}.status.json"
        if not any(path.is_file() for path in (events_path, manifest_path, status_path)):
            return None

        events: list[dict[str, Any]] = []
        if events_path.is_file():
            try:
                lines = events_path.read_bytes().splitlines(keepends=True)
            except OSError as exc:
                raise ValueError(f"Could not read {events_path}: {exc}") from exc
            for index, line in enumerate(lines):
                try:
                    event = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    # A hard power loss can leave only the final JSONL record partial.
                    if index == len(lines) - 1 and not line.endswith(b"\n"):
                        break
                    raise ValueError(
                        f"Invalid event record in {events_path} at line {index + 1}."
                    ) from exc
                if not isinstance(event, dict):
                    raise TypeError(
                        f"Invalid event record in {events_path} at line {index + 1}."
                    )
                event_id = event.get("run_id")
                if event_id is not None and str(event_id).lower() != target_id:
                    raise ValueError(f"Run event ID does not match {target_id}.")
                events.append(event)

        manifest = read_object(manifest_path)
        status = read_object(status_path)
        started = next(
            (event for event in events if event.get("event") == "run_started"),
            None,
        )
        if started is None and status:
            started = {
                key: status[key]
                for key in (
                    "reconnects_run_id",
                    "reconnect_execution_marker",
                    "execution_marker",
                    "source_mode",
                    "code_chars",
                )
                if key in status
            }
        if started is None:
            started = {}
        if manifest:
            for key in (
                "reconnects_run_id",
                "reconnect_execution_marker",
                "execution_marker",
            ):
                if key not in started and key in manifest:
                    started[key] = manifest[key]
        return {
            "events": events,
            "manifest": manifest,
            "status": status,
            "started": started,
        }

    current = read_record(normalized_id)
    if current is None:
        raise ValueError(
            f"No local run records found for {normalized_id} in {directory}."
        )

    # A reconnect can itself be interrupted. Follow observer links so a later
    # reconnect still finds the original run's completion marker.
    lineage: list[tuple[str, dict[str, Any]]] = [(normalized_id, current)]
    visited = {normalized_id}
    while len(lineage) < 32:
        started = lineage[-1][1]["started"]
        parent_id = started.get("reconnects_run_id") if started else None
        if not isinstance(parent_id, str) or not re.fullmatch(
            r"[0-9a-fA-F]{32}", parent_id
        ):
            break
        parent_id = parent_id.lower()
        if parent_id in visited:
            raise ValueError("Reconnect run records contain a parent cycle.")
        parent = read_record(parent_id)
        if parent is None:
            break
        lineage.append((parent_id, parent))
        visited.add(parent_id)

    session_url: str | None = None
    saw_url_candidate = False
    for _, record in lineage:
        url_candidates: list[str] = []
        events = record["events"]
        for event in events:
            if event.get("event") in {"session_ready", "notebook_started", "session_identified"}:
                event_url = event.get("url")
                if isinstance(event_url, str) and event_url.strip():
                    url_candidates.append(event_url.strip())
            result = event.get("result")
            if isinstance(result, dict):
                event_url = result.get("session_url")
                if isinstance(event_url, str) and event_url.strip():
                    url_candidates.append(event_url.strip())
        for item in (record["status"], record["manifest"]):
            if item is None:
                continue
            result = item.get("result")
            event_url = result.get("session_url") if isinstance(result, dict) else None
            if not event_url:
                event_url = item.get("session_url")
            if isinstance(event_url, str) and event_url.strip():
                url_candidates.append(event_url.strip())
        started = record["started"]
        if started:
            event_url = started.get("session_url")
            if isinstance(event_url, str) and event_url.strip():
                url_candidates.append(event_url.strip())
        saw_url_candidate = saw_url_candidate or bool(url_candidates)
        valid_urls = []
        for candidate in url_candidates:
            parsed = urllib.parse.urlsplit(candidate)
            if (
                parsed.scheme == "https"
                and parsed.hostname == "molab.marimo.io"
                and parsed.username is None
                and parsed.password is None
                and (
                    re.fullmatch(r"/notebooks/nb_[A-Za-z0-9_-]+/?", parsed.path)
                    or parsed.path.startswith("/github/")
                )
            ):
                valid_urls.append(candidate)
        if valid_urls:
            session_url = valid_urls[-1]
            break
    if session_url is None:
        if not saw_url_candidate:
            raise ValueError(
                "The saved run has no Molab session URL. It may have stopped before "
                "Molab created a notebook session."
            )
        raise ValueError(
            "The saved run has no valid durable Molab notebook URL. The /new "
            "route cannot reconnect to the original execution; refusing to open "
            "a fresh page. Leave a live observer untouched, or recover the "
            "verified checkpoint after the original session ends."
        )
    parsed_url = urllib.parse.urlsplit(session_url)
    if parsed_url.path.startswith("/github/") or any(
        record["started"]
        and record["started"].get("source_mode") == "molab_github_preview"
        for _, record in lineage
    ):
        raise ValueError(
            "This run used Molab's native GitHub preview route, which does not "
            "identify a reusable live notebook session. Reconnect to a runner-"
            "created session or an explicit Molab notebook URL instead."
        )

    marker: str | None = None
    marker_pattern = re.compile(
        rf"^{re.escape(EXECUTION_MARKER)}:([0-9a-fA-F]{{32}})$"
    )
    for source_id, record in lineage:
        started = record["started"]
        manifest = record["manifest"]
        explicit_marker = (
            (
                started.get("reconnect_execution_marker")
                or started.get("execution_marker")
            )
            if started
            else None
        ) or (manifest.get("reconnect_execution_marker") if manifest else None)
        if isinstance(explicit_marker, str) and marker_pattern.fullmatch(
            explicit_marker
        ):
            marker = explicit_marker
            break
        has_injected_code = bool(
            (
                started
                and isinstance(started.get("code_chars"), int)
                and started["code_chars"] > 0
            )
            or any(
                event.get("event") == "execution_triggered"
                for event in record["events"]
            )
            or (manifest and manifest.get("source_sha256"))
        )
        if has_injected_code:
            marker = f"{EXECUTION_MARKER}:{source_id}"
            break

    submitted_hash = None
    for _, record in lineage:
        for event in record["events"]:
            if event.get("event") == "code_acknowledged" and event.get("execution_marker") == marker:
                value = event.get("injected_source_sha256")
                if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
                    if submitted_hash is not None and submitted_hash != value:
                        raise ValueError("Saved source acknowledgements disagree.")
                    submitted_hash = value
    return ReconnectTarget(session_url=session_url, execution_marker=marker,
                           execution_source_sha256=submitted_hash)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Python code or notebooks on Molab.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  molab_runner.py --code "print('hello')" --gpu none --json
  molab_runner.py --file train.py --verify-gpu --stream --run-dir molab_runs
  molab_runner.py --file train.py --dataset data.csv --dataset labels.parquet --json
  molab_runner.py --session-url https://molab.marimo.io/notebooks/nb_... --file train.py
  molab_runner.py --file train.py --add-connection --no-headless --stream
  molab_runner.py --file train.py --verify-gpu --timeout 600 --json
  molab_runner.py --file train.py --capture-environment --json
  molab_runner.py --url https://github.com/org/repo/blob/main/notebook.ipynb --json
  molab_runner.py --url https://github.com/org/repo/blob/main/notebook.py --github-preview --stream
  molab_runner.py --inspect-run RUN_ID --follow-run --run-dir molab_runs
  molab_runner.py --reconnect-run RUN_ID --timeout 3600 --stream
""",
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=None,
        help="Input Python file, code string, or URL.",
    )
    parser.add_argument("--diagnose-ui", action="store_true", help="Read editor and bundle-upload metadata without submitting code.")
    parser.add_argument(
        "-f",
        "--file",
        dest="file_path",
        help="Local or remote Python, marimo, or Jupyter notebook.",
    )
    parser.add_argument("-c", "--code", dest="code_str", help="Python source string.")
    parser.add_argument(
        "-u",
        "--url",
        dest="url",
        help="Public source URL or an existing Molab notebook URL.",
    )
    parser.add_argument(
        "--session-url",
        help=(
            "Existing Molab notebook to run source in. The runner adds a new cell "
            "so existing connection and setup cells stay intact."
        ),
    )
    parser.add_argument(
        "--add-connection",
        action="store_true",
        help=(
            "Open Molab's Add Connection dialog before execution. Requires "
            "--no-headless so provider credentials or OAuth stay in the Molab UI."
        ),
    )
    parser.add_argument(
        "--connection-timeout",
        type=_positive_int,
        default=900,
        help="Seconds to wait for Add Connection setup (default: 900).",
    )
    parser.add_argument(
        "--secret-env-file",
        help="Read one key from this local dotenv file into Molab's protected Secrets UI; never upload the file.",
    )
    parser.add_argument(
        "--secret-key", default="HF_TOKEN",
        help="Only this dotenv key is configured (default: HF_TOKEN). Requires --secret-env-file.",
    )
    parser.add_argument(
        "--github-preview",
        action="store_true",
        help=(
            "Open a GitHub blob URL through Molab's native preview route to "
            "retain repository files; requires a GitHub blob URL."
        ),
    )
    parser.add_argument(
        "--gpu",
        default="blackwell",
        help="GPU alias (blackwell), exact Molab label, or none.",
    )
    parser.add_argument(
        "--verify-gpu",
        action="store_true",
        help="Run a tiny CUDA forward/backward preflight before user code.",
    )
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Chromium headlessly (default: true).",
    )
    parser.add_argument(
        "-o",
        "--output-screenshot",
        dest="screenshot_path",
        help="Path for the execution screenshot.",
    )
    parser.add_argument(
        "--no-screenshot", action="store_true",
        help="Disable screenshots; automatically enforced when setting a protected secret.",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=_positive_int,
        default=120,
        help="Execution timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--profile-dir",
        default=str(DEFAULT_PROFILE_DIR),
        help="Persistent Chromium profile directory.",
    )
    parser.add_argument(
        "--executable-path",
        default="/usr/bin/chromium",
        help="Chromium executable path.",
    )
    parser.add_argument(
        "--remote-max-mb",
        type=_positive_int,
        default=10,
        help="Maximum source size for local/remote inputs in MiB.",
    )
    parser.add_argument(
        "--dataset",
        dest="dataset_paths",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "Local data file to upload through Molab's Files panel before "
            "execution. Repeat for multiple files."
        ),
    )
    parser.add_argument(
        "--dataset-upload-timeout",
        type=_positive_int,
        default=300,
        help="Seconds to wait for Molab to confirm dataset uploads (default: 300).",
    )
    parser.add_argument(
        "--max-code-chars",
        type=_positive_int,
        default=DEFAULT_MAX_CODE_CHARS,
        help="Maximum source characters sent to CodeMirror.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Directory for a JSONL event stream and final run manifest.",
    )
    parser.add_argument(
        "--inspect-run",
        metavar="RUN_ID",
        help="Read status and results for a local run without launching Molab.",
    )
    parser.add_argument(
        "--reconnect-run",
        metavar="RUN_ID",
        help=(
            "Start a new observer for the Molab session saved in a prior local run; "
            "does not resubmit its code."
        ),
    )
    parser.add_argument(
        "--status-run", action="append", default=[], metavar="RUN_ID",
        help="Read current owned-run status, then return; repeat for both arms in one browser. Never executes code.",
    )
    parser.add_argument(
        "--watch-seconds", type=_positive_int,
        help="With --status-run, keep one read-only multi-run observer for this many seconds.",
    )
    parser.add_argument(
        "--status-interval", type=_positive_int, default=30,
        help="Seconds between --status-run watch snapshots (default: 30).",
    )
    parser.add_argument(
        "--status-ready-timeout", type=_positive_int, default=20,
        help="Bounded frame/source readiness per status snapshot (default: 20 seconds).",
    )
    parser.add_argument(
        "--follow-run",
        action="store_true",
        help=(
            "With --inspect-run, print events until the run reaches "
            "a terminal state."
        ),
    )
    parser.add_argument(
        "--follow-timeout",
        type=_positive_int,
        default=None,
        help=(
            "Maximum seconds to wait for --follow-run to reach a terminal event "
            "(default: 3600)."
        ),
    )
    parser.add_argument(
        "--snapshot-source",
        action="store_true",
        help=(
            "Store the resolved executable source as a private run artifact; "
            "requires --run-dir or --stream and may preserve secrets in source."
        ),
    )
    parser.add_argument(
        "--capture-environment",
        action="store_true",
        help=(
            "Capture Python, platform, and installed package versions as a "
            "runtime_environment artifact before user code."
        ),
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Short experiment or run label stored in events and manifest.",
    )
    parser.add_argument(
        "--metadata",
        default="{}",
        help='JSON object of reproducibility fields, e.g. {"seed":42}.',
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Print newline-delimited JSON progress/log events and final result.",
    )
    parser.add_argument(
        "--stream-full", action="store_true",
        help="With --stream, include full repeated output on stdout; full evidence is always retained on disk.",
    )
    parser.add_argument(
        "--no-cancel-on-timeout",
        action="store_true",
        help="Leave a timed-out remote cell running instead of requesting interrupt.",
    )
    parser.add_argument(
        "--cancel-on-timeout", action="store_true",
        help="Explicitly request interruption on an execution deadline; default leaves the cloud job untouched.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Print exactly one structured JSON result.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logs on stderr.",
    )
    return parser.parse_args()


async def _diagnose_existing_ui(args: argparse.Namespace) -> dict[str, Any]:
    """Inspect native UI structure without returning notebook source or credentials."""
    client = MolabRunner(MolabConfig(
        gpu="none", profile_dir=args.profile_dir, executable_path=args.executable_path,
        headless=args.headless, capture_screenshot=False,
    ))
    context = None
    try:
        async with async_playwright() as playwright:
            context = await client._launch_browser(playwright)
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto(args.session_url, wait_until="domcontentloaded", timeout=60000)
            frame = await client._get_editor_frame(page, require_editable=False)
            report = await frame.evaluate("""async () => {
                const editors = await Promise.all([...document.querySelectorAll('.cm-content')].map(async (e, i) => {
                    const view = e.cmTile?.view || e.cmView?.view;
                    const text = view?.state?.doc?.toString() || e.innerText || '';
                    const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
                    return {index:i, editable:e.isContentEditable, view_found:!!view,
                        readonly:view?.state?.readOnly ?? null, doc_chars:text.length,
                        rendered_chars:(e.innerText || '').length,
                        sha256:[...new Uint8Array(digest)].map(b=>b.toString(16).padStart(2,'0')).join(''),
                        markers:[...text.matchAll(/__MOLAB_EXECUTION_OK__:[a-f0-9]{32}/g)].map(m=>m[0]),
                        editor_keys:Object.keys(e).filter(k=>/^cm|react/i.test(k)),
                        in_cell:!!e.closest('.marimo-cell')};
                }));
                const response = await fetch('/api/files/list_files', {method:'POST', credentials:'same-origin',
                    headers:{'Content-Type':'application/json'},body:JSON.stringify({})});
                const listing = response.ok ? await response.json() : {};
                return {editors, files_http:response.status,
                    bundle_files:(listing.files || []).filter(f=>f.name?.startsWith('molab_pack')).map(f=>({
                        name:f.name,size:f.size,size_type:typeof f.size,is_directory:f.isDirectory,
                        keys:Object.keys(f),path_matches_root:f.path === listing.root?.replace(/\\/$/,'')+'/'+f.name})),
                    controls:[...document.querySelectorAll('button')].map(b=>b.innerText?.trim())
                        .filter(s=>s && /^(connect|reconnect|restart|run|upload|cancel)/i.test(s)).slice(0,25)};
            }""")
            report.update({"timestamp": _utc_now(), "read_only": True, "code_submitted": False})
            if args.run_dir:
                output = Path(args.run_dir) / f"ui_diagnostic_{time.time_ns()}.json"
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(report, indent=2), encoding="utf-8")
                output.chmod(0o600)
                report["report_path"] = str(output)
            await context.close()
            context = None
            return report
    finally:
        if context is not None:
            await context.close()
        client._release_profile_lock()


def main() -> int:
    args = parse_args()
    if args.diagnose_ui:
        if not args.session_url or args.file_path or args.code_str or args.input or args.dataset_paths or args.verify_gpu or args.secret_env_file:
            print("--diagnose-ui requires --session-url and accepts no execution/upload/secret actions.", file=sys.stderr)
            return 2
        print(json.dumps(asyncio.run(_diagnose_existing_ui(args)), indent=2), flush=True)
        return 0
    max_input_bytes = args.remote_max_mb * 1024 * 1024
    run_dir = args.run_dir or (
        str(DEFAULT_RUN_DIR)
        if args.stream or args.reconnect_run or args.status_run
        else None
    )
    if args.stream_full and not args.stream:
        print("--stream-full requires --stream.", file=sys.stderr)
        return 2
    if args.cancel_on_timeout and args.no_cancel_on_timeout:
        print("Choose only one timeout cancellation policy.", file=sys.stderr)
        return 2
    if args.watch_seconds is not None and not args.status_run:
        print("--watch-seconds requires --status-run.", file=sys.stderr)
        return 2
    if args.status_run:
        if (args.input or args.file_path or args.code_str is not None or args.url
                or args.session_url or args.inspect_run or args.reconnect_run
                or args.follow_run or args.follow_timeout is not None
                or args.dataset_paths or args.add_connection or args.secret_env_file
                or args.github_preview or args.verify_gpu or args.capture_environment
                or args.snapshot_source or args.cancel_on_timeout
                or (args.stream and args.json_output)):
            print("--status-run is read-only and cannot be combined with execution, configuration or other run actions.",
                  file=sys.stderr)
            return 2
        try:
            if len(args.status_run) > 8 or len(set(args.status_run)) != len(args.status_run):
                raise ValueError("Pass one to eight distinct --status-run IDs.")
            targets = {run_id.lower(): load_reconnect_target(run_id, run_dir) for run_id in args.status_run}
            client = MolabRunner(MolabConfig(
                gpu="none", profile_dir=args.profile_dir, executable_path=args.executable_path,
                headless=args.headless, capture_screenshot=False, run_dir=run_dir,
                run_name=args.run_name, observation_ready_timeout=args.status_ready_timeout),
                event_callback=(lambda event: print(json.dumps(
                    event if args.stream_full else compact_stream_event(event), ensure_ascii=False), flush=True))
                    if args.stream else None)
            result = asyncio.run(client.observe_runs(targets,
                watch_seconds=args.watch_seconds or 0, interval_seconds=args.status_interval))
            if not args.stream:
                # Raw source/output stays in private local artifacts, not the
                # usual status answer. --stream-full is the explicit raw view.
                print(json.dumps(compact_stream_event(result), indent=2, ensure_ascii=False))
            return 0 if result["success"] else 1
        except (ValueError, RuntimeError, PlaywrightError, OSError) as exc:
            print(json.dumps({"success": False, "status": "observation_error",
                              "error_type": type(exc).__name__, "error": str(exc)}), flush=True)
            return 1
    if args.inspect_run:
        if args.reconnect_run:
            print(
                "--inspect-run and --reconnect-run cannot be combined.",
                file=sys.stderr,
            )
            return 2
        if not run_dir:
            print("--inspect-run requires --run-dir.", file=sys.stderr)
            return 2
        if args.stream or args.snapshot_source:
            print(
                "--inspect-run cannot be combined with --stream or --snapshot-source.",
                file=sys.stderr,
            )
            return 2
        if args.follow_timeout is not None and not args.follow_run:
            print("--follow-timeout requires --follow-run.", file=sys.stderr)
            return 2
        if (
            args.input
            or args.file_path
            or args.code_str
            or args.url
            or args.session_url
            or args.dataset_paths
            or args.add_connection
            or args.secret_env_file
        ):
            print(
                "--inspect-run cannot be combined with notebook input.",
                file=sys.stderr,
            )
            return 2
        return inspect_run(
            run_id=args.inspect_run,
            run_dir=run_dir,
            follow=args.follow_run,
            follow_timeout=args.follow_timeout or 3600,
        )
    if args.follow_run:
        print("--follow-run requires --inspect-run.", file=sys.stderr)
        return 2
    if args.follow_timeout is not None:
        print(
            "--follow-timeout requires --inspect-run --follow-run.",
            file=sys.stderr,
        )
        return 2
    if args.reconnect_run and (
        args.input
        or args.file_path
        or args.code_str is not None
        or args.url
        or args.session_url
        or args.dataset_paths
        or args.add_connection
        or args.secret_env_file
    ):
        print(
            "--reconnect-run cannot be combined with notebook input.",
            file=sys.stderr,
        )
        return 2
    if args.reconnect_run and (
        args.github_preview
        or args.verify_gpu
        or args.capture_environment
        or args.snapshot_source
    ):
        print(
            "--reconnect-run cannot be combined with --github-preview, "
            "--verify-gpu, --capture-environment, or --snapshot-source.",
            file=sys.stderr,
        )
        return 2
    if args.stream and args.json_output:
        print("--stream and --json select different stdout formats.", file=sys.stderr)
        return 2
    if args.session_url and args.url:
        print(
            "Use --session-url for the notebook target and --file/--code for "
            "source; do not combine --session-url with --url.",
            file=sys.stderr,
        )
        return 2
    if args.session_url and args.github_preview:
        print("--session-url cannot be combined with --github-preview.", file=sys.stderr)
        return 2
    if args.session_url:
        try:
            args.session_url = validate_session_url(args.session_url)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    if args.secret_env_file and not args.session_url:
        print("--secret-env-file requires an explicit --session-url notebook target.", file=sys.stderr)
        return 2
    if args.add_connection and args.headless:
        print(
            "--add-connection requires --no-headless so provider credentials "
            "and OAuth stay in Molab's UI.",
            file=sys.stderr,
        )
        return 2
    if args.add_connection and args.github_preview:
        print("--add-connection cannot be combined with --github-preview.", file=sys.stderr)
        return 2
    if args.github_preview and (
        args.verify_gpu or args.capture_environment or args.snapshot_source
    ):
        print(
            "--github-preview cannot be combined with --verify-gpu, "
            "--capture-environment, or --snapshot-source because it runs the "
            "native notebook without injecting runner code.",
            file=sys.stderr,
        )
        return 2
    if args.snapshot_source and not run_dir:
        print(
            "--snapshot-source requires --run-dir or --stream.",
            file=sys.stderr,
        )
        return 2
    try:
        metadata = json.loads(args.metadata)
        if not isinstance(metadata, dict):
            raise ValueError("--metadata must decode to a JSON object.")
    except (json.JSONDecodeError, ValueError) as exc:
        message = f"Invalid run metadata: {exc}"
        if args.stream:
            print(
                json.dumps(
                    {
                        "event": "input_error",
                        "timestamp": _utc_now(),
                        "error": message,
                    }
                ),
                flush=True,
            )
        else:
            print(message, file=sys.stderr)
        return 2
    try:
        reconnect_target = None
        if args.reconnect_run:
            reconnect_target = load_reconnect_target(args.reconnect_run, run_dir)
            code = ""
            session_url = reconnect_target.session_url
            dataset_files = []
        else:
            code, session_url = resolve_input_code(
                input_source=args.input,
                file_path=args.file_path,
                code_str=args.code_str,
                url=args.url,
                remote_max_bytes=max_input_bytes,
                max_code_chars=args.max_code_chars,
                github_preview=args.github_preview,
            )
            if args.session_url:
                if not code.strip():
                    raise ValueError(
                        "--session-url requires executable source from --file, "
                        "--code, or the positional input."
                    )
                session_url = args.session_url
            if args.add_connection and not code.strip():
                raise ValueError("--add-connection requires executable source.")
            dataset_files = prepare_dataset_files(args.dataset_paths)
    except Exception as exc:  # noqa: BLE001
        result = _failure_result("input_error", str(exc))
        if args.stream:
            print(
                json.dumps(
                    {
                        "event": "input_error",
                        "timestamp": _utc_now(),
                        "error": str(exc),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        elif args.json_output:
            print(result.to_json())
        else:
            print(f"Input resolution failed: {exc}", file=sys.stderr)
        return 1

    config = MolabConfig(
        profile_dir=args.profile_dir,
        executable_path=args.executable_path,
        headless=args.headless,
        gpu=args.gpu,
        timeout=args.timeout,
        screenshot_path=args.screenshot_path,
        capture_screenshot=not args.no_screenshot,
        verbose=args.verbose,
        verify_gpu=args.verify_gpu,
        remote_max_bytes=max_input_bytes,
        max_code_chars=args.max_code_chars,
        store_source_snapshot=args.snapshot_source,
        capture_environment=args.capture_environment,
        run_name=args.run_name,
        metadata=metadata,
        reconnects_run_id=(args.reconnect_run.lower() if args.reconnect_run else None),
        reconnect_marker=(
            reconnect_target.execution_marker if reconnect_target else None
        ),
        expected_execution_source_sha256=(
            reconnect_target.execution_source_sha256 if reconnect_target else None
        ),
        dataset_files=dataset_files,
        dataset_upload_timeout=args.dataset_upload_timeout,
        append_code_cell=bool(args.session_url or args.add_connection),
        add_connection=args.add_connection,
        connection_timeout=args.connection_timeout,
        secret_env_file=args.secret_env_file,
        secret_key=args.secret_key,
        preserve_existing_session=bool(
            reconnect_target or args.session_url
        ),
    )
    config.cancel_on_timeout = (
        False if reconnect_target else args.cancel_on_timeout
    )
    config.run_dir = run_dir

    def write_event(event: dict[str, Any]) -> None:
        print(json.dumps(event if args.stream_full else compact_stream_event(event),
                         ensure_ascii=False), flush=True)

    runner = MolabRunner(
        config,
        event_callback=write_event if args.stream else None,
    )
    try:
        result = asyncio.run(runner.run(code=code, session_url=session_url))
    except KeyboardInterrupt:
        result = _failure_result("interrupted", "Execution interrupted by the user.")
        if args.stream:
            print(
                json.dumps(
                    {
                        "event": "run_interrupted",
                        "timestamp": _utc_now(),
                        "result": result.to_dict(),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        elif args.json_output:
            print(result.to_json())
        else:
            print(result.error, file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        result = _failure_result("launcher_error", str(exc))
        if args.stream:
            if runner.last_result is None:
                print(
                    json.dumps(
                        {
                            "event": "run_failed",
                            "timestamp": _utc_now(),
                            "error": str(exc),
                            "result": result.to_dict(),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        elif args.json_output:
            print(result.to_json())
        else:
            print(f"Execution failed: {exc}", file=sys.stderr)
        return 1

    if args.stream:
        # run_finished, emitted by MolabRunner, contains the final result.
        pass
    elif args.json_output:
        print(result.to_json())
    else:
        result.print_summary()
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
