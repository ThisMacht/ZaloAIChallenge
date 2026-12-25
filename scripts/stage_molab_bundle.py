"""Build a self-contained `outputs/molab_pack_v2.tar` packing code + all 44 compiled businesses as Zstd Parquet."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tarfile

from datamate.compiler.bundle_cache import export_split_to_parquet_pack

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pack_fingerprint(split_dir: Path) -> str:
    digest = hashlib.sha256()
    sources = [REPO_ROOT / "pyproject.toml", REPO_ROOT / "uv.lock"]
    for folder in ("compiler", "rt"):
        sources.extend(sorted((REPO_ROOT / "src" / "datamate" / folder).glob("*.py")))
    sources.extend(sorted(path for path in split_dir.rglob("*") if path.is_file()))
    for path in sources:
        digest.update(path.relative_to(REPO_ROOT).as_posix().encode("utf-8"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def build_molab_bundle(out_path: str | Path | None = None) -> dict[str, object]:
    pack_cache = REPO_ROOT / "outputs" / "compiled_packs"
    for split_name in ("train", "public_test"):
        target_pack = pack_cache / split_name
        done_flag = target_pack / ".pack_complete"
        fingerprint = _pack_fingerprint(REPO_ROOT / "dataset" / split_name)
        cached = json.loads(done_flag.read_text(encoding="utf-8")) if done_flag.exists() else {}
        if cached.get("fingerprint") != fingerprint:
            stats = export_split_to_parquet_pack(REPO_ROOT / "dataset" / split_name, target_pack)
            done_flag.write_text(json.dumps({**stats, "fingerprint": fingerprint}), encoding="utf-8")

    target = Path(out_path) if out_path else (REPO_ROOT / "outputs" / "molab_pack_v2.tar")
    target.parent.mkdir(parents=True, exist_ok=True)

    include_files: list[tuple[str, Path]] = [
        ("pyproject.toml", REPO_ROOT / "pyproject.toml"),
        ("README.md", REPO_ROOT / "README.md"),
        ("predict.sh", REPO_ROOT / "predict.sh"),
    ]
    for folder in ("src/datamate", "scripts", "rules"):
        base = REPO_ROOT / folder
        if base.exists():
            for p in sorted(base.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    include_files.append((p.relative_to(REPO_ROOT).as_posix(), p))

    for split_name in ("train", "public_test"):
        s_pack = pack_cache / split_name
        for p in sorted(s_pack.rglob("*")):
            if p.is_file():
                rel = f"dataset/{split_name}/{p.relative_to(s_pack).as_posix()}"
                include_files.append((rel, p))

    # Parquet files are ALREADY zstd-16 compressed; plain `.tar` avoids redundant gzip CPU work!
    manifest_entries: dict[str, dict[str, object]] = {}
    with tarfile.open(target, "w") as tf:
        for rel, fpath in include_files:
            raw = fpath.read_bytes()
            manifest_entries[rel] = {"bytes": len(raw), "sha256": _sha256_bytes(raw)}
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

        manifest_bytes = json.dumps({"files": manifest_entries}, indent=2, ensure_ascii=False).encode("utf-8")
        ti_m = tarfile.TarInfo(name="BUNDLE_MANIFEST.json")
        ti_m.size = len(manifest_bytes)
        tf.addfile(ti_m, io.BytesIO(manifest_bytes))

    bundle_bytes = target.read_bytes()
    info = {
        "bundle_path": str(target),
        "bundle_bytes": len(bundle_bytes),
        "bundle_mb": round(len(bundle_bytes) / (1024 * 1024), 2),
        "bundle_sha256": _sha256_bytes(bundle_bytes),
        "file_count": len(manifest_entries),
    }
    (target.with_suffix(".tar.meta.json")).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    print(json.dumps(build_molab_bundle(), indent=2))
