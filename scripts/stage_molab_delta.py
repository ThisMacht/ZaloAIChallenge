"""Stage checksum-verified ASCII bundle parts, optionally reusing a remote base archive."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import inspect
import io
import json
from pathlib import Path
import tarfile
import textwrap


def _rebuild_bundle(parts, delta_sha256, base_name, upload_dir):
    """Self-contained remote reconstruction; this function is embedded in the launcher."""
    import base64
    import gzip
    import hashlib
    import io
    import json
    from pathlib import Path
    import tarfile

    def locate(name):
        matches = [p for p in [Path(name), *Path('.').glob('**/' + name)] if p.is_file()]
        if not matches:
            raise FileNotFoundError(name)
        return matches[0]

    encoded = bytearray()
    for name, size, expected in parts:
        raw = locate(name).read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('Transport part checksum mismatch: ' + name)
        encoded.extend(raw)
    compressed = base64.b64decode(encoded, validate=True)
    if hashlib.sha256(compressed).hexdigest() != delta_sha256:
        raise ValueError('Delta archive checksum mismatch')
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(compressed))) as delta:
        config = json.loads(delta.extractfile('DELTA_CONFIG.json').read())
        base = locate(base_name) if config['base_sha256'] else None
        if base and hashlib.sha256(base.read_bytes()).hexdigest() != config['base_sha256']:
            raise ValueError('Existing base archive changed')
        manifest = json.loads(delta.extractfile('BUNDLE_MANIFEST.json').read())
        directory = Path(upload_dir) / config['target_sha256'][:12]
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / ('molab_pack_' + config['target_sha256'][:12] + '.tar')
        if not target.exists():
            from contextlib import ExitStack

            temporary = target.with_suffix('.partial')
            with ExitStack() as stack:
                old = stack.enter_context(tarfile.open(base)) if base else None
                rebuilt = stack.enter_context(tarfile.open(temporary, 'w'))
                delta_names = set(delta.getnames())
                for name in config['order']:
                    source = delta if name in delta_names else old
                    if source is None:
                        raise ValueError('Missing bundle member: ' + name)
                    raw = source.extractfile(name).read()
                    if name in manifest['files']:
                        expected = manifest['files'][name]
                        if len(raw) != expected['bytes'] or hashlib.sha256(raw).hexdigest() != expected['sha256']:
                            raise ValueError('Bundle member checksum mismatch: ' + name)
                    member = tarfile.TarInfo(name)
                    member.size = len(raw)
                    rebuilt.addfile(member, io.BytesIO(raw))
            if temporary.stat().st_size != config['target_bytes'] or hashlib.sha256(temporary.read_bytes()).hexdigest() != config['target_sha256']:
                raise ValueError('Reconstructed full bundle checksum mismatch')
            temporary.replace(target)
        if target.stat().st_size != config['target_bytes'] or hashlib.sha256(target.read_bytes()).hexdigest() != config['target_sha256']:
            raise ValueError('Staged bundle changed')
        print('[verified bundle] ' + config['target_sha256'], flush=True)
        return target, config['target_sha256']


def stage_bundle_transport(
    bundle: str | Path,
    *,
    base_inventory: str | Path | None = None,
    base_name: str = 'molab_pack_v2.tar',
    part_bytes: int = 512 * 1024,
    benchmark_only: bool = False,
    stacks: list[str] | None = None,
) -> dict:
    """Consume the deterministic tar produced by stage_molab_bundle.py."""
    if part_bytes <= 0:
        raise ValueError('part_bytes must be positive')
    if Path(base_name).name != base_name:
        raise ValueError('base_name must be an archive filename')
    bundle = Path(bundle).resolve()
    inventory = json.loads(Path(base_inventory).read_text()) if base_inventory else None
    target_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    with tarfile.open(bundle) as full:
        order = full.getnames()
        if len(order) != len(set(order)) or any(not member.isfile() for member in full):
            raise ValueError('Bundle must contain unique regular files')
        manifest = json.loads(full.extractfile('BUNDLE_MANIFEST.json').read())
        if set(order) != set(manifest['files']) | {'BUNDLE_MANIFEST.json'}:
            raise ValueError('Bundle manifest does not cover its members')
        changed = [name for name, info in manifest['files'].items()
                   if not inventory or inventory['manifest']['files'].get(name) != info]
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode='w') as delta:
            for name in [*changed, 'BUNDLE_MANIFEST.json']:
                delta.addfile(full.getmember(name), full.extractfile(name))
            config = {
                'order': order, 'base_sha256': inventory['bundle']['sha256'] if inventory else None,
                'target_sha256': target_sha, 'target_bytes': bundle.stat().st_size,
            }
            raw = json.dumps(config).encode()
            member = tarfile.TarInfo('DELTA_CONFIG.json')
            member.size = len(raw)
            delta.addfile(member, io.BytesIO(raw))
    compressed = gzip.compress(buffer.getvalue(), compresslevel=9, mtime=0)
    delta_sha = hashlib.sha256(compressed).hexdigest()
    stem = 'molab_delta_' + delta_sha[:12]
    bundle.with_name(stem + '.tar.gz').write_bytes(compressed)
    encoded = base64.b64encode(compressed)
    parts = []
    for index, start in enumerate(range(0, len(encoded), part_bytes)):
        raw = encoded[start:start + part_bytes]
        part = bundle.with_name(f'{stem}_{index:03d}.txt')
        if part.exists() and part.read_bytes() != raw:
            raise ValueError(f'Immutable transport part changed: {part}')
        part.write_bytes(raw)
        parts.append({'path': str(part), 'name': part.name, 'bytes': len(raw),
                      'sha256': hashlib.sha256(raw).hexdigest()})
    launcher = bundle.with_name(stem + ('_benchmark_launch.py' if benchmark_only else '_launch.py'))
    launch_body = (
        inspect.getsource(_rebuild_bundle) + '\nimport os, tarfile\n'
        f'_target, _sha = _rebuild_bundle({[(p["name"], p["bytes"], p["sha256"]) for p in parts]!r}, '
        f'{delta_sha!r}, {base_name!r}, os.environ.get("DATAMATE_UPLOAD_DIR", "/tmp/datamate_uploads"))\n'
        'os.environ["DATAMATE_PACK_PATH"] = str(_target)\n'
        'os.environ["DATAMATE_PACK_SHA256"] = _sha\n'
        f'os.environ["DATAMATE_BENCHMARK_ONLY"] = {("1" if benchmark_only else "0")!r}\n'
        f'os.environ["DATAMATE_BENCHMARK_STACKS"] = {(",".join(stacks or []))!r}\n'
        'with tarfile.open(_target) as _archive:\n'
        '    _source = _archive.extractfile("scripts/molab_full_pipeline.py").read().decode("utf-8")\n'
        'exec(_source, {"__name__": "__main__"})\n'
    )
    # Marimo rejects shared top-level imports/assignments across notebook cells.
    launcher.write_text('def _launch_datamate_bundle():\n' + textwrap.indent(launch_body, '    ')
                        + '\n_launch_datamate_bundle()\n', encoding='utf-8')
    return {'launcher': str(launcher), 'upload_parts': parts, 'delta_sha256': delta_sha,
            'bundle_sha256': target_sha, 'changed_files': len(changed), 'delta_bytes': len(compressed),
            'benchmark_only': benchmark_only, 'stacks': stacks or []}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--base-inventory', type=Path)
    parser.add_argument('--base-name', default='molab_pack_v2.tar')
    args = parser.parse_args()
    print(json.dumps(stage_bundle_transport(args.bundle, base_inventory=args.base_inventory,
                                           base_name=args.base_name), indent=2))
