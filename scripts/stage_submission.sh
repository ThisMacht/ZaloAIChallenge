#!/usr/bin/env bash
# Stage the /code build context for the ZAC submission image into build/submit (weights are hardlinked, not copied).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=build/submit
MODEL_SRC=outputs/p8_20261115/docker_models/primary
if [ "$#" -gt 0 ]; then
    [[ "$#" == 1 && "$1" == --calibrated ]] || { echo "usage: $0 [--calibrated]" >&2; exit 2; }
    OUT=build/calibrated
    MODEL_SRC=build/submit/models/calibrated.json
fi
[ -e "$MODEL_SRC" ] || { echo "missing $MODEL_SRC" >&2; exit 1; }
[ -e "$OUT" ] && { echo "refusing to overwrite $OUT"; exit 1; }
mkdir -p "$OUT/models" "$OUT/training_code"
if [ "$#" -eq 0 ]; then cp -al "$MODEL_SRC" "$OUT/models/primary"; fi
rsync -a --exclude __pycache__ --exclude '*.pyc' src/ "$OUT/src/"
cp pyproject.toml docker/Dockerfile docker/requirements.txt docker/predict.sh docker/README.md "$OUT/"
cp docker/training_code/README.md "$OUT/training_code/"
PYTHONPATH=src:. uv run --locked python - "$OUT" "$MODEL_SRC" <<'PY'
import json, sys
from pathlib import Path
from scripts.prepare_p8_delivery import freeze
from datamate.deployment import sha
out = Path(sys.argv[1])
source = Path(sys.argv[2])
if source.is_file():
    from scripts.stage_docker_models import stage_final_manifest
    print(stage_final_manifest(source, out/'models'))
else:
    print(freeze(out/'models/primary', out/'models/deployment.json', tensor_parallel_size=2))
files = {p.relative_to(out).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
         for p in sorted((out/'models').rglob('*')) if p.is_file()}
manifest = dict(training_performed=source.is_file(), data_generation_performed=False,
    base_model=dict(id='Qwen/Qwen3-14B', url='https://huggingface.co/Qwen/Qwen3-14B',
                    revision='40c069824f4251a91eefaf281ebe4c544efd3e18', license='Apache-2.0'),
    inference_assets={'/code/'+k: v for k, v in files.items()},
    datasets={'calibration': 'DataMate reserved training businesses'} if source.is_file() else {})
(out/'training_code/data_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY
echo "staged $OUT"; du -sh --apparent-size "$OUT"
