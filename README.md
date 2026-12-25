# DataMate · Zalo AI Challenge 2026

**Group 42 · FITHCMUS-42**

This single-commit export contains the team's post-submission code. The course report and results describe the earlier submitted image. This version updates date handling, prompt sizing, nested JSON output and abstention. It also removes competition files, data-specific experiments, raw logs and external archive links. The optional example selector requires matching rule rows. The team submits the report separately.

DataMate answers Vietnamese questions about a business's spreadsheets and databases. It compiles the files into DuckDB, retrieves matching cell values and asks Qwen3-14B for one Python program that queries DuckDB. A failed execution can trigger one repair. A separate check can request a correction for order-counting errors. The system abstains if no valid result is available or the prompt exceeds the input budget.

The submission uses the unmodified [Qwen/Qwen3-14B checkpoint](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18) (14,768,307,200 parameters, Apache-2.0, BF16). The original system needs no training step, adapter or fitted calibrator. The LoRA results in the report are a separate experiment. See [the image README](docker/README.md) for the exact controller and generation settings.

## Environment

- Linux x86-64 with Docker, an NVIDIA driver compatible with CUDA 12.9 and NVIDIA Container Toolkit. The competition reference machine has two RTX 5090 GPUs with 32 GB VRAM each and 512 GB host RAM. The image uses both GPUs with tensor parallelism 2.
- The image uses Python 3.13.11, PyTorch 2.11.0 and vLLM 0.26.0. [Runtime pins](docker/requirements.txt) are separate from the CPU development environment in `uv.lock`.
- Allow space for the model checkpoint, image and Docker build cache. Downloading assets and building require network access. Prediction runs offline.

## 1. Prepare a split

Run the shell commands from the repository root. Obtain the authorized split from the competition and extract it with this layout. Keep the original business folders intact.

```text
dataset/eval/
├── questions.jsonl
├── rulebook.md
├── calendar.csv
└── data/
    └── <business_id>/
        ├── README.md
        └── <CSV, XLSX or SQLite files>
```

Use a label-free input directory. The submitted entry point rejects a split containing `answers.jsonl`. Preprocessing runs automatically for each business during prediction. No separate database export is required.

## 2. Build the post-submission version from source

Use Bash, GNU coreutils, rsync and uv. The staging script hardlinks the checkpoint, so keep `outputs/` and `build/` on the same filesystem. Start with a fresh `build/submit` path. The script refuses to overwrite an existing build.

```bash
uv sync --locked --group dev
uvx --from 'huggingface_hub==1.33.0' hf download Qwen/Qwen3-14B \
  --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 \
  --local-dir outputs/p8_20261115/docker_models/primary
bash scripts/stage_submission.sh
docker build --tag datamate:traces build/submit
```

The draft image collects raw traces. The staging script copies [docker/Dockerfile](docker/Dockerfile) and [docker/predict.sh](docker/predict.sh) and records the model hashes, source fingerprint and runtime settings in `models/deployment.json`. The root Dockerfile and prediction script belong to an earlier workflow.

### Fit the post-submission abstention model

Use the authorized original training split under `dataset/train` with all 30 original business folders under `data/`. The split is computed from the sorted local folder names. For a custom training path, set `DATAMATE_TRAIN_DIR` to that same path. The staging command selects the eight reserved businesses and copies only inputs. Use fresh paths and verify the target GPU profile before collecting traces. Keep the training answers outside Docker.

```bash
DRAFT=build/submit/models/deployment.json
uv run --locked python scripts/prepare_p8_delivery.py stage-calibration \
  --train dataset/train --destination outputs/calibration_inputs --manifest "$DRAFT"
mkdir outputs/calibration_run
docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g \
  --entrypoint bash -v "$PWD/outputs/calibration_inputs:/data:ro" \
  -v "$PWD/outputs/calibration_run:/result" datamate:traces /code/predict.sh --collect-traces
```

After a complete run, fit on the reserved training answers in `dataset/train/answers.jsonl`. The command checks the receipt, runtime, logs and predictions before reading labels. Keep the source and draft assets unchanged between steps.

```bash
uv run --locked python scripts/prepare_p8_delivery.py fit-calibration \
  --train dataset/train --manifest "$DRAFT" \
  --receipt outputs/calibration_inputs_receipt.json --run outputs/calibration_run
bash scripts/stage_submission.sh --calibrated
IMAGE=datamate:calibrated
docker build --tag "$IMAGE" build/calibrated
```

No fitted weights are distributed. The ten-coefficient model can abstain at estimated correctness probability ≤ 0.5. It is enabled only if it improves PA in cross-validation holding out each industry in turn. Check `enabled` in the fit report. Qwen weights stay frozen.

## 3. Run offline inference

Use the same shell in which you set `IMAGE`. Each invocation creates a fresh output directory because the entry point can overwrite prior predictions.

```bash
SPLIT="$PWD/dataset/eval"
mkdir -p outputs
RESULT="$(mktemp -d "$PWD/outputs/run.XXXXXXXX")"
docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g \
  --entrypoint bash -v "$SPLIT:/data:ro" -v "$RESULT:/result" \
  "$IMAGE" /code/predict.sh
wc -l "$SPLIT/questions.jsonl" "$RESULT/submission.jsonl"
```

Check the container exit status and compare line counts. The runner appends records business by business. An interrupted run can leave a partial file. A completed run records `completed: true` in `inference_runtime.json`. Keep databases, per-question logs and raw model calls private because they can contain competition data.

## Repository and CPU checks

| Path | Purpose |
| --- | --- |
| `src/datamate/compiler/` | File loading, typed DuckDB tables and schema summaries |
| `src/datamate/agent/`, `src/datamate/rt/` | Prompts, generation, execution, repair and answer formatting |
| `src/datamate/calibration/`, `src/datamate/synth/` | Calibration and synthetic-data experiments |
| `scripts/`, `docker/` | Research tools, submission staging and image files |
| `tests/` | Selected synthetic regression tests |


For a synthetic deployment check on CPU, run the following with uv.

```bash
uv sync --locked --group dev
uv run --locked pytest -q tests/test_final_deployment.py
```

The broader development suite expects the original 30 business folders under `dataset/train/data/` for the split definitions. Keep these files, question manifests and run outputs outside Git.

```bash
uv run --locked pytest -q
```

The course report distinguishes the single-GPU private uploads from the two-GPU submission. CPU tests cannot establish GPU parity or the organizers' final score.
