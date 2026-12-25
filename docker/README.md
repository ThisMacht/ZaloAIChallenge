# DataMate — post-submission image

Run: `bash /code/predict.sh` (no arguments). Reads read-only `/data`, writes `/result/submission.jsonl`
(appended business by business, so partial runs keep their answers) and one JSON log per question in
`/result/logs/<id>.json`. Fully offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`); all weights are in the image.

Use a fresh output directory for each run. A previous submission in the same directory can be overwritten.

Run the image with `docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g
--entrypoint bash -v <split>:/data:ro -v <out>:/result <image> /code/predict.sh`.

## Approach

1. **Read data.** Each business folder (`csv`/`xlsx`/`sqlite` + `README.md`) is compiled into a local DuckDB
   database with typed columns, header detection and a schema dossier (`src/datamate/compiler/`). Semantic views are off.
2. **Generate code.** For each question, Qwen3-14B (thinking disabled, greedy, seed 0, ≤640 new tokens, 32,768
   context) receives the rulebook, the schema dossier, bounded value evidence and the question (with the solar–lunar
   calendar facts for its `as_of_date`), and writes one Python program that queries DuckDB (`src/datamate/agent/`).
3. **Execute.** The program runs in a sandbox (`src/datamate/agent/executor.py`) with packaged deterministic helpers
   (`src/datamate/rt/`: money/number parsing, rounding, percent change, shift/weekday logic, answer rendering).
4. **Choose the answer.** Execution errors trigger one repair attempt. A semantic audit can request one more
   program for a suspected counting or join error. A verified order-count correction can replace the original
   answer. The system abstains when it has no valid result or the prompt exceeds the input budget.

Controller id: `semantic_sql_repair_guarded_values_v2_time_of_day`. Inference settings are frozen in
`/code/models/deployment.json` (checksums of every model file, runtime pins, source fingerprint); the CLI refuses
overrides. Normal prediction requires a fitted manifest. Only use `bash /code/predict.sh --collect-traces`
to collect raw calibration traces from the draft image. This bypasses the abstention model and journals
model calls under `/result/native_calls/`. See the repository README for the complete build procedure.

### Log fields (`/result/logs/<id>.json`)

`id`, `answer` (final typed record), `elapsed_ms` (per question, batched questions share the batch wall time
evenly), `thinking` (`null`: thinking mode is disabled, no reasoning text is generated), `code` (the generated program
that produced the final answer), `output` (its typed result or error), followed by the full trace (every generation,
program, execution result and repair stage in call order).

## Models

| Name | Source | Revision | Release | License | Parameters |
|---|---|---|---|---|---|
| Qwen3-14B (base, unmodified, bf16) | https://huggingface.co/Qwen/Qwen3-14B | `40c069824f4251a91eefaf281ebe4c544efd3e18` | 2025-04-29 | Apache-2.0 | 14,768,307,200 |

The final image adds ten logistic regression coefficients for abstention (14,768,307,210 parameters total). No adapter.
Tensor parallelism 2 across the two RTX 5090 GPUs.

## Data and training

Only the abstention model is fitted, using reserved training businesses. Qwen stays frozen. See
`/code/training_code/README.md`.

## Runtime

Python 3.13.11, PyTorch 2.11.0+cu129, vLLM 0.26.0+cu129 (`/code/requirements.txt`). `VLLM_BATCH_INVARIANT=1` for
batch-invariant greedy decoding; `NCCL_P2P_DISABLE=1` as recommended for the reference GPU pair.
