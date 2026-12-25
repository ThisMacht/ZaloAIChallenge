# Post-submission calibration

The original submission used the frozen Qwen3-14B checkpoint without calibration.
The draft image collects label-free traces. The final image also contains a logistic
regression model fitted on reserved training businesses. Neither image fine-tunes Qwen.

Follow the repository README to run `scripts/prepare_p8_delivery.py fit-calibration`
on the host. The fitting and decision logic lives in
`/code/src/datamate/calibration/single_path.py`. The weights, checksums and deployment
settings are recorded in `/code/models/` and `data_manifest.json`. Training labels
and raw traces stay outside the image.
