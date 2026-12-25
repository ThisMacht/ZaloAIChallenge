"""Compiler or agent changes invalidate old benchmark/calibration artifacts."""

import pytest

from datamate.provenance import inference_source_fingerprint, require_current_inference_source


def test_source_fingerprint_tracks_inference_code_independently_of_checkout_path(tmp_path):
    for name in ["first", "second"]:
        root = tmp_path / name
        (root / "compiler").mkdir(parents=True)
        (root / "compiler" / "compile.py").write_text("CURRENT_COMPILER = True\n")
        (root / "cli.py").write_text("CONTROLLER = 'old'\n")
        (root / "deployment.py").write_text("PROFILE = 'old'\n")
        (root / "documentation.py").write_text("HELP_TEXT = 'old'\n")
    first, second = tmp_path / "first", tmp_path / "second"
    assert inference_source_fingerprint(first) == inference_source_fingerprint(second)
    (second / "documentation.py").write_text("HELP_TEXT = 'new'\n")
    assert inference_source_fingerprint(first) == inference_source_fingerprint(second)
    for name in ('cli.py','deployment.py','compiler/compile.py'):
        path=second/name;original=path.read_text()
        path.write_text(original+'CHANGED = True\n')
        assert inference_source_fingerprint(first) != inference_source_fingerprint(second)
        path.write_text(original)


def test_missing_or_stale_artifact_code_is_rejected():
    require_current_inference_source({"inference_source_sha256": inference_source_fingerprint()})
    for provenance in [{}, {"inference_source_sha256": "old compiler"}]:
        with pytest.raises(ValueError, match="different or unrecorded inference code"):
            require_current_inference_source(provenance)
