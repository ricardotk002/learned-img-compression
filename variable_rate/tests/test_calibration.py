from types import SimpleNamespace

import pytest
import torch

from variable_rate.calibration import search


def test_validation_preference_fallback_and_unreachable_rate():
    # Two overlapping rate ranges. Validation prefers q1. The encoder exposes
    # bytes only, so a search cannot use the current image's PSNR to choose q.
    codec = SimpleNamespace(model=SimpleNamespace(levels=2), checkpoint_hash="abc",
                            encode=lambda x, q, d: (bytes(round(100 * (1 + q) / d)), 0))
    table = {"checkpoint_sha256": "abc", "controls": [
        {"quality": 0, "efficient": False, "bpp": 0.08, "psnr": 20},
        {"quality": 1, "efficient": True, "bpp": 0.12, "psnr": 30}]}
    x = torch.zeros(1, 3, 100, 100)
    result = search(codec, x, 0.12, table)
    assert result["quality"] == 1 and abs(result["error_bpp"]) < 0.001
    assert result["bpp"] == 8 * len(result["blob"]) / 10000
    assert search(codec, x, 0.05, table)["quality"] == 0
    assert search(codec, x, 0.9, table)["outside_tested_range"]
    assert search(codec, x, 0.9)["bpp"] == 0.32
    with pytest.raises(ValueError, match="checkpoint"):
        search(codec, x, 0.1, {"checkpoint_sha256": "wrong"})
