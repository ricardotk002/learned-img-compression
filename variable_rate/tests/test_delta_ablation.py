import pandas as pd
import pytest

from variable_rate.experiments.analyze_delta import coverage, paired_bd
from variable_rate.experiments.evaluate_delta import FIXED, controls


def test_paired_image_resampling_preserves_a_known_rate_ratio():
    # Large complexity differences between images would confound unpaired draws.
    anchor = pd.DataFrame([
        {"image": image, "quality": 0, "delta": 2**(-i),
         "file_bpp": scale * 2**i, "psnr": 26 + i + scale}
        for image, scale in [("a", 0.02), ("b", 0.2), ("c", 0.3)] for i in range(4)
    ])
    test = anchor.iloc[::-1].copy()
    test.file_bpp *= 0.8
    result = paired_bd(test, anchor, draws=50)
    assert result["valid"] == 50
    for key in ("bd_rate_percent", "low_95", "high_95"):
        assert result[key] == pytest.approx(-20)
    with pytest.raises(ValueError, match="identical images"):
        paired_bd(test[test.image != "a"], anchor)
    with pytest.raises(ValueError, match="Incomplete"):
        paired_bd(test.iloc[1:], anchor)


def test_target_between_disjoint_quality_ranges_is_not_bracketed():
    frame = pd.DataFrame({"image": ["a"] * 4, "quality": [0, 0, 1, 1], "delta": [1, 2, 1, 2],
                          "file_bpp": [0.2, 0.1, 0.5, 0.4]})
    within, gap, hit = coverage(frame, [0.15, 0.30, 0.40])
    assert within["bracketed"] == 1 and within["grid_within_5pct"] == 0
    assert gap["bracketed"] == gap["grid_within_5pct"] == 0
    assert hit["bracketed"] == hit["grid_within_5pct"] == 1


def test_only_missing_controls_are_added_to_the_primary_sweep():
    primary, extra = set(controls(False)), set(controls(True))
    assert len(primary) == 30 and len(extra) == 20
    assert primary.isdisjoint(extra)
    assert {name for name, _, _ in extra} == {"conditioning-only", FIXED}
    assert all(d != 1 for _, _, d in extra)
