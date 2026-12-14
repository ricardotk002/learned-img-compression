import pytest
import torch

from balle2018.codec import Codec
from balle2018.model import build_model
from balle2018.runtime import save_checkpoint
from variable_rate.calibration import search
from variable_rate.search_cache import SearchCodec


def test_search_reuses_only_same_image_and_quality_with_exact_bytes(tmp_path):
    config = {"type": "variable", "N": 8, "M": 12, "levels": 2}
    model = build_model(config)
    with torch.no_grad():
        # Identity initialization would hide accidental reuse across qualities.
        model.conditions["g_a_6"].bias.weight[1].fill_(1.5)
    path = tmp_path / "model.pt"
    save_checkpoint(path, {"config": {"model": config}, "model": model.state_dict()})
    codec = Codec(path)
    image = torch.rand(1, 3, 65, 83)
    cached = SearchCodec(codec, image)
    for q, delta in [(1, 2.0), (0, 1.0), (1, 0.5), (0, 0.8271), (1, 1.1)]:
        assert cached.encode(image, q, delta)[0] == codec.encode(image, q, delta)[0]
    target = len(codec.encode(image, 1, 1.2)[0]) * 8 / (65 * 83)
    assert cached.search(image, target) == codec.search(image, target)
    table = {"checkpoint_sha256": codec.checkpoint_hash, "controls": [
        {"quality": 1, "efficient": True, "bpp": target, "psnr": 20}]}
    assert search(cached, image, target, table) == search(codec, image, target, table)
    with pytest.raises(ValueError, match="different"):
        cached.encode(image.clone())
    image.zero_()
    with pytest.raises(ValueError, match="modified"):
        cached.encode(image)
