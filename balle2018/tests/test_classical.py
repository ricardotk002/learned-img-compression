import json

import pandas as pd
import pytest
from PIL import Image

from balle2018.classical import benchmark, encode, match
from balle2018.runtime import sha256
from balle2018.tests.fixtures import make_data


def test_matching_accounts_for_the_written_container_and_the_correct_image(tmp_path):
    make_data(tmp_path)
    manifest = tmp_path / "test.json"
    path = tmp_path / "image5.png"
    with Image.open(path) as im:
        target = len(encode(im, "JPEG", 43))
        quality, _ = match(im, "JPEG", target)
        assert len(encode(im, "JPEG", quality)) == target
    anchor = tmp_path / "per_image.csv"
    pd.DataFrame([dict(image=str(path), width=203, height=192, file_bytes=target,
                       method="learned", checkpoint_sha256="abc", quality=1, delta=1.0,
                       psnr=30.0, ms_ssim=0.95)]).to_csv(anchor, index=False)
    output = tmp_path / "matched"
    benchmark(manifest, output, anchor, repeats=1, threads=2, save=True)
    rows = pd.read_csv(output / "per_image.csv")
    assert set(rows.method) == {"JPEG", "JPEG2000"}
    for r in rows.itertuples():
        file = next((output / r.method / "0").glob("*"))
        with Image.open(file) as im:
            assert im.format == r.method and im.size == (203, 192)
        assert r.file_bytes == file.stat().st_size
        assert r.file_bpp == pytest.approx(8 * r.file_bytes / (203 * 192))
        assert r.error_percent == pytest.approx(100 * (r.file_bytes / target - 1))
    assert json.loads((output / "summary.json").read_text())["metadata"]["manifest_sha256"] == sha256(manifest)
    with pytest.raises(ValueError, match="one anchor row"):
        benchmark(tmp_path / "val.json", output, anchor, repeats=1, threads=2)
