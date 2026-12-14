"""Acquire only the 100 original 1200x1200 RGB scenes from Tecnick OLD_SAMPLING."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

from PIL import Image

from balle2018.data import read_manifest
from balle2018.prepare_data import download
from balle2018.runtime import ROOT, sha256, write_json

URL = "https://downloads.sourceforge.net/project/testimages/OLD/OLD_SAMPLING/testimages.zip"
# SourceForge's published checksum for the original archive.
ARCHIVE_SHA1 = "6747b5a73c10539a6605352fcc5e1ddec1fc4b9c"


def main():
    os.chdir(ROOT)
    archive = Path("balle2018/data/downloads/tecnick-testimages.zip")
    download(URL, archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha1").hexdigest() != ARCHIVE_SHA1:
            raise ValueError(f"Unexpected archive checksum: {archive}")
    images = Path("balle2018/data/tecnick")
    images.mkdir(exist_ok=True)
    manifest = Path("balle2018/data/manifests/tecnick.json")
    hashes = {}
    excluded = set()
    for name in ("div2k-train-hr", "kodak"):
        info = Path(f"balle2018/data/manifests/div2k-pilot/{name}-metadata.json")
        excluded.update(json.loads(info.read_text())["files"].values())
    with zipfile.ZipFile(archive) as source:
        for index in range(1, 101):
            path = images / f"RGB_OR_1200x1200_{index:03d}.png"
            data = source.read(f"TESTIMAGES/RGB/RGB_OR_1200x1200/{path.name}")
            digest = hashlib.sha256(data).hexdigest()
            if digest in excluded or digest in hashes.values():
                raise ValueError(f"Duplicate Tecnick image: {path}")
            if path.exists() and sha256(path) != digest:
                raise FileExistsError(f"Unexpected local file: {path}")
            if not path.exists():
                path.write_bytes(data)
            with Image.open(path) as im:
                if im.size != (1200, 1200) or im.mode != "RGB" or data[24] != 8:
                    raise ValueError(f"Unexpected PNG format: {path}")
                im.load()
            hashes[os.path.relpath(path, manifest.parent)] = digest
    if manifest.exists() and json.loads(manifest.read_text()) != list(hashes):
        raise FileExistsError(f"Different manifest already exists: {manifest}")
    write_json(manifest, list(hashes))
    write_json(manifest.with_name("tecnick-metadata.json"), {
        "dataset_name": "Tecnick OLD_SAMPLING/RGB_OR_1200x1200", "url": URL,
        "archive_sha256": sha256(archive), "files": hashes,
        "credit": "Nicola Asuni, Tecnick.com, TESTIMAGES https://testimages.org/",
        "license": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    })
    print(f"Verified {len(read_manifest(manifest))} original RGB PNGs. {manifest}: {sha256(manifest)}")


if __name__ == "__main__":
    main()
