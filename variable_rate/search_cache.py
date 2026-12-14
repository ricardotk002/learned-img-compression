"""Reuse Δ-independent encoder work within one target-rate request."""

import time

import torch

from balle2018.bitstream import pack
from balle2018.codec import Codec
from balle2018.data import pad_image


class SearchCodec(Codec):
    """A short-lived view of a CPU codec for one immutable batch of one image.

    Each quality has different conditional transforms. Only probes of the same
    quality can reuse y, the z stream, and the physical Gaussian scales.
    """

    def __init__(self, codec, image):
        if image.ndim != 4 or image.shape[0] != 1 or image.device.type != "cpu":
            raise ValueError("Expected one CPU image in NCHW format")
        self.model = codec.model
        self.checkpoint = codec.checkpoint
        self.checkpoint_hash = codec.checkpoint_hash
        self.image = image
        self.version = image._version
        self.cache = {}

    def _features(self, quality):
        model = self.model
        y = model.transform("g_a", pad_image(self.image), quality)
        z = model.transform("h_a", y.abs(), quality)
        shape = tuple(z.shape[-2:])
        strings = model.entropy_bottleneck.compress(z)
        z_hat = model.entropy_bottleneck.decompress(strings, shape)
        scales = model.transform("h_s", z_hat, quality)
        return y, strings, shape, model.gaussian_conditional.lower_bound_scale(scales)

    @torch.no_grad()
    def encode(self, image, quality=0, delta=1.0):
        if image is not self.image or image._version != self.version:
            raise ValueError("Start a new search for a different or modified image")
        start = time.perf_counter()
        self.model.controls(quality, delta)
        if quality not in self.cache:
            self.cache[quality] = self._features(quality)
        y, z_strings, shape, scales = self.cache[quality]
        # The symbols, scale-table indices and header all depend on Δ.
        gaussian = self.model.gaussian_conditional
        indexes = gaussian.build_indexes(scales / delta)
        y_strings = gaussian.compress(y / delta, indexes)
        encoded = {"strings": [y_strings, z_strings], "shape": shape}
        blob = pack(encoded, *image.shape[-2:], quality, delta, self.checkpoint_hash,
                    self.model.model_config)
        return blob, time.perf_counter() - start
