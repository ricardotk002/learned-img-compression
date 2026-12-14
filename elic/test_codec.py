import unittest

import torch
from PIL import Image
from balle2017.evaluate import classical_encode

from balle2017.arithmetic import Arithmetic
from .codec import code_values, compress, decompress
from .model import ELIC, ELICSmall, GROUPS


class ELICCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_tail_symbols_round_trip(self):
        mean = torch.tensor([0.25, -0.25, 0., 0., 0., 0.])
        scale = torch.tensor([0.11, 0.11, 1., 2., 4., 8.])
        values = mean+torch.tensor([-92., 71., -32., 32., -4., 5.])
        for logistic in (False, True):
            coder = Arithmetic()
            code_values(coder, mean, scale, values, logistic=logistic)
            decoded = code_values(Arithmetic(coder.finish()), mean, scale, logistic=logistic)
            torch.testing.assert_close(decoded, values, atol=0, rtol=0)

    def test_jpeg2000_bitstream_enables_rgb_color_transform(self):
        for mode, expected in (('RGB', 1), ('L', 0)):
            image = Image.new(mode, (192, 192))
            data = classical_encode(image, 'jpeg2000', 10)
            cod = data.index(bytes([0xff, 0x52]))
            # JPEG2000 COD: marker, length, style, progression, layers, then MCT.
            self.assertEqual(data[cod+8], expected)

    @torch.no_grad()
    def test_nonanchors_cannot_influence_their_own_prediction(self):
        model = ELICSmall(width=8).eval()
        hyper = torch.randn(1, 2*sum(GROUPS), 4, 4)

        def trace(change_nonanchors):
            parameters = []

            def visit(index, mask, mean, scale):
                parameters.append((mean.clone(), scale.clone()))
                return mean + (1 if change_nonanchors and index == 0 and len(parameters) == 2 else 0)

            model.traverse(hyper, visit)
            return parameters

        original, changed = trace(False), trace(True)
        for i in range(2):
            for left, right in zip(original[i], changed[i]):
                torch.testing.assert_close(left, right, atol=0, rtol=0)
        self.assertFalse(torch.equal(original[2][0], changed[2][0]))

    @torch.no_grad()
    def test_independent_file_decode_at_odd_size(self):
        encoder = ELICSmall(width=8).eval()
        decoder = ELICSmall(width=8).eval()
        decoder.load_state_dict(encoder.state_dict())
        image = torch.rand(1, 3, 33, 67)
        stream = compress(encoder, image)
        expected = encoder(image)
        actual = decompress(decoder, stream)
        for key in ('x_hat', 'y_hat'):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        self.assertEqual(actual['x_hat'].shape, image.shape)
        self.assertEqual(sum(actual[key] for key in ('header_bytes', 'z_bytes', 'y_bytes')), len(stream))
        with self.assertRaises(ValueError):
            decompress(decoder, stream[:-1])

    @torch.no_grad()
    def test_spatial_ablation_round_trip_and_fingerprint(self):
        full = ELIC(width=8).eval()
        ablated = ELIC(width=8, context_mode='no_spatial').eval()
        ablated.load_state_dict(full.state_dict(), strict=False)
        x = torch.rand(1, 3, 33, 67)
        stream = compress(ablated, x)
        torch.testing.assert_close(decompress(ablated, stream)['x_hat'],
                                   ablated(x)['x_hat'], atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, 'Checkpoint'):
            decompress(full, stream)

    @torch.no_grad()
    def test_spatial_ablation_ignores_anchor_values(self):
        model = ELIC(width=8, context_mode='no_spatial').eval()
        hyper = torch.randn(1, 2*sum(GROUPS), 4, 4)
        traces = []
        for offset in (0., 10.):
            parameters = []
            def visit(index, mask, mean, scale):
                if index == 0:
                    parameters.append((mean.clone(), scale.clone()))
                return mean + offset
            model.traverse(hyper, visit)
            traces.append(parameters)
        for left, right in zip(traces[0][1], traces[1][1]):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
