"""Tiny processor and encoder for exercising the installed training path offline."""

import io
import math
import tarfile
from types import SimpleNamespace

import torch
from PIL import Image


def shards(root, counts=(4, 6), missing=None):
    for i, count in enumerate(counts):
        with tarfile.open(root / f"{i}.tar", "w") as tar:
            for j in range(count):
                image = Image.new("RGB", (7, 9), (j * 20, i * 40, 30))
                buf = io.BytesIO()
                image.save(buf, "PNG")
                for suffix, value in [("png", buf.getvalue()), ("txt", f"Sample {j}".encode())]:
                    if i == j == 0 and suffix == missing:
                        continue
                    entry = tarfile.TarInfo(f"{i}-{j}.{suffix}")
                    entry.size = len(value)
                    tar.addfile(entry, io.BytesIO(value))
    return str(root / "{0..1}.tar")


class Processor:
    def __call__(self, *, return_tensors, images=None, text=None, **kwargs):
        assert return_tensors == "pt"
        if images is not None:
            assert kwargs == {"max_num_patches": 256}
            return {
                "pixel_values": (torch.tensor([im.getpixel((0, 0)) for im in images]) / 255)
                .repeat(1, 256)
                .unsqueeze(1)
                .expand(-1, 256, -1),
                "pixel_attention_mask": torch.ones(len(images), 256, dtype=torch.int32),
                "spatial_shapes": torch.ones(len(images), 2, dtype=torch.long),
            }
        assert kwargs == {"max_length": 64, "padding": "max_length", "truncation": True}
        assert all(s == s.lower() for s in text)
        self.text = text
        return {"input_ids": torch.tensor([list(s.encode()[:64].ljust(64, b" ")) for s in text])}


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(projection_size=3))
        self.logit_scale = torch.nn.Parameter(torch.tensor(math.log(120)))
        self.logit_bias = torch.nn.Parameter(torch.tensor(-5.0))

    def get_image_features(self, pixel_values, pixel_attention_mask, spatial_shapes):
        assert not self.training and not torch.is_grad_enabled()
        assert not any(p.requires_grad for p in self.parameters())
        assert pixel_attention_mask.dtype == torch.int32
        assert spatial_shapes.dtype == torch.long
        assert pixel_values.shape[1:] == (256, 768)
        assert pixel_attention_mask.shape == pixel_values.shape[:2]
        assert spatial_shapes.shape == (len(pixel_values), 2)
        return pixel_values[:, 0, :3]

    def get_text_features(self, input_ids):
        assert input_ids.shape[1] == 64 and input_ids.dtype == torch.long
        return input_ids.float().reshape(-1, 8, 8).mean(1)[:, :3] / 128


def factory():
    return Encoder(), Processor()
