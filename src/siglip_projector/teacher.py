"""One frozen SigLIP2 encoder and one preprocessing policy for training and evaluation."""

import torch
from transformers import AutoModel, AutoProcessor

WIDTH = 1152
MODEL = "google/siglip2-so400m-patch16-naflex"
REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"


def load_teacher():
    model = AutoModel.from_pretrained(MODEL, revision=REVISION)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    return model.eval().requires_grad_(False), processor


def images(processor, batch):
    inputs = processor(images=list(batch), max_num_patches=256, return_tensors="pt")
    return {k: inputs[k] for k in ("pixel_values", "pixel_attention_mask", "spatial_shapes")}


def captions(processor, texts):
    tokens = processor(
        text=[text.lower() for text in texts],
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )
    # This NaFlex snapshot pools at the final padded position.
    return {"input_ids": tokens["input_ids"]}


@torch.no_grad()
def encode(feature_fn, inputs, device):
    return feature_fn(**{key: value.to(device) for key, value in inputs.items()})
