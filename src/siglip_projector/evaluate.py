"""Measure zero-shot top-1 and top-5 accuracy on an ImageNet validation tree."""

import argparse
from functools import partial

import torch
from open_clip import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES
from timm.data import ImageNetInfo
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from . import teacher
from .checkpoints import load_projection_head


@torch.inference_mode()
def classifier(model, processor, head, device, names, templates):
    """Average unit prompt vectors for each class and normalize the mean."""
    columns = []
    for start in range(0, len(names), 10):
        batch = names[start : start + 10]
        prompts = [template(name) for name in batch for template in templates]
        inputs = teacher.captions(processor, prompts)
        text = teacher.encode(model.get_text_features, inputs, device)
        vectors = head.project(text).reshape(len(batch), len(templates), -1)
        columns.append(F.normalize(vectors.mean(dim=1), dim=-1))
    return torch.cat(columns).T


def _collate(processor, batch):
    images, targets = zip(*batch)
    return teacher.images(processor, images), torch.tensor(targets)


@torch.inference_mode()
def accuracy(model, head, device, loader, classes):
    correct = torch.zeros(2, device=device, dtype=torch.long)
    count = 0
    for images, target in loader:
        image = teacher.encode(model.get_image_features, images, device)
        logits = 100.0 * head.project(image) @ classes
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite class scores.")
        matches = logits.topk(5, dim=1).indices.eq(target.to(device)[:, None])
        correct[0] += matches[:, 0].sum()
        correct[1] += matches.any(dim=1).sum()
        count += target.numel()
    if not count:
        raise ValueError("Empty validation set.")
    return tuple(n / count for n in correct.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--head", required=True, help="Local projection weights in Safetensors format."
    )
    parser.add_argument(
        "--val", required=True, help="Validation root with one directory per synset."
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    data = ImageFolder(args.val)
    if data.classes != ImageNetInfo().label_names():
        parser.error("Expected 1,000 validation directories in ImageNet class order.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    head = load_projection_head(args.head, device=device)
    if head.linear.in_features != teacher.WIDTH:
        parser.error(f"Expected a head for {teacher.WIDTH}-dimensional SigLIP2 features.")
    model, processor = teacher.load_teacher()
    model.to(device)
    loader = DataLoader(
        data,
        batch_size=args.batch_size,
        num_workers=args.workers,
        collate_fn=partial(_collate, processor),
    )
    classes = classifier(
        model, processor, head, device, IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES
    )
    top1, top5 = accuracy(model, head, device, loader, classes)
    print(f"Top-1 {top1:.6f}  Top-5 {top5:.6f}")


if __name__ == "__main__":
    main()
