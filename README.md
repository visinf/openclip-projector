# OpenCLIP Projector

A small [OpenCLIP](https://github.com/mlfoundations/open_clip) add-on for training a shared projector on frozen SigLIP2 image and text features.

## Checkpoints

[LucidLyra](https://arxiv.org/abs/2610.40495) uses the **128-D** projector. All three heads take 1,152-dimensional [SigLIP2 SO400M/16 NaFlex](https://huggingface.co/google/siglip2-so400m-patch16-naflex) features.

| Output | Checkpoint | Size |
| --- | --- | ---: |
| 64-D | [siglip2-projector-64.safetensors](./checkpoints/siglip2-projector-64.safetensors) | 22.7 MB |
| **128-D** | [siglip2-projector-128.safetensors](./checkpoints/siglip2-projector-128.safetensors) | 24.2 MB |
| 256-D | [siglip2-projector-256.safetensors](./checkpoints/siglip2-projector-256.safetensors) | 27.2 MB |

## Use a checkpoint

The repository includes all three checkpoints.
Install the package with `python -m pip install .` from the repository root.
Run the example from the same directory.

```python
import torch
from siglip_projector import load_projection_head

head = load_projection_head("checkpoints/siglip2-projector-128.safetensors")
features = torch.randn(4, 1152)  # Replace with raw image or text embeddings.
projected = head.project(features)  # Four normalized 128-D vectors
```

## Train your own

Pair images and captions in local WebDataset tar files, such as `001.jpg` and `001.txt`.

```sh
python -m pip install '.[train]'
siglip-train --shards 'data/{0000..0007}.tar' --samples 4096 \
  --dim 128 --batch-size 32 --epochs 2 --warmup 20 --output runs/single
siglip-export runs/single/epoch-2.pt projector.safetensors
```

## Acknowledgments

We adapted most of the code in this project from [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip).
We thank the OpenCLIP authors and contributors for sharing their work ([Ilharco et al., 2021](https://doi.org/10.5281/zenodo.5143773)).

[MIT license](LICENSE) for code · [Apache 2.0](checkpoints/LICENSE) for weights
