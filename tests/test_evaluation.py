import sys
from types import SimpleNamespace

import pytest
import torch
from helpers import factory
from PIL import Image
from safetensors.torch import save_file
from torch.nn import functional as F

from siglip_projector import ProjectionNetwork, evaluate, load_projection_head


def test_evaluation(tmp_path):
    torch.manual_seed(7)
    model, processor = factory()
    model.eval().requires_grad_(False)
    state = {"projection." + k: v for k, v in ProjectionNetwork(3, 5).state_dict().items()}
    path = tmp_path / "head.safetensors"
    save_file(state, path)
    head = load_projection_head(path)
    names = list("ABCDEFGHIJK")
    templates = [lambda c: c + " Shape", lambda c: "A " + c]
    columns = evaluate.classifier(model, processor, head, "cpu", names, templates)
    assert processor.text == ["k shape", "a k"]
    assert columns.shape == (5, 11)
    torch.testing.assert_close(columns.norm(dim=0), torch.ones(11))
    for j, name in enumerate(names):
        inputs = evaluate.teacher.captions(processor, [template(name) for template in templates])
        features = model.get_text_features(**inputs)
        expected = F.normalize(head.project(features).mean(0), dim=0)
        torch.testing.assert_close(columns[:, j], expected)
    # Choose targets with known ranks, and leave a short last batch.
    x = torch.rand(3, 3)
    order = (100.0 * head.project(x) @ columns).topk(6).indices
    labels = order[torch.arange(3), [0, 4, 5]]

    def batch(s):
        n = len(x[s])
        return {
            "pixel_values": x[s].repeat(1, 256).unsqueeze(1).expand(-1, 256, -1),
            "pixel_attention_mask": torch.ones(n, 256, dtype=torch.int32),
            "spatial_shapes": torch.ones(n, 2, dtype=torch.long),
        }, labels[s]

    assert evaluate.accuracy(
        model, head, "cpu", [batch(slice(2)), batch(slice(2, None))], columns
    ) == (1 / 3, 2 / 3)


def test_eval_rejects_invalid_head_before_teacher(tmp_path, monkeypatch):
    path = tmp_path / "invalid.safetensors"
    save_file({"unrecognized": torch.zeros(1)}, path)
    monkeypatch.setattr(sys, "argv", ["siglip-eval", "--head", str(path), "--val", str(tmp_path)])

    def forbidden():
        pytest.fail("Loaded the teacher for invalid inputs.")

    monkeypatch.setattr(evaluate.teacher, "load_teacher", forbidden)
    dataset = SimpleNamespace(classes=[])
    monkeypatch.setattr(evaluate, "ImageFolder", lambda _: dataset)
    for names in (["n01440764"], sorted(str(i) for i in range(1000))):
        dataset.classes = names
        with pytest.raises(SystemExit):
            evaluate.main()
    dataset.classes = evaluate.ImageNetInfo().label_names()
    with pytest.raises(ValueError, match="six projection"):
        evaluate.main()
    save_file({"projection." + k: v for k, v in ProjectionNetwork(3, 5).state_dict().items()}, path)
    with pytest.raises(SystemExit):
        evaluate.main()


def test_eval_command(tmp_path, monkeypatch, capsys):
    names = evaluate.ImageNetInfo().label_names()
    assert len(names) == len(evaluate.IMAGENET_CLASSNAMES) == 1000
    assert names == sorted(names)
    root = tmp_path / "val"
    colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    for name, rgb in zip(names, colors):
        (root / name).mkdir(parents=True)
        Image.new("RGB", (5, 5), tuple(255 * v for v in rgb)).save(root / name / "image.png")
    # Cyan ranks red last. The other six images match their class exactly.
    Image.new("RGB", (5, 5), (0, 255, 255)).save(root / names[0] / "extra.png")
    path = tmp_path / "head.safetensors"
    state = {
        "projection." + k: torch.zeros_like(v)
        for k, v in ProjectionNetwork(3, 3).state_dict().items()
    }
    state["projection.linear.weight"] = torch.eye(3)
    save_file(state, path)
    monkeypatch.setattr(sys, "argv", ["siglip-eval", "--head", str(path), "--val", str(root)])
    monkeypatch.setattr(
        evaluate, "ImageNetInfo", lambda: SimpleNamespace(label_names=lambda: names[:6])
    )
    monkeypatch.setattr(evaluate, "IMAGENET_CLASSNAMES", list("ABCDEF"))
    monkeypatch.setattr(evaluate, "OPENAI_IMAGENET_TEMPLATES", [str])
    monkeypatch.setattr(evaluate.teacher, "WIDTH", 3)
    model, processor = factory()
    palette = torch.tensor(colors, dtype=torch.float32)
    monkeypatch.setattr(
        model, "get_text_features", lambda input_ids: palette[input_ids[:, 0] - ord("a")]
    )
    monkeypatch.setattr(
        evaluate.teacher, "load_teacher", lambda: (model.eval().requires_grad_(False), processor)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    evaluate.main()
    assert capsys.readouterr().out.strip() == "Top-1 0.857143  Top-5 0.857143"
