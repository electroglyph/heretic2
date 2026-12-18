import json

import torch
from safetensors.torch import load_file, save_file

from heretic.muse_glimmer import expand_checkpoint


def test_glimmer_expands_all_formats_across_shards(tmp_path):
    config = {
        "model_type": "muse_glimmer",
        "quantization_config": {
            "quant_method": "fractional_q4",
            "bits": 4,
            "group_size": 256,
        },
        "vision_config": {"hidden_size": 32},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    scale = torch.tensor([[0.25, 0.125]], dtype=torch.float16)
    offset = torch.tensor([[-3.5, -1.5]], dtype=torch.float16)
    first = {
        "text.weight_packed": torch.full((1, 256), 0xE2, dtype=torch.uint8),
        "text.weight_scale": scale,
        "vision.weight_packed": torch.full((1, 32), 0xE2, dtype=torch.uint8),
        "vision.weight_min": offset,
        "value.weight": torch.arange(-32, 32, dtype=torch.int8).view(1, 64),
        "norm.weight": torch.ones(4, dtype=torch.bfloat16),
    }
    second = {
        "text.weight_offset": offset,
        "vision.weight_scale": scale,
        "value.weight_scale": scale.clone(),
    }
    index = {}
    for filename, data in (("a.safetensors", first), ("b.safetensors", second)):
        save_file(data, tmp_path / filename)
        index.update(dict.fromkeys(data, filename))
    manifest = "model.safetensors.index.json"
    (tmp_path / manifest).write_text(json.dumps({"weight_map": index}))
    out = tmp_path / "expanded"
    expand_checkpoint(tmp_path, out)
    expanded = json.loads((out / "config.json").read_text())
    assert expanded == {
        "model_type": "muse_glimmer",
        "vision_config": config["vision_config"],
    }
    meta = json.loads((out / manifest).read_text())
    tensors = load_file(out / meta["weight_map"]["text.weight"])
    assert set(tensors) == {
        "text.weight",
        "vision.weight",
        "value.weight",
        "norm.weight",
    }
    assert all(t.dtype == torch.bfloat16 for t in tensors.values())
    assert meta["metadata"]["total_size"] == sum(t.nbytes for t in tensors.values())
    q = torch.tensor([2, 14]).repeat(2, 1).float()
    assert torch.equal(
        tensors["text.weight"].view(2, 128, 2)[:, 0], (q + offset.T) * scale.T
    )
    assert torch.equal(
        tensors["vision.weight"].view(2, 16, 2)[:, 0], q * scale.T + offset.T
    )
    assert torch.equal(
        tensors["value.weight"].view(2, 32), first["value.weight"].view(2, 32) * scale.T
    )
    assert torch.equal(tensors["norm.weight"], first["norm.weight"])
