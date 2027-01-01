import torch

from zengine.utils.safetensors import SafeTensorsFile, load_file, save_file


def test_roundtrip_all_dtypes(tmp_path):
    tensors = {
        "a": torch.randn(3, 5),
        "b": torch.randn(7).to(torch.bfloat16),
        "c": torch.randn(2, 2, 2).half(),
        "d": torch.arange(10, dtype=torch.int64)[2:8],  # view with storage offset
        "e": torch.tensor([True, False]),
        "empty": torch.empty(0, 4),
    }
    path = tmp_path / "x.safetensors"
    save_file(tensors, path, metadata={"format": "pt"})
    back = load_file(path)
    assert back.keys() == tensors.keys()
    for k, v in tensors.items():
        assert back[k].dtype == v.dtype and torch.equal(back[k], v), k
    with SafeTensorsFile(path) as f:
        assert f.metadata == {"format": "pt"}
