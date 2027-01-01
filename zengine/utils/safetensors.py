"""Minimal, dependency-free reader/writer for the safetensors format.

Format: an 8-byte little-endian header length N, then N bytes of JSON mapping
tensor names to ``{"dtype", "shape", "data_offsets": [begin, end]}``, then
the raw tensor bytes. Offsets are relative to the end of the header.
"""

from __future__ import annotations

import ctypes
import json
import mmap
import struct
from pathlib import Path
from typing import Iterator

import torch

_DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
_NAMES = {v: k for k, v in _DTYPES.items()}


class SafeTensorsFile:
    """Memory-mapped, lazily-materialized view of one ``.safetensors`` file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        (n,) = struct.unpack("<Q", self._mm[:8])
        header = json.loads(self._mm[8 : 8 + n])
        self.metadata = header.pop("__metadata__", {})
        self._header = header
        self._base = 8 + n

    def keys(self) -> list[str]:
        return list(self._header)

    def get(self, name: str) -> torch.Tensor:
        info = self._header[name]
        dtype = _DTYPES[info["dtype"]]
        begin, end = info["data_offsets"]
        raw = self._mm[self._base + begin : self._base + end]  # bytes copy
        if end == begin:
            return torch.empty(info["shape"], dtype=dtype)
        t = torch.frombuffer(bytearray(raw), dtype=dtype)
        return t.reshape(info["shape"])

    def items(self) -> Iterator[tuple[str, torch.Tensor]]:
        for k in self._header:
            yield k, self.get(k)

    def close(self) -> None:
        self._mm.close()
        self._fh.close()

    def __enter__(self) -> "SafeTensorsFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def load_file(path: str | Path) -> dict[str, torch.Tensor]:
    with SafeTensorsFile(path) as f:
        return dict(f.items())


def save_file(tensors: dict[str, torch.Tensor], path: str | Path, metadata: dict[str, str] | None = None) -> None:
    header: dict = {}
    if metadata:
        header["__metadata__"] = metadata
    blobs, offset = [], 0
    for name, t in tensors.items():
        t = t.detach().cpu().clone()  # clone -> compact storage, no offset
        # ctypes avoids a numpy dependency (numpy has no bfloat16 anyway).
        data = ctypes.string_at(t.data_ptr(), t.numel() * t.element_size()) if t.numel() else b""
        header[name] = {"dtype": _NAMES[t.dtype], "shape": list(t.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)  # align data to 8 bytes
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)
