"""Append-only JSONL metrics log (one JSON object per line)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from zengine.distributed.parallel import tp_rank


class MetricsLogger:
    """Writes ``{"step", "time", **metrics}`` lines; only rank 0 writes."""

    def __init__(self, path: str | Path | None, echo: bool = True):
        self.path = Path(path) if path else None
        self.echo = echo and tp_rank() == 0
        if self.path and tp_rank() == 0:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, step: int, metrics: dict, prefix: str = "") -> None:
        rec = {"step": step, "time": round(time.time(), 3), **{f"{prefix}{k}": v for k, v in metrics.items()}}
        if self.path and tp_rank() == 0:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if self.echo:
            shown = " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items() if k != "time")
            print(shown, flush=True)


def read_metrics(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
