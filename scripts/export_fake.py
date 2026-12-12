import json
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from utils.export_distillation import _gather_tensor, clean_name

checkpoint, output = map(Path, sys.argv[1:])
metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
dist.init_process_group("gloo", timeout=timedelta(hours=1))
try:
    rank = dist.get_rank()
    if dist.get_world_size() != metadata["world_size"]:
        raise ValueError("进程数必须等于 checkpoint 的分片数")
    if output.exists():
        raise FileExistsError(output)

    state = torch.load(
        checkpoint / f"rank_{rank:05d}.pt",
        map_location="cpu",
        weights_only=False,
    )
    if state["step"] != metadata["step"] or state["signature"] != metadata["signature"]:
        raise ValueError("分片与 checkpoint 元数据不匹配")

    fake = state["fake"]["model"]
    del state
    full = {}
    for name in sorted(fake):
        tensor = _gather_tensor(fake[name])
        if rank == 0:
            key = clean_name(name)
            if key in full:
                raise ValueError(f"重复权重键: {key}")
            full[key] = tensor

    if rank == 0:
        temporary = output.with_suffix(".pt.tmp")
        torch.save({"fake": full, "step": metadata["step"]}, temporary)
        temporary.replace(output)
        print(f"已导出 {len(full)} 个 fake 权重张量到 {output}", flush=True)
    dist.barrier()
finally:
    dist.destroy_process_group()
