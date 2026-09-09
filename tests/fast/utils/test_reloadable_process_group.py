"""CPU coverage for collective dispatch across process-group reloads."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist

from miles.utils import reloadable_process_group as reloadable


def test_collectives_use_current_backend_after_reload(tmp_path, monkeypatch):
    # Preserve main's forwarding contract; no GPU or external cluster is needed.
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=15),
    )
    cls = reloadable.ReloadableProcessGroup
    monkeypatch.setattr(cls, "GROUPS", {})
    monkeypatch.setattr(reloadable, "old_new_group_dict", {os.getpid(): dist.new_group})
    try:
        wrapper = cls(dist.new_group(backend="gloo"), (), {"backend": "gloo"})
        for cycle in range(3):
            tensor = torch.tensor([float(cycle + 1)])
            wrapper.allreduce([tensor]).wait()
            torch.testing.assert_close(tensor, torch.tensor([float(cycle + 1)]))
            # A cached wrapper must resolve the newly created communication backend.
            assert wrapper._get_backend(torch.device("cpu")) is wrapper.group._get_backend(torch.device("cpu"))
            cls.destroy_process_groups()
            assert wrapper.group is None
            cls.reload_process_groups()
    finally:
        cls.destroy_process_groups()
        dist.destroy_process_group()
