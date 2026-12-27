from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.utils.common import ceil_align, ceil_div

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator


class RowShard(msgspec.Struct, frozen=True, kw_only=True):
    """Partition replicated indexer queries and gather their selections in row order.

    CPU scores are row-independent. GPU prefill kernels using bf16 logits can
    change picks near the selection floor when the tile's row count changes.
    """

    group: GroupCoordinator
    rank: int
    world: int
    # GPU prefill groups 128 // heads rows into an MMA tile. Use 1 on CPU.
    row_align: int
    # Optional outer communicator world/offset when ``world`` is a replica
    # subgroup inside ``group`` (e.g. MiniMax TP8 with 4 index heads -> 2-rank
    # replica pairs sharing ``attn_tp_group`` without a separate NCCL group).
    group_world: int = 0
    group_offset: int = 0

    def rows_per_rank(self, num_rows: int) -> int:
        return ceil_align(ceil_div(num_rows, self.world), self.row_align)

    def local_rows(self, num_rows: int) -> slice:
        per = self.rows_per_rank(num_rows)
        start = min(self.rank * per, num_rows)
        return slice(start, min(start + per, num_rows))

    def gather(self, local: torch.Tensor, num_rows: int) -> torch.Tensor:
        """``[num_rows, ...]`` from every rank's ``[rows_per_rank, ...]`` share;
        the last share's padding rows fall past ``num_rows`` and are dropped."""
        outer_world = self.group_world or self.world
        if outer_world == self.world and self.group_offset == 0:
            gathered = local.new_empty((self.world * local.shape[0], *local.shape[1:]))
            self.group.all_gather_into_tensor(gathered, local.contiguous())
            return gathered[:num_rows]
        gathered_all = local.new_empty((outer_world, *local.shape))
        self.group.all_gather_into_tensor(
            gathered_all.view(outer_world * local.shape[0], *local.shape[1:]),
            local.contiguous(),
        )
        sub = gathered_all[self.group_offset : self.group_offset + self.world]
        return sub.reshape(self.world * local.shape[0], *local.shape[1:])[:num_rows]

    def gather_into(self, out: torch.Tensor, local: torch.Tensor) -> None:
        outer_world = self.group_world or self.world
        if (
            outer_world == self.world
            and self.group_offset == 0
            and out.size(0) == self.world * local.size(0)
            and out.is_contiguous()
        ):
            self.group.all_gather_into_tensor(out, local.contiguous())
        else:
            out.copy_(self.gather(local, out.size(0)))
