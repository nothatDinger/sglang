"""C4 index-key page layouts shared by the prefill backup and CPU decode."""

import torch
import triton
import triton.language as tl


def index_key_views(
    payload: torch.Tensor,
    split_scales: torch.Tensor | None,
    page_size: int,
    fp4: bool,
    preshuffle: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Views only. Address a row as [page, slot // 16, slot % 16, group, byte]
    # in all three wire layouts without gathering or transposing entire pages.
    pages, tiles = payload.size(0), page_size // 16
    if split_scales is not None:
        assert fp4 and page_size == 64
        keys = payload.view(pages, 4, tiles, 16, 16).permute(0, 2, 3, 1, 4)
        scales = split_scales.view(pages, 4, 16, tiles).permute(0, 3, 2, 1)
        return keys, scales

    groups = 4 if fp4 else 8
    keys, scales = payload.split((page_size * groups * 16, page_size * 4), dim=1)
    if preshuffle and not fp4:
        keys = keys.view(pages, tiles, groups, 16, 16).transpose(2, 3)
    else:
        keys = keys.view(pages, tiles, 16, groups, 16)
    if not fp4:
        scales = scales.view(torch.float32)
    return keys, scales.view(pages, tiles, 16, -1)


@triton.jit
def _copy_index_rows(
    src_keys,
    src_scales,
    dst_keys,
    dst_scales,
    src_slots,
    dst_slots,
    count,
    PAGE: tl.constexpr,
    KS: tl.constexpr,
    SS: tl.constexpr,
    KEY_BYTES: tl.constexpr,
    SCALES: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    src = tl.load(src_slots + rows, rows < count, other=0).to(tl.int64)
    dst = tl.load(dst_slots + rows, rows < count, other=0).to(tl.int64)
    valid = (src > 0) & (dst > 0)
    # Logical views use [page, tile, row in tile, group, byte in group]
    # for keys and [page, tile, row in tile, scale] for scales.
    src_key = src // PAGE * KS[0] + src % PAGE // 16 * KS[1] + src % 16 * KS[2]
    dst_key = dst // PAGE * KS[0] + dst % PAGE // 16 * KS[1] + dst % 16 * KS[2]
    col = tl.arange(0, KEY_BYTES)
    offset = col // 16 * KS[3] + col % 16
    key = tl.load(
        src_keys + src_key[:, None] + offset[None, :], valid[:, None], other=0
    )
    tl.store(dst_keys + dst_key[:, None] + offset[None, :], key, valid[:, None])

    src_scale = src // PAGE * SS[0] + src % PAGE // 16 * SS[1] + src % 16 * SS[2]
    dst_scale = dst // PAGE * SS[0] + dst % PAGE // 16 * SS[1] + dst % 16 * SS[2]
    group = tl.arange(0, SCALES) * SS[3]
    scale = tl.load(
        src_scales + src_scale[:, None] + group[None, :], valid[:, None], other=0
    )
    tl.store(dst_scales + dst_scale[:, None] + group[None, :], scale, valid[:, None])


def copy_index_rows(
    src: tuple[torch.Tensor, torch.Tensor],
    dst: tuple[torch.Tensor, torch.Tensor],
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    page_size: int,
) -> None:
    """Slots are compressor destinations, with zero denoting an unwritten row."""
    keys, scales = src
    dst_keys, dst_scales = dst
    assert keys.stride() == dst_keys.stride() and scales.stride() == dst_scales.stride()
    if src_slots.numel():
        _copy_index_rows[(triton.cdiv(src_slots.numel(), 16),)](
            keys,
            scales,
            dst_keys,
            dst_scales,
            src_slots,
            dst_slots,
            src_slots.numel(),
            page_size,
            keys.stride(),
            scales.stride(),
            keys.size(3) * 16,
            scales.size(3),
            16,
        )
