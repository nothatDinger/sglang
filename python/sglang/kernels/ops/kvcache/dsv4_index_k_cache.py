"""Paged C4 index-key transfers between host storage and device scoring buffers."""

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


def copy_packed_index_rows(
    src_buffers, dst_buffers, src_slots, dst_slots, page_size, *, fp4, preshuffle
):
    def views(buffers):
        return index_key_views(
            buffers[0].view(torch.uint8),
            buffers[1] if len(buffers) == 2 else None,
            page_size,
            fp4,
            preshuffle,
        )

    copy_index_rows(
        views(src_buffers), views(dst_buffers), src_slots, dst_slots, page_size
    )


@triton.jit
def _collect_index_pages(
    table,
    lengths,
    seen,
    pages,
    count,
    warm_pages,
    track_step,
    missing_pages,
    missing_count,
    columns,
    capacity,
    row_stride,
    col_stride,
    len_stride,
    PAGE: tl.constexpr,
    LENGTH_DIVISOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(lengths + req * len_stride)
    # A partial group of four full tokens has no compressed index row yet.
    visible = (cols < columns) & (cols * PAGE < length // LENGTH_DIVISOR)
    ids = tl.load(table + req * row_stride + cols * col_stride, visible, other=-1)
    valid = (ids >= 0) & (ids < capacity)
    # A shared prefix appears only once in the transfer list. Padding and
    # stale page-table entries past a request's length never touch the cache.
    previous = tl.atomic_xchg(seen + ids, 1, mask=valid, sem="relaxed")
    take = valid & (previous == 0)
    destinations = tl.atomic_add(
        count + tl.full((BLOCK,), 0, tl.int32), 1, mask=take, sem="relaxed"
    )
    tl.store(pages + destinations, ids, mask=take)
    if missing_pages is not None:
        warm = tl.load(warm_pages + ids, mask=take, other=0)
        missing = take & ((tl.load(track_step) == 0) | (warm == 0))
        dest = tl.atomic_add(
            missing_count + tl.full((BLOCK,), 0, tl.int32),
            1,
            mask=missing,
            sem="relaxed",
        )
        tl.store(missing_pages + dest, ids, mask=missing)


def collect_index_pages(
    table,
    lengths,
    page_size,
    seen,
    pages,
    count,
    *,
    length_divisor=1,
    warm_pages=None,
    track_step=None,
    missing_pages=None,
    missing_count=None,
):
    """Collect the visible pages and, when requested, the first-layer misses."""
    seen.zero_()
    count.zero_()
    if missing_count is not None:
        missing_count.zero_()
    if table.numel():
        rows, columns = table.shape
        lengths = lengths.view(-1)
        assert lengths.numel() == rows
        _collect_index_pages[(rows, triton.cdiv(columns, 64))](
            table,
            lengths,
            seen,
            pages,
            count,
            warm_pages,
            track_step,
            missing_pages,
            missing_count,
            columns,
            pages.numel(),
            *table.stride(),
            lengths.stride(0),
            page_size,
            length_divisor,
            64,
        )


@triton.jit
def _load_index_pages(
    src,
    dst,
    pages,
    count,
    enabled,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    num_pages = tl.load(count)
    if enabled is not None:
        # Tail prefetch is useful only for a scheduler-owned decode batch.
        num_pages = tl.where(tl.load(enabled) != 0, num_pages, 0)
    for i in range(tl.program_id(0), num_pages, tl.num_programs(0)):
        page = tl.load(pages + i).to(tl.int64)
        pos = page * WORDS + offsets
        data = tl.load(src + pos, mask=offsets < WORDS, other=0)
        tl.store(dst + pos, data, mask=offsets < WORDS)


def load_index_pages(src, dst, pages, count, *, enabled=None):
    """Copy the selected packed pages at their original physical addresses."""
    src = src.view(torch.uint8).view(torch.int32)
    dst = dst.view(torch.uint8).view(torch.int32)
    words = src[0].numel()
    # Bound the number of copy CTAs sharing the device with the active indexer.
    _load_index_pages[(min(32, pages.numel()),)](
        src, dst, pages, count, enabled, words, triton.next_power_of_2(words)
    )
