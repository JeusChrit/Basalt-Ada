"""Shared Rademacher FWHT, UE4M3, and per-expert Hessian helpers for Adabess splicers."""
import struct
import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def build_ue4m3():
    vals = []
    for c in range(127):
        e, m = c >> 3, c & 7
        vals.append((m / 512.0) if e == 0 else ((1.0 + m / 8.0) * (2.0 ** (e - 7))))
    return torch.tensor(vals, dtype=torch.float32, device=DEV)

UE4M3 = build_ue4m3()
UE4M3_MID = 0.5 * (UE4M3[:-1] + UE4M3[1:])
STEPS = (-2, -1, 0, 1, 2)

def ue4m3_round(x):
    return torch.clamp(torch.searchsorted(UE4M3_MID, x.clamp(min=0.0, max=448.0)), 0, 126)

def make_rademacher_hN(N: int):
    idx = np.arange(N, dtype=np.uint64)
    signs_np = np.where(((idx * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) >> np.uint64(31), -1.0, 1.0).astype(np.float32)
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < N:
        H = np.block([[H, H], [H, -H]])
    H /= np.sqrt(float(N))
    return torch.from_numpy(signs_np).to(DEV), torch.from_numpy(H).to(DEV)

def load_cal_stats(path: str):
    with open(path, "rb") as f:
        magic, calls = struct.unpack("<2i", f.read(8))
        assert magic == 0x43414C31, f"Bad magic: {hex(magic)}"
        x2 = np.fromfile(f, dtype=np.float32, count=40 * 256 * 2048).reshape(40, 256, 2048)
        h2 = np.fromfile(f, dtype=np.float32, count=40 * 256 * 512).reshape(40, 256, 512)
        cx = np.fromfile(f, dtype=np.float32, count=40 * 2048 * 2048).reshape(40, 2048, 2048)
        ch = np.fromfile(f, dtype=np.float32, count=40 * 512 * 512).reshape(40, 512, 512)
    print(f"Loaded cal stats ({calls} calls): x2={x2.shape}, h2={h2.shape}", flush=True)
    return x2, h2, cx, ch

def to_corr_f64(gram_triu: np.ndarray):
    g = np.triu(gram_triu.astype(np.float64))
    g = g + np.triu(g, 1).T
    d = np.maximum(np.diag(g), 1e-12)
    inv_sd = 1.0 / np.sqrt(d)
    c = g * inv_sd[:, None] * inv_sd[None, :]
    np.fill_diagonal(c, 1.0)
    return torch.from_numpy(c).to(DEV)

def rot_hessian_batch(cw_np: np.ndarray, corr_t: torch.Tensor, signs: torch.Tensor, HN: torch.Tensor):
    cw = torch.from_numpy(np.ascontiguousarray(cw_np, np.float64)).to(DEV)
    row_sum = cw.sum(dim=-1, keepdim=True)
    active = row_sum[:, 0] > 0
    mean_cw = cw[active].mean(dim=0, keepdim=True).clamp(min=1e-12) if active.any() else torch.ones((1, cw.shape[-1]), dtype=torch.float64, device=DEV)
    cw = torch.where(row_sum > 0, cw.clamp(min=1e-12), mean_cw)
    sq = torch.sqrt(cw) * signs.to(torch.float64)[None, :]
    H = sq[:, :, None] * corr_t[None, :, :] * sq[:, None, :]
    Hd = HN.to(torch.float64)
    return torch.matmul(torch.matmul(Hd[None], H), Hd[None]).contiguous()

TILE_COORDS = []
for _tid in range(136):
    _by, _rem = 0, _tid
    while _rem >= 16 - _by:
        _rem -= 16 - _by; _by += 1
    TILE_COORDS.append((_by, _by + _rem))

def load_layer_per_expert_he(he_dir: str, L: int):
    win, loc = L // 8, L % 8
    path = f"{he_dir}/he_w{win}.bin"
    floats_per_layer = 256 * 136 * 1024
    with open(path, "rb") as f:
        f.seek(loc * floats_per_layer * 4)
        tiles = np.fromfile(f, dtype=np.float32, count=floats_per_layer).reshape(256, 136, 32, 32)
    full = np.empty((256, 512, 512), dtype=np.float32)
    for tid, (by, bx) in enumerate(TILE_COORDS):
        r0, c0 = by * 32, bx * 32
        full[:, r0:r0+32, c0:c0+32] = tiles[:, tid]
        if bx > by:
            full[:, c0:c0+32, r0:r0+32] = np.swapaxes(tiles[:, tid], 1, 2)
    tr = np.trace(full, axis1=1, axis2=2)
    active = tr > 0
    if not np.all(active):
        mean_h = full[active].mean(axis=0) if np.any(active) else np.eye(512, dtype=np.float32)
        full[~active] = mean_h
    return full, int((~active).sum())
