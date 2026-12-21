#!/usr/bin/env python3
"""Splice Qwen4-35B-A3B BF16 experts into Adabess type 48 (B=16 LM31_ROT) using per-expert Hessians."""
import argparse, json, math, os, shutil, struct, sys, time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_file import ModelFile
from common import DEV, UE4M3, STEPS, make_rademacher_hN, ue4m3_round, load_cal_stats, to_corr_f64, rot_hessian_batch, load_layer_per_expert_he
from retag_pack import retag

LM_INT  = torch.tensor([1, 4, 7, 10, 14, 18, 23, 31, -1, -4, -7, -10, -14, -18, -23, -31], dtype=torch.float32, device=DEV)
LM_NORM = LM_INT / 31.0

def lm31_b16_gptq_batch(w_rot, h_rot, base_damp=0.10, block=128):
    B, R, K = w_rot.shape
    w_orig = w_rot; w = w_rot.clone(); h = h_rot.clone()
    dg0 = torch.diagonal(h, dim1=1, dim2=2); dg0[dg0 <= 0] = 1.0
    eye = torch.eye(K, dtype=torch.float64, device=DEV)
    mean_d = dg0.mean(-1)[:, None, None]
    for damp in (base_damp, max(base_damp * 2.5, 0.25), 0.5, 1.0):
        try:
            hd = h + damp * mean_d * eye
            hinv = torch.linalg.cholesky(torch.linalg.inv(hd)).mT.to(torch.float32).contiguous()
            dg = torch.diagonal(hd, dim1=1, dim2=2).to(torch.float32)
            break
        except RuntimeError:
            continue
    del h

    gs_norm = w.abs().amax(dim=(1, 2)).clamp(min=1e-12) / 448.0
    gs_tail = gs_norm / 31.0
    codes = torch.empty((B, R, K), dtype=torch.uint8, device=DEV)
    sc_out = torch.empty((B, R, K // 16), dtype=torch.uint8, device=DEV)
    w_dq = torch.empty_like(w)

    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        w1 = w[:, :, i1:i2].clone(); e1 = torch.zeros_like(w1); hi = hinv[:, i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if c % 16 == 0:
                blk = w1[:, :, i:i + 16]; cw = dg[:, None, c:c + 16]
                c0 = ue4m3_round(blk.abs().amax(-1) / gs_norm[:, None])
                be = bc = bsd = None
                for d in STEPS:
                    cc = torch.clamp(c0 + d, 0, 126)
                    sd = UE4M3[cc] * gs_norm[:, None]
                    inv = torch.where(sd > 0, 1.0 / sd.clamp(min=1e-30), torch.zeros_like(sd))
                    idx = ((blk * inv[..., None])[..., None] - LM_NORM).abs().argmin(-1)
                    err = (((LM_NORM[idx] * sd[..., None] - blk) ** 2) * cw).sum(-1)
                    if be is None: be, bc, bsd = err, cc, sd
                    else:
                        bt = err < be
                        be = torch.where(bt, err, be); bc = torch.where(bt, cc, bc); bsd = torch.where(bt, sd, bsd)
                sc_out[:, :, c // 16] = bc.to(torch.uint8)
                sd = bsd; inv = torch.where(sd > 0, 1.0 / sd.clamp(min=1e-30), torch.zeros_like(sd))
            idx = ((w1[:, :, i] * inv)[..., None] - LM_NORM).abs().argmin(-1)
            codes[:, :, c] = idx.to(torch.uint8)
            dq = LM_NORM[idx] * sd
            w_dq[:, :, c] = dq
            err = (w1[:, :, i] - dq) / hi[:, i, i][:, None]
            w1[:, :, i:] -= err[:, :, None] * hi[:, None, i, i:]
            e1[:, :, i] = err
        if i2 < K:
            w[:, :, i2:] -= torch.bmm(e1, hinv[:, i1:i2, i2:])

    e64 = (w_orig - w_dq).to(torch.float64); w64 = w_orig.to(torch.float64)
    num = (torch.bmm(e64, h_rot) * e64).sum().item()
    den = (torch.bmm(w64, h_rot) * w64).sum().item() + 1e-12
    wn  = ((w_orig - w_dq) ** 2).sum().item(); wd = (w_orig ** 2).sum().item() + 1e-12
    sc_np = sc_out.cpu().numpy().reshape(B, R, K // 64, 4)
    q_np  = codes.cpu().numpy().reshape(B, R, K // 64, 4, 16)
    nib   = (q_np[:, :, :, :, :8] | (q_np[:, :, :, :, 8:] << 4)).reshape(B, R, K // 64, 32)
    packed = np.concatenate([sc_np, nib], axis=-1).astype(np.uint8)
    return packed, gs_tail.cpu().numpy().astype(np.float32), (num, den, wn, wd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Base Qwen4-35B-A3B-NVFP4.basalt pack")
    ap.add_argument("--bf16", required=True, help="Directory with Qwen4 BF16 safetensors")
    ap.add_argument("--stats", required=True, help="Path to qwen4_cal_stats_v2.bin")
    ap.add_argument("--he-dir", required=True, help="Directory containing he_w0.bin..he_w4.bin")
    ap.add_argument("--out", required=True, help="Output .basalt path (updated in-place if exists)")
    ap.add_argument("--damp", type=float, default=0.10)
    a = ap.parse_args()

    if not Path(a.out).exists():
        print(f"Copying {a.base} -> {a.out} ...", flush=True)
        shutil.copyfile(a.base, a.out)

    x2, _, cx, _ = load_cal_stats(a.stats)
    mf = ModelFile(a.out)
    exp_off, _ = mf.section("experts")
    layout = [tuple(int(v) for v in l.split()[:5]) for l in mf.read("experts.layout").decode().splitlines() if l.strip() and not l.startswith("#")]
    wmap = json.load(open(os.path.join(a.bf16, "model.safetensors.index.json")))["weight_map"]
    s2048, H2048 = make_rademacher_hN(2048); s512, H512 = make_rademacher_hN(512)
    s512_d, H512_d = s512.double(), H512.double()

    t0 = time.time()
    with open(a.out, "r+b") as fout:
        for L in range(40):
            tl = time.time()
            corr_x = to_corr_f64(cx[L])
            he_all, _ = load_layer_per_expert_he(a.he_dir, L)
            gk = f"model.language_model.layers.{L}.mlp.experts.gate_up_proj"
            dk = f"model.language_model.layers.{L}.mlp.experts.down_proj"
            with safe_open(os.path.join(a.bf16, wmap[gk]), framework="pt", device="cpu") as fg: gu_all = fg.get_tensor(gk)
            with safe_open(os.path.join(a.bf16, wmap[dk]), framework="pt", device="cpu") as fd: dn_all = fd.get_tensor(dk)
            _, _, _, lay_off, bsz = layout[L]
            stg = [0.0]*4; std = [0.0]*4

            for e0 in range(0, 256, 32):
                e1 = e0 + 32
                gu = gu_all[e0:e1].to(device=DEV, dtype=torch.float32)
                dn = dn_all[e0:e1].to(device=DEV, dtype=torch.float32)
                gu_r = (gu * s2048) @ H2048
                dn_r = (dn * s512)  @ H512

                Hx_rot = rot_hessian_batch(x2[L, e0:e1], corr_x, s2048, H2048)
                pg, sg_t, mg = lm31_b16_gptq_batch(gu_r[:, :512], Hx_rot, base_damp=a.damp)
                pu, su_t, mu = lm31_b16_gptq_batch(gu_r[:, 512:], Hx_rot, base_damp=a.damp)
                del Hx_rot
                for k in range(4): stg[k] += mg[k] + mu[k]

                he_b = torch.from_numpy(np.ascontiguousarray(he_all[e0:e1], np.float64)).to(DEV)
                he_b = he_b * s512_d[None, :, None] * s512_d[None, None, :]
                Hh_rot = torch.matmul(torch.matmul(H512_d[None], he_b), H512_d[None]).contiguous()
                pd, sd_t, md = lm31_b16_gptq_batch(dn_r, Hh_rot, base_damp=a.damp)
                del he_b, Hh_rot
                for k in range(4): std[k] += md[k]

                for i in range(32):
                    e = e0 + i
                    tail = struct.pack("<4f", float(sg_t[i]), float(su_t[i]), float(sd_t[i]), 0.0)
                    blob = np.ascontiguousarray(pg[i]).tobytes() + np.ascontiguousarray(pu[i]).tobytes() + np.ascontiguousarray(pd[i]).tobytes() + tail
                    assert len(blob) == bsz
                    fout.seek(exp_off + lay_off + e * bsz)
                    fout.write(blob)

            db = lambda x, y: -10.0 * math.log10(max(x / y, 1e-12))
            if (L + 1) % 5 == 0 or L == 0 or L == 39:
                print(f"Layer {L:2d}/39 ({time.time()-tl:4.1f}s) | H-dB: gu={db(stg[0],stg[1]):5.2f} dn={db(std[0],std[1]):5.2f} | wt-dB: gu={db(stg[2],stg[3]):5.2f} dn={db(std[2],std[3]):5.2f}", flush=True)

    retag(a.out, 48)
    print(f"DONE: {a.out} (type 48 LM31_ROT) spliced in {time.time() - t0:.1f}s!")

if __name__ == "__main__":
    main()
