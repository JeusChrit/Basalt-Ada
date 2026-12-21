#!/usr/bin/env python3
"""Splice Qwen4-35B-A3B BF16 experts into Adabess type 49 (IMMA_U4_G64) with optional Hessian CD refinement."""
import argparse, json, math, os, shutil, struct, sys, time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_file import ModelFile
from common import DEV, make_rademacher_hN, load_cal_stats, to_corr_f64, rot_hessian_batch, load_layer_per_expert_he
from retag_pack import retag

ALPHAS = (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64)

def u4_g64_gptq_lsq_cd_batch(w_rot, h_rot, base_damp=0.10, cd_passes=0, block=128):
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

    n_grp = K // 64
    codes = torch.empty((B, R, K), dtype=torch.uint8, device=DEV)
    sc_out = torch.empty((B, R, n_grp), dtype=torch.float16, device=DEV)
    zp_out = torch.empty((B, R, n_grp), dtype=torch.float16, device=DEV)
    w_dq = torch.empty_like(w)

    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        w1 = w[:, :, i1:i2].clone(); e1 = torch.zeros_like(w1); hi = hinv[:, i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if c % 64 == 0:
                blk = w1[:, :, i:i + 64]
                cw = dg[:, None, c:c + 64]
                cw = cw / cw.mean(-1, keepdim=True).clamp(min=1e-30)
                lo0, hi0 = blk.amin(-1), blk.amax(-1)
                mid, span = 0.5 * (lo0 + hi0), (hi0 - lo0).clamp(min=1e-12)
                best_e = best_s = best_z = None
                for a in ALPHAS:
                    sc_h = (span * a / 15.0).to(torch.float16)
                    sc = sc_h.to(torch.float32).clamp(min=1e-12)
                    zp_h = (mid - 7.5 * sc).to(torch.float16)
                    zp = zp_h.to(torch.float32)
                    q = torch.clamp(torch.round((blk - zp[..., None]) / sc[..., None]), 0.0, 15.0)
                    err = (((q * sc[..., None] + zp[..., None] - blk) ** 2) * cw).sum(-1)
                    if best_e is None: best_e, best_s, best_z = err, sc_h, zp_h
                    else:
                        bt = err < best_e
                        best_e = torch.where(bt, err, best_e); best_s = torch.where(bt, sc_h, best_s); best_z = torch.where(bt, zp_h, best_z)
                S0 = cw.sum(-1); Sw = (cw * blk).sum(-1)
                for _ in range(2):
                    sc = best_s.to(torch.float32).clamp(min=1e-12); zp = best_z.to(torch.float32)
                    q = torch.clamp(torch.round((blk - zp[..., None]) / sc[..., None]), 0.0, 15.0)
                    Sq = (cw * q).sum(-1); Sqq = (cw * q * q).sum(-1); Sqw = (cw * q * blk).sum(-1)
                    den = S0 * Sqq - Sq * Sq; ok = den > (1e-6 * S0 * Sqq)
                    sn = torch.where(ok, (S0 * Sqw - Sq * Sw) / den.clamp(min=1e-12), sc)
                    zn = torch.where(ok, (Sw - sn * Sq) / S0, zp)
                    sh = sn.clamp(min=1e-6).to(torch.float16); zh = zn.to(torch.float16)
                    sf = sh.to(torch.float32).clamp(min=1e-12); zf = zh.to(torch.float32)
                    e2 = (((torch.clamp(torch.round((blk - zf[..., None]) / sf[..., None]), 0.0, 15.0) * sf[..., None] + zf[..., None] - blk) ** 2) * cw).sum(-1)
                    bt = e2 < best_e
                    best_e = torch.where(bt, e2, best_e); best_s = torch.where(bt, sh, best_s); best_z = torch.where(bt, zh, best_z)
                g_idx = c // 64
                sc_out[:, :, g_idx] = best_s; zp_out[:, :, g_idx] = best_z
                sc = best_s.to(torch.float32).clamp(min=1e-12); zp = best_z.to(torch.float32)
            q = torch.clamp(torch.round((w1[:, :, i] - zp) / sc), 0.0, 15.0)
            codes[:, :, c] = q.to(torch.uint8)
            dq = q * sc + zp
            w_dq[:, :, c] = dq
            err = (w1[:, :, i] - dq) / hi[:, i, i][:, None]
            w1[:, :, i:] -= err[:, :, None] * hi[:, None, i, i:]
            e1[:, :, i] = err
        if i2 < K:
            w[:, :, i2:] -= torch.bmm(e1, hinv[:, i1:i2, i2:])

    if cd_passes > 0:
        H = hd.to(torch.float32)
        h_diag = torch.diagonal(H, dim1=1, dim2=2).clamp(min=1e-30)
        qf = codes.to(torch.float32)
        scf = sc_out.to(torch.float32); zpf = zp_out.to(torch.float32)
        G = torch.bmm(w_dq - w_orig, H)
        for _ in range(cd_passes):
            for c in range(K):
                s_c = scf[:, :, c // 64].clamp(min=1e-12)
                dq_step = torch.round(-G[:, :, c] / (h_diag[:, None, c] * s_c))
                q_old = qf[:, :, c]; q_new = torch.clamp(q_old + dq_step, 0.0, 15.0)
                dw = (q_new - q_old) * s_c
                if dw.abs().max() > 0:
                    qf[:, :, c] = q_new; w_dq[:, :, c] += dw
                    G += dw[:, :, None] * H[:, None, c, :]
            for g_idx in range(n_grp):
                c0, c1 = g_idx * 64, (g_idx + 1) * 64
                qg = qf[:, :, c0:c1]; Hgg = H[:, c0:c1, c0:c1]; Gg = G[:, :, c0:c1]
                Hu = torch.bmm(qg, Hgg); Hv = Hgg.sum(-1)[:, None, :]
                a11 = (Hu * qg).sum(-1); a12 = Hu.sum(-1); a22 = Hv.sum(-1)
                b1 = -(Gg * qg).sum(-1); b2 = -Gg.sum(-1)
                det = a11 * a22 - a12 * a12; ok = det > 1e-6 * a11 * a22
                ds = torch.where(ok, (a22 * b1 - a12 * b2) / det.clamp(min=1e-30), torch.zeros_like(b1))
                dz = torch.where(ok, (a11 * b2 - a12 * b1) / det.clamp(min=1e-30), torch.zeros_like(b2))
                sh = (scf[:, :, g_idx] + ds).clamp(min=1e-6).to(torch.float16)
                zh = (zpf[:, :, g_idx] + dz).to(torch.float16)
                ds_q = sh.to(torch.float32) - scf[:, :, g_idx]; dz_q = zh.to(torch.float32) - zpf[:, :, g_idx]
                dobj = -2.0 * (ds_q * b1 + dz_q * b2) + ds_q * ds_q * a11 + 2.0 * ds_q * dz_q * a12 + dz_q * dz_q * a22
                imp = dobj < 0
                ds_q = torch.where(imp, ds_q, torch.zeros_like(ds_q)); dz_q = torch.where(imp, dz_q, torch.zeros_like(dz_q))
                sc_out[:, :, g_idx] = torch.where(imp, sh, sc_out[:, :, g_idx])
                zp_out[:, :, g_idx] = torch.where(imp, zh, zp_out[:, :, g_idx])
                scf[:, :, g_idx] += ds_q; zpf[:, :, g_idx] += dz_q
                dw_g = ds_q[:, :, None] * qg + dz_q[:, :, None]
                w_dq[:, :, c0:c1] += dw_g; G += torch.bmm(dw_g, H[:, c0:c1, :])
        codes = qf.to(torch.uint8)

    e64 = (w_orig - w_dq).to(torch.float64); w64 = w_orig.to(torch.float64)
    num = (torch.bmm(e64, h_rot) * e64).sum().item(); den = (torch.bmm(w64, h_rot) * w64).sum().item() + 1e-12
    wn  = ((w_orig - w_dq) ** 2).sum().item(); wd = (w_orig ** 2).sum().item() + 1e-12
    q_np = codes.cpu().numpy()
    packed = (q_np[:, :, 0::2] | (q_np[:, :, 1::2] << 4)).astype(np.uint8)
    sz = torch.stack([sc_out, zp_out], dim=-1).cpu().numpy().astype(np.float16)
    return packed, sz, (num, den, wn, wd)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--he-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--damp", type=float, default=0.10)
    ap.add_argument("--cd-passes", type=int, default=2, help="Hessian Coordinate Descent refinement passes (default 2)")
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
            tail = struct.pack("<4f", 1.0, 1.0, 1.0, 0.0)

            for e0 in range(0, 256, 32):
                e1 = e0 + 32
                gu = gu_all[e0:e1].to(device=DEV, dtype=torch.float32)
                dn = dn_all[e0:e1].to(device=DEV, dtype=torch.float32)
                gu_r = (gu * s2048) @ H2048; dn_r = (dn * s512) @ H512

                Hx_rot = rot_hessian_batch(x2[L, e0:e1], corr_x, s2048, H2048)
                pgu, szgu, mg = u4_g64_gptq_lsq_cd_batch(gu_r, Hx_rot, base_damp=a.damp, cd_passes=a.cd_passes)
                del Hx_rot
                for k in range(4): stg[k] += mg[k]

                he_b = torch.from_numpy(np.ascontiguousarray(he_all[e0:e1], np.float64)).to(DEV)
                he_b = he_b * s512_d[None, :, None] * s512_d[None, None, :]
                Hh_rot = torch.matmul(torch.matmul(H512_d[None], he_b), H512_d[None]).contiguous()
                pdn, szdn, md = u4_g64_gptq_lsq_cd_batch(dn_r, Hh_rot, base_damp=a.damp, cd_passes=a.cd_passes)
                del he_b, Hh_rot
                for k in range(4): std[k] += md[k]

                for i in range(32):
                    e = e0 + i
                    blob = (np.ascontiguousarray(pgu[i, :512]).tobytes() + np.ascontiguousarray(szgu[i, :512]).tobytes() +
                            np.ascontiguousarray(pgu[i, 512:]).tobytes() + np.ascontiguousarray(szgu[i, 512:]).tobytes() +
                            np.ascontiguousarray(pdn[i]).tobytes() + np.ascontiguousarray(szdn[i]).tobytes() + tail)
                    assert len(blob) == bsz
                    fout.seek(exp_off + lay_off + e * bsz)
                    fout.write(blob)

            db = lambda x, y: -10.0 * math.log10(max(x / y, 1e-12))
            if (L + 1) % 5 == 0 or L == 0 or L == 39:
                print(f"Layer {L:2d}/39 ({time.time()-tl:4.1f}s) | H-dB: gu={db(stg[0],stg[1]):5.2f} dn={db(std[0],std[1]):5.2f} | wt-dB: gu={db(stg[2],stg[3]):5.2f} dn={db(std[2],std[3]):5.2f}", flush=True)

    retag(a.out, 49)
    print(f"DONE: {a.out} (type 49 IMMA_U4_G64, cd={a.cd_passes}) spliced in {time.time() - t0:.1f}s!")

if __name__ == "__main__":
    main()
