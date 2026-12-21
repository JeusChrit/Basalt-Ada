<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/adabess-lockup-dark.svg"><img src="assets/adabess-lockup-light.svg" alt="Adabess" width="460"></picture></p>

<p align="center">
  High-throughput <strong>NVIDIA Ada Lovelace (<code>sm_89</code>)</strong> engine &amp; custom 4-bit quantization formats for <a href="https://github.com/jesdga95/basalt">Basalt</a> (rebased on <a href="https://github.com/KurrynDev13/Basalt-Ada">Basalt-Ada v0.10.0</a>).
</p>

**Adabess** unlocks Ada's full **`IMMA.S8` (`660-780 TOPS`)** and **`IMMA.S4` (`1,321-1,561 TOPS`)** integer Tensor Cores on RTX 40-series GPUs &mdash; delivering **`+31% to +51%` faster prefill**, **`-511 MiB` lower 16K scratch VRAM**, faster speculative decode, and two auto-detected native `.basalt` 4-bit formats (**`type 48` `LM31_ROT`** beating official `NVFP4` &amp; consumer Blackwell on BF16 KLD, and **`type 49` `IMMA_U4_G64`** running native `IMMA.16864`).

---

## Verified Benchmarks (`Qwen4-35B-A3B`, Single RTX 4090)

**Test Conditions:**
- **Hardware:** Headless RTX 4090 (`sm_89`, `24,138 MiB` VRAM, `+150 MHz` core / `12,100 MHz` eff. mem = `1,161.6 GB/s`, `450 W` unless noted, `gpu-unlock-ada` active), Ryzen 9 7950X3D, 64 GB DDR5-6200, Windows 11, CUDA 13.4.
- **Flags:** `--seed 42 --kv int8 --ple-io ram --vram-reserve-mib 0` (DFlash 2 drafter on).
- **KLD Fairness:** Every pack uses the **identical `IQ4_NL` (`10.7 GiB`) RAM Engram table and `dense_i8` / `hc_fp8` trunk** (`30.3 GiB` total, `4.50 bpp` experts). Scored against the official BF16 reference (`jesdga/basalt-quality-v2`, `ref_qwen4_35b_assistant.safetensors`, **410 conversations / 201,448 assistant rows**).

| Engine / Pack (`30.3 GiB`, identical `IQ4_NL` Engram) | `pp4096` (eng) | `pp16384` (eng / wall) | `tg conv` | `tg struct` | `tg prose` | Smoke KLD (`21` convs) | **Full 410-Conv BF16 KLD** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock `Basalt-Ada` (`NVFP4`, FP16 `ada_gemm`, `396 W`) | `15,262` | `18,851` / `17,157` | `379` | `825` | `281` | `0.054838` | `0.071760` |
| **Adabess + Stock `NVFP4`** (`type 40`, zero repacking!) | **`21,188`** | **`24,749` / `24,060`** | **`408`** | **`892`** | **`328`** | `0.054838` | `0.071760` |
| **Adabess `B=16 LM_31`** (`type 48`, auto-detected!) | `20,965` | **`24,782` / `24,051`** | **`425`** | **`897-905`** | **`348`** | **`0.050374`** | **`0.066726`** (**`-15.4%` expert KLD vs `NVFP4`!**) |
| **Adabess `IMMA-U4-G64`** (`type 49`, auto-detected!) | **`22,927`** | **`26,772` / `25,926`** (`27,761` Fast) | `403` | `888` | `313` | `0.057905` | `0.074853` (`1.1969` PPL on 8K `conv 410`!) |

### Highlights
- **Works out-of-the-box on existing stock `NVFP4` packs:** **`+39%` `pp4096`**, **`+31%` engine / `+40%` wall `pp16384`**, **`+17%` prose decode**, **`-511.5 MiB` 16K scratch VRAM**, and **0.000000 KLD change**.
- **`type 48` (`LM31_ROT`) -> Quality &amp; All-Round best:** Beats official `NVFP4` (`0.07176`) and consumer Blackwell (`0.0713`) on full 410-conv BF16 KLD (**`0.066726`**, `93.86%` top-1, `PPL 1.2239` vs `1.2302`) at the exact same `30.3 GiB` / `4.50 bpp` size. Higher BF16 fidelity boosts DFlash 2 acceptance (`67.5%` conv / `63.0%` prose), pushing real decode to **`425` conv / `897-905` struct / `348` prose tok/s**.
- **`type 49` (`IMMA_U4_G64`) -> Best Prefill Speed:** Executes native `mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32` with `0x4B400000` accumulator seeding (zero `I2F`) and 2-term residual `down_proj`, hitting **`26.8K` engine / `25.9K` wall** (`+42%` eng / `+51%` wall over stock `Basalt-Ada`) while beating `NVFP4 W4A8` on 8K `conv 410` (`1.1969` vs `1.2085` PPL).

---

## What Adabess Adds Over Basalt-Ada

### Lossless Engine Upgrades (Active Automatically on Stock `NVFP4` Packs)
- **Flat GPU-grouped `W4A8` `k=64` `IMMA.S8` MoE prefill (`src/prefill/moe_fp4_ada.cuh`):** Collapses `~3,092` launches/pass to 2 flat batches/layer, decodes `UE4M3` via hardware `cvt.rn.f16x2.e4m3x2` (plus exact 0-ULP software fallback for `sm_86` Ampere) and branchless `0xC8643210u` register LUT, folding 4 sub-blocks into back-to-back `mma.m16n8k32.s8.s8`. Set `BASALT_ADA_W4A8=0` to force FP16 fallback.
- **BF16 `dm16` + `HcCombine` fusion (`src/prefill/moe_fp4_ada.cuh`):** Enables `tma_fits()` on Ada so `down_proj` writes BF16 `dm16` and `hc_read_kernel` fuses the MoE combine in shared memory &mdash; eliminating `moe_combine_kernel<8>` and saving **`511.5 MiB`** of 16K scratch VRAM (`3.33 -> 2.83 GiB`).
- **3-stage bank-conflict-free `128x128x64` `dense_i8` prefill (`src/prefill/i8_gemm_ada.cuh`):** Fixes 2-way `ldmatrix` bank conflicts (`(row >> 1) & 3`), upgrades `64x128` 2-stage -> `128x128` 3-stage, uses `ldmatrix.x4` on `B`, 2D L2 swizzling, hoisted scales, and 16-byte coalesced wide stores (0-ULP bit-identical `INT32` sums).
- **8-warp 3-stage `RowFast` `fp8_a8` prefill (`src/kernels/cuda/fp8_gemm.cu`):** Fixes 2-way bank conflicts and pairs `[256x8192]` `hc_down` row tiles to share activations in L2.
- **`32x8` `IMMA.16832` `dense_sk_mma_kernel` decode (`src/models/qwen4exp/kernels/dense_sk.cu`):** Uses Tensor Cores for `T = 4..8` DFlash 2 verify windows (bit-identical `Chain<CH>` order, `+11 to +32 tok/s` on `struct`).
- **Exact `--vram-reserve-mib` (`engine_run.cpp`, `prompt_read.cpp`):** Honors explicit `--vram-reserve-mib 0` on headless GPUs without the 256 MiB floor or hidden `1 GiB` `kOwnHeadroom`, keeping full upstream safety when omitted.

### Native Auto-Detect `.basalt` Formats (`type 48` &amp; `type 49`)
- **`GGML_TYPE_LM31_ROT = 48` (`B=16` Rotated Lloyd-Max 31):**
  - Full-width Rademacher FWHT ($H_{2048} D$ / $H_{512} D$) + 262K-token 6-domain GPTQ with exact per-expert `512x512` `down_proj` Hessians onto the 16-level symmetric Gaussian Lloyd-Max grid `+/-{1, 4, 7, 10, 14, 18, 23, 31}` (`4.50 bpp`, exact `36 B / 64` block).
  - Prefill runs `W4A8` (`MULT_S = 128, >> 5, INV_D = 0.25`, `44.65 dB` pure fold). Loop-free native decode (`src/kernels/cuda/iq_kernels.cu`) unpacks 4 weights per `__byte_perm` (`PRMT`) instruction with fused `H_2048`/`H_512` FWHT (0 extra launches). Compatible with `sm_86`, `sm_89`, and `sm_120`.
- **`GGML_TYPE_IMMA_U4_G64 = 49` (`G=64` Native `IMMA.16864`):**
  - Contiguous 64B-aligned `u4` codes (`524,288 B`) + row-major `half2(scale, zero)` (`65,536 B`) per matrix = exact `1,769,488 B` drop-in expert blob (`4.50 bpp`).
  - Prefill runs native `mma.m16n8k64.s4.u4` seeded with `0x4B400000` (zero `I2F`), with 2-term residual `s4` on `down_proj` and `< 4096` prompts (`BASALT_ADA_IMMA_TWO_GU=1` enables 2-term `gate_up` everywhere). Loop-free native decode centers `u4 -> s8` via zero-carry `((w + 0x78787878u) ^ 0x80808080u)` + exact `d * qsum` (`+8.1 dB` dot precision).

---

## Quick Start &amp; Building From Source

### Requirements
- NVIDIA Ada Lovelace GPU (`sm_89`, RTX 40-series), driver R580+ and CUDA 13 toolkit (`cublas64_13.dll` / `cublasLt64_13.dll`).
- CMake 3.30+, Ninja, and Visual Studio 2022+ (Windows x64) or GCC 13+ (Linux x64).

### Build (Windows x64)
```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded ^
  -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen4exp
cmake --build build --target basalt basalt-bench -j 16
```

### Build (Linux x64)
```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen4exp
cmake --build build --target basalt basalt-bench -j $(nproc)
```

### Run &amp; Benchmark
```powershell
.\bin\basalt.exe doctor
.\bin\basalt.exe serve --model Qwen4-35B-A3B-LM31-B16.basalt --kv int8 --ple-io ram --vram-reserve-mib 0
.\bin\basalt-bench.exe --model Qwen4-35B-A3B-LM31-B16.basalt --seed 42 -t conv,struct,prose -p 4096,16384 -- --kv int8 --ple-io ram --vram-reserve-mib 0
.\bin\basalt-bench.exe --model Qwen4-35B-A3B-LM31-B16.basalt --quality ref_qwen4_35b_assistant.safetensors
```

### Reproducible Splicing Tools (`tools/adabess/`)
- `tools/adabess/splice_lm31_b16.py` &mdash; Quantizes BF16 `Qwen4-35B-A3B` experts into `type 48` (`LM31_ROT`) using calibration stats &amp; per-expert Hessians.
- `tools/adabess/splice_imma_u4_g64.py` &mdash; Quantizes BF16 experts into `type 49` (`IMMA_U4_G64`) with optional `--cd-passes 2` Hessian Coordinate Descent.
- `tools/adabess/retag_pack.py` &mdash; 1-second in-place `experts.layout` type retagger.

---

## Documentation

Full upstream Basalt documentation lives in `docs/`: [running](docs/running.md), [configuration](docs/configuration/index.md), [models](docs/models/index.md), [precision](docs/precision/index.md), [API](docs/api.md), and [file format](docs/model-file.md).

## Credits &amp; License

- **Upstream Engine:** [Basalt](https://github.com/jesdga95/basalt) by Jes &mdash; s Gulfo (`jesdga95`) and contributors.
- **Ada Base Fork:** [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) by `KurrynDev13` and contributors.
- **Adapted Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), and [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0). See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

Licensed under the MIT License &mdash; see [LICENSE](LICENSE).
