---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
tags:
  - basalt
  - adabess
  - qwen4
  - quantization
  - rtx-4090
  - ada-lovelace
---

# Qwen4-35B-A3B &mdash; Adabess `LM31_ROT` (`type 48`, `4.50 bpp`)

An **Adabess** `.basalt` pack of `Qwen/Qwen4-35B-A3B` replacing the 10,240 routed MoE experts (`16.875 GiB`, exact `4.50 bpp` / `30.3 GiB` total) with **Hadamard-rotated `B=16` 16-level symmetric Gaussian Lloyd-Max (`+/-{1, 4, 7, 10, 14, 18, 23, 31}`)** weights calibrated via **262K-token 6-domain GPTQ** with **exact per-expert `512x512` `down_proj` Hessians**.

> **Requires:** [Adabess](https://github.com/JeusChrit/Basalt-Ada) (`adabess` branch, auto-detects `type 48` with zero env vars!). Compatible with RTX 40-series (`sm_89`), RTX 30-series (`sm_86`), and RTX 50-series (`sm_120`).

## Quality & Speed vs. Official `NVFP4` Pack (Strictly Fair &mdash; Identical `IQ4_NL` Engram & Dense Trunk!)

Evaluated with `basalt-bench --quality` against `jesdga/basalt-quality-v2` (`ref_qwen4_35b_assistant.safetensors`, **410 conversations / 201,448 assistant rows**) on a single headless RTX 4090 (`--seed 42 --kv int8 --ple-io ram --vram-reserve-mib 0`, DFlash 2 on):

| Pack (`30.3 GiB`, identical `IQ4_NL` Engram) | Full 410-Conv BF16 KLD | Same Top-1 | PPL (`base 1.1753`) | `p99.9` KLD | `pp16384` | `tg conv / struct / prose` |
|---|---:|---:|---:|---:|---:|---:|
| Official `Qwen4-35B-A3B-NVFP4.basalt` (`type 40`, on Adabess) | `0.071760 +/- 0.0038` | `93.62%` | `1.2302` | `3.5337` | `24,749` | `408 / 892 / 328` |
| **`Qwen4-35B-A3B-LM31-B16.basalt` (`type 48`, Adabess)** | **`0.066726 +/- 0.0036`** | **`93.86%`** | **`1.2239`** | **`3.1979`** | **`24,782`** | **`425 / 897 / 348`** |

- **`-15.4%` lower expert quantization KLD** than stock `NVFP4` (`0.0328 -> 0.0277` above the `~0.0390` non-expert floor) at the exact same `30.3 GiB` file size and VRAM footprint.
- **Higher DFlash 2 speculative acceptance** (`67.5%` conv / `63.0%` prose vs. `64.6%` / `60.9%`), yielding faster real-world decode (`425` conv / `348` prose tok/s).
- **W4A8 (`INT8`) prefill** at every prompt length (`24.8K` on 16K chunks) &mdash; higher long-prompt fidelity than 1-term `W4A4` FP4 prefill.

## Quick Run
```sh
basalt serve --model Qwen4-35B-A3B-LM31-B16.basalt --kv int8 --ple-io ram --vram-reserve-mib 0
```
