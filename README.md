# big-moe-small-laptop

Run **Qwen4-35B-A3B**, a 35-billion-parameter Mixture-of-Experts model, on an ordinary laptop with a 4 GB GPU, at ~28 tokens/s.

▶ **Video walkthrough:** [I Ran a 35B AI Model on a 4GB Laptop GPU. Here's Why It Works.](https://www.youtube.com/watch?v=keaPsIM0_IQ) It covers how MoE, quantization, the lookup table and the hybrid attention make this possible, and runs every command below live.

```bash
git clone https://github.com/ns-vikas/big-moe-small-laptop && cd big-moe-small-laptop
./setup.sh          # builds llama.cpp for your machine: CUDA → Vulkan → CPU
python3 pick.py     # reads your RAM/GPU, picks the quant + flags, explains why
./download.sh       # downloads only that quant
./run.sh            # chat  ·  ./run.sh server → OpenAI-compatible API on :8080
./bench.sh          # reproduce the numbers below on your machine
```

## Results (measured, not estimated)

Laptop: Ryzen 5 4600HS (6 cores) · 22 GB RAM · GTX 1650 Ti 4 GB · NVMe SSD · llama.cpp b344b48 · model `UD-IQ2_XXS` (23.4 GB)

| Setup | Prompt (pp512) | Generation (tg128) |
|---|---:|---:|
| CPU only | 48 t/s | 9.8 t/s |
| GPU + **all experts in RAM** (`-ngl 99 --cpu-moe`) | 142 t/s | 28.0 t/s |
| GPU + experts of 4 layers on the GPU (`-ncmoe 36`, what `pick.py` picks) | **144 t/s** | **28.7 t/s** |
| + MoE cache in VRAM (`--moe-cache-mib 896`) | n/a | ≈ +1–3 % |
| + multi-token prediction (`--spec-type draft-mtp`) | n/a | 22.6 t/s (slower), break-even with `--spec-draft-n-max 1` |

**Bigger than RAM? Still works.** The 4-bit `UD-Q4_K_M` (23.7 GB model file, with only ~19 GB of RAM free):

| 4-bit, `-ngl 99 --cpu-moe` | Prompt | Generation |
|---|---:|---:|
| first run (experts read from the SSD) | 11 t/s | 15.6 t/s |
| warm (the OS keeps the hot experts cached in RAM) | 36 t/s | **22.1 t/s** |
| + `--moe-cache-mib 300` ⚠ | 18 t/s | 9.2 t/s |

⚠ When the model is just above your RAM, llama.cpp's MoE cache switches to direct disk reads, which bypass the OS page cache. That was **2.4× slower** here. `pick.py` never adds it in that case.

Answer quality at ~2 bits per weight was good on everyday questions in our tests. Try it on yours: it's the cheapest quant that fits.

**Got different hardware?** Run `./bench.sh` and open a PR adding your table to [`results/RESULTS.md`](results/RESULTS.md).

## Why it works (short version)

1. **Mixture of Experts:** each layer has 256 small expert networks, and each token uses only 8 of them plus 1 shared one.
   35 B parameters are stored, but only ~3 B are used per token, so the compute cost is that of a small model.
2. **Experts in RAM, everything else on the GPU.** Attention, the router, shared experts and embeddings fit in ~2.2 GB of VRAM.
   The experts (most of the weights) stay in system RAM, and the CPU only touches the 8 a token picked.
3. **Quantization:** ~2 bits per weight (sensitive layers kept higher) shrinks the files from 113 GB to 23.4 GB.
4. **The lookup table stays on the SSD.** Almost half of the download is a 20 B-parameter n-gram embedding table (`per_layer_token_embd`).
   It is memory-mapped, so each token reads only its own rows and it never has to fit in RAM.
5. **Hybrid attention:** 30 of the 40 layers use Gated DeltaNet (fixed-size state), so the KV cache is ~20 KB per token instead of ~80 KB.

What did *not* help on this laptop, and why (all measured):
- **Bigger VRAM expert cache:** speed plateaus at ~28 t/s because the experts stream from RAM, which is the bottleneck.
- **MoE cache when the model is slightly bigger than RAM:** it switches to direct I/O and loses the OS page cache (2.4× slower).
- **Multi-token prediction:** each drafted token picks its *own* 8 experts, so verifying drafts multiplies expert reads from RAM.
  It helps dense models and big GPUs, but not experts-in-RAM setups.

## Files

| File | |
|---|---|
| `setup.sh` | clone + build llama.cpp (handles CUDA 12 + new gcc by using gcc-13 as the CUDA host compiler) |
| `pick.py` | quant + flag picker; calibrated on the laptop above (no dependencies) |
| `download.sh` | `hf download` of just the chosen quant |
| `run.sh` | `cli` or `server` with the picked flags (extra llama.cpp args after `--`) |
| `bench.sh` | CPU vs GPU vs picked placement, as a Markdown table |
| `tools/metrics.py` | logs RAM / VRAM / GPU load / disk reads of a running llama.cpp to CSV |
| `models/qwen4-35b-a3b.json` | quant sizes and split (model vs n-gram table) from the Hugging Face listing |

Environment overrides: `LLAMA_CPP_DIR` (default `./llama.cpp`), `MODELS_DIR` (default `./models`), `PORT`.

## Credits & licences
- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0). GGUF quants: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- Inference: [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
- This repo: MIT.
