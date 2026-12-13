# Community results

Run `./bench.sh` and add your table below (newest first). Please include RAM size and whether the model fit in RAM.

## GTX 1650 Ti 4 GB · Ryzen 5 4600HS · 22 GB RAM · UD-IQ2_XXS (reference machine)

| Setup | pp512 t/s | tg128 t/s |
|---|---:|---:|
| CPU only (6 threads) | 48.29 ± 0.10 | 9.81 ± 0.01 |
| CUDA, -ngl 99 -ncmoe 40 | 142.32 ± 0.87 | 28.02 ± 0.09 |
| CUDA, -ngl 99 -ncmoe 36 | 144.48 ± 1.22 | 28.70 ± 0.05 |

## Same machine · UD-Q4_K_M (23.7 GB model file > 19 GB free RAM), llama-server, 256 tokens, temp 0

| Setup | prompt t/s | gen t/s |
|---|---:|---:|
| CUDA, -ngl 99 --cpu-moe, run 1 (cold) | 10.0 | 18.4 |
| CUDA, -ngl 99 --cpu-moe, runs 2–3 (warm) | 35.5–38.5 | 22.1 |
| + --moe-cache-mib 300 (direct I/O path) | 18.1 | 9.2 |
