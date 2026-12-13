#!/usr/bin/env python3
"""Pick the right quant and llama.cpp flags for a big MoE model on *this* machine (stdlib only).

usage:
  python3 pick.py                 # explain the recommendation
  python3 pick.py --flags         # print only the llama.cpp flags (used by run.sh)
  python3 pick.py --quant         # print only the quant folder name (used by download.sh)
  python3 pick.py --quant-name UD-Q4_K_M   # force a quant, still get matching flags

The model is split in two:
  * the main file (attention, router, experts): must live in RAM (+ GPU) to be fast
  * the n-gram lookup table: memory-mapped, rows are read from the SSD on demand, so it does not count
With an NVIDIA GPU, everything except the experts goes on the GPU (-ngl 99 --cpu-moe);
spare VRAM then holds the experts of a few whole layers (-ncmoe N).
Calibrated on a 4 GB GTX 1650 Ti: IQ2_XXS used 2.2 GB of VRAM with all experts in RAM (4 expert layers fit on top);
Q4_K_M used 3.1 GB (no room for expert layers) and ran at 22 t/s warm although its 23.7 GB model exceeded free RAM.
"""
import argparse, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA_DIR = os.environ.get('LLAMA_CPP_DIR', os.path.join(HERE, 'llama.cpp'))
GB = 1e9      # file sizes: decimal GB, as Hugging Face lists them
GIB = 1024 ** 3  # memory: binary GB, as free/nvidia-smi/system monitors show it
RUNTIME_GPU_GB = 0.7      # CUDA compute buffers + KV cache at 4K context
GPU_SAFETY_GB = 0.75      # desktop / driver headroom (4 GB card: 4 expert layers OK, 6 → CUDA OOM)
RAM_HEADROOM_GB = 2.0     # OS + apps
SSD_WARN_RATIO = 1.0      # main file larger than free RAM → it streams from the SSD (works, much slower)


def ram_gb():
    m = {}
    for line in open('/proc/meminfo'):
        k, v = line.split(':')
        m[k] = int(v.split()[0]) * 1024 / GIB
    return m['MemTotal'], m['MemAvailable']


def gpu():
    if not shutil.which('nvidia-smi'):
        return None
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        name, total, used = [x.strip() for x in out.split(',')]
        return dict(name=name, total=int(total) * 1048576 / GIB, used=int(used) * 1048576 / GIB)
    except Exception:
        return None


def physical_cores():
    cores = set()
    phys = core = None
    for line in open('/proc/cpuinfo'):
        if line.startswith('physical id'):
            phys = line.split(':')[1].strip()
        elif line.startswith('core id'):
            core = line.split(':')[1].strip()
            cores.add((phys, core))
    return max(1, len(cores)) if cores else os.cpu_count() or 4


def plan(profile, quant_name=None, ctx=4096):
    total_ram, avail_ram = ram_gb()
    g = gpu()
    cuda_build = os.path.exists(os.path.join(LLAMA_DIR, 'build-cuda', 'bin', 'llama-server'))
    budget = avail_ram - RAM_HEADROOM_GB
    quants = profile['quants']
    if quant_name:
        q = next(x for x in quants if x['name'] == quant_name)
    else:
        fitting = [x for x in quants if x['main_gb'] * GB / GIB <= budget]
        q = fitting[-1] if fitting else quants[0]
    flags = ['-t', str(physical_cores()), '-c', str(ctx)]
    why = []
    # non-expert weights (attention, router, shared experts, embeddings) are kept at higher precision than the experts,
    # so they shrink less with the quant: fitted to 1.5 GB (IQ2_XXS, 11.9 GB file) and 2.4 GB (Q4_K_M, 23.7 GB file)
    nonexpert_file = profile['nonexpert_gb'][0] + profile['nonexpert_gb'][1] * q['main_gb']  # decimal GB of file
    nonexpert = nonexpert_file * GB / GIB  # → binary GB of memory
    per_layer = (q['main_gb'] - nonexpert_file) * GB / GIB / profile['layers']
    if g and cuda_build:
        gpu_base = nonexpert + RUNTIME_GPU_GB
        free = g['total'] - g['used'] - GPU_SAFETY_GB
        if gpu_base <= free:
            extra = max(0, min(profile['layers'], int((free - gpu_base) / per_layer)))
            flags += ['-ngl', '99', '-ncmoe', str(profile['layers'] - extra)]
            why.append(f"GPU {g['name']}: attention, router, shared experts and embeddings on the GPU (~{gpu_base:.1f} GB)")
            why.append(f"experts of {extra} layer(s) also on the GPU; the experts of the other {profile['layers'] - extra} stay in RAM (-ncmoe {profile['layers'] - extra})")
        else:
            flags += ['-ngl', '0']
            why.append(f"GPU has {free:.1f} GB free, not enough for the ~{gpu_base:.1f} GB non-expert part: CPU only")
    else:
        why.append('no CUDA build/GPU found: CPU only (run ./setup.sh on a machine with an NVIDIA GPU + CUDA for ~3x speed)')
    streams = q['main_gb'] * GB / GIB > budget * SSD_WARN_RATIO
    if streams:
        why.append('model > free RAM: the hot experts stay cached in RAM by the OS, the rest are read from the SSD '
                   '(measured: 4-bit, 23.7 GB model, 19 GB free → 16 t/s cold, 22 t/s warm). Do NOT add --moe-cache-mib here: '
                   'it switches to direct disk reads and was 2.4x slower')
    return dict(quant=q, flags=flags, why=why, ram=(total_ram, avail_ram), gpu=g, streams=streams)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=os.path.join(HERE, 'models', 'qwen4-35b-a3b.json'))
    ap.add_argument('--flags', action='store_true')
    ap.add_argument('--quant', action='store_true')
    ap.add_argument('--quant-name')
    ap.add_argument('--ctx', type=int, default=4096)
    a = ap.parse_args()
    profile = json.load(open(a.model))
    p = plan(profile, a.quant_name, a.ctx)
    if a.flags:
        print(' '.join(p['flags']))
        return
    if a.quant:
        print(p['quant']['name'])
        return
    q = p['quant']
    print(f"{profile['name']} on this machine")
    print(f"  RAM: {p['ram'][1]:.1f} GB free of {p['ram'][0]:.1f} GB" + (f" · GPU: {p['gpu']['name']}, {p['gpu']['total']:.1f} GB" if p['gpu'] else ' · no NVIDIA GPU'))
    print(f"\n→ quant: {q['name']}  ({q['total_gb']} GB download = {q['main_gb']} GB model + {q['table_gb']} GB n-gram table)")
    print(f"  the {q['table_gb']} GB table is memory-mapped: it stays on the SSD and only the rows a token needs are read")
    if p['streams']:
        print(f"  ⚠ the {q['main_gb']} GB model is larger than your free RAM: rarely-used experts will be read from the SSD")
    for w in p['why']:
        print(f"  · {w}")
    print(f"\n→ flags: {' '.join(p['flags'])}")
    print("  next: ./download.sh && ./run.sh")


if __name__ == '__main__':
    sys.exit(main())
