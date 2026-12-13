#!/usr/bin/env python3
"""Log memory, GPU and disk-read numbers for a running llama.cpp process to CSV (stdlib only).

usage: python3 tools/metrics.py --match llama-cli --out run.csv [--every 0.5]
Columns: t (s), ram_used_mb, ram_avail_mb, rss_mb (process), read_mb (bytes the process read from disk),
gpu_mem_mb, gpu_util (%). Stops when the process exits.
"""
import argparse, csv, os, subprocess, sys, time


def meminfo():
    m = {}
    for line in open('/proc/meminfo'):
        k, v = line.split(':')
        m[k] = int(v.split()[0]) // 1024
    return m['MemTotal'] - m['MemAvailable'], m['MemAvailable']


def find_pid(match):
    for pid in os.listdir('/proc'):
        if pid.isdigit():
            try:
                cmd = open(f'/proc/{pid}/cmdline', 'rb').read().split(b'\0')[0].decode()
            except OSError:
                continue
            if os.path.basename(cmd) == match:
                return int(pid)
    return None


def proc_stats(pid):
    rss = read = 0
    for line in open(f'/proc/{pid}/status'):
        if line.startswith('VmRSS:'):
            rss = int(line.split()[1]) // 1024
    try:
        for line in open(f'/proc/{pid}/io'):
            if line.startswith('read_bytes:'):
                read = int(line.split()[1]) // (1024 * 1024)
    except PermissionError:
        pass
    return rss, read


def gpu():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2).stdout
        mem, util = [int(x) for x in out.strip().split(',')[:2]]
        return mem, util
    except Exception:
        return '', ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='llama-cli')
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=float, default=0.5)
    a = ap.parse_args()
    pid = None
    t0 = time.time()
    while pid is None:
        pid = find_pid(a.match)
        if time.time() - t0 > 120:
            sys.exit(f'no process named {a.match}')
        time.sleep(0.2)
    t0 = time.time()
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'ram_used_mb', 'ram_avail_mb', 'rss_mb', 'read_mb', 'gpu_mem_mb', 'gpu_util'])
        while os.path.exists(f'/proc/{pid}'):
            try:
                rss, read = proc_stats(pid)
            except (FileNotFoundError, ProcessLookupError):
                break
            used, avail = meminfo()
            gm, gu = gpu()
            w.writerow([round(time.time() - t0, 2), used, avail, rss, read, gm, gu])
            f.flush()
            time.sleep(a.every)


if __name__ == '__main__':
    main()
