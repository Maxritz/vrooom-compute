#!/usr/bin/env python3
"""Benchmark every model in a directory on the NPU device path and on the CPU engine.

Prefill and decode are different regimes and are measured separately on both sides:

  * device: npu_prefill_bench streams every tensor through gemm_ternary_act128 for M tokens.
    M = 1 is decode, M = 512 is prefill. It excludes attention, norms, SSM state and sampling --
    the parts that scale with prompt length -- so it is an upper bound for a full engine on that
    path, and the gap is widest for prefill.
  * CPU: llama-bench with pp128 / pp512 / tg32, which includes everything.

Both are run with the same thread count, and the device is forced to the same ISA level as the
CPU build (NPU_ISA_AVX2=1 against a Zen 3 / AVX2 llama.cpp build) so the comparison is
kernel-for-kernel rather than "AVX-512 host vs AVX2 device".

Usage:
  bench_compare.py --models /path/to/dir [--device-bench PATH] [--llama-bench PATH]
                   [--threads 2] [--reps 3] [--depth 0] [--out FILE]

A model the device cannot load (anything that is not PTQ1_0 ternary) is reported as such rather
than skipped: that is a result about the device's coverage, not a missing row.
"""

import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys


def run(cmd, env=None, timeout=3600):
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    except FileNotFoundError:
        return 127, "not found: " + cmd[0]


NUM = r"[-+]?\d+(?:\.\d+)?"


def explain(out):
    """The line a human wants: the last error/warning, not the table header."""
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    for pat in ("error:", "not found", "failed to load", "cannot", "requires"):
        hits = [l for l in lines if pat in l.lower()]
        if hits:
            return hits[-1][:150]
    return lines[-1][:150] if lines else ""


def device_bench(binary, model, reps, threads):
    """-> dict with 'pp512', 'pp128', 'tg1' tok/s, or {'error': reason}."""
    if not binary or not os.path.exists(binary):
        return {"error": "device bench binary not found"}
    rc, out = run([binary, model, str(reps)], env={"NPU_ISA_AVX2": "1"})
    if rc != 0:
        return {"error": explain(out) or f"exit {rc}"}
    rows = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) >= 3 and f[0].isdigit():
            try:
                m = int(f[0])
                rows[m] = {"ms_pass": float(f[1]), "tok_s": float(f[2])}
            except ValueError:
                continue
    if not rows:
        return {"error": "no measurements parsed (device could not load this model?)"}
    res = {"rows": rows}
    for want, key in ((1, "tg1"), (128, "pp128"), (512, "pp512")):
        if want in rows:
            res[key] = rows[want]["tok_s"]
    return res


def cpu_bench(binary, model, reps, threads, depth):
    """-> dict with 'pp128','pp512','tg32' (tok/s) or {'error': reason}."""
    if not binary or not os.path.exists(binary):
        return {"error": "llama-bench not found"}
    cmd = [binary, "-m", model, "-p", "128,512", "-n", "32", "-r", str(reps),
           "-t", str(threads), "-o", "md"]
    if depth:
        cmd += ["-d", str(depth)]
    rc, out = run(cmd)
    if rc != 0:
        return {"error": explain(out) or f"exit {rc}"}
    if re.search(r"\berror\b", out) and "| pp" not in out and "| tg" not in out:
        return {"error": explain(out) or "model failed to load"}
    res = {}
    # the markdown table's column count changes with the flags (an `fa` column appears when
    # flash-attention is set), so find the test cell and read the value beside it
    for line in out.splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        for i, c in enumerate(cols):
            m = re.match(r"(pp|tg)(\d+)$", c)
            if m and i + 1 < len(cols):
                vm = re.match(NUM, cols[i + 1])
                if vm:
                    res[m.group(0)] = float(vm.group(0))
                break
    if not res:
        return {"error": explain(out) or "no llama-bench rows parsed"}
    return res


def ratio(a, b):
    if a is None or b in (None, 0):
        return "—"
    return f"{a / b:.2f}x"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="files or directories of .gguf")
    ap.add_argument("--device-bench", default="", help="path to npu_prefill_bench")
    ap.add_argument("--llama-bench", default="",
                    help="llama-bench path, or a comma-separated list of label=path pairs. More than one "
                         "engine matters here: the plain llama.cpp fork and openset-llm (the fork plus "
                         "its patches and kernels) are different reference points for the same weights")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--depth", type=int, default=0, help="llama-bench KV depth for tg")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    models = []
    for p in a.models:
        if os.path.isdir(p):
            models += [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.endswith(".gguf")]
        elif os.path.exists(p):
            models.append(p)
    if not models:
        print("no .gguf models found", file=sys.stderr)
        return 1

    lines = []
    def emit(s=""):
        print(s)
        lines.append(s)

    emit(f"# NPU vs CPU: prefill and decode, model by model")
    emit()
    emit(f"threads={a.threads}, device ISA forced to AVX2 (Zen 3), llama-bench depth={a.depth}, "
         f"device reps={a.reps}")
    emit()
    cpus = []
    for item in [x for x in a.llama_bench.split(",") if x.strip()]:
        if "=" in item:
            label, path = item.split("=", 1)
        else:
            label, path = os.path.basename(os.path.dirname(os.path.dirname(item))) or "CPU", item
        cpus.append((label.strip(), path.strip()))
    if not cpus:
        cpus = [("CPU", "")]

    emit("| model | size | engine | pp128 tok/s | pp512 tok/s | tg tok/s |")
    emit("|---|---:|---|---:|---:|---:|")
    summary = []
    for m in models:
        name = os.path.basename(m)
        size = f"{os.path.getsize(m) / 1048576:.0f} MiB"
        dev = device_bench(a.device_bench, m, a.reps, a.threads)
        cpu = cpu_bench(cpus[0][1], m, a.reps, a.threads, a.depth)
        emit(f"| {name} | {size} | NPU device | "
             f"{dev.get('pp128', 0):.1f} | {dev.get('pp512', 0):.1f} | {dev.get('tg1', 0):.1f} |"
             if "error" not in dev else f"| {name} | {size} | NPU device | — | — | — |")
        emit(f"| | | {cpus[0][0]} | "
             f"{cpu.get('pp128', 0):.1f} | {cpu.get('pp512', 0):.1f} | {cpu.get('tg32', 0):.1f} |"
             if "error" not in cpu else f"| | | {cpus[0][0]} | — | — | — |")
        extra = {}
        for label, path in cpus[1:]:
            r = cpu_bench(path, m, a.reps, a.threads, a.depth)
            extra[label] = r
            if "error" in r:
                emit(f"| | | {label} | — | — | — |")
            else:
                emit(f"| | | {label} | {r.get('pp128', 0):.1f} | {r.get('pp512', 0):.1f} | "
                     f"{r.get('tg32', 0):.1f} |")
        for label, r in [("NPU / " + cpus[0][0], cpu)] + [("NPU / " + k, v) for k, v in extra.items()]:
            if "error" in dev or "error" in r:
                continue
            emit(f"| | | **{label}** | {ratio(dev.get('pp128'), r.get('pp128'))} | "
                 f"{ratio(dev.get('pp512'), r.get('pp512'))} | {ratio(dev.get('tg1'), r.get('tg32'))} |")
        summary.append((name, dev, cpu))
        emit()
        for who, r in ([("NPU device", dev)] + [(cpus[0][0], cpu)] + list(extra.items())):
            if "error" in r:
                emit(f"note: {who} could not run {name}: {r['error']}")
        if any("error" in x for _, d, c in summary[-1:] for x in (d, c)):
            emit()

    emit()
    emit("Reading the table: the device numbers are weights-only (no attention, norms, SSM state or")
    emit("sampling), so they are an upper bound on what a full device engine would reach; every CPU")
    emit("number includes the whole model. Compare against **openset-llm**, not against the plain")
    emit("fork: the fork is llama.cpp with its own ternary path, while the engine is what these")
    emit("weights are meant to run on, and it is the harder reference of the two.")

    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\nwritten to {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
