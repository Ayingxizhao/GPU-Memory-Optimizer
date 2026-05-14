import gc
import torch
import torch.nn as nn
import torch.optim as optim
import torch.fx as fx
from typing import Any, Optional
from torchvision.models import resnet152
from transformers import BertModel, BertConfig

from graph_prof import GraphProfiler, NodeType
from graph_tracer import SEPFunction, compile
from activation_checkpoint import activation_checkpointing

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


WARMUP_ITERS  = 2
PROFILE_ITERS = 3
TIMING_ITERS  = 10   # how many timed iterations to average


# ── Model builders (same as memory_comparison.py) ─────────────────────────────

def build_resnet(batch_size: int):
    dev    = torch.device("cuda")
    model  = resnet152().to(dev)
    inp    = torch.randn(batch_size, 3, 224, 224, device=dev)
    target = torch.randint(0, 1000, (batch_size,), device=dev)
    optim_ = optim.Adam(model.parameters(), lr=1e-2, foreach=True, capturable=True)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.rand_like(p)
    optim_.step()
    optim_.zero_grad()
    return model, optim_, (inp, target)


def build_bert(batch_size: int):
    dev    = torch.device("cuda")
    config = BertConfig(
        vocab_size=30522, hidden_size=768,
        num_hidden_layers=12, num_attention_heads=12,
        intermediate_size=3072, max_position_embeddings=512,
    )
    model  = BertModel(config).to(dev)
    model.train()
    input_ids      = torch.randint(0, 30522, (batch_size, 128), device=dev)
    attention_mask = torch.ones(batch_size, 128, dtype=torch.long, device=dev)
    labels         = torch.randint(0, 2, (batch_size, 768), device=dev).float()
    optim_ = optim.Adam(model.parameters(), lr=1e-4, foreach=True, capturable=True)
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.rand_like(p)
    optim_.step()
    optim_.zero_grad()
    return model, optim_, (input_ids, attention_mask, labels)


# ── Train steps (same as memory_comparison.py) ────────────────────────────────

def resnet_train_step(model, optim_, inputs):
    loss = nn.functional.cross_entropy(model(inputs[0]), inputs[1])
    loss = SEPFunction.apply(loss)
    loss.backward()
    optim_.step()
    optim_.zero_grad()


def bert_train_step(model, optim_, inputs):
    input_ids, attention_mask, labels = inputs
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    loss    = nn.functional.mse_loss(outputs.pooler_output, labels)
    loss    = SEPFunction.apply(loss)
    loss.backward()
    optim_.step()
    optim_.zero_grad()


# ── Step 1: single timing measurement ─────────────────────────────────────────

def measure_latency_single(
    model_name:    str,
    build_fn,
    train_step_fn,
    batch_size:    int,
    use_ac:        bool,
) -> Optional[float]:
    label = "AC" if use_ac else "no-AC"
    print(f"\n  [{model_name} bs={batch_size} {label}]")

    torch.cuda.empty_cache()
    gc.collect()

    model, optim_, inputs = build_fn(batch_size)

    def make_transformation(use_ac: bool):
        def graph_transformation(gm: fx.GraphModule, args: Any) -> fx.GraphModule:
            profiler = GraphProfiler(gm)
            profiler.identify_activations(*args)

            # Warmup
            with torch.no_grad():
                for _ in range(WARMUP_ITERS):
                    profiler.run(*args)
                profiler.reset_stats()

            # Profiling iters
            with torch.no_grad():
                for _ in range(PROFILE_ITERS):
                    profiler.run(*args)

            profiler.aggregate_stats()

            # Apply AC rewrite if requested
            if use_ac:
                total_act = sum(
                    v for n, v in profiler.avg_memory.items()
                    if profiler.node_type.get(n) == NodeType.ACT and v > 0
                )
                mem_budget = int(total_act * 0.5)
                print(f"    [AC] total_act={total_act/1024**2:.1f} MB  budget={mem_budget/1024**2:.1f} MB")
                gm, _ = activation_checkpointing(gm, profiler=profiler, mem_budget=mem_budget)

            return gm

        return graph_transformation

    try:
        compiled_fn = compile(train_step_fn, make_transformation(use_ac))

        # One untracked call to trigger compilation
        compiled_fn(model, optim_, inputs)
        torch.cuda.synchronize()

        # Timed iterations using CUDA events (most accurate GPU timing)
        latencies_ms = []
        for _ in range(TIMING_ITERS):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event   = torch.cuda.Event(enable_timing=True)

            start_event.record()
            compiled_fn(model, optim_, inputs)
            end_event.record()

            torch.cuda.synchronize()
            latencies_ms.append(start_event.elapsed_time(end_event))

        mean_ms = sum(latencies_ms) / len(latencies_ms)
        print(f"    => mean latency: {mean_ms:.2f} ms  (over {TIMING_ITERS} iters)")
        return mean_ms

    except torch.cuda.OutOfMemoryError:
        print(f"    => OOM — skipping bs={batch_size} {label}")
        torch.cuda.empty_cache()
        gc.collect()
        return None
    finally:
        try:
            del compiled_fn
        except NameError:
            pass
        try:
            del model, optim_, inputs
        except NameError:
            pass
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

BATCH_SIZES = [4, 8, 16, 32]
def run_latency_sweep(model_name, build_fn, train_step_fn, batch_sizes=BATCH_SIZES):
    print(f"\n{'='*60}")
    print(f"  Latency Sweep: {model_name}")
    print(f"  Batch sizes: {batch_sizes}")
    print(f"{'='*60}")

    results = {}  # bs -> {'no_ac': float|None, 'ac': float|None}

    for bs in batch_sizes:
        noac_ms = measure_latency_single(model_name, build_fn, train_step_fn, bs, use_ac=False)
        if noac_ms is None:
            print(f"  no-AC OOM at bs={bs} — stopping sweep.")
            results[bs] = {'no_ac': None, 'ac': None}
            break

        ac_ms = measure_latency_single(model_name, build_fn, train_step_fn, bs, use_ac=True)
        results[bs] = {'no_ac': noac_ms, 'ac': ac_ms}

    # Print summary table
    print(f"\n  {'BS':>6}  {'no-AC (ms)':>12}  {'AC (ms)':>10}  {'overhead':>10}")
    print(f"  {'-'*44}")
    for bs, v in results.items():
        if v['no_ac'] is None:
            print(f"  {bs:>6}  {'OOM':>12}")
        else:
            overhead = ((v['ac'] - v['no_ac']) / v['no_ac'] * 100) if v['ac'] else float('nan')
            ac_str = f"{v['ac']:.2f}" if v['ac'] else "OOM"
            print(f"  {bs:>6}  {v['no_ac']:>12.2f}  {ac_str:>10}  {overhead:>+9.1f}%")

    return results
# plotting
def plot_latency(model_name, results):
    """
    Plots iteration latency (ms) vs batch size, w/ and w/o AC.
    Dark theme matching memory_comparison.py style.
    """
    batch_sizes = [bs for bs, v in results.items() if v.get('no_ac') is not None]
    noac_vals   = [results[bs]['no_ac'] for bs in batch_sizes]
    ac_vals     = [results[bs]['ac']    for bs in batch_sizes if results[bs].get('ac') is not None]
    ac_bs       = [bs for bs in batch_sizes if results[bs].get('ac') is not None]

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor('#0d0d12')
    ax.set_facecolor('#0d0d12')

    ax.plot(batch_sizes, noac_vals, color='#D85A30', linewidth=2.0,
            marker='o', markersize=7, label='Without AC')
    ax.plot(ac_bs, ac_vals, color='#1D9E75', linewidth=2.0,
            marker='s', markersize=7, label='With AC (μ-TWO)')

    # Annotate overhead % at each point
    for bs in batch_sizes:
        if results[bs].get('ac') is not None:
            noac = results[bs]['no_ac']
            ac   = results[bs]['ac']
            pct  = (ac - noac) / noac * 100
            ax.annotate(f'{pct:+.1f}%',
                        xy=(bs, max(noac, ac)),
                        xytext=(0, 10), textcoords='offset points',
                        ha='center', color='white', fontsize=9)

    ax.set_xlabel('Mini-batch size', color='white', fontsize=12)
    ax.set_ylabel('Iteration latency (ms)', color='white', fontsize=12)
    ax.set_title(f'Iteration Latency vs Batch Size — {model_name}',
                 color='white', fontsize=13)
    ax.legend(facecolor='#1c1c26', edgecolor='#333', labelcolor='white', fontsize=10)
    ax.set_xticks(batch_sizes)
    ax.tick_params(colors='white')
    ax.spines['left'].set_color('#444')
    ax.spines['bottom'].set_color('#444')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, color='#2a2a3a', linewidth=0.8, linestyle='--')
    ax.set_axisbelow(True)

    plt.tight_layout()
    fname = f'latency_{model_name.lower()}.png'
    plt.savefig(fname, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved {fname}")

# ── Sanity check ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import subprocess
    import sys
    import json

    models = [
        ("ResNet152", "build_resnet", "resnet_train_step"),
        ("BERT",      "build_bert",   "bert_train_step"),
    ]

    for model_name, build_fn_name, train_step_name in models:
        print(f"\n{'='*60}")
        print(f"  Latency Sweep: {model_name}")
        print(f"  Batch sizes: {BATCH_SIZES}")
        print(f"{'='*60}")

        results = {}
        for bs in BATCH_SIZES:
            for use_ac in [False, True]:
                label = "AC" if use_ac else "no-AC"
                cmd = [
                    sys.executable, "-c",
                    f"""
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
from latency_sweep import *
result = measure_latency_single('{model_name}', {build_fn_name}, {train_step_name}, {bs}, use_ac={use_ac})
print(f'RESULT:{{result}}')
"""
                ]
                out = subprocess.run(cmd, capture_output=True, text=True)
                # parse result
                for line in out.stdout.splitlines():
                    if line.startswith("RESULT:"):
                        val = line.split("RESULT:")[1].strip()
                        results.setdefault(bs, {})
                        results[bs]["ac" if use_ac else "no_ac"] = float(val) if val != "None" else None

            # stop no-AC sweep on OOM
            if results.get(bs, {}).get("no_ac") is None:
                print(f"  no-AC OOM at bs={bs} — stopping sweep.")
                break
            if results.get(bs, {}).get("ac") is None:
                print(f"  AC OOM at bs={bs} — stopping sweep.")
                break

        # print summary
        print(f"\n  {'BS':>6}  {'no-AC (ms)':>12}  {'AC (ms)':>10}  {'overhead':>10}")
        print(f"  {'-'*44}")
        for bs, v in results.items():
            if v.get('no_ac') is None:
                print(f"  {bs:>6}  {'OOM':>12}")
            else:
                overhead = ((v['ac'] - v['no_ac']) / v['no_ac'] * 100) if v.get('ac') else float('nan')
                ac_str = f"{v['ac']:.2f}" if v.get('ac') else "OOM"
                print(f"  {bs:>6}  {v['no_ac']:>12.2f}  {ac_str:>10}  {overhead:>+9.1f}%")
        plot_latency(model_name, results)
    