"""
memory_comparison.py — CS265 Activation Checkpointing Memory Comparison

For each model (BERT, ResNet152) and batch size (4, 8, 16, 32):
  1. Runs WITHOUT AC — records memory timeline
  2. Runs WITH AC    — records memory timeline after μ-TWO rewrite
  3. Saves side-by-side timeline PNG per batch size
  4. Saves peak ACT bar chart across all batch sizes

Output files:
  memory_timeline_{model}_bs{N}.png     — side-by-side no-AC vs AC timeline
  peak_act_bar_{model}.png              — bar chart of peak ACT across batch sizes
"""

import gc
import json
import os
import subprocess
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.fx as fx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
from torchvision.models import resnet152
from transformers import BertModel, BertConfig

from graph_prof import GraphProfiler, NodeType
from graph_tracer import SEPFunction, compile
from activation_checkpoint import activation_checkpointing


WARMUP_ITERS  = 2
PROFILE_ITERS = 3


# ── Model builders ─────────────────────────────────────────────────────────────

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


# ── Train steps ────────────────────────────────────────────────────────────────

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


# ── Core: run one condition, plot timeline, print RESULT JSON ──────────────────

def run_single(
    model_name:    str,
    build_fn,
    train_step_fn,
    batch_size:    int,
    use_ac:        bool,
) -> Optional[float]:
    """
    Runs one training step (with or without AC).
    - Saves the timeline PNG directly (Option A: plotting inside subprocess).
    - Returns peak_act_mb float, or None on OOM.

    When called as a subprocess entry point (_run_single_entry), prints
    RESULT:{peak_act_mb} to stdout so the parent can parse it.
    """
    label = "AC" if use_ac else "no-AC"
    print(f"\n  [{model_name} bs={batch_size} {label}]")

    torch.cuda.empty_cache()
    gc.collect()

    # partner_cache holds the no-AC data dict so we can plot both sides together.
    # When called as a subprocess, we store no-AC data to a temp JSON file and
    # the AC subprocess reads it back. But since each call is isolated, we instead
    # store the full timeline data and let the CALLER (parent) reconstruct plots.
    # For Option A we collect full data internally and plot inside this function
    # when both sides are available. Since subprocesses run one side at a time,
    # we write the timeline data to a temp file keyed by (model, bs, label) so
    # the AC subprocess can read the no-AC data and plot both sides together.

    CACHE_DIR = "/tmp/mc_cache"
    os.makedirs(CACHE_DIR, exist_ok=True)

    result_ref = {}

    def make_transformation(use_ac: bool):
        def graph_transformation(gm: fx.GraphModule, args: Any) -> fx.GraphModule:
            profiler = GraphProfiler(gm)
            profiler.identify_activations(*args)

            sep_name          = profiler.sep_node.name
            sep_bwd_name      = profiler.sep_bwd_node.name
            node_type_by_name = {n.name: t for n, t in profiler.node_type.items()}

            snapshots    = []
            node_counter = [0]
            sep_step     = [None]
            sep_bwd_step = [None]

            orig_run_node = profiler.run_node

            def patched_run_node(n):
                step = node_counter[0]
                node_counter[0] += 1
                result = orig_run_node(n)
                torch.cuda.synchronize()
                mem_mb = torch.cuda.memory_allocated() / 1024**2
                ntype  = node_type_by_name.get(n.name, NodeType.OTHER)
                snapshots.append((step, mem_mb, ntype.value))
                if n.name == sep_name:
                    sep_step[0] = step
                if n.name == sep_bwd_name:
                    sep_bwd_step[0] = step
                return result

            profiler.run_node = patched_run_node

            # Warmup
            with torch.no_grad():
                for _ in range(WARMUP_ITERS):
                    profiler.run(*args)
                profiler.reset_stats()

            # Profiling run — collect snapshots on last iter
            with torch.no_grad():
                for _ in range(PROFILE_ITERS):
                    snapshots.clear()
                    node_counter[0] = 0
                    sep_step[0]     = None
                    sep_bwd_step[0] = None
                    profiler.run(*args)

            profiler.aggregate_stats()


            # Param memory
            param_nodes   = {n for n, t in profiler.node_type.items() if t == NodeType.PARAM}
            param_bytes   = 0
            args_iter     = iter(args)
            for node in gm.graph.nodes:
                if node.op == 'placeholder':
                    t = next(args_iter)
                    if node in param_nodes and isinstance(t, torch.Tensor):
                        param_bytes += t.numel() * t.element_size()
            estimated_param_mb = param_bytes / 1024**2

            sep_idx      = sep_step[0] if sep_step[0] is not None else len(snapshots) - 1
            fwd_baseline = min(m for s, m, _ in snapshots if s <= sep_idx)

            # Compute peak ACT from snapshots on the original graph
            mem_at_sep = [m for s, m, _ in snapshots if s == sep_idx]
            peak_total_at_sep = mem_at_sep[0] if mem_at_sep else fwd_baseline
            peak_act_mb = max(0.0, peak_total_at_sep - fwd_baseline)

            result_ref['snapshots']          = list(snapshots)
            result_ref['sep_step']           = sep_step[0]
            result_ref['sep_bwd_step']       = sep_bwd_step[0]
            result_ref['estimated_param_mb'] = estimated_param_mb
            result_ref['fwd_baseline']       = fwd_baseline
            result_ref['peak_act_mb']        = peak_act_mb

            # Apply AC rewrite if requested
            if use_ac:
                total_act = sum(
                    v for n, v in profiler.avg_memory.items()
                    if profiler.node_type.get(n) == NodeType.ACT and v > 0
                )
                mem_budget = int(total_act * 0.5)
                print(f"    [AC] total_act={total_act/1024**2:.1f} MB  budget={mem_budget/1024**2:.1f} MB")
                gm, ac_peak_mb = activation_checkpointing(gm, profiler=profiler, mem_budget=mem_budget)
                result_ref['peak_act_mb'] = ac_peak_mb

            return gm

        return graph_transformation

    try:
        model, optim_, inputs = build_fn(batch_size)
        compiled_fn = compile(train_step_fn, make_transformation(use_ac))

        # Triggers compilation + graph_transformation (profiling + AC rewrite)
        compiled_fn(model, optim_, inputs)
        torch.cuda.synchronize()

        snaps        = result_ref['snapshots']
        sep_step     = result_ref['sep_step']
        fwd_baseline = result_ref['fwd_baseline']
        param_mb     = result_ref['estimated_param_mb']
        opt_states   = fwd_baseline - param_mb
        total_mems   = [s[1] for s in snaps]

        # Peak at sep node = real GPU memory_allocated() sampled right after
        # the sep node executes during the profiling pass. This is the true
        # forward-pass peak — the moment all saved activations are alive
        # simultaneously before backward starts freeing them.
        # This is the correct signal for AC because:
        #   - AC reduces activations alive at sep (fewer saved, recomputed later)
        #   - max_memory_allocated() over full step is wrong — captures
        #     backward recomputation spikes which inflate the AC peak
        sep_idx        = sep_step if sep_step is not None else len(snaps) - 1
        mem_at_sep     = [m for s, m, _ in snaps if s == sep_idx]
        peak_at_sep_mb = mem_at_sep[0] if mem_at_sep else fwd_baseline
        # For AC: use Algorithm G simulated peak from activation_checkpointing
        # For no-AC: use real GPU snapshot at sep node
        peak_act_mb = result_ref.get('peak_act_mb', peak_at_sep_mb)

        print(f"    fwd_baseline   : {fwd_baseline:.1f} MB")
        print(f"    peak at sep    : {peak_at_sep_mb:.1f} MB (real GPU snapshot at sep)")
        print(f"    peak ACT (reported): {peak_act_mb:.1f} MB")

        # Build the data dict (NodeType stored as int value, reconstruct for plotting)
        data = {
            'snapshots':    [(s, m, NodeType(t)) for s, m, t in snaps],
            'sep_step':     sep_step,
            'sep_bwd_step': result_ref['sep_bwd_step'],
            'fwd_baseline': fwd_baseline,
            'param_mb':     param_mb,
            'opt_states':   opt_states,
            'peak_act_mb':  peak_act_mb,
            'total_mems':   total_mems,
        }

        # Save this run's data to cache (as JSON-serializable form)
        cache_key  = f"{model_name}_bs{batch_size}_{'ac' if use_ac else 'noac'}"
        cache_path = os.path.join(CACHE_DIR, f"{cache_key}.json")
        cache_data = {
            'snapshots':    [(s, m, t) for s, m, t in snaps],  # t already int
            'sep_step':     sep_step,
            'sep_bwd_step': result_ref['sep_bwd_step'],
            'fwd_baseline': fwd_baseline,
            'param_mb':     param_mb,
            'opt_states':   opt_states,
            'peak_act_mb':  peak_act_mb,
            'total_mems':   total_mems,
        }
        with open(cache_path, 'w') as f:
            json.dump(cache_data, f)

        # If this is the AC run, check if no-AC cache exists and plot both together
        if use_ac:
            noac_cache_path = os.path.join(CACHE_DIR, f"{model_name}_bs{batch_size}_noac.json")
            if os.path.exists(noac_cache_path):
                with open(noac_cache_path) as f:
                    noac_raw = json.load(f)
                noac_data = {
                    'snapshots':    [(s, m, NodeType(t)) for s, m, t in noac_raw['snapshots']],
                    'sep_step':     noac_raw['sep_step'],
                    'sep_bwd_step': noac_raw['sep_bwd_step'],
                    'fwd_baseline': noac_raw['fwd_baseline'],
                    'param_mb':     noac_raw['param_mb'],
                    'opt_states':   noac_raw['opt_states'],
                    'peak_act_mb':  noac_raw['peak_act_mb'],
                    'total_mems':   noac_raw['total_mems'],
                }
                plot_timeline_pair(model_name, batch_size, noac_data, data)

        return peak_act_mb

    except torch.cuda.OutOfMemoryError:
        print(f"    OOM — skipping")
        return None

    finally:
        try:
            del model, optim_, inputs, compiled_fn
        except Exception:
            pass
        torch.cuda.empty_cache()
        gc.collect()


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_timeline_pair(
    model_name: str,
    batch_size: int,
    no_ac_data: Dict,
    ac_data:    Dict,
):
    """Side-by-side memory timeline: no-AC (left) vs AC (right)."""

    fig, axes = plt.subplots(1, 2, figsize=(20, 6))
    fig.patch.set_facecolor('#0d0d12')

    for ax, data, label in [
        (axes[0], no_ac_data, "Without AC"),
        (axes[1], ac_data,    "With AC (μ-TWO)"),
    ]:
        ax.set_facecolor('#0d0d12')

        snaps      = data['snapshots']
        sep_step   = data['sep_step']
        sep_bwd    = data['sep_bwd_step']
        param_mb   = data['param_mb']
        opt_states = data['opt_states']
        total_mems = data['total_mems']

        steps = [s[0] for s in snaps]
        n     = len(steps)

        # Subtract optimizer state floor so y-axis starts at 0
        total_plot = [max(0.0, m - opt_states) for m in total_mems]
        p  = np.array([param_mb] * n)
        tm = np.array(total_plot)
        s  = np.array(steps)

        # Build ACT/GRAD/OTHER layers
        sep_idx = sep_step if sep_step is not None else n - 1

        # Find optimizer start
        threshold      = (data['fwd_baseline'] - opt_states) * 1.05
        opt_start_step = steps[-1]
        for i, (step, mem_mb, _) in enumerate(snaps):
            if step > sep_idx and (mem_mb - opt_states) <= threshold:
                opt_start_step = step
                break

        act_layer   = []
        grad_layer  = []
        other_layer = []
        for i, (step, mem_mb, ntype) in enumerate(snaps):
            above = max(0.0, total_plot[i] - param_mb)
            if step <= sep_idx:
                act_layer.append(above)
                grad_layer.append(0.0)
                other_layer.append(0.0)
            elif step <= opt_start_step:
                act_layer.append(0.0)
                grad_layer.append(above)
                other_layer.append(0.0)
            else:
                act_layer.append(0.0)
                grad_layer.append(0.0)
                other_layer.append(above)

        a = np.array(act_layer)
        g = np.array(grad_layer)
        o = np.array(other_layer)

        max_mem = float(tm.max()) * 1.15

        ax.fill_between(s, 0,   p,     color='#7F77DD', alpha=0.75, label='PARAM', zorder=2)
        ax.fill_between(s, p,   p+a,   color='#1D9E75', alpha=0.80, label='ACT',   zorder=2)
        ax.fill_between(s, p+a, p+a+g, color='#D85A30', alpha=0.80, label='GRAD',  zorder=2)
        ax.fill_between(s, p+a+g, p+a+g+o, color='#888780', alpha=0.70, label='OTHER', zorder=2)
        ax.plot(s, tm, color='white', linewidth=1.5, linestyle='--',
                label='total (excl. opt states)', zorder=5)

        # Phase lines
        if sep_step is not None:
            ax.axvline(x=steps[sep_idx], color='white', linewidth=1.2,
                       linestyle='--', alpha=0.6, zorder=4)
            ax.text(steps[sep_idx] + n*0.003, max_mem*0.99, 'sep',
                    color='white', fontsize=9, va='top', alpha=0.8)
        if sep_bwd is not None:
            ax.axvline(x=steps[sep_bwd], color='white', linewidth=0.8,
                       linestyle=':', alpha=0.4, zorder=4)
            ax.text(steps[sep_bwd] + n*0.003, max_mem*0.89, 'sep_bwd',
                    color='white', fontsize=8, va='top', alpha=0.5)

        # Peak annotation
        peak_idx = int(np.argmax(tm))
        peak_val = float(tm[peak_idx])
        ax.annotate(f'{peak_val:.0f} MB (peak)',
                    xy=(steps[peak_idx], peak_val),
                    xytext=(max(steps[0], steps[peak_idx] - n*0.10), peak_val * 0.82),
                    arrowprops=dict(arrowstyle='->', color='white', lw=1.2),
                    color='white', fontsize=10)

        # Peak ACT annotation
        peak_act = data['peak_act_mb']
        ax.text(0.02, 0.97, f'Peak ACT: {peak_act:.0f} MB',
                transform=ax.transAxes, color='#1D9E75', fontsize=11,
                va='top', fontweight='bold')

        ax.legend(loc='upper right', facecolor='#1c1c26',
                  edgecolor='#333', labelcolor='white', fontsize=9)
        ax.set_title(f'{model_name} bs={batch_size} — {label}',
                     color='white', fontsize=12)
        ax.set_xlabel('Graph node index', color='white')
        ax.set_ylabel('Memory (MB, excl. optimizer states)', color='white')
        ax.tick_params(colors='white')
        ax.spines['left'].set_color('#444')
        ax.spines['bottom'].set_color('#444')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_xlim(steps[0], steps[-1])
        ax.set_ylim(0, max_mem)

    plt.tight_layout()
    fname = f'memory_timeline_{model_name.lower()}_bs{batch_size}.png'
    plt.savefig(fname, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved {fname}")


def plot_peak_act_bar(
    model_name:   str,
    batch_sizes:  List[int],
    noac_peaks:   List[float],
    ac_peaks:     List[float],
):
    """Bar chart comparing peak ACT memory across batch sizes."""
    x     = np.arange(len(batch_sizes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#0d0d12')
    ax.set_facecolor('#0d0d12')

    bars_noac = ax.bar(x - width/2, noac_peaks, width,
                       color='#D85A30', alpha=0.85, label='Without AC')
    bars_ac   = ax.bar(x + width/2, ac_peaks,   width,
                       color='#1D9E75', alpha=0.85, label='With AC (μ-TWO)')

    # Annotate reduction %
    for i, (noac, ac) in enumerate(zip(noac_peaks, ac_peaks)):
        if noac > 0 and ac > 0:
            pct = (noac - ac) / noac * 100
            ax.text(x[i], max(noac, ac) * 1.03, f'-{pct:.0f}%',
                    ha='center', color='white', fontsize=10, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([f'bs={bs}' for bs in batch_sizes], color='white')
    ax.set_ylabel('Peak Memory at Sep Node (MB)', color='white')
    ax.set_title(f'Peak Forward Memory: AC vs No-AC — {model_name}',
                 color='white', fontsize=13)
    ax.legend(facecolor='#1c1c26', edgecolor='#333', labelcolor='white', fontsize=10)
    ax.tick_params(colors='white')
    ax.spines['left'].set_color('#444')
    ax.spines['bottom'].set_color('#444')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    fname = f'peak_act_bar_{model_name.lower()}.png'
    plt.savefig(fname, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved {fname}")


# ── Subprocess entry point ─────────────────────────────────────────────────────

def _subprocess_run(model_name: str, build_fn_name: str, train_step_name: str,
                    batch_size: int, use_ac: bool):
    """
    Called inside a fresh subprocess. Runs run_single and prints
    RESULT:{peak_act_mb} so the parent can parse it.
    """
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    build_fn      = globals()[build_fn_name]
    train_step_fn = globals()[train_step_name]
    result = run_single(model_name, build_fn, train_step_fn, batch_size, use_ac)
    print(f"RESULT:{result}")


# ── Main ───────────────────────────────────────────────────────────────────────

def run_comparison(
    model_name:     str,
    build_fn_name:  str,
    train_step_name: str,
    batch_sizes:    List[int],
):
    """
    Runs each (bs, use_ac) condition in a fresh subprocess for full GPU isolation.
    The subprocess handles profiling + timeline PNG saving itself (Option A).
    Parent only collects peak_act_mb floats and produces the bar chart.
    """
    print(f"\n{'='*60}")
    print(f"  Memory Comparison: {model_name}")
    print(f"  Batch sizes: {batch_sizes}")
    print(f"{'='*60}")

    noac_peaks = []
    ac_peaks   = []

    def _run_subprocess_v2(bs: int, use_ac: bool) -> Optional[float]:
        label = "AC" if use_ac else "no-AC"
        cmd = [
            sys.executable, __file__,
            '--subprocess',
            '--model',   model_name,
            '--build',   build_fn_name,
            '--train',   train_step_name,
            '--bs',      str(bs),
            '--use_ac',  str(int(use_ac)),
        ]
        env = os.environ.copy()
        env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

        result_val = None
        # Stream stdout so progress prints are visible in real time
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, env=env)
        for line in proc.stdout:
            print(line, end='', flush=True)
            if line.startswith("RESULT:"):
                val = line.split("RESULT:")[1].strip()
                result_val = None if val == "None" else float(val)
        proc.wait()
        return result_val

    for bs in batch_sizes:
        noac_peak = _run_subprocess_v2(bs, use_ac=False)
        ac_peak   = _run_subprocess_v2(bs, use_ac=True)

        if noac_peak is None or ac_peak is None:
            print(f"  Skipping bs={bs} — OOM in one or both conditions")
            noac_peaks.append(0.0)
            ac_peaks.append(0.0)
            continue

        noac_peaks.append(noac_peak)
        ac_peaks.append(ac_peak)

    # Bar chart — parent collects all peaks and plots once
    valid_bs     = [bs for bs, n, a in zip(batch_sizes, noac_peaks, ac_peaks) if n > 0]
    valid_noac   = [n  for n in noac_peaks if n > 0]
    valid_ac     = [a  for a in ac_peaks   if a > 0]
    if valid_bs:
        plot_peak_act_bar(model_name, valid_bs, valid_noac, valid_ac)

    # Summary table
    print(f"\n  {'BS':>6} {'No-AC peak at sep (MB)':>24} {'AC peak at sep (MB)':>20} {'Reduction':>12}")
    print(f"  {'-'*62}")
    for bs, noac, ac in zip(batch_sizes, noac_peaks, ac_peaks):
        if noac > 0:
            pct = (noac - ac) / noac * 100
            print(f"  {bs:>6} {noac:>22.1f} {ac:>18.1f} {pct:>11.1f}%")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--subprocess', action='store_true',
                        help='Run as subprocess worker (internal use)')
    parser.add_argument('--model',   default='')
    parser.add_argument('--build',   default='')
    parser.add_argument('--train',   default='')
    parser.add_argument('--bs',      type=int, default=4)
    parser.add_argument('--use_ac',  type=int, default=0)
    args = parser.parse_args()

    if args.subprocess:
        # Subprocess worker mode — run one condition and exit
        os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
        torch.cuda.set_per_process_memory_fraction(0.55)
        _subprocess_run(args.model, args.build, args.train, args.bs, bool(args.use_ac))
    else:
        # Main orchestrator mode
        BATCH_SIZES = [4, 8, 16, 32]

        # BERT
        run_comparison("BERT",      "build_bert",   "bert_train_step",   BATCH_SIZES)

        # ResNet152
        run_comparison("ResNet152", "build_resnet", "resnet_train_step", BATCH_SIZES)