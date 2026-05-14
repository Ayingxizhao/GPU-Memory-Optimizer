import gc
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.fx as fx
from torchvision.models import resnet152
from transformers import BertModel, BertConfig

from graph_prof import GraphProfiler, NodeType
from graph_tracer import SEPFunction, compile
from activation_checkpoint import activation_checkpointing

# ── Constants ─────────────────────────────────────────────────────────────────

BATCH_SIZES   = [64]
WARMUP_ITERS  = 2
PROFILE_ITERS = 3
MEM_FRACTION  = 8 / 22
CACHE_DIR     = "/tmp/bench_cache"

#model_names: List[str] = ["ResNet152", "BERT"]
model_names: List[str] = ["BERT"]


# ── Experiment class ──────────────────────────────────────────────────────────

class Experiment:
    def __init__(self, model_name: str, batch_size: int, use_ac: bool):
        assert model_name in model_names
        dev = torch.device("cuda")
        self.model_name = model_name
        self.batch_size = batch_size
        self.use_ac     = use_ac
        self.result_ref: Dict = {}

        if model_name == "ResNet152":
            inp    = torch.randn(batch_size, 3, 224, 224, device=dev)
            target = torch.randint(0, 1000, (batch_size,), device=dev)
            self.example_inputs = (inp, target)
            with torch.device(dev):
                self.model = resnet152()

            def resnet_train_step(model, optim_, example_inputs):
                loss = F.cross_entropy(model(example_inputs[0]), example_inputs[1])
                loss = SEPFunction.apply(loss)
                loss.backward()
                optim_.step()
                optim_.zero_grad()

            self.train_step = resnet_train_step
            self.optimizer  = optim.Adam(
                self.model.parameters(), lr=1e-2, foreach=True, capturable=True
            )

        elif model_name == "BERT":
            config = BertConfig(
                vocab_size=30522, hidden_size=768,
                num_hidden_layers=12, num_attention_heads=12,
                intermediate_size=3072, max_position_embeddings=512,
            )
            self.model = BertModel(config).to(dev)
            self.model.train()
            input_ids      = torch.randint(0, 30522, (batch_size, 128), device=dev)
            attention_mask = torch.ones(batch_size, 128, dtype=torch.long, device=dev)
            labels         = torch.randint(0, 2, (batch_size, 768), device=dev).float()
            self.example_inputs = (input_ids, attention_mask, labels)

            def bert_train_step(model, optim_, example_inputs):
                input_ids, attention_mask, labels = example_inputs
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss    = F.mse_loss(outputs.pooler_output, labels)
                loss    = SEPFunction.apply(loss)
                loss.backward()
                optim_.step()
                optim_.zero_grad()

            self.train_step = bert_train_step
            self.optimizer  = optim.Adam(
                self.model.parameters(), lr=1e-4, foreach=True, capturable=True
            )

    def init_opt_states(self):
        for p in self.model.parameters():
            if p.requires_grad:
                p.grad = torch.rand_like(p)
        self.optimizer.step()
        self.optimizer.zero_grad()

    def graph_transformation(self, gm: fx.GraphModule, args: Any) -> fx.GraphModule:
        # ── Step 1: static analysis ───────────────────────────────────────────
        graph_profiler = GraphProfiler(gm)

        # ── Step 2: dynamic ACT detection ─────────────────────────────────────
        graph_profiler.identify_activations()

        # ── Step 3: profile + snapshot collection ─────────────────────────────
        sep_name      = graph_profiler.sep_node.name
        sep_bwd_name  = graph_profiler.sep_bwd_node.name
        snapshots     = []
        fwd_mem_steps = []
        node_counter  = [0]
        sep_step      = [None]
        sep_bwd_step  = [None]

        orig_run_node = graph_profiler.run_node

        def patched_run_node(n):
            step = node_counter[0]
            node_counter[0] += 1

            result = orig_run_node(n)
            torch.cuda.synchronize()
            mem_mb = torch.cuda.memory_allocated() / 1024**2
            ntype  = graph_profiler.node_type.get(n, NodeType.OTHER)
            snapshots.append((step, mem_mb, ntype.value))
            if n in graph_profiler._fwd_nodes:
                fwd_mem_steps.append(torch.cuda.memory_allocated())
            if n.name == sep_name:
                sep_step[0] = step
            if n.name == sep_bwd_name:
                sep_bwd_step[0] = step
            # Swap OUT: move ACT tensors to CPU after their last forward use
            for act_node, last_use in graph_profiler.last_fwd_use.items():
                if last_use == n:
                    val = graph_profiler.env.get(act_node)
                    if isinstance(val, torch.Tensor) and val.is_cuda:
                        gpu_tensor = val
                        graph_profiler.env[act_node] = None
                        del gpu_tensor
            torch.cuda.empty_cache()
            return result

        graph_profiler.run_node = patched_run_node
        with torch.no_grad():
            for _ in range(WARMUP_ITERS):
                graph_profiler.run_forward_only(*args)
            graph_profiler.reset_stats()
            for _ in range(PROFILE_ITERS):
                snapshots.clear()
                fwd_mem_steps.clear()
                node_counter[0] = 0
                sep_step[0]     = None
                sep_bwd_step[0] = None
                graph_profiler.run_forward_only(*args)

        graph_profiler.aggregate_stats()
        graph_profiler.run_node = orig_run_node  # restore

        # real GPU snapshot at sep node
        sep_idx        = sep_step[0] if sep_step[0] is not None else len(snapshots) - 1
        mem_at_sep     = [m for s, m, _ in snapshots if s == sep_idx]
        peak_at_sep_mb = mem_at_sep[0] if mem_at_sep else 0.0
        fwd_baseline_mb = peak_at_sep_mb
        graph_profiler.fwd_baseline = int(peak_at_sep_mb * 1024**2)
        peak_act_mb    = peak_at_sep_mb  # default; overridden for AC below

        print(f"    fwd_baseline : {fwd_baseline_mb:.1f} MB")
        print(f"    peak at sep  : {peak_at_sep_mb:.1f} MB")

        # ── Step 4: schedule + rewrite (AC only) ──────────────────────────────
        if self.use_ac:
            # Paper-correct budget: GPU cap minus measured peak at sep
            GPU_total  = torch.cuda.get_device_properties(0).total_memory * MEM_FRACTION
            mem_budget = GPU_total - peak_at_sep_mb * 1024**2 - 1500 * 1024**2 
            print(f"    GPU total    : {GPU_total / 1024**2:.1f} MB")
            print(f"    mem_budget   : {mem_budget / 1024**2:.1f} MB")

            gm, ac_sim_peak_mb = activation_checkpointing(
                gm, profiler=graph_profiler, mem_budget=mem_budget
            )
            peak_act_mb = ac_sim_peak_mb
            print(f"    AC sim peak  : {ac_sim_peak_mb:.1f} MB")

        # Store for subprocess to read back
        self.result_ref = {
            'snapshots':       [(s, m, t) for s, m, t in snapshots],
            'sep_step':        sep_step[0],
            'sep_bwd_step':    sep_bwd_step[0],
            'fwd_baseline_mb': fwd_baseline_mb,
            'peak_at_sep_mb':  peak_at_sep_mb,
            'peak_act_mb':     peak_act_mb,
        }

        return gm

    def run(self) -> Optional[float]:
        """Run one condition. Returns peak_act_mb or None on OOM."""
        try:
            self.init_opt_states()
            compiled_fn = compile(self.train_step, self.graph_transformation)
            print(f"    [DEBUG] running first compiled_fn call (graph transformation)...")
            compiled_fn(self.model, self.optimizer, self.example_inputs)
            print(f"    [DEBUG] first call done, peak: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB")
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
            print(f"    [DEBUG] running second compiled_fn call (real training)...")
            compiled_fn(self.model, self.optimizer, self.example_inputs)
            torch.cuda.synchronize()
            print(f"    [DEBUG] real peak: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MB")

            peak_act_mb = self.result_ref.get('peak_act_mb')

            # Save cache for timeline plotting
            os.makedirs(CACHE_DIR, exist_ok=True)
            label      = 'ac' if self.use_ac else 'noac'
            cache_path = os.path.join(
                CACHE_DIR, f"{self.model_name}_bs{self.batch_size}_{label}.json"
            )
            with open(cache_path, 'w') as f:
                json.dump(self.result_ref, f)

            # If AC run and no-AC cache exists, plot timeline pair
            if self.use_ac:
                noac_path = os.path.join(
                    CACHE_DIR, f"{self.model_name}_bs{self.batch_size}_noac.json"
                )
                if os.path.exists(noac_path):
                    with open(noac_path) as f:
                        noac_data = json.load(f)
                    plot_timeline_pair(
                        self.model_name, self.batch_size,
                        noac_data, self.result_ref
                    )

            return peak_act_mb

        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            print(f"OOM — skipping (mem allocated: {torch.cuda.memory_allocated()/1024**2:.1f} MB)")
            raise 
        finally:
            try:
                del self.model, self.optimizer, self.example_inputs
            except Exception:
                pass
            torch.cuda.empty_cache()
            gc.collect()


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_timeline_pair(
    model_name: str,
    batch_size: int,
    noac_data:  Dict,
    ac_data:    Dict,
):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('#0d0d12')

    def _plot_one(ax, data, title):
        ax.set_facecolor('#0d0d12')
        snaps    = data['snapshots']
        sep_step = data.get('sep_step')
        sep_bwd  = data.get('sep_bwd_step')
        steps    = [s for s, m, _ in snaps]
        mems     = [m for s, m, _ in snaps]
        fwd_base = data['fwd_baseline_mb']

        ax.plot(steps, mems, color='#4E9AF1', linewidth=1.2, label='Total memory')
        if sep_step is not None:
            ax.axvline(sep_step, color='#F1C40F', linestyle='--',
                       linewidth=1, label='sep (fwd end)')
        if sep_bwd is not None:
            ax.axvline(sep_bwd, color='#E74C3C', linestyle='--',
                       linewidth=1, label='sep_bwd (bwd end)')
        ax.axhline(fwd_base, color='#95A5A6', linestyle=':', linewidth=1,
                   label=f'fwd_baseline ({fwd_base:.0f} MB)')

        ax.set_title(title, color='white', fontsize=11)
        ax.set_xlabel('Node step', color='white')
        ax.set_ylabel('Memory (MB)', color='white')
        ax.tick_params(colors='white')
        ax.spines['left'].set_color('#444')
        ax.spines['bottom'].set_color('#444')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.yaxis.grid(True, color='#2a2a3a', linewidth=0.6, linestyle='--')
        ax.legend(facecolor='#1c1c26', edgecolor='#333',
                  labelcolor='white', fontsize=8)

    noac_peak = noac_data['peak_act_mb']
    ac_peak   = ac_data['peak_act_mb']
    _plot_one(axes[0], noac_data, f'Without AC — peak {noac_peak:.0f} MB')
    _plot_one(axes[1], ac_data,   f'With AC (μ-TWO) — peak {ac_peak:.0f} MB')

    fig.suptitle(
        f'Memory Timeline: {model_name} bs={batch_size}',
        color='white', fontsize=13
    )
    plt.tight_layout()
    fname = f'memory_timeline_{model_name.lower()}_bs{batch_size}.png'
    plt.savefig(fname, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved {fname}")


def plot_peak_bar(
    model_name:   str,
    batch_sizes:  List[int],
    noac_peaks:   List[Optional[float]],
    ac_peaks:     List[Optional[float]],
    gpu_limit_mb: float,
):
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#0d0d12')
    ax.set_facecolor('#0d0d12')

    x     = np.arange(len(batch_sizes))
    width = 0.35

    for i, (bs, noac, ac) in enumerate(zip(batch_sizes, noac_peaks, ac_peaks)):
        # no-AC bar
        if noac is None:
            ax.bar(x[i] - width/2, gpu_limit_mb, width,
                   color='#D85A30', alpha=0.4, hatch='//', edgecolor='white')
            ax.text(x[i] - width/2, gpu_limit_mb * 1.02, 'OOM',
                    ha='center', color='white', fontsize=9, fontweight='bold')
        else:
            ax.bar(x[i] - width/2, noac, width, color='#D85A30',
                   label='Without AC' if i == 0 else '')

        # AC bar
        if ac is not None:
            ax.bar(x[i] + width/2, ac, width, color='#1D9E75',
                   label='With AC (μ-TWO)' if i == 0 else '')
            if noac is not None:
                pct = (noac - ac) / noac * 100
                ax.annotate(f'{pct:+.1f}%',
                            xy=(x[i] + width/2, ac),
                            xytext=(0, 6), textcoords='offset points',
                            ha='center', color='white', fontsize=9)
            else:
                ax.annotate('AC enables ✓',
                            xy=(x[i] + width/2, ac),
                            xytext=(0, 6), textcoords='offset points',
                            ha='center', color='#1D9E75', fontsize=9,
                            fontweight='bold')
        else:
            ax.bar(x[i] + width/2, gpu_limit_mb, width,
                   color='#1D9E75', alpha=0.4, hatch='//', edgecolor='white')
            ax.text(x[i] + width/2, gpu_limit_mb * 1.02, 'OOM',
                    ha='center', color='white', fontsize=9, fontweight='bold')

    # GPU cap line
    ax.axhline(gpu_limit_mb, color='#E74C3C', linestyle='--', linewidth=1.5,
               label=f'GPU limit ({gpu_limit_mb:.0f} MB)')

    ax.set_xticks(x)
    ax.set_xticklabels([f'bs={bs}' for bs in batch_sizes])
    ax.set_xlabel('Mini-batch size', color='white', fontsize=12)
    ax.set_ylabel('Peak Memory at Sep Node (MB)', color='white', fontsize=12)
    ax.set_title(f'Peak Memory: AC vs No-AC — {model_name}', color='white', fontsize=13)
    ax.legend(facecolor='#1c1c26', edgecolor='#333', labelcolor='white', fontsize=10)
    ax.tick_params(colors='white')
    ax.spines['left'].set_color('#444')
    ax.spines['bottom'].set_color('#444')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, color='#2a2a3a', linewidth=0.8, linestyle='--')
    ax.set_axisbelow(True)
    plt.tight_layout()

    fname = f'peak_memory_bar_{model_name.lower()}.png'
    plt.savefig(fname, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved {fname}")


# ── Subprocess helpers ────────────────────────────────────────────────────────

def _subprocess_run(model_name: str, batch_size: int, use_ac: bool):
    """Worker: sets memory cap, runs experiment, prints RESULT:{peak_mb}."""
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    torch.cuda.set_per_process_memory_fraction(MEM_FRACTION)

    exp    = Experiment(model_name, batch_size, use_ac)
    result = exp.run()
    print(f"RESULT:{result}")


def _run_subprocess(model_name: str, batch_size: int, use_ac: bool) -> Optional[float]:
    """Spawns subprocess, streams output, returns parsed float or None."""
    cmd = [
        sys.executable, __file__,
        '--subprocess',
        '--model',  model_name,
        '--bs',     str(batch_size),
        '--use_ac', str(int(use_ac)),
    ]
    env = os.environ.copy()
    env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

    result_val = None
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env
    )
    for line in proc.stdout:
        print(line, end='', flush=True)
        if line.startswith("RESULT:"):
            val = line.split("RESULT:")[1].strip()
            result_val = None if val == "None" else float(val)
    proc.wait()
    return result_val


# ── Comparison loop ───────────────────────────────────────────────────────────

def run_comparison(model_name: str):
    print(f"\n{'='*60}")
    print(f"  Memory Comparison: {model_name}")
    print(f"  Batch sizes: {BATCH_SIZES}")
    print(f"  GPU memory cap: ~{MEM_FRACTION * 22:.1f} GB")
    print(f"{'='*60}")

    noac_peaks: List[Optional[float]] = []
    ac_peaks:   List[Optional[float]] = []

    for bs in BATCH_SIZES:
        noac = _run_subprocess(model_name, bs, use_ac=False)
        ac   = _run_subprocess(model_name, bs, use_ac=True)
        noac_peaks.append(noac)
        ac_peaks.append(ac)

    # GPU limit for bar chart (capped value)
    gpu_limit_mb = torch.cuda.get_device_properties(0).total_memory / 1024**2 * MEM_FRACTION

    plot_peak_bar(model_name, BATCH_SIZES, noac_peaks, ac_peaks, gpu_limit_mb)

    # Summary table
    print(f"\n  {'BS':>6}  {'No-AC (MB)':>12}  {'AC (MB)':>10}  {'Note':>22}")
    print(f"  {'-'*56}")
    for bs, noac, ac in zip(BATCH_SIZES, noac_peaks, ac_peaks):
        noac_str = f"{noac:.1f}" if noac is not None else "OOM"
        ac_str   = f"{ac:.1f}"   if ac   is not None else "OOM"
        if noac is None and ac is not None:
            note = "<- AC enables this"
        elif noac is not None and ac is not None:
            pct  = (noac - ac) / noac * 100
            note = f"{pct:.1f}% reduction"
        else:
            note = ""
        print(f"  {bs:>6}  {noac_str:>12}  {ac_str:>10}  {note:>22}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--subprocess', action='store_true',
                        help='Run as subprocess worker (internal)')
    parser.add_argument('--model',  default='ResNet152', choices=model_names)
    parser.add_argument('--bs',     type=int, default=16)
    parser.add_argument('--use_ac', type=int, default=0)
    args = parser.parse_args()

    if args.subprocess:
        _subprocess_run(args.model, args.bs, bool(args.use_ac))
    else:
        for model_name in model_names:
            run_comparison(model_name)