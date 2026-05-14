# Efficent Activation Checkpointing via Scheduling

Implementation of the **μ-TWO activation checkpointing algorithm** using **PyTorch FX graph rewriting**. The system profiles a joint forward-backward computation graph, identifies activation tensors, and selectively recomputes them during the backward pass to reduce peak GPU memory — trading a small latency overhead for significant memory savings.

---

## Key Results

### Memory Timelines — ResNet-152 (no AC baseline)

Peak activation memory grows **linearly with batch size** (968 MB → 5683 MB from bs=4 to bs=32). The peak occurs at the **fwd/bwd boundary** (`sep` marker), confirming that activations accumulate throughout the forward pass and are consumed in reverse during backprop.

| Batch Size | Peak Memory (no AC) |
|------------|-------------------|
| 4          | 968 MB            |
| 8          | 1638 MB           |
| 16         | 2970 MB           |
| 32         | 5683 MB           |

![Memory Timeline ResNet-152 bs=4](figures/memory_timeline/memory_timeline_resnet152_bs4.png)
![Memory Timeline ResNet-152 bs=32](figures/memory_timeline/memory_timeline_resnet152_bs32.png)

### Memory Timelines — BERT (no AC baseline)

BERT shows a different profile: peak occurs **earlier in the backward pass** (not at `sep`) due to its attention mechanism producing large intermediate gradients. Peak memory is less sensitive to batch size (~1273–2904 MB across bs=4–32).

![Memory Timeline BERT bs=4](figures/memory_timeline/memory_timeline_bert_bs4.png)
![Memory Timeline BERT bs=32](figures/memory_timeline/memory_timeline_bert_bs32.png)

### Latency Overhead (with AC vs. without AC)

μ-TWO incurs a **small, predictable recomputation overhead** — well within acceptable bounds for memory-constrained training.

| Model      | bs=4   | bs=8   | bs=16  | bs=32  |
|------------|--------|--------|--------|--------|
| ResNet-152 | +3.9%  | +4.8%  | +8.2%  | +6.7%  |
| BERT       | +2.2%  | +1.0%  | +2.5%  | +2.7%  |

![Latency ResNet-152](figures/latency_bar_charts/latency_resnet152.png)
![Latency BERT](figures/latency_bar_charts/latency_bert.png)

---

## Background

During neural network training, **activations account for 70–85% of peak GPU memory**. They are produced in forward order but consumed in reverse order during backprop — meaning they sit idle in memory for the entire backward pass before being freed. Activation checkpointing addresses this by **discarding selected activations after the forward pass** and recomputing them on-demand during backprop.

---

## Implementation

The system is built on **PyTorch FX**, which exposes the full joint forward-backward computation graph as a rewritable IR.

```
PHASE 1: GraphProfiler (graph_prof.py)
    → Intercepts node execution via fx.Interpreter
    → Classifies nodes as PARAM / ACT / GRAD / OTHER
    → Identifies ACT nodes via transitive BFS from sep → sep_backward boundary
    → Records per-node runtime and memory delta

PHASE 2: μ-TWO Scheduler (activation_checkpoint.py)
    → Greedily selects recompute candidates given a memory budget
    → Ranks activations by memory-to-recompute-cost ratio

PHASE 3: Graph Rewriter (activation_checkpoint.py)
    → Extracts recompute subgraphs using _extract_graph_with_inputs_outputs
    → Reinserts them before first_bwd_use via node_copy + replace_subsequent_uses_of
```

**Key implementation details:**
- **fwd/bwd boundary detection** uses `sep` / `sep_backward` custom ops injected by `graph_tracer.py` — not `tangent` placeholders
- **ACT identification** uses transitive BFS (not direct-user check) to handle multi-hop intermediates like `getitem`, `view`, `relu_` in BERT
- **Latency benchmarking** uses subprocess isolation per experiment to prevent GPU memory fragmentation from polluting measurements

---

## Repo Structure

```
project/
├── src/
│   ├── graph_prof.py            # Phase 1: GraphProfiler (fx.Interpreter subclass)
│   ├── activation_checkpoint.py # Phase 2 + 3: scheduler + graph rewriter
│   ├── graph_tracer.py          # FX tracing infrastructure + sep/sep_backward ops
│   └── benchmarks.py            # Benchmark driver: memory timelines + latency sweeps
├── figures/
│   ├── memory_timeline/         # Per-model, per-batch-size memory timeline PNGs
│   └── latency/                 # Iteration latency vs batch size plots
└── README.md
```

---

## How to Run

### Requirements

```bash
pip install torch torchvision transformers matplotlib numpy
```

Requires a CUDA-capable GPU. Tested on **NVIDIA A10G (22 GB)**.

### Run benchmarks

```bash
# Memory timeline (no AC) — generates figures/memory_timeline/*.png
python src/benchmarks.py --mode memory --model ResNet152 --batch-sizes 4 8 16 32

# Latency sweep (with and without AC)
python src/benchmarks.py --mode latency --model ResNet152 --batch-sizes 4 8 16 32
python src/benchmarks.py --mode latency --model BERT --batch-sizes 4 8 16 32
```

> **Note:** Each latency experiment runs in a **subprocess** to ensure GPU memory isolation between AC and no-AC conditions.

### Memory budget

The `--force-budget` flag (in MB) sets the activation memory constraint for the μ-TWO scheduler:

```bash
python src/benchmarks.py --mode latency --model ResNet152 --force-budget 2000
```

---

## Hardware

All experiments run on an **AWS SLURM cluster** with NVIDIA A10G GPUs (22 GB VRAM).