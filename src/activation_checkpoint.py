import torch
import torch.nn as nn
import torch.fx as fx
from typing import Dict, List, NamedTuple, Optional, Set, Tuple
from torch.fx.experimental.proxy_tensor import make_fx
from torch._functorch.partitioners import _extract_graph_with_inputs_outputs
from graph_tracer import SEPFunction
from graph_prof import GraphProfiler, NodeType
import operator


#unit testing
def custom_fn(w1: torch.Tensor, w2: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    z = torch.mm(w1, x)
    z = nn.functional.relu(z)
    z = torch.mm(z, w2)
    z = nn.functional.relu(z)
    z = z.sum()
    z = SEPFunction.apply(z)
    z.backward()
    return w1.grad, w2.grad


def replace_subsequent_uses_of(graph, old_node, new_node):
    found = False
    for node in graph.nodes:
        if node == new_node:
            found = True
            continue
        if found and old_node in node.all_input_nodes:
            node.replace_input_with(old_node, new_node)


def remove_detach_nodes(gm: fx.GraphModule) -> fx.GraphModule:
    for node in gm.graph.nodes:
        if node.target == torch.ops.aten.detach.default:
            input_node = node.all_input_nodes[0]
            node.replace_all_uses_with(input_node)
            if len(node.users) == 0:
                gm.graph.erase_node(node)
    gm.graph.lint()
    gm.recompile()
    return gm


def get_name_to_node_map(gm: fx.GraphModule) -> Dict[str, fx.Node]:
    name_to_node = {}
    for node in gm.graph.nodes:
        name_to_node[node.name] = node
    return name_to_node


# ──────────────────────────────────────────────────────────────────────────────
# Piece 1: Candidate set builder
# ──────────────────────────────────────────────────────────────────────────────

class Candidate(NamedTuple):
    """One ACT node eligible for the recompute-or-retain decision."""
    node:          fx.Node        # the ACT node itself
    memory_bytes:  float          # avg memory allocated by this node (bytes)
    recomp_time:   float          # estimated recompute cost (ms)
    recomp_ratio:  float          # memory_bytes / recomp_time — higher = better
    first_bwd_use: fx.Node        # first backward node that reads this activation
    recomp_srcs:   List[fx.Node]  # immediate inputs needed to recompute this node


def _build_rank_map(gm: fx.GraphModule) -> Dict[fx.Node, int]:
    return {node: i for i, node in enumerate(gm.graph.nodes)}


def build_candidate_set(
    gm:       fx.GraphModule,
    profiler: GraphProfiler,
) -> List[Candidate]:
    """
    Build the list of ACT nodes the scheduler can choose to recompute.

    Eligibility:
      - NodeType == ACT
      - Has a recorded first_bwd_use (is actually used in backward)
      - Was profiled (has avg_runtime and avg_memory entries)
      - memory_bytes > 0 (actually allocates something worth freeing)

    Scoring:
      recomp_ratio = memory_bytes / recomp_time  (from μ-TWO paper Table B)
      Higher ratio = more memory freed per ms of recompute overhead.

    Returns candidates sorted by recomp_ratio descending.
    """
    assert hasattr(profiler, "avg_runtime"), (
        "Call profiler.aggregate_stats() before build_candidate_set()"
    )

    act_nodes: Set[fx.Node] = {
        n for n, t in profiler.node_type.items() if t == NodeType.ACT
    }

    candidates: List[Candidate] = []

    for node in act_nodes:
        # ── Eligibility checks ────────────────────────────────────────────────
        if node not in profiler.first_bwd_use:
            continue  # not used in backward — nothing to save
        if node not in profiler.avg_runtime:
            continue  # not profiled
        if node not in profiler.avg_memory:
            continue  # not profiled

        memory_bytes = profiler.avg_memory[node]
        if memory_bytes <= 0:
            continue  # no memory to free (view/alias op)

        # ── Recompute cost ────────────────────────────────────────────────────
        # recomp_time = this node's own runtime + runtime of any ACT-typed
        # inputs that would also need recomputing. Placeholder/PARAM inputs
        # are always in memory so contribute zero recompute cost.
        first_bwd   = profiler.first_bwd_use[node]
        recomp_srcs = list(node.all_input_nodes)

        node_runtime = profiler.avg_runtime[node]
        src_overhead = sum(
            profiler.avg_runtime.get(s, 0.0)
            for s in recomp_srcs
            if profiler.node_type.get(s, NodeType.OTHER) == NodeType.ACT
        )
        recomp_time  = max(node_runtime + src_overhead, 1e-6)  # avoid div/0
        recomp_ratio = memory_bytes / recomp_time

        candidates.append(Candidate(
            node=node,
            memory_bytes=memory_bytes,
            recomp_time=recomp_time,
            recomp_ratio=recomp_ratio,
            first_bwd_use=first_bwd,
            recomp_srcs=recomp_srcs,
        ))

    # Best recompute candidates (most memory per ms) first
    candidates.sort(key=lambda c: c.recomp_ratio, reverse=True)

    print(f"\n[CandidateSet] {len(candidates)} eligible ACT nodes")
    print(f"{'Node':<35} {'Mem(MB)':>8} {'RecompT(ms)':>12} {'Ratio':>10}")
    print("-" * 70)
    for c in candidates[:20]:  # top 20 only to avoid flooding output
        print(
            f"{c.node.name:<35} "
            f"{c.memory_bytes / 1024**2:>8.3f} "
            f"{c.recomp_time:>12.3f} "
            f"{c.recomp_ratio:>10.4f}"
        )
    if len(candidates) > 20:
        print(f"  ... ({len(candidates) - 20} more)")

    return candidates


# ──────────────────────────────────────────────────────────────────────────────
# Piece 2: Memory simulator — Algorithm G from μ-TWO paper (Appendix A.6)
# ──────────────────────────────────────────────────────────────────────────────

def _simulate_peak_memory(
    gm:             fx.GraphModule,
    profiler:       GraphProfiler,
    all_candidates: List[Candidate],
    recompute_set:  Set[fx.Node],
) -> float:
    """
    Simulates peak forward activation memory following Algorithm G from the
    μ-TWO paper (Appendix A.6), recompute-only variant (no swapping).

    Key insight from Algorithm G:
      - fw_inter_mem tracks activations held between their last_fw_use and
        end of forward pass (tensors saved for backward)
      - An activation is ADDED to fw_inter_mem at its last_fw_use node
      - A recomputed activation is NOT added (deleted after last_fw_use)
      - Peak = max fw_inter_mem across all forward nodes

    Matches paper Algorithm G lines 32-34:
        for tnode in node.last_forward_uses:
            fw_inter_mem += tnode.memory_size
    and lines 26-27 (to_delete for recomputed nodes):
        for dnode in node.to_delete:
            fw_inter_mem -= dnode.memory_size
    """
    candidate_mem: Dict[fx.Node, float] = {
        c.node: c.memory_bytes for c in all_candidates
    }
    last_fwd_map: Dict[fx.Node, fx.Node] = profiler.last_fwd_use

    fw_inter_mem: float = 0.0
    peak_mem:     float = 0.0

    for node in gm.graph.nodes:
        if node == profiler.sep_node:
            peak_mem = max(peak_mem, fw_inter_mem)
            break

        # At each node, add retained activations whose last forward use
        # is THIS node — they are now "saved for backward"
        for act_node, last_use in last_fwd_map.items():
            if last_use == node and act_node in candidate_mem:
                if act_node not in recompute_set:
                    fw_inter_mem += candidate_mem[act_node]
                # Recomputed nodes: deleted after last_fw_use, not counted

        peak_mem = max(peak_mem, fw_inter_mem)

    return peak_mem


# ──────────────────────────────────────────────────────────────────────────────
# Piece 3: Dependency validator
# ──────────────────────────────────────────────────────────────────────────────

def _validate_recomp_srcs(
    candidate:     Candidate,
    retained_set:  Set[fx.Node],
    recompute_set: Set[fx.Node],
    profiler:      GraphProfiler,
) -> bool:
    """
    μ-TWO constraint (Algorithms E & F): every recomp_src must be available
    at the time this node needs to be recomputed during the backward pass.

    A src is available if it is:
      (a) a placeholder (weight/input — always in memory), OR
      (b) a non-ACT node (OTHER/PARAM/GRAD — not subject to checkpointing), OR
      (c) a retained ACT node (still in GPU memory), OR
      (d) a recomputed ACT node — it will be recomputed on demand before
          this node needs it. The graph rewriter handles multi-hop recompute
          chains via _extract_graph_with_inputs_outputs.

    The only truly invalid case is an ACT src that is neither retained
    nor being recomputed — dropped with no recovery path.
    """
    for src in candidate.recomp_srcs:
        if src.op == "placeholder":
            continue  # always available
        src_type = profiler.node_type.get(src, NodeType.OTHER)
        if src_type != NodeType.ACT:
            continue  # PARAM/GRAD/OTHER — not checkpointed, always available
        # ACT src is available if retained OR being recomputed (on-demand)
        if src not in retained_set and src not in recompute_set:
            return False  # dropped with no recovery path
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Piece 4: Greedy scheduler (μ-TWO Algorithm B, recompute-only)
# ──────────────────────────────────────────────────────────────────────────────

def schedule_activations(
    gm:         fx.GraphModule,
    profiler:   GraphProfiler,
    mem_budget: Optional[float] = None,
) -> Tuple[List[Candidate], List[Candidate], float]:
    """
    Greedy recompute-only scheduler (μ-TWO Algorithm B, recompute-only variant).

    Stop condition (Algorithm B lines 23-26):
      Simulate peak memory after each decision using Algorithm G.
      Stop when simulated peak <= mem_budget.

    mem_budget defaults to 50% of total candidate ACT memory if not given.

    Returns (nodes_to_recompute, nodes_to_retain, final_peak_bytes).
    """
    candidates = build_candidate_set(gm, profiler)

    if not candidates:
        print("[Scheduler] No eligible candidates — nothing to recompute.")
        return [], [], 0.0

    total_act_memory = sum(c.memory_bytes for c in candidates)

    if mem_budget is None:
        mem_budget = total_act_memory * 0.5
        print(f"[Scheduler] No mem_budget given — defaulting to 50% of candidate ACT memory")

    print(f"[Scheduler] Total candidate ACT memory : {total_act_memory / 1024**2:.1f} MB")
    print(f"[Scheduler] Memory budget              : {mem_budget / 1024**2:.1f} MB")

    recompute_set: Set[fx.Node] = set()
    retained_set:  Set[fx.Node] = {
        n for n, t in profiler.node_type.items() if t == NodeType.ACT
    }
    remaining: List[Candidate] = list(candidates)  # sorted desc by recomp_ratio

    for step in range(len(candidates)):
        # Algorithm G: simulate peak with current recompute_set
        current_peak = _simulate_peak_memory(gm, profiler, candidates, recompute_set)

        # Algorithm B lines 23-26: exit if peak <= mem_budget
        if current_peak <= mem_budget:
            print(f"[Scheduler] Step {step}: peak {current_peak/1024**2:.1f} MB ≤ budget — done.")
            break

        # Pick best valid candidate: highest recomp_ratio with all srcs safe
        chosen: Optional[Candidate] = None
        for c in remaining:
            if _validate_recomp_srcs(c, retained_set, recompute_set, profiler):
                chosen = c
                break

        if chosen is None:
            print(f"[Scheduler] Step {step}: no valid candidate left — stopping.")
            break

        recompute_set.add(chosen.node)
        retained_set.discard(chosen.node)
        remaining.remove(chosen)

        print(
            f"[Scheduler] Step {step}: recompute '{chosen.node.name}' "
            f"(saves {chosen.memory_bytes/1024**2:.2f} MB, "
            f"costs {chosen.recomp_time:.3f} ms, "
            f"ratio={chosen.recomp_ratio:.4f})"
        )

    nodes_to_recompute = [c for c in candidates if c.node in recompute_set]
    nodes_to_retain    = [c for c in candidates if c.node not in recompute_set]

    final_peak = _simulate_peak_memory(gm, profiler, candidates, recompute_set)
    print(f"\n[Scheduler] Final simulated peak ACT : {final_peak/1024**2:.1f} MB")
    print(f"[Scheduler] Nodes to recompute       : {len(nodes_to_recompute)}")
    print(f"[Scheduler] Nodes to retain          : {len(nodes_to_retain)}")

    return nodes_to_recompute, nodes_to_retain, final_peak


# ──────────────────────────────────────────────────────────────────────────────
# Piece 5: Graph rewriter — wires scheduler output into the FX graph
# ──────────────────────────────────────────────────────────────────────────────
def activation_checkpointing(
    gm:         fx.GraphModule,
    profiler:   Optional[GraphProfiler] = None,
    mem_budget: Optional[float] = None,
) -> fx.GraphModule:
    # ── Fallback: original hardcoded example (no profiler) ───────────────────
    if profiler is None:
        name_to_node = get_name_to_node_map(gm)
        first_back_access        = name_to_node["t"]
        node_to_recompute        = [name_to_node["relu"]]
        node_to_recompute_names  = ["relu"]
        nodes_required_to_recompute = [name_to_node["w1_1"], name_to_node["x_1"]]
        recompute_subgraph = _extract_graph_with_inputs_outputs(
            joint_graph=gm.graph,
            inputs=nodes_required_to_recompute,
            outputs=node_to_recompute,
        )
        recompute_subgraph.print_tabular()
        with gm.graph.inserting_before(first_back_access):
            for n in recompute_subgraph.nodes:
                if n.op == "placeholder" or n.op == "output":
                    continue
                new_node = gm.graph.node_copy(
                    n, arg_transform=lambda arg: name_to_node[arg.name]
                )
                if n.name in node_to_recompute_names:
                    old_node = name_to_node[n.name]
                    replace_subsequent_uses_of(gm.graph, old_node=old_node, new_node=new_node)
                name_to_node[n.name] = new_node
        gm.graph.lint()
        gm.recompile()
        return gm

    # ── Real path: profiler-driven μ-TWO scheduler ───────────────────────────
    nodes_to_recompute, nodes_to_retain, final_peak = schedule_activations(gm, profiler, mem_budget=mem_budget)
    if not nodes_to_recompute:
        print("[AC] Nothing to recompute — returning graph unchanged.")
        return gm, final_peak / 1024**2

    for candidate in nodes_to_recompute:
        # Refresh every iteration — previous rewrites change the graph
        name_to_node = get_name_to_node_map(gm)

        node      = candidate.node
        first_bwd = candidate.first_bwd_use

        print(f"\n[AC] Rewriting '{node.name}' — insert recompute before '{first_bwd.name}'")

        with gm.graph.inserting_before(first_bwd):
            new_node = gm.graph.node_copy(
                node,
                arg_transform=lambda arg: name_to_node.get(arg.name, arg)
            )

        # Redirect all backward uses of the original node to the recomputed copy
        replace_subsequent_uses_of(gm.graph, old_node=node, new_node=new_node)

        # For tuple-output nodes (e.g. native_dropout returns (tensor, mask)),
        # the getitem children also need to be redirected in the backward.
        # replace_subsequent_uses_of only handles direct users of node,
        # not the getitem nodes that unpack the tuple.
        node_val = node.meta.get("val", None)
        if isinstance(node_val, (tuple, list)):
            for user in list(node.users):
                if (user.op == 'call_function' and
                    user.target == operator.getitem):
                    idx = user.args[1]
                    with gm.graph.inserting_before(first_bwd):
                        new_getitem = gm.graph.call_function(
                            operator.getitem, args=(new_node, idx)
                        )
                    replace_subsequent_uses_of(gm.graph, old_node=user, new_node=new_getitem)

        print(f"  [DEBUG] '{node.name}' remaining users: {[u.name for u in node.users]}")

        name_to_node[node.name] = new_node

    gm.graph.lint()
    gm.recompile()
    return gm, final_peak / 1024**2

if __name__ == "__main__":
    w1 = torch.randn(1024, 1024, device="cuda", requires_grad=True)
    w2 = torch.randn(2048, 512, device="cuda", requires_grad=True)
    x  = torch.randn(1024, 2048, device="cuda")

    graph_module = make_fx(custom_fn)(w1, w2, x)
    graph_module = remove_detach_nodes(graph_module)
    print("Original graph of custom fn (fwd+bwd): ")
    graph_module.graph.print_tabular()

    with torch.no_grad():
        old_grads = graph_module(w1, w2, x)

    new_graph_module = activation_checkpointing(graph_module)
    print("Modified graph of custom fn (fwd+bwd+activation_checkpointing): ")
    new_graph_module.graph.print_tabular()

    with torch.no_grad():
        new_grads = new_graph_module(w1, w2, x)

    print("Result verification")
    for old_grad, new_grad in zip(old_grads, new_grads):
        print(torch.allclose(old_grad, new_grad))