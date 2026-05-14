from enum import Enum
from typing import Dict, Any, Optional, Set
import torch
import torch.fx as fx


class OP(str, Enum):
    CALL_FUNCTION = "call_function"
    CALL_MODULE = "call_module"
    CALL_METHOD = "call_method"
    GET_ATTR = "get_attr"
    OUTPUT = "output"
    PLACEHOLDER = "placeholder"


class NodeType(Enum):
    PARAM = 0   # model parameter (placeholder, part of optimizer param list)
    ACT = 1     # intermediate activation: created in fwd, used in bwd
    GRAD = 2    # gradient tensor: output of a backward op, consumed by optimizer
    OTHER = 3   # everything else


class GraphProfiler(fx.Interpreter):
    def __init__(self, module: fx.GraphModule, garbage_collect_values: bool = True):
        super().__init__(module, garbage_collect_values)

        # ── Step 1: Find fwd/bwd boundary ─────────────────────────────────────
        self.sep_node: Optional[fx.Node] = None
        self.sep_bwd_node: Optional[fx.Node] = None

        for node in self.module.graph.nodes:
            if node.target == torch.ops.separator.sep.default:
                self.sep_node = node
            if node.target == torch.ops.separator.sep_backward.default:
                self.sep_bwd_node = node

        assert self.sep_node is not None, "Could not find sep node"
        assert self.sep_bwd_node is not None, "Could not find sep_backward node"

        all_nodes   = list(self.module.graph.nodes)
        sep_idx     = all_nodes.index(self.sep_node)
        sep_bwd_idx = all_nodes.index(self.sep_bwd_node)

        self._all_nodes   = all_nodes
        self._sep_idx     = sep_idx
        self._sep_bwd_idx = sep_bwd_idx

        fwd_nodes = set(all_nodes[:sep_idx + 1])
        bwd_nodes = set(all_nodes[sep_bwd_idx:])

        self._fwd_nodes = fwd_nodes
        self._bwd_nodes = bwd_nodes

        # ── Step 2: Identify params and grads ─────────────────────────────────
        param_nodes: Set[fx.Node] = set()
        grad_nodes:  Set[fx.Node] = set()

        for node in self.module.graph.nodes:
            if node.op == OP.CALL_FUNCTION and "fused_adam" in str(node.target):
                for p in node.args[0]:
                    if isinstance(p, fx.Node):
                        param_nodes.add(p)
                for g in node.args[1]:
                    if isinstance(g, fx.Node):
                        grad_nodes.add(g)
                break

        if not param_nodes:
            for node in self.module.graph.nodes:
                if (node.op == OP.CALL_FUNCTION and
                        "foreach_addcdiv" in str(node.target)):
                    for a in node.args[0]:
                        if isinstance(a, fx.Node):
                            param_nodes.add(a)
                    break

        optimizer_op_keywords = {
            "foreach_add", "foreach_mul", "foreach_div",
            "foreach_sub", "foreach_addcdiv", "foreach_addcmul",
            "fused_adam",
        }
        for node in self.module.graph.nodes:
            if node.op != OP.CALL_FUNCTION:
                continue
            target_str = str(node.target)
            if not any(kw in target_str for kw in optimizer_op_keywords):
                continue
            for arg in node.args:
                if isinstance(arg, (list, tuple)):
                    for a in arg:
                        if (isinstance(a, fx.Node)
                                and a.op != OP.PLACEHOLDER
                                and a in bwd_nodes):
                            grad_nodes.add(a)
                elif (isinstance(arg, fx.Node)
                        and arg.op != OP.PLACEHOLDER
                        and arg in bwd_nodes):
                    grad_nodes.add(arg)

        # ── Step 3: Initial classification ────────────────────────────────────
        # ACT nodes are identified after __init__ by calling
        # identify_activations() which uses autograd dependency tracing.
        self.node_type: Dict[fx.Node, NodeType] = {}

        for node in all_nodes:
            if node in param_nodes:
                self.node_type[node] = NodeType.PARAM
            elif node in grad_nodes:
                self.node_type[node] = NodeType.GRAD
            else:
                self.node_type[node] = NodeType.OTHER

        # ── Step 4: Lifetime analysis ──────────────────────────────────────────
        self._rebuild_lifetime_analysis()

        # ── Summary ───────────────────────────────────────────────────────────
        self._print_summary()

        self.node_runtimes: Dict[fx.Node, list] = {}
        self.node_memory:   Dict[fx.Node, list] = {}

    def _rebuild_lifetime_analysis(self) -> None:
        self.last_fwd_use:  Dict[fx.Node, fx.Node] = {}
        self.first_bwd_use: Dict[fx.Node, fx.Node] = {}
        self.last_fwd_use_all: Dict[fx.Node, fx.Node] = {} # all nodes

        required_bw_nodes: set = set(self._all_nodes[self._sep_bwd_idx + 1:])

        node_idx = {n: i for i, n in enumerate(self._all_nodes)}

        for node, ntype in self.node_type.items():
            if ntype != NodeType.ACT:
                continue

            fwd_users = [u for u in node.users if u in self._fwd_nodes]
            if fwd_users:
                self.last_fwd_use[node] = max(fwd_users, key=lambda u: node_idx[u])

            # Transitive search for first_bwd_use:
            # Walk through intermediate nodes until we reach required_bw_nodes,
            # taking the EARLIEST (minimum) reachable backward node.
            # Insertion before this node ensures the recomputed tensor is
            # available for all backward users.
            first_bwd = None
            frontier  = list(node.users)
            visited   = set()
            while frontier:
                u = frontier.pop(0)
                if u in visited:
                    continue
                visited.add(u)
                if u in required_bw_nodes:
                    if first_bwd is None or node_idx[u] > node_idx[first_bwd]:
                        first_bwd = u
                else:
                    frontier.extend(u.users)
            if first_bwd is not None:
                self.first_bwd_use[node] = first_bwd
        for node in self._fwd_nodes:
            if node.op == 'placeholder':
                continue
            fwd_users = [u for u in node.users if u in self._fwd_nodes]
            if fwd_users:
                self.last_fwd_use_all[node] = max(fwd_users, key=lambda u: node_idx[u])

    def _print_summary(self) -> None:
        n_params = sum(1 for t in self.node_type.values() if t == NodeType.PARAM)
        n_acts   = sum(1 for t in self.node_type.values() if t == NodeType.ACT)
        n_grads  = sum(1 for t in self.node_type.values() if t == NodeType.GRAD)
        print(f"[GraphProfiler] fwd boundary : {self.sep_node.name}")
        print(f"[GraphProfiler] bwd boundary : {self.sep_bwd_node.name}")
        print(f"[GraphProfiler] PARAM={n_params}  ACT={n_acts}  GRAD={n_grads}")

    def identify_activations(self) -> None:
        required_bw_nodes = set(self._all_nodes[self._sep_bwd_idx:])
        upgraded = 0

        for node in self._all_nodes:
            if node.op == 'placeholder' or node not in self._fwd_nodes:
                continue
            if self.node_type.get(node) in (NodeType.PARAM, NodeType.GRAD):
                continue
            # Transitive BFS: walk only through fwd intermediates (getitem/view)
            # until we hit a bwd node. Stop at anything outside fwd to avoid
            # bleeding into the loss region or optimizer ops.
            frontier, visited = list(node.users), set()
            while frontier:
                u = frontier.pop(0)
                if u in visited: continue
                visited.add(u)
                if u in self._bwd_nodes:
                    self.node_type[node] = NodeType.ACT
                    upgraded += 1
                    break
                if u in self._fwd_nodes:
                    frontier.extend(u.users)

        self._rebuild_lifetime_analysis()
        print(f"[identify_activations] upgraded {upgraded} OTHER→ACT, total ACT={sum(1 for t in self.node_type.values() if t == NodeType.ACT)}")
        print(f"[identify_activations] GPU mem: {torch.cuda.memory_allocated()/1024**2:.1f} MB")

    def run(self, *args, initial_env=None, enable_io_processing=True) -> Any:
        return super().run(*args, initial_env=initial_env,
                          enable_io_processing=enable_io_processing)
    
    def run_forward_only(self, *args) -> None:
        # Clear env from previous run to release GPU tensors before re-filling
        if hasattr(self, 'env') and self.env:
            for k in list(self.env.keys()):
                self.env[k] = None
            self.env.clear()
        torch.cuda.empty_cache()

        args_iter = iter(args)
        self.env = {}
        for node in self.module.graph.nodes:
            if node.op == 'placeholder':
                self.env[node] = next(args_iter)
                continue
            self.env[node] = self.run_node(node)
            if node == self.sep_node:
                break

    def run_node(self, n: fx.Node) -> Any:
        mem_before = torch.cuda.memory_allocated()
        start = torch.cuda.Event(enable_timing=True)
        end   = torch.cuda.Event(enable_timing=True)
        start.record()
        result = super().run_node(n)
        end.record()
        torch.cuda.synchronize()
        elapsed   = start.elapsed_time(end)
        mem_after = torch.cuda.memory_allocated()

        if n not in self.node_runtimes:
            self.node_runtimes[n] = []
        self.node_runtimes[n].append(elapsed)

        if n not in self.node_memory:
            self.node_memory[n] = []
        self.node_memory[n].append(mem_after - mem_before)

        return result

    def aggregate_stats(self) -> None:
        self.avg_runtime: Dict[fx.Node, float] = {}
        self.avg_memory:  Dict[fx.Node, float] = {}
        for node, times in self.node_runtimes.items():
            self.avg_runtime[node] = sum(times) / len(times)
        for node, mems in self.node_memory.items():
            self.avg_memory[node] = sum(mems) / len(mems)

    def print_stats(self) -> None:
        print(f"\n{'Node':<35} {'Type':<8} {'Time(ms)':>10} {'Mem(MB)':>10}")
        print("-" * 67)
        total_time = 0.0
        for node in self.module.graph.nodes:
            if node not in self.avg_runtime:
                continue
            ntype = self.node_type.get(node, NodeType.OTHER)
            t_ms  = self.avg_runtime[node]
            m_mb  = self.avg_memory[node] / (1024 ** 2)
            total_time += t_ms
            if ntype == NodeType.ACT:
                print(f"{node.name:<35} {ntype.name:<8} {t_ms:>10.3f} {m_mb:>10.3f}")
        print("-" * 67)
        print(f"{'Total graph time (ms)':<35} {'':8} {total_time:>10.3f}")
        act_mem = sum(
            self.avg_memory[n] for n, t in self.node_type.items()
            if t == NodeType.ACT and n in self.avg_memory
        ) / (1024 ** 2)
        print(f"{'Total ACT memory (MB)':<35} {'':8} {'':10} {act_mem:>10.3f}")

    def reset_stats(self) -> None:
        self.node_runtimes = {}
        self.node_memory   = {}