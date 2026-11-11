"""
Two task families added for the TAI extension, each with an exact solver-built
computation graph G* in the same format as dag_lib (val, rank, nid_text, kind;
G.graph: family, answer_node, critical_path).

  circuit_value  (Tier 3, P-complete)  -- Boolean Circuit Value Problem.
  shortest_path  (Tier 2, general DP)  -- single-source shortest path on a
                                          weighted DAG; a `window` knob changes
                                          G* depth/width at a FIXED node count.

Unlike the five original families, both name their nodes with labels that
carry no order information (gates and graph nodes are listed in shuffled
order under shuffled names), so the model has to work out the dependency
order itself.  Order fidelity for these families is computed on node
*position* (first line where a node's label is assigned a value), not on
value matching -- see label_cga().
"""
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx

# ======================================================================
# Circuit Value Problem
# ======================================================================
_OPS = {"AND": lambda a, b: a & b, "OR": lambda a, b: a | b, "XOR": lambda a, b: a ^ b}


@dataclass
class CircuitInstance:
    inputs: dict            # {"x1": 0, ...}
    gates: dict             # {"G3": ("AND", ["G1", "x2"]), "G5": ("NOT", ["G3"]), ...}
    listing: list           # gate names in the (shuffled) order shown in the prompt
    output: str             # name of the output gate
    values: dict            # gate -> 0/1 (exact)
    topo: list              # gate names in a valid evaluation order
    final_answer: int
    num_gates: int
    cot_steps: list = field(default_factory=list)
    window: int = 0


class CircuitValueGenerator:
    """Random gates over a sliding window of earlier gates; the instance is the
    cone of gates feeding the last one, kept only if the cone has exactly
    `num_gates` gates.  The window (cycled per instance like shortest_path)
    changes depth/width at a fixed gate count."""
    def __init__(self, num_inputs: int = 5, p_not: float = 0.15, p_input: float = 0.3,
                 seed: int = 2024, windows=(2, 4, None)):
        self.num_inputs, self.p_not, self.p_input, self.windows = num_inputs, p_not, p_input, windows
        self.rng = random.Random(seed)
        self._k = 0

    def _one(self, num_gates, window):
        r = self.rng
        inputs = {f"x{i+1}": r.randint(0, 1) for i in range(self.num_inputs)}
        M = int(num_gates * 1.6) + 2
        spec = []
        for j in range(M):
            recent = [g for g, _, _ in spec[max(0, len(spec) - window):]]
            pick = lambda: (r.choice(list(inputs)) if (not recent or r.random() < self.p_input)
                            else r.choice(recent))
            if recent and r.random() < self.p_not:
                spec.append((f"t{j}", "NOT", [r.choice(recent)]))
            else:
                a = pick(); b = pick()
                for _ in range(10):
                    if b != a: break
                    b = pick()
                if b == a: continue
                spec.append((f"t{j}", r.choice(list(_OPS)), [a, b]))
        args = {g: ar for g, _, ar in spec}
        out = spec[-1][0]; cone, stack = set(), [out]
        while stack:
            g = stack.pop()
            if g in cone or g not in args: continue
            cone.add(g); stack.extend(args[g])
        if len(cone) != num_gates:
            return None
        spec = [x for x in spec if x[0] in cone]
        vals = dict(inputs)
        for gid, op, ar in spec:
            vals[gid] = (1 - vals[ar[0]]) if op == "NOT" else _OPS[op](vals[ar[0]], vals[ar[1]])
        made = [g for g, _, _ in spec]
        order = list(made); r.shuffle(order)
        rename = {old: f"G{i+1}" for i, old in enumerate(order)}
        ren = lambda x: rename.get(x, x)
        return CircuitInstance(inputs=inputs, gates={rename[g]: (op, [ren(a) for a in ar]) for g, op, ar in spec},
                               listing=[rename[g] for g in order], output=rename[out],
                               values={rename[g]: vals[g] for g in made}, topo=[rename[g] for g in made],
                               final_answer=vals[out], num_gates=num_gates)

    def generate(self, num_gates: int) -> CircuitInstance:
        want = self._k % 2          # alternate output 0/1 so the answer is not guessable
        window = self.windows[(self._k // 2) % len(self.windows)] or 10 ** 6
        self._k += 1
        for _ in range(200000):
            inst = self._one(num_gates, window)
            if inst is not None and inst.final_answer == want:
                inst.window = window
                inst.cot_steps = [circuit_step_text(inst, g) for g in inst.topo]
                return inst
        raise RuntimeError("circuit generator failed")


def circuit_step_text(inst, g, val=None):
    op, args = inst.gates[g]
    v = inst.values[g] if val is None else val
    return f"{g} = {op}({', '.join(args)}) = {v}"


def format_circuit_prompt(inst: CircuitInstance) -> str:
    ins = ", ".join(f"{k} = {v}" for k, v in inst.inputs.items())
    lines = "\n".join(f"{g} = {inst.gates[g][0]}({', '.join(inst.gates[g][1])})" for g in inst.listing)
    return (
        f"A Boolean circuit has these input values: {ins}.\n"
        f"Its gates are listed below in no particular order (AND, OR, XOR take two inputs; "
        f"NOT takes one; every value is 0 or 1):\n\n{lines}\n\n"
        f"What is the value of gate {inst.output}?\n\n"
        f"Think step by step: evaluate the gates one at a time, writing each as a line "
        f"'<gate> = <0 or 1>', and then give the final answer on the last line in the form "
        f"'Answer: 0' or 'Answer: 1'."
    )


def corrupt_circuit_step(inst, rng=None):
    rng = rng or random.Random()
    def f(steps):
        if not steps:
            return "", None
        idx = rng.randint(0, len(steps) - 1)
        g = inst.topo[idx]
        wrong = 1 - inst.values[g]
        return "\n".join(steps[:idx] + [circuit_step_text(inst, g, wrong)]), wrong
    return f


def circuit_dag(inst):
    """Gates only: the inputs are constants given in the prompt, so they are not
    G* nodes (a gate reading only inputs has rank 0).  Node attr `args` keeps the
    argument list (gate names or input names) for exact propagation."""
    G = nx.DiGraph()
    for g in inst.topo:
        op, args = inst.gates[g]
        G.add_node(g, val=str(inst.values[g]), rank=0, kind="gate", nid_text=g, op=op, args=list(args))
        for a in args:
            if a in inst.gates:
                G.add_edge(a, g)
    for g in inst.topo:
        pr = list(G.predecessors(g))
        G.nodes[g]["rank"] = (1 + max(G.nodes[p]["rank"] for p in pr)) if pr else 0
    cp, cur = [], inst.output
    while True:
        cp.append(cur)
        pr = list(G.predecessors(cur))
        if not pr:
            break
        cur = max(pr, key=lambda n: G.nodes[n]["rank"])
    G.graph.update(family="circuit_value", answer_node=inst.output, critical_path=cp[::-1],
                   inputs=dict(inst.inputs))
    return G


# ======================================================================
# Shortest path on a weighted DAG
# ======================================================================
@dataclass
class ShortestPathInstance:
    names: list             # node names; names[0] = source, names[-1] = target (topological index order hidden)
    edges: list             # [(u, v, w)] in shuffled listing order
    dist: dict              # name -> exact shortest distance from source
    source: str
    target: str
    window: int             # how far back a node may draw predecessors (small -> deep/narrow)
    final_answer: int
    num_nodes: int
    topo: list = field(default_factory=list)
    cot_steps: list = field(default_factory=list)


class ShortestPathGenerator:
    LETTERS = list("ABCDEFGHJKLMNPQRSTUVWXYZ")

    def __init__(self, max_w: int = 9, seed: int = 2024, windows=(2, 3, None)):
        self.max_w, self.windows = max_w, windows
        self.rng = random.Random(seed)
        self._k = 0

    def generate(self, num_nodes: int) -> ShortestPathInstance:
        r = self.rng
        window = self.windows[self._k % len(self.windows)] or num_nodes
        self._k += 1
        idx_edges = []
        for j in range(1, num_nodes):
            lo = max(0, j - window)
            cand = list(range(lo, j))
            k = min(len(cand), r.choice([1, 2, 2, 3]))
            for i in r.sample(cand, k):
                idx_edges.append((i, j, r.randint(1, self.max_w)))
        # make sure the target depends on more than one route when possible
        d = [0] + [None] * (num_nodes - 1)
        for j in range(1, num_nodes):
            d[j] = min(d[i] + w for i, jj, w in idx_edges if jj == j)
        names = r.sample(self.LETTERS, num_nodes)
        nm = lambda i: names[i]
        edges = [(nm(i), nm(j), w) for i, j, w in idx_edges]
        r.shuffle(edges)
        inst = ShortestPathInstance(names=names, edges=edges, dist={nm(i): d[i] for i in range(num_nodes)},
                                    source=nm(0), target=nm(num_nodes - 1), window=window,
                                    final_answer=d[-1], num_nodes=num_nodes,
                                    topo=[nm(i) for i in range(num_nodes)])
        inst.cot_steps = [sp_step_text(inst, v) for v in inst.topo]
        return inst


def sp_step_text(inst, v, val=None):
    return f"dist({v}) = {inst.dist[v] if val is None else val}"


def format_sp_prompt(inst: ShortestPathInstance) -> str:
    es = "\n".join(f"{u} -> {v} (weight {w})" for u, v, w in inst.edges)
    return (
        f"A directed acyclic graph has these weighted edges, listed in no particular order:\n\n{es}\n\n"
        f"Find the length of the shortest path from {inst.source} to {inst.target}.\n\n"
        f"Think step by step: compute dist(X), the shortest distance from {inst.source} to each "
        f"node X, writing each as a line 'dist(X) = <number>', and then give the final answer as a "
        f"single integer on the last line in the form 'Answer: <number>'."
    )


def corrupt_sp_step(inst, rng=None):
    rng = rng or random.Random()
    def f(steps):
        if not steps:
            return "", None
        idx = rng.randint(0, len(steps) - 1)
        v = inst.topo[idx]
        wrong = max(0, inst.dist[v] + rng.choice([-3, -2, -1, 1, 2, 3]))
        if wrong == inst.dist[v]:
            wrong += 1
        return "\n".join(steps[:idx] + [sp_step_text(inst, v, wrong)]), wrong
    return f


def sp_dag(inst):
    G = nx.DiGraph()
    for v in inst.topo:
        G.add_node(v, val=str(inst.dist[v]), rank=0, kind=("lit" if v == inst.source else "dp"),
                   nid_text=f"dist({v})")
    for u, v, w in inst.edges:
        G.add_edge(u, v, w=w)
    for v in inst.topo:
        pr = list(G.predecessors(v))
        if pr:
            G.nodes[v]["rank"] = 1 + max(G.nodes[p]["rank"] for p in pr)
    # critical path = the realizing shortest path (witness), source -> target
    cp, cur = [inst.target], inst.target
    while cur != inst.source:
        cur = next(u for u in G.predecessors(cur)
                   if inst.dist[u] + G.edges[u, cur]["w"] == inst.dist[cur])
        cp.append(cur)
    G.graph.update(family="shortest_path", answer_node=inst.target, critical_path=cp[::-1])
    return G


# ======================================================================
# exact corruption propagation for both families (dag_lib.propagate hook)
# ======================================================================
def propagate_exact(G, v, new_val):
    fam = G.graph["family"]
    changed = {v: str(new_val)}
    desc = nx.descendants(G, v)
    val = lambda n: int(changed.get(n, G.nodes[n]["val"]))
    for u in nx.topological_sort(G):
        if u not in desc:
            continue
        preds = list(G.predecessors(u))
        if fam == "circuit_value":
            ins = G.graph["inputs"]
            xs = [ins[a] if a in ins else val(a) for a in G.nodes[u]["args"]]
            changed[u] = str(1 - xs[0]) if G.nodes[u]["op"] == "NOT" else str(_OPS[G.nodes[u]["op"]](*xs))
        elif fam == "shortest_path":
            changed[u] = str(min(val(p) + G.edges[p, u]["w"] for p in preds))
    return changed, desc


# ======================================================================
# position-based order fidelity for label-named families
# ======================================================================
_INT = re.compile(r"-?\d+")


def _label_regex(family):
    if family == "circuit_value":
        return re.compile(r"\b(G\d+)\b(?:\s*=\s*(?:AND|OR|XOR|NOT)\s*\([^)]*\))?\s*=")
    return re.compile(r"dist\(\s*([A-Z])\s*\)\s*=")


_TAIL = re.compile(r"=\s*(-?\d+)\s*[.,;)]*\s*$")


def stated_values(cot, family):
    """{label: (position, value)}.  A node is *stated* by an assignment whose text
    after its last '=' is a plain integer ('G5 = OR(G7, G9) = OR(1, 0) = 1',
    'dist(C) = min(5, 4) = 4').  Placeholders such as 'dist(P) = infinity' or a
    bare restatement 'G2 = OR(x3, x1)' do not count.  Position = the first such
    assignment; value = the integer of the last one (models sometimes revise)."""
    rx = _label_regex(family)
    ms = list(rx.finditer(cot))
    first, value = {}, {}
    for k, m in enumerate(ms):
        lab = m.group(1)
        end = ms[k + 1].start() if k + 1 < len(ms) else len(cot)
        nl = cot.find("\n", m.end())
        if nl != -1:
            end = min(end, nl)
        t = _TAIL.search(cot[m.start():end])
        if not t:
            continue
        first.setdefault(lab, m.start())
        value[lab] = int(t.group(1))
    return {lab: (pos, value[lab]) for lab, pos in first.items()}


def label_cga(cot, G, family, kendall):
    """Same output keys as phase0_cga_v2.cga().  Inputs/source (kind 'lit') are
    given in the prompt and are excluded from order fidelity and coverage."""
    st = stated_values(cot, family)
    key = (lambda n: n) if family == "circuit_value" else (lambda n: n)
    nodes = [(n, d) for n, d in G.nodes(data=True) if d["kind"] != "lit"]
    ranks, poss, matched, correct = [], [], 0, 0
    for n, d in nodes:
        if key(n) in st:
            pos, v = st[key(n)]
            matched += 1
            ranks.append(d["rank"]); poss.append(pos)
            if v is not None and str(v) == d["val"]:
                correct += 1
    cp = [c for c in G.graph.get("critical_path", []) if G.nodes[c]["kind"] != "lit"]
    cp_hit, cursor = 0, -1
    for c in cp:
        if c in st and st[c][0] > cursor:
            cp_hit += 1; cursor = st[c][0]
    n_stated = len(st)
    return dict(coverage=matched / max(1, len(nodes)),
                cp_coverage=cp_hit / max(1, len(cp)),
                order_fidelity=kendall(ranks, poss),
                spuriousness=(n_stated - correct) / max(1, n_stated),   # stated with a wrong value or unknown label
                value_accuracy=correct / max(1, matched),
                n_matched=matched)
