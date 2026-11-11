"""Datasets for the paper, all saved under data/ on the DGX (synced to the Desktop):

  real      : public maths word-problem sets, saved as JSONL with a common format
              (GSM8K test/train, SVAMP, ASDiv, MATH-500, GSM-Hard - whatever is downloadable)
  graphword : OUR new dataset of natural-language word problems generated from an exact computation graph.
              Each problem has: the story, the question, the exact graph (nodes, edges, values, ranks),
              the set of needed nodes, distractor sentences (facts the answer does not need), and an exact
              ledger trace.  Controlled factors: number of operations, dependency window (depth vs width)
              and number of distractors.
"""
import argparse, gzip, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(HERE)
OUT = os.path.join(P, "data")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ real datasets
def real():
    from datasets import load_dataset
    os.makedirs(os.path.join(OUT, "real"), exist_ok=True)
    specs = [
        ("gsm8k_test", lambda: load_dataset("openai/gsm8k", "main", split="test"), lambda r: (r["question"], r["answer"].split("####")[-1].strip())),
        ("gsm8k_train", lambda: load_dataset("openai/gsm8k", "main", split="train"), lambda r: (r["question"], r["answer"].split("####")[-1].strip())),
        ("svamp", lambda: load_dataset("ChilleD/SVAMP", split="test"), lambda r: (r["Body"] + " " + r["Question"], str(r["Answer"]))),
        ("asdiv", lambda: load_dataset("EleutherAI/asdiv", split="validation"), lambda r: (r["body"] + " " + r["question"], r["answer"].split(" ")[0])),
        ("math500", lambda: load_dataset("HuggingFaceH4/MATH-500", split="test"), lambda r: (r["problem"], r["answer"])),
        ("gsm_hard", lambda: load_dataset("reasoning-machines/gsm-hard", split="train"), lambda r: (r["input"], str(r["target"]))),
    ]
    card = {}
    for name, load, conv in specs:
        try:
            ds = load(); n = 0
            with open(os.path.join(OUT, "real", f"{name}.jsonl"), "w") as f:
                for i, r in enumerate(ds):
                    q, a = conv(r)
                    f.write(json.dumps(dict(id=i, question=q, answer=a, source=name)) + "\n"); n += 1
            card[name] = n; log("saved", name, n)
        except Exception as e:
            card[name] = f"failed: {e}"; log("failed", name, e)
    json.dump(card, open(os.path.join(OUT, "real", "CARD.json"), "w"), indent=1)


# ------------------------------------------------------------------ graphword
NAMES = ["Asha", "Ravi", "Meera", "Arjun", "Sara", "Kabir", "Lina", "Omar", "Priya", "Tom", "Nina", "Vikram", "Zara", "Dev", "Ana", "Ishaan"]
ITEMS = [("apples", "basket"), ("books", "shelf"), ("pens", "box"), ("marbles", "jar"), ("stamps", "album"), ("coins", "purse"),
         ("cookies", "tin"), ("stickers", "folder"), ("shells", "bucket"), ("cards", "deck")]
ADJ = ["red", "blue", "green", "yellow", "small", "large", "old", "new", "wooden", "metal", "round", "square", "striped", "silver",
       "golden", "brown", "white", "black", "tall", "short"]


def make_problem(rng, n_ops, window, n_distract):
    item, cont = rng.choice(ITEMS)
    owner = rng.choice(NAMES)
    adjs = rng.sample(ADJ, n_ops + n_distract + 4)
    label = lambda i: f"the {adjs[i]} {cont}"
    nodes = []          # dict(id, label, value, expr, parents, text)
    n_leaves = rng.randint(2, 3)
    for i in range(n_leaves):
        v = rng.randint(3, 40)
        nodes.append(dict(id=i, label=label(i), value=v, expr=str(v), parents=[], text=f"{label(i).capitalize()} has {v} {item}."))
    total = n_ops + n_distract
    for i in range(n_leaves, n_leaves + total):
        lo = 0 if window is None else max(0, i - window)
        pool = list(range(lo, i))
        for _ in range(50):
            op = rng.choice(["add", "sub", "mul", "div", "addc", "subc"])
            a = rng.choice(pool); A = nodes[a]
            if op in ("add", "sub"):
                if len(pool) < 2:
                    continue
                b = rng.choice([x for x in pool if x != a]); B = nodes[b]
                if op == "add":
                    v, expr, par = A["value"] + B["value"], f"[{a+1}] + [{b+1}]", [a, b]
                    txt = f"{label(i).capitalize()} has as many {item} as {A['label']} and {B['label']} together."
                else:
                    if A["value"] <= B["value"]:
                        continue
                    v, expr, par = A["value"] - B["value"], f"[{a+1}] - [{b+1}]", [a, b]
                    txt = f"{label(i).capitalize()} has as many {item} as {A['label']} has more than {B['label']}."
            elif op == "mul":
                k = rng.randint(2, 4)
                if A["value"] * k > 5000:
                    continue
                v, expr, par = A["value"] * k, f"[{a+1}] * {k}", [a]
                txt = f"{label(i).capitalize()} has {k} times as many {item} as {A['label']}."
            elif op == "div":
                k = rng.choice([2, 3, 4])
                if A["value"] % k:
                    continue
                v, expr, par = A["value"] // k, f"[{a+1}] / {k}", [a]
                txt = f"{label(i).capitalize()} has {['', '', 'half', 'a third', 'a quarter'][k]} as many {item} as {A['label']}."
            elif op == "addc":
                k = rng.randint(2, 15)
                v, expr, par = A["value"] + k, f"[{a+1}] + {k}", [a]
                txt = f"{label(i).capitalize()} has {k} more {item} than {A['label']}."
            else:
                k = rng.randint(1, 9)
                if A["value"] <= k:
                    continue
                v, expr, par = A["value"] - k, f"[{a+1}] - {k}", [a]
                txt = f"{label(i).capitalize()} has {k} fewer {item} than {A['label']}."
            nodes.append(dict(id=i, label=label(i), value=v, expr=expr, parents=par, text=txt))
            break
        else:
            return None
    # answer = the last non-distractor op; distractors are the last n_distract nodes, made independent of the answer
    ans_id = n_leaves + n_ops - 1
    need, stack = set(), [ans_id]
    while stack:
        x = stack.pop()
        if x in need:
            continue
        need.add(x); stack.extend(nodes[x]["parents"])
    if len(need) < max(3, (n_ops + n_leaves) // 2):
        return None
    rank = {}
    for nd in nodes:
        rank[nd["id"]] = 0 if not nd["parents"] else 1 + max(rank[p] for p in nd["parents"])
    order = list(range(len(nodes)))
    shown = order[:]; rng.shuffle(shown)
    shown = [x for x in shown if nodes[x]["parents"] == []] + [x for x in order if nodes[x]["parents"]]   # leaves first, then rules
    story = f"{owner} keeps {item} in several {cont}s. " + " ".join(nodes[x]["text"] for x in shown)
    question = f"How many {item} does {nodes[ans_id]['label']} have?"
    ren = {x: j + 1 for j, x in enumerate([x for x in order if x in need])}     # consecutive ledger numbers
    import re as _re
    rexpr = lambda e: _re.sub(r"\[(\d+)\]", lambda mm: f"[{ren[int(mm.group(1)) - 1]}]", e)
    trace = "\n".join(f"[{ren[x]}] {item} in {nodes[x]['label']}: {rexpr(nodes[x]['expr'])} = {nodes[x]['value']}" for x in order if x in need)
    import networkx as nx
    G = nx.DiGraph(); [G.add_node(x) for x in order]; [G.add_edge(p, x) for x in order for p in nodes[x]["parents"]]
    depth = max(rank[x] for x in need) + 1
    width = max(sum(1 for x in need if rank[x] == r) for r in range(depth))
    return dict(question=story + " " + question, answer=nodes[ans_id]["value"], answer_node=ans_id,
                nodes=[dict(id=n["id"], label=n["label"], value=n["value"], expr=n["expr"], parents=n["parents"], rank=rank[n["id"]],
                            needed=n["id"] in need, distractor=n["id"] not in need) for n in nodes],
                edges=[[u, v] for u, v in G.edges()], trace=trace + f"\nAnswer: {nodes[ans_id]['value']}",
                n_ops=n_ops, window=window, n_distract=n_distract, depth=depth, width=width, n_needed=len(need))


def graphword(n_per_cell, split, seed):
    rng = random.Random(seed)
    os.makedirs(os.path.join(OUT, "graphword"), exist_ok=True)
    path = os.path.join(OUT, "graphword", f"graphword_{split}.jsonl.gz")
    n = 0
    with gzip.open(path, "wt") as f:
        for n_ops in (3, 5, 7, 9):
            for window in (1, 2, None):
                for nd in (0, 2, 4):
                    k = 0
                    while k < n_per_cell:
                        pr = make_problem(rng, n_ops, window, nd)
                        if pr is None:
                            continue
                        pr.update(id=f"gw_{split}_{n_ops}_{window}_{nd}_{k}", split=split)
                        f.write(json.dumps(pr) + "\n"); k += 1; n += 1
    log("graphword", split, n, path)
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    a = ap.parse_args()
    if a.task == "real":
        real()
    elif a.task == "graphword":
        card = {"test": graphword(50, "test", 1), "train": graphword(1000, "train", 2)}
        rng = random.Random(9)
        ex = make_problem(rng, 5, 2, 2)
        card["example"] = ex
        json.dump(card, open(os.path.join(OUT, "graphword", "CARD.json"), "w"), indent=1)
