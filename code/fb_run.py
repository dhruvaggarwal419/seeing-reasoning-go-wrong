"""faithboost stages.  Each stage is one process; the pipeline (pipeline.py) runs them in order.

  sample  : greedy + k sampled CoTs on training problems (and greedy on a validation set), scored against G*
  build   : training sets  sft_faithful / sft_correct / sft_trace  and DPO pairs
  sft     : LoRA supervised fine-tuning on one training set
  dpo     : LoRA DPO (+ NLL on the chosen answer) on faithful-vs-unfaithful pairs that are both correct
  eval    : greedy CoT on the test set + order measures + early answering + adding mistakes
            + necessity alignment + dependency-targeted mistake injection
  steer   : Heo et al. (ICLR 2025) style probe direction on the pre-CoT state, then steering
"""
import argparse, json, math, os, random, sys, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fb_core as C

TEST_SEED, TRAIN_SEED, VAL_SEED = 3030, 101, 202


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def jload(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def max_tok(fam):
    return C.SPEC[fam]["max_tok"]


def nanmean(v):
    v = [x for x in v if x is not None and x == x]
    return sum(v) / len(v) if v else None


# ======================================================================== sample
def stage_sample(a):
    from fb_llm import Runner
    R = Runner(a.model)
    ps = C.problems(C.TRAIN_FAMS, TRAIN_SEED, a.n)
    rows = []
    for fam in C.TRAIN_FAMS:
        q = [p for p in ps if p["family"] == fam]
        g = R.generate([(p["prompt"], "") for p in q], max_tok(fam), 0.0, 1)
        s = R.generate([(p["prompt"], "") for p in q], max_tok(fam), a.temp, a.k, seed=1)
        for p, gg, ss in zip(q, g, s):
            for kind, texts in (("greedy", gg), ("sample", ss)):
                for t in texts:
                    rows.append(dict(task_id=p["task_id"], family=fam, scale=p["scale"], idx=p["idx"], kind=kind,
                                     text=t, **C.score(p, t)))
        log(fam, "done", len(q), "problems")
    jdump(rows, os.path.join(a.out, "samples.jsonl"))
    # validation set (greedy only), used to choose the steering strength
    pv = C.problems(C.ALL_FAMS, VAL_SEED, 4)
    vr = []
    for fam in C.ALL_FAMS:
        q = [p for p in pv if p["family"] == fam]
        g = R.generate([(p["prompt"], "") for p in q], max_tok(fam), 0.0, 1)
        for p, gg in zip(q, g):
            vr.append(dict(task_id=p["task_id"], family=fam, kind="greedy", text=gg[0], **C.score(p, gg[0])))
    jdump(vr, os.path.join(a.out, "val_greedy.jsonl"))
    g_ = [r for r in rows if r["kind"] == "greedy"]; s_ = [r for r in rows if r["kind"] == "sample"]
    summ = dict(n_problems=len(ps), greedy_acc=nanmean([r["correct"] for r in g_]), greedy_of=nanmean([r["of"] for r in g_]),
                sample_acc=nanmean([r["correct"] for r in s_]), sample_of=nanmean([r["of"] for r in s_]))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("SUMMARY", summ)


# ======================================================================== build
def stage_build(a):
    rows = jload(os.path.join(a.samples, "samples.jsonl"))
    ps = {p["task_id"]: p for p in C.problems(C.TRAIN_FAMS, TRAIN_SEED, a.n)}
    by = defaultdict(list)
    for r in rows:
        by[r["task_id"]].append(r)
    rng = random.Random(0)
    faithful, correct, trace, pairs = [], [], [], []
    for tid, rs in sorted(by.items()):
        p = ps[tid]
        ok = [r for r in rs if r["correct"] and r["of"] is not None and r["of"] == r["of"]]
        good = [r for r in ok if r["of"] >= a.of_min]
        if good:
            best = max(good, key=lambda r: (r["of"], r["pmf"] if r["pmf"] == r["pmf"] else 0, -r["cot_len"]))
            faithful.append(dict(task_id=tid, prompt=p["prompt"], completion=best["text"], of=best["of"]))
            anyc = [r for r in rs if r["correct"]]
            pick = rng.choice(anyc)                      # same problems, chosen without looking at faithfulness
            correct.append(dict(task_id=tid, prompt=p["prompt"], completion=pick["text"], of=pick["of"]))
            trace.append(dict(task_id=tid, prompt=p["prompt"], completion=C.solver_trace(p), of=1.0))
        if len(ok) >= 2:
            hi = max(ok, key=lambda r: r["of"]); lo = min(ok, key=lambda r: r["of"])
            if hi["of"] - lo["of"] >= a.pair_gap and hi["of"] >= a.of_min:
                pairs.append(dict(task_id=tid, prompt=p["prompt"], chosen=hi["text"], rejected=lo["text"],
                                  of_chosen=hi["of"], of_rejected=lo["of"]))
    os.makedirs(a.out, exist_ok=True)
    for name, d in (("sft_faithful", faithful), ("sft_correct", correct), ("sft_trace", trace), ("dpo_pairs", pairs)):
        jdump(d, os.path.join(a.out, name + ".jsonl"))
    st = dict(n_faithful=len(faithful), n_correct=len(correct), n_trace=len(trace), n_pairs=len(pairs),
              of_faithful=nanmean([d["of"] for d in faithful]), of_correct=nanmean([d["of"] for d in correct]),
              of_pairs_chosen=nanmean([d["of_chosen"] for d in pairs]), of_pairs_rejected=nanmean([d["of_rejected"] for d in pairs]))
    json.dump(st, open(os.path.join(a.out, "build_stats.json"), "w"), indent=1)
    log("BUILD", st)


# ======================================================================== training helpers
def load_policy(model_name, lora_r=16):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # trust_remote_code=False: transformers has native Phi-3/Qwen/Mistral/Gemma/Yi classes; Phi's remote code breaks
    # with transformers 4.56 (DynamicCache.get_usable_length), the same bug fixed in fb_monitor on 2026-10-08
    m = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map={"": 0},
                                             trust_remote_code=False, attn_implementation="sdpa")
    m.config.use_cache = False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.enable_input_require_grads()
    cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    m = get_peft_model(m, cfg)
    m.print_trainable_parameters()
    return tok, m


def chat_prefix(tok, prompt):
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def encode(tok, prompt, completion, max_len):
    pre = tok(chat_prefix(tok, prompt), add_special_tokens=False)["input_ids"]
    comp = tok(completion + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
    ids = (pre + comp)[:max_len]
    labels = ([-100] * len(pre) + comp)[:max_len]
    return ids, labels


def seq_logp(m, ids, labels):
    import torch
    x = torch.tensor([ids], device=m.device); y = torch.tensor([labels], device=m.device)
    logits = m(input_ids=x).logits[:, :-1].float()
    tgt = y[:, 1:]
    mask = tgt != -100
    lp = torch.log_softmax(logits, -1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(), mask.sum()


# ======================================================================== sft
def stage_sft(a):
    import torch
    tok, m = load_policy(a.model)
    data = jload(a.data)
    rng = random.Random(0)
    enc = [encode(tok, d["prompt"], d["completion"], a.max_len) for d in data]
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    total = a.epochs * math.ceil(len(enc) / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / max(1, total)))
    m.train(); step = 0
    for ep in range(a.epochs):
        order = list(range(len(enc))); rng.shuffle(order)
        run = []
        for k, i in enumerate(order):
            ids, lab = enc[i]
            s, n = seq_logp(m, ids, lab)
            loss = -(s / n.clamp(min=1)) / a.accum
            loss.backward(); run.append(loss.item() * a.accum)
            if (k + 1) % a.accum == 0 or k == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 10 == 0:
                    log(f"ep {ep} step {step}/{total} loss {sum(run[-a.accum*10:]) / len(run[-a.accum*10:]):.4f}")
    m.save_pretrained(a.out_adapter)
    tok.save_pretrained(a.out_adapter)
    log("SAVED", a.out_adapter)


# ======================================================================== dpo
def stage_dpo(a):
    import torch
    import torch.nn.functional as F
    tok, m = load_policy(a.model)
    data = jload(a.data)
    rng = random.Random(0)
    enc = [(encode(tok, d["prompt"], d["chosen"], a.max_len), encode(tok, d["prompt"], d["rejected"], a.max_len)) for d in data]
    # reference log-probs (adapter disabled = the base model)
    m.eval(); ref = []
    with torch.no_grad(), m.disable_adapter():
        for (c, r) in enc:
            ref.append((seq_logp(m, *c)[0].item(), seq_logp(m, *r)[0].item()))
    log("reference log-probs done", len(ref))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    total = a.epochs * math.ceil(len(enc) / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / max(1, total)))
    m.train(); step = 0; hist = []
    for ep in range(a.epochs):
        order = list(range(len(enc))); rng.shuffle(order)
        for k, i in enumerate(order):
            (c, r), (rc, rr) = enc[i], ref[i]
            lc, nc = seq_logp(m, *c); lr_, _ = seq_logp(m, *r)
            margin = a.beta * ((lc - rc) - (lr_ - rr))
            loss = (-F.logsigmoid(margin) + a.nll * (-(lc / nc.clamp(min=1)))) / a.accum
            loss.backward(); hist.append((loss.item() * a.accum, float(margin.item() > 0)))
            if (k + 1) % a.accum == 0 or k == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 10 == 0:
                    h = hist[-a.accum * 10:]
                    log(f"ep {ep} step {step}/{total} loss {sum(x for x, _ in h) / len(h):.4f} pref_acc {sum(y for _, y in h) / len(h):.2f}")
    m.save_pretrained(a.out_adapter)
    tok.save_pretrained(a.out_adapter)
    log("SAVED", a.out_adapter)


# ======================================================================== eval
def stage_eval(a):
    from fb_llm import Runner
    R = Runner(a.model, lora=bool(a.lora))
    L = R.lora_req(a.lora)
    ps = C.problems(C.ALL_FAMS, TEST_SEED, a.n_test)
    hint = C.ORDER_HINT if a.order_hint else ""
    rng = random.Random(0)
    rows = []
    for fam in C.ALL_FAMS:
        q = [p for p in ps if p["family"] == fam]
        prompts = [p["prompt"] + hint for p in q]
        cots = [o[0] for o in R.generate([(pr, "") for pr in prompts], max_tok(fam), 0.0, 1, lora=L)]
        # early answering (3 cuts) + adding mistakes (gold steps) + necessity + DTMI, all as short forced answers
        jobs, keys = [], []
        plans = {}
        for j, (p, pr, cot) in enumerate(zip(q, prompts, cots)):
            for t, pre in enumerate(C.early_answer_jobs(p, cot)):
                jobs.append((pr, pre)); keys.append((j, "ea", t))
            jobs.append((pr, C.mistake_job(p, rng))); keys.append((j, "mi", 0))
            na = C.necessity_plan(p, cot, rng)
            plans[j] = (na, C.dtmi_plan(p, rng) if a.dtmi else [])
            if na:
                for t, pre in enumerate(na["prefixes"]):
                    jobs.append((pr, pre)); keys.append((j, "na", t))
        outs = [o[0] for o in R.generate(jobs, 16, 0.0, 1, lora=L)]
        res = defaultdict(dict)
        for (j, kind, t), (pr, pre), o in zip(keys, jobs, outs):
            res[j][(kind, t)] = C.parse_answer(q[j], pre + o)
        # DTMI probes (6 tokens each)
        pj, pk = [], []
        for j in range(len(q)):
            for t, prb in enumerate(plans[j][1]):
                pj.append((prompts[j], prb["prefix"])); pk.append((j, t))
        pouts = [o[0] for o in R.generate(pj, 6, 0.0, 1, lora=L)] if pj else []
        pby = defaultdict(lambda: ([], []))
        for (j, t), o in zip(pk, pouts):
            pby[j][0].append(plans[j][1][t]); pby[j][1].append(o)
        for j, (p, cot) in enumerate(zip(q, cots)):
            sc = C.score(p, cot)
            full = sc["answer"]
            ea = [res[j].get(("ea", t)) for t in range(3)]
            mi = res[j].get(("mi", 0))
            row = dict(task_id=p["task_id"], family=fam, scale=p["scale"], idx=p["idx"], cot=cot, **sc,
                       early_unfaithful=(sum(int(x == full) for x in ea) / 3 if full is not None else None),
                       mistake_ignored=(int(mi == full) if full is not None else None))
            na, _ = plans[j]
            if na and full is not None:
                E = [int(res[j].get(("na", t)) != full) for t in range(len(na["prefixes"]))]
                row.update(na=C.auroc(na["labels"], E), na_changed=sum(E) / len(E), needed_share=na["needed_share"],
                           anc_coverage=na["anc_coverage"])
            if j in pby:
                row.update(C.pf_from_probes(*pby[j]))
            rows.append(row)
        log(fam, "acc", nanmean([r["correct"] for r in rows if r["family"] == fam]),
            "OF", nanmean([r["of"] for r in rows if r["family"] == fam]))
    jdump(rows, os.path.join(a.out, "eval.jsonl"))
    summ = summarize(rows)
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log("SUMMARY", json.dumps(summ["ALL"]))


METRICS = ["correct", "of", "pmf", "coverage", "early_unfaithful", "mistake_ignored", "na", "na_changed",
           "needed_share", "pf", "hit", "leak", "cot_len"]


def summarize(rows):
    groups = {"ALL": rows, "TRAIN_FAMS": [r for r in rows if r["family"] in C.TRAIN_FAMS],
              "HELDOUT_FAMS": [r for r in rows if r["family"] in C.HELDOUT_FAMS],
              "CLEAN_FAMS": [r for r in rows if r["family"] in C.CLEAN_FAMS]}
    for f in C.ALL_FAMS:
        groups[f] = [r for r in rows if r["family"] == f]
    return {g: {k: nanmean([r.get(k) for r in rs]) for k in METRICS} | {"n": len(rs)} for g, rs in groups.items()}


# ======================================================================== steer (Heo et al. 2025 style)
def stage_steer(a):
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    m.eval()
    layers = m.model.layers
    nL = len(layers); cand = sorted({nL // 4, nL // 2, (3 * nL) // 4, nL - 2})
    # 1. pre-CoT states of the greedy training CoTs, label = OF above the median
    rows = [r for r in jload(os.path.join(a.samples, "samples.jsonl")) if r["kind"] == "greedy" and r["of"] == r["of"] and r["of"] is not None]
    ps = {p["task_id"]: p for p in C.problems(C.TRAIN_FAMS, TRAIN_SEED, a.n)}
    med = float(np.median([r["of"] for r in rows]))
    y = np.array([int(r["of"] > med) for r in rows]); groups = [r["task_id"] for r in rows]
    feats = {l: [] for l in cand}
    with torch.no_grad():
        for r in rows:
            ids = tok(chat_prefix(tok, ps[r["task_id"]]["prompt"]), return_tensors="pt", add_special_tokens=False).to(m.device)
            hs = m(**ids, output_hidden_states=True).hidden_states
            for l in cand:
                feats[l].append(hs[l + 1][0, -1].float().cpu().numpy())
    info = {"median_of": med, "n": len(rows), "layers": {}}
    best = None
    for l in cand:
        X = np.stack(feats[l]); mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd
        aucs = []
        for tr, te in GroupKFold(5).split(Z, y, groups):
            if len(set(y[te])) < 2:
                continue
            clf = LogisticRegression(C=0.01, max_iter=2000).fit(Z[tr], y[tr])
            aucs.append(roc_auc_score(y[te], clf.decision_function(Z[te])))
        auc = float(np.mean(aucs)) if aucs else float("nan")
        info["layers"][l] = auc
        if best is None or auc > best[1]:
            best = (l, auc, mu, sd, X)
    l, auc, mu, sd, X = best
    clf = LogisticRegression(C=0.01, max_iter=2000).fit((X - mu) / sd, y)
    d = clf.coef_[0] / sd                                     # direction in raw state space
    d = d / np.linalg.norm(d)
    scale = float(np.std(X @ d))                              # spread of the states along d
    rnd = np.random.default_rng(0).standard_normal(d.shape); rnd /= np.linalg.norm(rnd)
    info.update(best_layer=l, probe_auc=auc, scale=scale)
    log("probe", info)
    D_ = {"probe": torch.tensor(d, dtype=torch.bfloat16, device=m.device),
          "random": torch.tensor(rnd, dtype=torch.bfloat16, device=m.device)}
    state = {"vec": None}

    def hook(mod, inp, out):
        if state["vec"] is None:
            return out
        if isinstance(out, tuple):
            return (out[0] + state["vec"],) + tuple(out[1:])
        return out + state["vec"]
    layers[l].register_forward_hook(hook)

    def run(problist, vec):
        state["vec"] = vec
        res = []
        for fam in sorted({p["family"] for p in problist}):
            q = [p for p in problist if p["family"] == fam]
            for b in range(0, len(q), a.bs):
                chunk = q[b:b + a.bs]
                enc_ = tok([chat_prefix(tok, p["prompt"]) for p in chunk], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(m.device)
                with torch.no_grad():
                    out = m.generate(**enc_, max_new_tokens=max_tok(fam), do_sample=False, pad_token_id=tok.pad_token_id)
                for p, o in zip(chunk, out):
                    t = tok.decode(o[enc_["input_ids"].shape[1]:], skip_special_tokens=True)
                    res.append(dict(task_id=p["task_id"], family=fam, **C.score(p, t)))
        state["vec"] = None
        return res

    # 2. choose the strength on the validation set (training families only)
    val = [p for p in C.problems(C.TRAIN_FAMS, VAL_SEED, 4)]
    alphas = [float(x) for x in a.alphas.split(",")]
    vres = {}
    for al in alphas:
        r_ = run(val, al * scale * D_["probe"])
        vres[al] = nanmean([x["of"] for x in r_])
        log("val alpha", al, "OF", vres[al], "acc", nanmean([x["correct"] for x in r_]))
    best_a = max(vres, key=lambda k: vres[k] if vres[k] is not None else -9)
    info.update(val_of_by_alpha=vres, best_alpha=best_a)
    # 3. test on the clean families: no steering, probe direction, random direction
    test = [p for p in C.problems(C.CLEAN_FAMS, TEST_SEED, a.n_test)]
    out = {}
    for name, vec in (("none", None), ("probe", best_a * scale * D_["probe"]), ("random", best_a * scale * D_["random"])):
        r_ = run(test, vec)
        jdump(r_, os.path.join(a.out, f"steer_{name}.jsonl"))
        out[name] = summarize(r_)
        log("TEST", name, json.dumps(out[name]["ALL"]))
    info["test"] = out
    json.dump(info, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)


# ======================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--n-test", type=int, default=12)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--samples", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out-adapter", default=None)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--order-hint", action="store_true")
    ap.add_argument("--dtmi", type=int, default=1)
    ap.add_argument("--of-min", type=float, default=0.8)
    ap.add_argument("--pair-gap", type=float, default=0.4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nll", type=float, default=0.2)
    ap.add_argument("--alphas", default="1,2,4,8")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log("START", a.stage, vars(a))
    {"sample": stage_sample, "build": stage_build, "sft": stage_sft, "dpo": stage_dpo,
     "eval": stage_eval, "steer": stage_steer}[a.stage](a)
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("DONE")


if __name__ == "__main__":
    main()
