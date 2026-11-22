#!/usr/bin/env python3
"""Evaluate concepto -> clave SAT systems on the held-out test set.

Modes (pick with --mode):
  model      : an mlx-lm model (+ optional LoRA adapter). Greedy, batched.  <- the fine-tuned student
               use --adapter-path none to score the BASE model zero-shot (the honest baseline)
  retrieval  : embeddings over the official descriptions + palabras similares (sentence-transformers)
  rerank     : retrieval top-k candidates -> a local teacher picks one (OpenAI-compatible endpoint)
  score      : score an existing predictions JSONL ({concepto, gold, pred})

Metrics: exact (8 digits), class (6), family (4), segment (2), top-5 (retrieval), invalid-format rate.
Every run appends a row to results/RESULTS.md and saves predictions to results/preds_<run>.jsonl.

Examples
  python scripts/eval.py --mode model --model Qwen/Qwen3-8B --adapter-path none --run base-zeroshot
  python scripts/eval.py --mode model --model Qwen/Qwen3-8B --adapter-path adapters/smoke --run smoke
  python scripts/eval.py --mode retrieval --run e5-base
  python scripts/eval.py --mode rerank --teacher-model openai/gpt-oss-120b --run rerank-120b
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import (
    SYSTEM_PROMPT,
    hierarchy_match,
    parse_clave,
    read_jsonl,
    user_prompt,
    write_jsonl,
)


# --------------------------------------------------------------------------- data
def load_test(path: Path, limit: int = 0) -> list[dict]:
    rows = []
    for ex in read_jsonl(path):
        msgs = ex["messages"]
        concepto = msgs[1]["content"].removeprefix("Concepto: ")
        gold = parse_clave(msgs[2]["content"])
        rows.append({"concepto": concepto, "gold": gold, "gold_text": msgs[2]["content"]})
    return rows[:limit] if limit else rows


def score(rows: list[dict]) -> dict:
    n = len(rows)
    agg = {"exact": 0, "class": 0, "family": 0, "segment": 0, "invalid": 0, "top5": 0, "has_top5": 0}
    for r in rows:
        h = hierarchy_match(r.get("pred"), r["gold"])
        for k in ("exact", "class", "family", "segment"):
            agg[k] += h[k]
        agg["invalid"] += r.get("pred") is None
        if "top5" in r:
            agg["has_top5"] += 1
            agg["top5"] += r["gold"] in r["top5"]
    out = {k: round(100 * agg[k] / n, 2) for k in ("exact", "class", "family", "segment", "invalid")}
    out["top5"] = round(100 * agg["top5"] / agg["has_top5"], 2) if agg["has_top5"] else None
    out["n"] = n
    return out


def report(run: str, mode: str, metrics: dict, rows: list[dict], extra: str = ""):
    res = Path("results")
    res.mkdir(exist_ok=True)
    write_jsonl(res / f"preds_{run}.jsonl", rows)
    md = res / "RESULTS.md"
    if not md.exists():
        md.write_text("| run | mode | n | exact | class(6) | family(4) | segment(2) | top-5 | invalid % | notes |\n"
                      "|---|---|---|---|---|---|---|---|---|---|\n", encoding="utf-8")
    top5 = f"{metrics['top5']}" if metrics["top5"] is not None else "—"
    with open(md, "a", encoding="utf-8") as f:
        f.write(f"| {run} | {mode} | {metrics['n']} | **{metrics['exact']}** | {metrics['class']} | "
                f"{metrics['family']} | {metrics['segment']} | {top5} | {metrics['invalid']} | {extra} |\n")
    print(json.dumps(metrics, indent=2))
    print(f"[eval] predictions -> {res / f'preds_{run}.jsonl'} ; table -> {md}")


# --------------------------------------------------------------------------- mode: model
def run_model(args, rows):
    import mlx.core as mx  # noqa: F401
    from mlx_lm import load
    from mlx_lm.generate import batch_generate

    adapter = None if (not args.adapter_path or args.adapter_path.lower() == "none") else args.adapter_path
    print(f"[model] loading {args.model} adapter={adapter}")
    model, tokenizer = load(args.model, adapter_path=adapter)

    def encode(concepto: str) -> list[int]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(concepto)}]
        try:
            return tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False,
                                                 enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)

    prompts = [encode(r["concepto"]) for r in rows]
    t0 = time.time()
    outs = []
    bs = args.batch_size
    for i in range(0, len(prompts), bs * 4):
        chunk = prompts[i:i + bs * 4]
        resp = batch_generate(model, tokenizer, chunk, max_tokens=args.max_tokens,
                              completion_batch_size=bs, prefill_batch_size=min(bs, 8))
        outs.extend(resp.texts)
        print(f"[model] {min(i + len(chunk), len(prompts))}/{len(prompts)}  {time.time() - t0:.0f}s", end="\r")
    print()
    for r, text in zip(rows, outs):
        r["raw"] = text.strip()
        r["pred"] = parse_clave(text)
    return f"{args.model} / {adapter or 'no adapter'}; {len(rows) / (time.time() - t0):.1f} ex/s"


# --------------------------------------------------------------------------- mode: retrieval
def build_index(args):
    """Embed official descriptions + palabras similares; return (model, matrix, labels)."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    claves = json.loads(Path(args.claves).read_text(encoding="utf-8"))
    docs, labels = [], []
    for c in claves:
        docs.append(c["texto"]); labels.append(c["id"])
        for s in c["similares"]:
            docs.append(s); labels.append(c["id"])
    st = SentenceTransformer(args.embed_model)
    prefix_d, prefix_q = ("passage: ", "query: ") if "e5" in args.embed_model.lower() else ("", "")
    print(f"[retrieval] embedding {len(docs):,} index entries with {args.embed_model}")
    mat = st.encode([prefix_d + d for d in docs], batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    return st, np.asarray(mat), labels, prefix_q


def retrieve(st, mat, labels, prefix_q, conceptos: list[str], k: int = 10) -> list[list[str]]:
    import numpy as np
    q = st.encode([prefix_q + c for c in conceptos], batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    sims = np.asarray(q) @ mat.T
    out = []
    for row in sims:
        order = np.argsort(-row)
        seen, ranked = set(), []
        for j in order:
            lab = labels[j]
            if lab not in seen:
                seen.add(lab); ranked.append(lab)
            if len(ranked) >= k:
                break
        out.append(ranked)
    return out


def run_retrieval(args, rows):
    st, mat, labels, prefix_q = build_index(args)
    ranked = retrieve(st, mat, labels, prefix_q, [r["concepto"] for r in rows], k=10)
    for r, cands in zip(rows, ranked):
        r["pred"] = cands[0]
        r["top5"] = cands[:5]
    return f"{args.embed_model}, index = texto + similares"


# --------------------------------------------------------------------------- mode: rerank (teacher)
def run_rerank(args, rows):
    from openai import OpenAI

    claves = {c["id"]: c for c in json.loads(Path(args.claves).read_text(encoding="utf-8"))}
    st, mat, labels, prefix_q = build_index(args)
    ranked = retrieve(st, mat, labels, prefix_q, [r["concepto"] for r in rows], k=args.rerank_k)
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    t0 = time.time()
    for i, (r, cands) in enumerate(zip(rows, ranked), 1):
        options = "\n".join(f"- {c} | {claves[c]['texto']}" for c in cands if c in claves)
        prompt = (f"Concepto de factura: \"{r['concepto']}\"\n\nElige la clave SAT correcta entre estas opciones:\n"
                  f"{options}\n\nResponde SOLO con la clave de 8 dígitos.")
        try:
            resp = client.chat.completions.create(model=args.teacher_model, temperature=0, max_tokens=400,
                                                  messages=[{"role": "user", "content": prompt}])
            r["raw"] = (resp.choices[0].message.content or "").strip()
            r["pred"] = parse_clave(r["raw"])
        except Exception as e:  # noqa: BLE001
            r["raw"] = f"ERROR {e!s:.100}"; r["pred"] = None
        r["top5"] = cands[:5]
        if i % 20 == 0:
            print(f"[rerank] {i}/{len(rows)}  {time.time() - t0:.0f}s", end="\r")
    print()
    return f"retrieval top-{args.rerank_k} ({args.embed_model}) -> {args.teacher_model}"


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["model", "retrieval", "rerank", "score"], required=True)
    ap.add_argument("--run", required=True, help="name for this run (used in results/)")
    ap.add_argument("--test", default="data/dataset/test.jsonl")
    ap.add_argument("--claves", default="data/dataset/claves.json")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N test rows")
    # model
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter-path", default="adapters/smoke", help="LoRA adapter dir, or 'none' for the base model")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=40)
    # retrieval / rerank
    ap.add_argument("--embed-model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--rerank-k", type=int, default=10)
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--api-key", default="lm-studio")
    ap.add_argument("--teacher-model", default="openai/gpt-oss-120b")
    # score
    ap.add_argument("--predictions", default=None, help="JSONL with {concepto, gold, pred[, top5]} for --mode score")
    args = ap.parse_args()

    if args.mode == "score":
        rows = read_jsonl(Path(args.predictions))
        extra = f"scored from {args.predictions}"
    else:
        rows = load_test(Path(args.test), args.limit)
        print(f"[eval] {len(rows):,} test examples from {args.test}")
        extra = {"model": run_model, "retrieval": run_retrieval, "rerank": run_rerank}[args.mode](args, rows)

    metrics = score(rows)
    report(args.run, args.mode, metrics, rows, extra)


if __name__ == "__main__":
    main()
