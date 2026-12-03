#!/usr/bin/env python3
"""Evalúa el modelo que elige entre candidatas, sobre un dataset de build_rerank_dataset.py.

A diferencia de `eval.py --mode model`, usa el prompt tal como viene en el archivo de
test (con su lista de candidatas), no lo reconstruye.

Reporta, además del acierto exacto, cuánto acierta cuando la clave correcta SÍ estaba
entre las candidatas y cuánto cuando NO: la segunda cifra dice si el modelo sabe
salirse de la lista.

Uso:
  python scripts/eval_rerank.py --run rerank --adapter-path adapters/rerank
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, "scripts")
import eval as ev  # score() y report() del evaluador original
from common import parse_clave, read_jsonl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--test", default="data/dataset_rerank_v3/test.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter-path", default="adapters/rerank", help="carpeta del adaptador, o 'none'")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from mlx_lm import load
    from mlx_lm.generate import batch_generate

    ejemplos = read_jsonl(Path(args.test))
    if args.limit:
        ejemplos = ejemplos[: args.limit]
    adapter = None if args.adapter_path.lower() == "none" else args.adapter_path
    print(f"[rerank] {len(ejemplos)} ejemplos | modelo {args.model} | adaptador {adapter}")
    model, tok = load(args.model, adapter_path=adapter)

    def encode(msgs):
        try:
            return tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=False, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=False)

    rows, prompts = [], []
    for ex in ejemplos:
        msgs = ex["messages"]
        user = msgs[1]["content"]
        rows.append({
            "concepto": user.split("\n", 1)[0].replace("Concepto: ", "", 1),
            "gold": parse_clave(msgs[-1]["content"]),
            "top5": re.findall(r"^- (\d{8}) \|", user, flags=re.M),  # las candidatas mostradas
        })
        prompts.append(encode(msgs[:-1]))

    t0, outs, bs = time.time(), [], args.batch_size
    for i in range(0, len(prompts), bs * 4):
        chunk = prompts[i:i + bs * 4]
        resp = batch_generate(model, tok, chunk, max_tokens=args.max_tokens,
                              completion_batch_size=bs, prefill_batch_size=min(bs, 8))
        outs.extend(resp.texts)
        print(f"[rerank] {min(i + len(chunk), len(prompts))}/{len(prompts)}  {time.time() - t0:.0f}s", end="\r")
    print()
    for r, text in zip(rows, outs):
        r["raw"] = text.strip()
        r["pred"] = parse_clave(text)

    dentro = [r for r in rows if r["gold"] in r["top5"]]
    fuera = [r for r in rows if r["gold"] not in r["top5"]]
    pct = lambda xs: round(100 * sum(r["pred"] == r["gold"] for r in xs) / len(xs), 2) if xs else None
    eligio_de_lista = round(100 * sum(r["pred"] in r["top5"] for r in rows) / len(rows), 2)
    print(f"correcta ENTRE las candidatas: {len(dentro)} casos, acierto {pct(dentro)}%")
    print(f"correcta FUERA de las candidatas: {len(fuera)} casos, acierto {pct(fuera)}%")
    print(f"respondió con una clave de la lista: {eligio_de_lista}%")

    extra = (f"{args.model} / {adapter or 'no adapter'}; con candidatas: dentro {pct(dentro)} (n={len(dentro)}), "
             f"fuera {pct(fuera)} (n={len(fuera)}); {len(rows) / (time.time() - t0):.1f} ex/s")
    ev.report(args.run, "rerank-model", ev.score(rows), rows, extra)


if __name__ == "__main__":
    main()
