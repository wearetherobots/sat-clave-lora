#!/usr/bin/env python3
"""Generate realistic concepto variants per clave with a LOCAL teacher model.

Talks to any OpenAI-compatible endpoint (LM Studio: http://localhost:1234/v1,
llama-server: http://localhost:8080/v1, mlx_lm.server: http://localhost:8080/v1).
Nothing leaves the machine.

Resumable: results are appended to --out as they arrive; re-running skips claves
already done. Kill it, resume it, no drama (lesson of iteration 900).

Usage
  python scripts/augment_teacher.py --claves data/dataset/claves.json \
      --base-url http://localhost:1234/v1 --model openai/gpt-oss-120b --per-clave 8 --concurrency 2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

from common import read_jsonl

PROMPT = """Eres un contador mexicano. Te doy la descripción oficial de un servicio del catálogo del SAT.
Escribe {n} conceptos de factura distintos con los que un negocio real facturaría ESE servicio.

Reglas:
- Cada concepto debe nombrar con claridad el servicio concreto: quien lo lea debe poder adivinar la descripción oficial.
- Usa sinónimos naturales o formas coloquiales en lugar de repetir las palabras de la descripción oficial.
- Varía el formato: unos en MAYÚSCULAS y otros en minúsculas; algunos con periodo, número de contrato u orden de compra;
  algunos con un cliente o proyecto inventado.
- Abrevia solo palabras que de verdad pertenezcan al concepto. No agregues "mantenimiento", "administración",
  "honorarios" ni "consultoría" si el servicio no trata de eso.
- Nunca escribas instrucciones, comentarios, ni números de clave dentro del concepto.
- Entre 3 y 12 palabras cada uno.
- Responde SOLO con JSON válido: {{"conceptos": ["...", "..."]}}

Descripción oficial: {texto}
Palabras similares: {similares}
"""


def extract_json(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


async def one(client, sem, model, clave: dict, n: int, temperature: float, max_retries: int = 3) -> dict:
    prompt = PROMPT.format(n=n, clave=clave["id"], texto=clave["texto"],
                           similares=", ".join(clave["similares"]) or "(ninguna)")
    async with sem:
        for attempt in range(max_retries):
            try:
                kwargs = dict(model=model, temperature=temperature, max_tokens=900, extra_body={"reasoning_effort": "none"},
                              messages=[{"role": "user", "content": prompt}])
                try:
                    resp = await client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
                except Exception:  # server without response_format support
                    resp = await client.chat.completions.create(**kwargs)
                data = extract_json(resp.choices[0].message.content or "")
                items = data.get("conceptos") if isinstance(data, dict) else None
                if isinstance(items, list):
                    clean = [str(x).strip() for x in items if isinstance(x, (str, int, float)) and str(x).strip()]
                    clean = [x for x in clean if 2 <= len(x.split()) <= 20]
                    if clean:
                        return {"clave": clave["id"], "variants": clean[: n + 2]}
            except Exception as e:  # noqa: BLE001
                wait = 2 * (attempt + 1)
                print(f"[teacher] {clave['id']} attempt {attempt + 1} failed: {e!s:.120} — retry in {wait}s")
                await asyncio.sleep(wait)
    return {"clave": clave["id"], "variants": [], "error": "no_valid_json"}


async def main_async(args):
    from openai import AsyncOpenAI  # pip install openai

    universe = json.loads(Path(args.claves).read_text(encoding="utf-8"))
    out = Path(args.out)
    done = {r["clave"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [c for c in universe if c["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[teacher] universe={len(universe):,} done={len(done):,} todo={len(todo):,} model={args.model}")
    if not todo:
        return

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key)
    sem = asyncio.Semaphore(args.concurrency)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_ok = n_fail = 0
    with open(out, "a", encoding="utf-8") as f:
        tasks = [asyncio.create_task(one(client, sem, args.model, c, args.per_clave, args.temperature)) for c in todo]
        for i, fut in enumerate(asyncio.as_completed(tasks), 1):
            row = await fut
            if row["variants"]:
                n_ok += 1
            else:
                n_fail += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(tasks):
                rate = i / (time.time() - t0)
                eta = (len(tasks) - i) / rate / 60 if rate else 0
                print(f"[teacher] {i}/{len(tasks)}  ok={n_ok} fail={n_fail}  {rate:.2f} claves/s  ETA {eta:.0f} min")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--claves", default="data/dataset/claves.json")
    ap.add_argument("--out", default="data/teacher_variants.jsonl")
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--api-key", default="lm-studio")
    ap.add_argument("--model", required=True, help="model id as the server names it, e.g. openai/gpt-oss-120b")
    ap.add_argument("--per-clave", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=0, help="only process the first N pending claves (smoke test)")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
