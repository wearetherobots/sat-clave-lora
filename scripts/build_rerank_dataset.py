#!/usr/bin/env python3
"""Dataset para la versión que ELIGE entre candidatos en lugar de memorizar claves.

Parte de un dataset ya construido (train/valid/test.jsonl + claves.json) y a cada
ejemplo le agrega las k claves candidatas que propone la búsqueda por embeddings
sobre las descripciones oficiales (el mismo índice que `eval.py --mode retrieval`).

Decisiones:
- El objetivo es SIEMPRE la clave correcta, esté o no entre las candidatas. Así el
  modelo usa las candidatas cuando ayudan y lo que memorizó cuando no.
- Las candidatas se barajan por ejemplo. Si se dejaran en el orden de la búsqueda,
  el modelo podría aprender "elige la primera" sin leer nada.
- El índice NO incluye ejemplos de entrenamiento: medimos que eso empeora la
  búsqueda (de 54.37 a 32.43), y además filtraría el test.

Uso:
  python scripts/build_rerank_dataset.py --src data/dataset_smoke_v3 --out data/dataset_rerank_v3
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
import numpy as np
from sentence_transformers import SentenceTransformer

from common import assistant_target, parse_clave, read_jsonl, write_jsonl

SYSTEM_RERANK = (
    "Eres un clasificador de conceptos de CFDI 4.0. Recibes el concepto de una factura y una "
    "lista de claves candidatas del catálogo c_ClaveProdServ del SAT, propuestas por un buscador. "
    "La clave correcta suele estar entre las candidatas, pero no siempre: si ninguna corresponde "
    "al concepto, responde con la clave correcta que conozcas. Responde únicamente en el formato:\n"
    "CLAVE | DESCRIPCIÓN"
)


def user_rerank(concepto: str, candidatas: list[str], textos: dict[str, str]) -> str:
    lineas = "\n".join(f"- {c} | {textos[c]}" for c in candidatas)
    return f"Concepto: {concepto}\n\nCandidatas:\n{lineas}"


class Buscador:
    """Índice de descripciones oficiales + palabras similares, como en eval.py."""

    def __init__(self, claves: list[dict], modelo: str):
        self.st = SentenceTransformer(modelo)
        self.e5 = "e5" in modelo.lower()
        docs, self.labels = [], []
        for c in claves:
            docs.append(c["texto"]); self.labels.append(c["id"])
            for s in c["similares"]:
                docs.append(s); self.labels.append(c["id"])
        self.mat = self._enc(docs, "passage: ")

    def _enc(self, textos: list[str], prefijo: str) -> np.ndarray:
        pre = prefijo if self.e5 else ""
        return np.asarray(
            self.st.encode([pre + t for t in textos], batch_size=128, normalize_embeddings=True),
            dtype="float64",
        )

    def top(self, conceptos: list[str], k: int) -> list[list[str]]:
        sims = np.einsum("ik,jk->ij", self._enc(conceptos, "query: "), self.mat)
        salida = []
        for fila in sims:
            vistos, orden = set(), []
            for j in np.argsort(-fila):
                lab = self.labels[j]
                if lab not in vistos:
                    vistos.add(lab); orden.append(lab)
                if len(orden) >= k:
                    break
            salida.append(orden)
        return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/dataset_smoke_v3")
    ap.add_argument("--out", default="data/dataset_rerank_v3")
    ap.add_argument("--k", type=int, default=5, help="candidatas por ejemplo")
    ap.add_argument("--embed-model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    claves = json.loads((src / "claves.json").read_text(encoding="utf-8"))
    textos = {c["id"]: c["texto"] for c in claves}
    buscador = Buscador(claves, args.embed_model)
    print(f"[indice] {len(buscador.labels):,} entradas para {len(claves):,} claves")

    stats = {"src": str(src), "k": args.k, "embed_model": args.embed_model}
    for split in ("train", "valid", "test"):
        filas = read_jsonl(src / f"{split}.jsonl")
        conceptos = [f["messages"][1]["content"].replace("Concepto: ", "", 1) for f in filas]
        golds = [parse_clave(f["messages"][2]["content"]) for f in filas]
        ranking = buscador.top(conceptos, args.k)
        rng = random.Random(f"{args.seed}-{split}")
        ejemplos, en_lista, primero = [], 0, 0
        for concepto, gold, cands in zip(conceptos, golds, ranking):
            en_lista += gold in cands
            primero += cands[0] == gold
            barajadas = cands[:]
            rng.shuffle(barajadas)
            ejemplos.append({"messages": [
                {"role": "system", "content": SYSTEM_RERANK},
                {"role": "user", "content": user_rerank(concepto, barajadas, textos)},
                {"role": "assistant", "content": assistant_target(gold, textos[gold])},
            ]})
        n = write_jsonl(out / f"{split}.jsonl", ejemplos)
        stats[split] = {
            "n": n,
            "correcta_entre_candidatas_pct": round(100 * en_lista / n, 2),
            "busqueda_top1_pct": round(100 * primero / n, 2),
        }
        print(f"[{split}] {n:,} ejemplos | correcta entre las {args.k}: {stats[split]['correcta_entre_candidatas_pct']}% "
              f"| top-1 de la búsqueda: {stats[split]['busqueda_top1_pct']}%")
    shutil.copy(src / "claves.json", out / "claves.json")
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[listo] {out}/")


if __name__ == "__main__":
    main()
