#!/usr/bin/env python3
"""Ronda 3: el emisor como entrada. Diseño en RONDA3.md.

Lee data/real/facturas_v2.jsonl (privado, fuera del repo), parte por fecha y mide:
  S0  clase más frecuente del emisor en su historial
  S1  vecino más cercano (embeddings) dentro del historial del emisor
  S4  búsqueda por texto con el nombre del emisor agregado a la consulta (arranque en frío)
y prepara el test de S2 (el adaptador que elige, con candidatas tomadas del historial).

  python scripts/ronda3.py preparar --corte 2025-10-01
  python scripts/eval_rerank.py --run real-r3-s2 --adapter-path adapters/rerank --test data/real/r3/s2_test.jsonl
  python scripts/ronda3.py reportar
"""
from __future__ import annotations
import argparse, collections, json, random, re, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import numpy as np
from common import assistant_target, read_jsonl, write_jsonl

REAL = Path("data/real"); R3 = REAL / "r3"
def huella(s): return re.sub(r"[\d\W_]+", " ", s.lower()).strip()
def norm(s): return re.sub(r"\s+", " ", s).strip()[:300]

def preparar(args):
    from build_rerank_dataset import SYSTEM_RERANK, Buscador, user_rerank
    claves = json.loads(Path("data/dataset_smoke_v3/claves.json").read_text(encoding="utf-8"))
    textos = {c["id"]: c["texto"] for c in claves}
    filas = [json.loads(l) for l in open(REAL / "facturas_v2.jsonl", encoding="utf-8")]
    n_total = len(filas)
    filas = [f for f in filas if f["tipo"] in ("I", "E") and f["clave"] != "01010101" and f["fecha"]]
    for f in filas: f["clase"] = f["clave"][:6] + "00"; f["concepto"] = norm(f["concepto"])
    n_ie = len(filas)
    filas = [f for f in filas if f["clase"] in textos and len(huella(f["concepto"])) >= 6]
    hist = [f for f in filas if f["fecha"] < args.corte]
    post = [f for f in filas if f["fecha"] >= args.corte]
    H = collections.defaultdict(list)
    for f in hist: H[f["emisor_rfc"]].append(f)
    global_moda = collections.Counter(f["clase"] for f in hist).most_common(1)[0][0]
    vistos, test = set(), []
    for f in post:
        k = (f["emisor_rfc"], huella(f["concepto"]), f["clase"])
        if k in vistos: continue
        vistos.add(k); test.append(f)
    b = Buscador(claves, args.embed_model)
    q = b._enc([f["concepto"] for f in test], "query: ")
    top_txt = b.top([f["concepto"] for f in test], 5)
    top_s4 = b.top([f"{f['concepto']}. Emisor: {f['emisor']}" for f in test], 5)
    rng = random.Random(3407); s2, meta = [], []
    for i, f in enumerate(test):
        h = H.get(f["emisor_rfc"], [])
        frec = [c for c, _ in collections.Counter(x["clase"] for x in h).most_common()]
        estrato = "C" if not h else ("A" if f["clase"] in frec else "B")
        s0 = frec[0] if frec else global_moda
        if h:
            uniq = {}
            for x in h: uniq.setdefault(x["concepto"], x["clase"])
            m = b._enc(list(uniq), "query: ")
            s1 = list(uniq.values())[int(np.argmax(np.einsum("jk,k->j", m, q[i])))]
        else:
            s1 = top_txt[i][0]
        cands = frec[:5] + [c for c in top_txt[i] if c not in frec[:5]]
        cands = cands[:5]; bar = cands[:]; rng.shuffle(bar)
        s2.append({"messages": [{"role": "system", "content": SYSTEM_RERANK},
                                {"role": "user", "content": user_rerank(f["concepto"], bar, textos)},
                                {"role": "assistant", "content": assistant_target(f["clase"], textos[f["clase"]])}]})
        meta.append({"gold": f["clase"], "estrato": estrato, "emitida": f["emisor_rfc"] == args.rfc_propio,
                     "dup": huella(f["concepto"]) in {huella(x["concepto"]) for x in h},
                     "s0": s0, "s1": s1, "s4": top_s4[i][0], "txt": top_txt[i][0],
                     "en_hist": f["clase"] in frec, "en_cands": f["clase"] in cands, "en_txt5": f["clase"] in top_txt[i],
                     "emisor_rfc": f["emisor_rfc"], "n_hist": len(h)})
    R3.mkdir(parents=True, exist_ok=True)
    write_jsonl(R3 / "s2_test.jsonl", s2); write_jsonl(R3 / "meta.jsonl", meta)
    write_jsonl(R3 / "test_privado.jsonl", [{"concepto": f["concepto"], "emisor": f["emisor"], "regimen": f["regimen"], "gold": m["gold"],
                                             "estrato": m["estrato"], "emitida": m["emitida"]} for f, m in zip(test, meta)])
    info = {"corte": args.corte, "conceptos_extraidos": n_total, "ingreso_egreso_no_genericos": n_ie, "en_universo_515": len(filas),
            "historial": len(hist), "emisores_historial": len(H), "posteriores_al_corte": len(post), "test": len(test),
            "emisores_test": len({m["emisor_rfc"] for m in meta})}
    (R3 / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=1, ensure_ascii=False))

def pct(a, b): return round(100 * a / b, 2) if b else None

def reportar(args):
    meta = read_jsonl(R3 / "meta.jsonl")
    preds = read_jsonl(Path("results") / f"preds_{args.run}.jsonl")
    assert len(preds) == len(meta)
    for m, p in zip(meta, preds):
        assert p["gold"] == m["gold"]; m["s2"] = p["pred"]
    def acc(rows, k): return pct(sum(r[k] == r["gold"] for r in rows), len(rows))
    cortes = {"total": meta, "A (clase ya vista en el emisor)": [m for m in meta if m["estrato"] == "A"],
              "B (clase nueva para el emisor)": [m for m in meta if m["estrato"] == "B"],
              "C (emisor sin historial)": [m for m in meta if m["estrato"] == "C"],
              "emitidas": [m for m in meta if m["emitida"]], "recibidas": [m for m in meta if not m["emitida"]],
              "sin casi-duplicados": [m for m in meta if not m["dup"]]}
    out = {"info": json.loads((R3 / "info.json").read_text()), "aciertos": {}}
    for nombre, rows in cortes.items():
        out["aciertos"][nombre] = {"n": len(rows), **{s: acc(rows, s) for s in ("txt", "s0", "s1", "s2", "s4")}}
    out["cobertura"] = {"clase_en_historial_del_emisor": pct(sum(m["en_hist"] for m in meta), len(meta)),
                        "clase_entre_las_5_candidatas_de_S2": pct(sum(m["en_cands"] for m in meta), len(meta)),
                        "clase_entre_las_5_de_la_busqueda_por_texto": pct(sum(m["en_txt5"] for m in meta), len(meta))}
    def auto(rows, ks):
        co = [r for r in rows if len({r[k] for k in ks}) == 1]
        return {"n": len(co), "cobertura": pct(len(co), len(rows)), "precision": acc(co, ks[0])}
    out["asignacion_automatica"] = {"S0=S1=S2": auto(meta, ["s0", "s1", "s2"]), "S0=S1": auto(meta, ["s0", "s1"]),
                                    "S1=S2": auto(meta, ["s1", "s2"]),
                                    "S0=S1=S2, sin casi-duplicados": auto(cortes["sin casi-duplicados"], ["s0", "s1", "s2"])}
    e = collections.Counter(m["emisor_rfc"] for m in meta)
    out["concentracion"] = {"emisores": len(e), "mayor_emisor_n": e.most_common(1)[0][1]}
    (R3 / "reporte.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paso", choices=["preparar", "reportar"])
    ap.add_argument("--corte", default="2025-10-01")
    ap.add_argument("--rfc-propio", default="", help="RFC de la empresa dueña de los datos, para separar emitidas de recibidas")
    ap.add_argument("--embed-model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--run", default="real-r3-s2")
    a = ap.parse_args()
    preparar(a) if a.paso == "preparar" else reportar(a)
