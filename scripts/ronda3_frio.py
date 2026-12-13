#!/usr/bin/env python3
"""Ronda 3, arranque en frío: ¿ayuda saber quién factura cuando el emisor no tiene historial?

Un modelo local SIN entrenar (vía Ollama) recibe el catálogo completo de 515 clases y elige.
Dos condiciones sobre los mismos casos:
  texto    solo el concepto
  emisor   el concepto + nombre y régimen fiscal del emisor
Se corre sobre todo el test de la ronda 3 escondiendo el historial (arranque en frío simulado)
y se reporta aparte el estrato C, los emisores que de verdad no tienen historial.

  python scripts/ronda3_frio.py --model qwen3.5:27b
Lee data/real/r3/test_privado.jsonl (privado). Escribe data/real/r3/frio_<modelo>.json(l).
"""
from __future__ import annotations
import argparse, json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, "scripts")
from common import parse_clave, read_jsonl, write_jsonl

R3 = Path("data/real/r3")
REGIMEN = {"601": "General de Ley Personas Morales", "603": "Personas Morales con Fines no Lucrativos",
           "605": "Sueldos y Salarios", "606": "Arrendamiento", "612": "Personas Físicas con Actividades Empresariales y Profesionales",
           "616": "Sin obligaciones fiscales", "621": "Incorporación Fiscal", "625": "Actividades con ingresos a través de Plataformas Tecnológicas",
           "626": "Régimen Simplificado de Confianza"}
SISTEMA = ("Eres un clasificador de conceptos de CFDI 4.0. Elige, del catálogo siguiente, la clave c_ClaveProdServ "
           "que corresponde al concepto de la factura. Responde únicamente con la clave de 8 dígitos.\n\nCatálogo:\n{catalogo}")

def chat(url, model, sistema, usuario, num_ctx):
    body = {"model": model, "stream": False, "think": False,
            "messages": [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
            "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 24}}
    req = urllib.request.Request(url + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return d["message"]["content"], d.get("prompt_eval_count", 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5:27b")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    claves = json.loads(Path("data/dataset_smoke_v3/claves.json").read_text(encoding="utf-8"))
    validas = {c["id"] for c in claves}
    sistema = SISTEMA.format(catalogo="\n".join(f"{c['id']} | {c['texto']}" for c in claves))
    test = read_jsonl(R3 / "test_privado.jsonl")
    if a.limit: test = test[:a.limit]
    filas, t0 = [], time.time()
    for i, f in enumerate(test):
        u_txt = f"Concepto: {f['concepto']}"
        reg = REGIMEN.get(f["regimen"], f["regimen"])
        u_emi = f"Emisor: {f['emisor']}\nRégimen fiscal del emisor: {reg}\nConcepto: {f['concepto']}"
        fila = {"gold": f["gold"], "estrato": f["estrato"], "emitida": f["emitida"]}
        for nombre, u in (("texto", u_txt), ("emisor", u_emi)):
            raw, ntok = chat(a.url, a.model, sistema, u, a.num_ctx)
            p = parse_clave(raw)
            fila[nombre] = p; fila[nombre + "_valida"] = p in validas
            if i == 0: print(f"[{nombre}] tokens de entrada: {ntok} | respuesta: {raw[:40]!r}", flush=True)
        filas.append(fila)
        if (i + 1) % 20 == 0: print(f"{i+1}/{len(test)}  {time.time()-t0:.0f}s", flush=True)
    tag = a.model.replace(":", "_").replace("/", "_")
    write_jsonl(R3 / f"frio_{tag}.jsonl", filas)
    def pct(x, n): return round(100 * x / n, 2) if n else None
    def resumen(rows):
        n = len(rows)
        return {"n": n, "texto": pct(sum(r["texto"] == r["gold"] for r in rows), n), "emisor": pct(sum(r["emisor"] == r["gold"] for r in rows), n),
                "familia_texto": pct(sum((r["texto"] or "")[:4] == r["gold"][:4] for r in rows), n),
                "familia_emisor": pct(sum((r["emisor"] or "")[:4] == r["gold"][:4] for r in rows), n),
                "clave_fuera_del_catalogo_emisor": pct(sum(not r["emisor_valida"] for r in rows), n),
                "gana_emisor": sum(r["emisor"] == r["gold"] != r["texto"] for r in rows),
                "gana_texto": sum(r["texto"] == r["gold"] != r["emisor"] for r in rows)}
    out = {"modelo": a.model, "todos (historial escondido)": resumen(filas),
           "C (emisor sin historial)": resumen([r for r in filas if r["estrato"] == "C"]),
           "recibidas": resumen([r for r in filas if not r["emitida"]]), "emitidas": resumen([r for r in filas if r["emitida"]])}
    (R3 / f"frio_{tag}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))

if __name__ == "__main__":
    main()
