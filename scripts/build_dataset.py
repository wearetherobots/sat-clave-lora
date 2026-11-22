#!/usr/bin/env python3
"""Build the mlx-lm chat dataset: CFDI concepto -> clave SAT (c_ClaveProdServ).

Pipeline
  1. Load the official catalog (phpcfdi mirror of the SAT SQLite dumps).
  2. Pick the label universe (--scope / --segments / --claves-file).
  3. Generate variants per clave:
       - the official description (always in train)
       - the SAT's own "palabras similares"
       - deterministic noise (caps, abbreviations, periods, typos — how a contador writes a concepto)
       - teacher-generated variants, if --teacher-file exists (see augment_teacher.py)
  4. Dedupe, stratified split by clave (every clave is seen in train), write JSONL.

Outputs (in --out):
  train.jsonl / valid.jsonl / test.jsonl   -> mlx-lm "chat" format, ready for `mlx_lm.lora`
  claves.json                              -> label universe (for eval + teacher)
  stats.json                               -> counts
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from common import (
    SYSTEM_PROMPT,
    assistant_target,
    ensure_catalog,
    load_catalog,
    normalize,
    user_prompt,
    write_jsonl,
    read_jsonl,
)

# --------------------------------------------------------------------------- noise
ABBREV = [
    (r"\bservicios?\b", "SERV."),
    (r"\bmantenimiento\b", "MTTO"),
    (r"\bconsultor[íi]a\b", "CONSULT."),
    (r"\bdesarrollo\b", "DESARR."),
    (r"\badministraci[óo]n\b", "ADMON."),
    (r"\bprofesionales?\b", "PROF."),
    (r"\bequipos?\b", "EQ."),
    (r"\blicencias?\b", "LIC."),
    (r"\bcapacitaci[óo]n\b", "CAPAC."),
    (r"\binstalaci[óo]n\b", "INST."),
    (r"\breparaci[óo]n\b", "REP."),
    (r"\bprogramaci[óo]n\b", "PROG."),
    (r"\bsoftware\b", "SW"),
    (r"\bhardware\b", "HW"),
    (r"\bpara\b", "P/"),
    (r"\bcomputadoras?\b", "COMPUTO"),
    (r"\bcomercial(es)?\b", "COM."),
    (r"\bindustrial(es)?\b", "IND."),
    (r"\bel[ée]ctric[oa]s?\b", "ELEC."),
    (r"\bdocumentos?\b", "DOCS"),
]
PREFIXES = ["PAGO DE", "ANTICIPO", "PAGO PARCIAL", "COMPLEMENTO", "HONORARIOS POR", "RENTA DE", "VENTA DE", "SUMINISTRO DE"]
SUFFIXES = [
    "MES DE OCTUBRE 2026", "PERIODO 01-31 OCT 2026", "SEGUN CONTRATO", "HITO 2/3", "1 PZA",
    "ORDEN DE COMPRA 4521", "FACT. COMPLEMENTARIA", "PAGO 1 DE 3", "SEGUN COTIZACION", "NOVIEMBRE",
    "QUINCENA 2", "PROYECTO FASE II", "SUCURSAL NORTE", "40 HRS", "SEGUN OC 118", "(CFDI 4.0)",
]
STOPWORDS = {"de", "la", "el", "los", "las", "o", "y", "del", "para", "en", "a"}


def strip_accents(s: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def typo(s: str, rng: random.Random) -> str:
    if len(s) < 8:
        return s
    i = rng.randrange(1, len(s) - 2)
    kind = rng.random()
    if kind < 0.4 and s[i].lower() in "aeiou":          # drop a vowel
        return s[:i] + s[i + 1:]
    if kind < 0.7:                                       # swap neighbours
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    return s[:i] + s[i] + s[i:]                          # double a letter


def noise_variants(texto: str, rng: random.Random, n: int) -> list[str]:
    """Deterministic, cheap approximations of how conceptos show up in real CFDIs."""
    out = []
    base_forms = [texto, texto.upper(), strip_accents(texto).upper(), texto.lower(), strip_accents(texto).lower()]
    for _ in range(n * 3):
        s = rng.choice(base_forms)
        r = rng.random()
        if r < 0.45:                                     # abbreviations
            for pat, rep in ABBREV:
                if rng.random() < 0.6:
                    s = re.sub(pat, rep, s, flags=re.I)
        if rng.random() < 0.35:                          # drop stopwords
            s = " ".join(w for w in s.split() if w.lower() not in STOPWORDS or rng.random() < 0.3)
        if rng.random() < 0.35:
            s = f"{rng.choice(PREFIXES)} {s}"
        if rng.random() < 0.45:
            s = f"{s} {rng.choice(SUFFIXES)}"
        if rng.random() < 0.25:
            s = typo(s, rng)
        if rng.random() < 0.15:                          # truncation, as in short concepto fields
            words = s.split()
            if len(words) > 4:
                s = " ".join(words[: rng.randrange(3, len(words))])
        s = re.sub(r"\s+", " ", s).strip()
        if normalize(s) and normalize(s) != normalize(texto):
            out.append(s)
        if len(out) >= n:
            break
    return out


# --------------------------------------------------------------------------- scope
def select_universe(catalog: list[dict], args) -> list[dict]:
    if args.claves_file:
        wanted = {line.strip()[:8] for line in Path(args.claves_file).read_text().splitlines() if line.strip()}
        chosen = [c for c in catalog if c["id"] in wanted]
        missing = wanted - {c["id"] for c in chosen}
        if missing:
            print(f"[scope] WARNING: {len(missing)} claves not in catalog, e.g. {sorted(missing)[:5]}")
        return chosen
    segs = None
    if args.segments:
        segs = {s.strip().zfill(2) for s in args.segments.split(",")}
    out = []
    for c in catalog:
        seg = int(c["id"][:2])
        if segs is not None and c["id"][:2] not in segs:
            continue
        if args.scope == "services" and not (70 <= seg <= 95):
            continue
        if args.scope == "services-classes" and not (70 <= seg <= 95 and c["id"].endswith("00")):
            continue
        out.append(c)
    if args.max_claves and len(out) > args.max_claves:
        rng = random.Random(args.seed)
        # stratified by segment: keep proportions
        by_seg = defaultdict(list)
        for c in out:
            by_seg[c["id"][:2]].append(c)
        keep = []
        for seg, items in sorted(by_seg.items()):
            k = max(1, round(len(items) * args.max_claves / len(out)))
            keep.extend(rng.sample(items, min(k, len(items))))
        out = sorted(keep, key=lambda c: c["id"])
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/dataset", help="output directory")
    ap.add_argument("--catalog-dir", default="data/catalogos", help="where to clone/find the SAT catalog mirror")
    ap.add_argument("--scope", choices=["services-classes", "services", "all"], default="services",
                    help="label universe: 515 service classes (smoke) | 3,756 service claves (default) | 52k everything")
    ap.add_argument("--segments", default=None, help="comma list of 2-digit segments to keep, e.g. 80,81,84")
    ap.add_argument("--claves-file", default=None, help="text file with one clave per line (your own distribution)")
    ap.add_argument("--max-claves", type=int, default=0, help="cap the universe (stratified by segment)")
    ap.add_argument("--noise-per-clave", type=int, default=6, help="deterministic noisy variants per clave")
    ap.add_argument("--teacher-file", default="data/teacher_variants.jsonl",
                    help="JSONL from augment_teacher.py ({clave, variants:[..]}); skipped if missing")
    ap.add_argument("--max-variants", type=int, default=12, help="cap of total variants per clave (after dedupe)")
    ap.add_argument("--test-max", type=int, default=0, help="cap test set size (0 = one per eligible clave)")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    repo = ensure_catalog(Path(args.catalog_dir))
    catalog = load_catalog(repo)
    print(f"[catalog] {len(catalog):,} claves loaded")

    universe = select_universe(catalog, args)
    # The SAT catalog has identical descriptions under different claves ("Servicios de herrería" x2).
    # Training both as different labels for the same text is noise: keep the class-level clave (…00) if
    # present, otherwise the lowest id, and log the rest.
    by_text: dict[str, list[dict]] = defaultdict(list)
    for c in universe:
        by_text[normalize(c["texto"])].append(c)
    dropped = []
    keep_ids = set()
    for items in by_text.values():
        items = sorted(items, key=lambda c: (not c["id"].endswith("00"), c["id"]))
        keep_ids.add(items[0]["id"])
        dropped.extend((c["id"], items[0]["id"], c["texto"]) for c in items[1:])
    universe = [c for c in universe if c["id"] in keep_ids]
    if dropped:
        print(f"[scope] dropped {len(dropped)} claves whose official text duplicates another clave's (kept the first):")
        for cid, kept, texto in dropped[:10]:
            print(f"         {cid} -> dup of {kept}: {texto[:70]}")
    print(f"[scope] {args.scope}: {len(universe):,} claves in the label universe")

    teacher = {}
    tpath = Path(args.teacher_file)
    if tpath.exists():
        for row in read_jsonl(tpath):
            teacher[row["clave"]] = row.get("variants", [])
        print(f"[teacher] variants loaded for {len(teacher):,} claves from {tpath}")
    else:
        print(f"[teacher] {tpath} not found — building with catalog + deterministic noise only")

    train, valid, test = [], [], []
    per_clave_counts = []
    # pre-register every official description so no generated variant can collide with another clave's
    # canonical text (identical official textos across claves do exist in the catalog; they stay in train only)
    seen_global: set[str] = {normalize(c["texto"]) for c in universe}

    def example(concepto: str, c: dict) -> dict:
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt(concepto)},
                {"role": "assistant", "content": assistant_target(c["id"], c["texto"])},
            ]
        }

    for c in universe:
        # (text, source) — source decides holdout preference: teacher > similares > noise
        variants: list[tuple[str, int]] = []
        variants += [(v, 0) for v in teacher.get(c["id"], [])]
        variants += [(v, 1) for v in c["similares"]]
        variants += [(v, 2) for v in noise_variants(c["texto"], rng, args.noise_per_clave)]
        # dedupe within clave and against everything already emitted (a concepto string maps to ONE clave)
        uniq: list[tuple[str, int]] = []
        local = {normalize(c["texto"])}
        for v, src in variants:
            k = normalize(v)
            if not k or k in local or k in seen_global:
                continue
            local.add(k)
            uniq.append((v, src))
        rng.shuffle(uniq)
        uniq = uniq[: max(0, args.max_variants - 1)]
        seen_global.update(normalize(v) for v, _ in uniq)
        seen_global.add(normalize(c["texto"]))
        uniq.sort(key=lambda t: t[1])           # realistic (teacher) variants first -> preferred for holdout
        uniq = [v for v, _ in uniq]

        # official text always trains; hold out noisy variants only
        train.append(example(c["texto"], c))
        holdout = []
        if len(uniq) >= 4:          # need >= 2 left for train after holding out 2
            holdout = uniq[:2]
            uniq = uniq[2:]
        elif len(uniq) == 3:
            holdout = uniq[:1]
            uniq = uniq[1:]
        if len(holdout) >= 1:
            test.append(example(holdout[0], c))
        if len(holdout) == 2:
            valid.append(example(holdout[1], c))
        train.extend(example(v, c) for v in uniq)
        per_clave_counts.append(1 + len(uniq) + len(holdout))

    if args.test_max and len(test) > args.test_max:
        test = rng.sample(test, args.test_max)
    rng.shuffle(train)

    n_train = write_jsonl(out / "train.jsonl", train)
    n_valid = write_jsonl(out / "valid.jsonl", valid)
    n_test = write_jsonl(out / "test.jsonl", test)
    (out / "claves.json").write_text(json.dumps(universe, ensure_ascii=False, indent=0), encoding="utf-8")

    stats = {
        "scope": args.scope,
        "claves": len(universe),
        "train": n_train,
        "valid": n_valid,
        "test": n_test,
        "teacher_claves_covered": sum(1 for c in universe if c["id"] in teacher),
        "dropped_duplicate_officials": [{"clave": d[0], "kept": d[1], "texto": d[2]} for d in dropped],
        "avg_variants_per_clave": round(sum(per_clave_counts) / max(1, len(per_clave_counts)), 2),
        "approx_iters_per_epoch_batch4": (n_train + 3) // 4,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"[done] dataset in {out}/ — point `mlx_lm.lora --data {out}` at it")


if __name__ == "__main__":
    main()
