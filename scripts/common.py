"""Shared helpers for the SAT c_ClaveProdServ fine-tuning kit."""
from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import unicodedata
from pathlib import Path
from typing import Iterable

CATALOG_REPO = "https://github.com/phpcfdi/resources-sat-catalogs.git"
CATALOG_SCHEMA = "database/schemas/cfdi_40_productos_servicios.sql"
CATALOG_DATA = "database/data/cfdi_40_productos_servicios.sql"

SYSTEM_PROMPT = (
    "Eres un clasificador de conceptos de CFDI 4.0. Dado el concepto de una factura, "
    "responde únicamente con la clave del catálogo c_ClaveProdServ del SAT (8 dígitos) "
    "y su descripción oficial, en el formato:\nCLAVE | DESCRIPCIÓN"
)

CLAVE_RE = re.compile(r"\b(\d{8})\b")


def user_prompt(concepto: str) -> str:
    return f"Concepto: {concepto}"


def assistant_target(clave: str, texto: str) -> str:
    return f"{clave} | {texto}"


def normalize(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace — used for dedup only."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9%/\- ]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def parse_clave(generation: str) -> str | None:
    """Pull the first 8-digit code out of a model answer (tolerates <think> blocks)."""
    text = re.sub(r"<think>.*?</think>", " ", generation, flags=re.S)
    m = CLAVE_RE.search(text)
    return m.group(1) if m else None


def hierarchy_match(pred: str | None, gold: str) -> dict[str, bool]:
    """Exact + hierarchical partial credit (segment 2 / family 4 / class 6 / commodity 8)."""
    if not pred:
        return {"segment": False, "family": False, "class": False, "exact": False}
    return {
        "segment": pred[:2] == gold[:2],
        "family": pred[:4] == gold[:4],
        "class": pred[:6] == gold[:6],
        "exact": pred == gold,
    }


def ensure_catalog(dest: Path) -> Path:
    """Clone the phpcfdi mirror of the SAT catalogs if it is not already there."""
    repo = dest / "resources-sat-catalogs"
    if not (repo / CATALOG_DATA).exists():
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[catalog] cloning {CATALOG_REPO} -> {repo}")
        subprocess.run(["git", "clone", "--depth", "1", CATALOG_REPO, str(repo)], check=True)
    return repo


def load_catalog(repo: Path) -> list[dict]:
    """Load c_ClaveProdServ (CFDI 4.0) from the mirror's SQLite dumps.

    Returns a list of {"id", "texto", "similares": [..]} sorted by id.
    """
    con = sqlite3.connect(":memory:")
    con.executescript((repo / CATALOG_SCHEMA).read_text(encoding="utf-8"))
    con.executescript((repo / CATALOG_DATA).read_text(encoding="utf-8"))
    rows = con.execute(
        "select id, texto, similares from cfdi_40_productos_servicios "
        "where vigencia_hasta = '' or vigencia_hasta is null order by id"
    ).fetchall()
    out = []
    for cid, texto, similares in rows:
        sims = [s.strip() for s in (similares or "").split(",") if s.strip()]
        sims = [s for s in sims if normalize(s) and normalize(s) != normalize(texto)]
        out.append({"id": cid, "texto": texto.strip(), "similares": sims})
    return out


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n
