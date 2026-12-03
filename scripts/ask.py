"""Consulta interactiva al modelo fusionado: concepto de factura -> clave SAT.

Uso:  python scripts/ask.py [ruta_del_modelo]
      (por defecto: fused/qwen3-8b-sat-clave)
"""
import sys

sys.path.insert(0, "scripts")
from mlx_lm import load, generate
from common import SYSTEM_PROMPT, user_prompt, parse_clave

ruta = sys.argv[1] if len(sys.argv) > 1 else "fused/qwen3-8b-sat-clave"
model, tok = load(ruta)
print(f"Modelo cargado: {ruta}")
print("Escribe un concepto de factura (Enter vacío para salir).")
while True:
    try:
        concepto = input("\nConcepto> ").strip()
    except EOFError:
        break
    if not concepto:
        break
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(concepto)},
    ]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=False, enable_thinking=False)
    except TypeError:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=False)
    out = generate(model, tok, prompt=ids, max_tokens=40)
    print("Respuesta:", out.strip(), "| clave:", parse_clave(out))
