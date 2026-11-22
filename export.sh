#!/usr/bin/env bash
# Fusiona el adaptador con el modelo base y lo deja listo para LM Studio (MLX nativo en Apple Silicon).
# GGUF (para edPC / Ollama / llama.cpp) es opcional: GGUF=1 ./export.sh
#
#   MODEL=Qwen/Qwen3-8B ADAPTER=adapters/full ./export.sh
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-Qwen/Qwen3-8B}"
ADAPTER="${ADAPTER:-adapters/full}"
NAME="${NAME:-qwen3-8b-sat-clave}"
OUT="${OUT:-fused/$NAME}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama/llama.cpp}"      # tu build con Metal
LMSTUDIO_DIR="${LMSTUDIO_DIR:-$HOME/.lmstudio/models/watr}"  # LM Studio indexa <publisher>/<modelo>/

# 1) Fusión LoRA -> pesos completos (MLX, bf16). Incluye config.json y tokenizer.
mlx_lm.fuse --model "$MODEL" --adapter-path "$ADAPTER" --save-path "$OUT"
echo "[export] modelo fusionado en $OUT"

# 2) LM Studio en Apple Silicon carga carpetas MLX directamente.
mkdir -p "$LMSTUDIO_DIR"
ln -sfn "$(pwd)/$OUT" "$LMSTUDIO_DIR/$NAME"
echo "[export] enlazado en $LMSTUDIO_DIR/$NAME — si LM Studio no lo lista, mueve la carpeta en vez del symlink"

# 3) GGUF opcional (convert_hf_to_gguf.py requiere: pip install -r $LLAMA_CPP_DIR/requirements.txt)
if [[ "${GGUF:-0}" == "1" ]]; then
  python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$OUT" --outfile "$OUT/$NAME-bf16.gguf" --outtype bf16
  "$LLAMA_CPP_DIR/build/bin/llama-quantize" "$OUT/$NAME-bf16.gguf" "$OUT/$NAME-Q4_K_M.gguf" Q4_K_M
  echo "[export] GGUF listo: $OUT/$NAME-Q4_K_M.gguf"
fi

# Prueba rápida del modelo fusionado:
#   mlx_lm.generate --model "$OUT" --prompt "Concepto: SERV. DE CONSULTORIA EN TI MES OCT 2026" --system-prompt "$(python -c 'import sys; sys.path.insert(0,"scripts"); from common import SYSTEM_PROMPT; print(SYSTEM_PROMPT)')" --max-tokens 40
