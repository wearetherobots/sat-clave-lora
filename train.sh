#!/usr/bin/env bash
# Entrenamiento LoRA con mlx-lm en la Mac. Uso:
#   ./train.sh smoke    # adaptador rápido (configs/lora_smoke.yaml) — termina algo primero
#   ./train.sh full     # corrida completa (configs/lora_full.yaml)
#   ./train.sh resume   # reanuda `full` desde el último checkpoint (adapters/full/adapters.safetensors)
set -euo pipefail
cd "$(dirname "$0")"

cmd="${1:-smoke}"
mkdir -p logs

# caffeinate: la Mac no se duerme ni baja el reloj del GPU a media corrida.
# Reglas de la iteración 900: enchufada, sin otras cargas de GPU (cierra LM Studio), no tocar la máquina.
run() { caffeinate -i mlx_lm.lora "$@" 2>&1 | tee "logs/${cmd}_$(date +%Y%m%d_%H%M%S).log"; }

case "$cmd" in
  smoke)  run --config configs/lora_smoke.yaml ;;
  full)   run --config configs/lora_full.yaml ;;
  resume) run --config configs/lora_full.yaml --resume-adapter-file adapters/full/adapters.safetensors ;;
  *) echo "uso: $0 {smoke|full|resume}"; exit 1 ;;
esac
