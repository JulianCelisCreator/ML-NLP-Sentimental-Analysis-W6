#!/usr/bin/env bash
# Workshop 6 experiment queue. Resumable: a run whose metrics.json exists is skipped.
# Usage (from the project root):  nohup scripts/run_transfer_grid.sh > runs/workshop6/grid.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
# Training needs torch; the Workshop 2 environment has the ROCm GPU build (see pyproject.toml).
PYTHON="${PYTHON:-$(cd ../segundo_taller && pwd)/.venv/bin/python}"
PY="env -u VIRTUAL_ENV $PYTHON -m src.transfer"
RUNS=runs/workshop6/transfer
SEEDS="${SEEDS:-42 43 44}"

run() {  # run <name> <args...>
  local name=$1; shift
  if [[ -f "$RUNS/$name/metrics.json" ]]; then echo "skip $name"; return; fi
  echo "=== $(date +%H:%M) start $name"
  $PY --run-name "$name" "$@" || echo "!!! $name failed"
}

# 1. Zero-shot transfer (deterministic: one run each)
run w2_zero_shot_ctx0 --init w2 --strategy zero_shot --n-context 0
run w2_zero_shot_ctx1 --init w2 --strategy zero_shot --n-context 1

for s in $SEEDS; do
  # 2. Main transfer comparison (context = 1 previous turn, class weights)
  run w2_head_ctx1_s$s         --init w2 --strategy head --seed $s
  run rbase_head_ctx1_s$s      --init roberta-base --strategy head --seed $s
  run w2_full_ctx1_s$s         --init w2 --strategy full --seed $s
  run rbase_full_ctx1_s$s      --init roberta-base --strategy full --seed $s
  run w2_partial4_ctx1_s$s     --init w2 --strategy partial --unfreeze-layers 4 --seed $s
done

for s in $SEEDS; do
  # 3. Ablations on the W2 full fine-tune
  run w2_full_ctx0_s$s         --init w2 --strategy full --n-context 0 --seed $s
  run w2_full_ctx3_s$s         --init w2 --strategy full --n-context 3 --max-len 192 --seed $s
  run w2_full_ctx1_clean_s$s   --init w2 --strategy full --nonverbal drop --fillers false --seed $s
  run w2_full_ctx1_nobal_s$s   --init w2 --strategy full --balance none --seed $s
  run w2_full_ctx1_overs_s$s   --init w2 --strategy full --balance oversample --seed $s
done
for s in $SEEDS; do
  # 3b. Follow-up chosen on validation: generic pre-training without dialogue context
  run rbase_full_ctx0_s$s      --init roberta-base --strategy full --n-context 0 --seed $s
done

# 4. From-scratch baselines (CPU) and class-balancing comparison with the W5 cWGAN-GP
if [[ ! -f "$RUNS/scratch_tfidf_lr/metrics.json" ]]; then env -u VIRTUAL_ENV $PYTHON -m src.baselines --model tfidf; fi
for s in $SEEDS; do
  [[ -f "$RUNS/scratch_bigru_s$s/metrics.json" ]] || env -u VIRTUAL_ENV $PYTHON -m src.baselines --model bigru --seed $s --threads 4
done
[[ -f runs/workshop6/balancing/results.json ]] || env -u VIRTUAL_ENV $PYTHON -u -m src.gan_balancing
echo "=== $(date +%H:%M) grid finished"
