#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./eval_seeds.sh pusht/my_model
#
# Example:
#   ./eval_seeds.sh pusht/lewm
#
# policy should be the path relative to $STABLEWM_HOME,
# without _object.ckpt.

#MODEL="${1:?Usage: $0 <policy>}"
#MODEL="lewm_pusht_reproduction/weights_epoch_10.pt"
# MODEL="quantized/lewm_relative/quantized-8b/weights-per_tensor-8b.pt"
MODEL="mas34/lewm_repro_quantized"
# MODEL="quentinll/lewm-pusht"

# Evaluation seeds
SEEDS=(42 100 2026 3407 1234)


# Make a filesystem-safe model name for logs
MODEL_NAME=$(echo "$MODEL" | tr '/' '_')

RESULT_DIR="eval_results/smoke/${MODEL_NAME}"
mkdir -p "$RESULT_DIR"

SUMMARY="$RESULT_DIR/summary.txt"
: > "$SUMMARY"

echo "Model: $MODEL"
echo "Seeds: ${SEEDS[*]}"d
echo "Results: $RESULT_DIR"
echo

for SEED in "${SEEDS[@]}"; do
    LOG="$RESULT_DIR/seed_${SEED}.log"

    echo "========================================"
    echo "Evaluating seed $SEED"
    echo "========================================"

    start=`date +%s`

    python -O eval_wm.py \
        --config-name=pusht \
        policy="$MODEL" \
        seed="$SEED" \
        objective=goal_mse \
        solver=online_cem_sliding \
        solver.window_size=64 \
        2>&1 | tee "$LOG"

    # python eval_wm.py \
    # policy="$MODEL" \
    # solver=online_cem_sim_sliding \
    # solver.virtual_latency=128 \
    # solver.virtual_ii=1 \
    # solver.max_in_flight=64 \
    # solver.admission_group_size=8 \
    # #solver.metrics_jsonl=/absolute/path/sliding_L64_B64.jsonl \
    # seed="$SEED"
    # 2>&1 | tee "$LOG"

    echo

    end=`date +%s`
    runtime=$((end-start))

    echo
    echo "========================================"
    echo "Runtime: ${runtime} s"
    echo "========================================"
    echo 

done

echo "========================================"
echo "Evaluation complete"
echo "========================================"
echo

# Extract success rate from each evaluation log.
: > "$SUMMARY"

for SEED in "${SEEDS[@]}"; do
    LOG="$RESULT_DIR/seed_${SEED}.log"

    RATE=$(grep -oE "'success_rate': [0-9]+([.][0-9]+)?" "$LOG" \
        | tail -1 \
        | grep -oE '[0-9]+([.][0-9]+)?')

    echo "$SEED $RATE" >> "$SUMMARY"
done

# Print formatted results and calculate statistics.
python - "$SUMMARY" <<'PY'
import sys
import statistics

summary_file = sys.argv[1]

results = []

with open(summary_file) as f:
    for line in f:
        seed, rate = line.split()
        results.append((seed, float(rate)))

rates = [rate for _, rate in results]

print("PushT evaluation")
print("-----------------")

for seed, rate in results:
    print(f"seed {seed:<6} {rate:6.2f}%")

print()
print(f"mean:       {statistics.mean(rates):6.2f}%")

if len(rates) > 1:
    print(f"std:        {statistics.stdev(rates):6.2f}%")
else:
    print("std:           N/A")
PY