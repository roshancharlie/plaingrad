#!/usr/bin/env bash
# Compare three architectures on Covertype. Extra arguments go to every run.
# Usage, from the repository root: bash examples/compare.sh [--epochs 2 ...]
set -euo pipefail
mkdir -p runs

run() {
    local name=$1
    shift
    python -m examples.train_deep --dataset covertype --max-train 100000 --epochs 6 --workers 2 \
        --width 64 --monitor "runs/$name.json" "$@" | tee "runs/$name.log"
}

run A_shallow_tanh --arch mlp --depth 1 --activation tanh --dropout 0 "$@"
run B_deep_mlp --arch mlp --depth 4 --activation relu --dropout 0 "$@"
run C_resnet --arch resnet --depth 4 --activation relu --expansion 1 --dropout 0.05 "$@"
