#!/bin/sh
# Re-creates the evaluation tables of Chapter 4 from the saved networks (no training). About 10 minutes on a laptop CPU.
# Outputs go to check_out/ so the saved results are not overwritten. Compare them with RESULTS_MAP.md and VERIFY.md.
set -e
ROOT=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$ROOT/check_out"
cd "$ROOT/lti"
python classical_baseline.py > "$ROOT/check_out/classical_baseline.txt"
python heldout.py            > "$ROOT/check_out/heldout.txt"
python gamma_check.py        > "$ROOT/check_out/gamma_check.txt"
python multi_table.py        > "$ROOT/check_out/multi_table.txt"
python baseline_eval.py      > "$ROOT/check_out/baseline_eval.txt"
cd "$ROOT/pendulum"
python heldout5.py gf1.15,gf1.3 0,1 > "$ROOT/check_out/heldout5.txt"
python ic_test.py                   > "$ROOT/check_out/ic_test.txt"
python diag_nn1.py                  > "$ROOT/check_out/diag_nn1.txt"
python verify_pendulum_math.py      > "$ROOT/check_out/verify_pendulum_math.txt"
python lipschitz_forms.py           > "$ROOT/check_out/lipschitz_forms.txt"
echo "done -> check_out/"
