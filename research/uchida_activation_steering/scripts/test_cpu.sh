#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
python -B src/analyze.py selftest
python -B src/b_runner.py selftest
python -B src/cd_runner.py
python -B src/c_choice_probe.py
python -B src/c_expanded_extract_v2.py
python -B src/c_expanded_eval_v2.py
python -B src/c_positive_control.py
python -B src/focus_pilot.py
python -B src/a3_self_judge.py
python -B - <<'PY'
import numpy as np
from orthogonal_d2 import factorial_metrics
a=np.zeros((36,2560),dtype=np.float32)
b=a.copy();a[:,0]=1;b[:,1]=1
m=factorial_metrics(a,b,a+b)
assert len(m)==36
assert all(abs(r["cos_AB_sum"]-1)<1e-6 and r["relative_interaction"]<1e-6 for r in m)
print("D2 synthetic orthogonal/additive geometry PASS")
PY
python -B scripts/aggregate_release.py --help >/dev/null
python -B scripts/report_abcd.py --help >/dev/null
python -B scripts/report_c_d2.py --help >/dev/null
echo "Release CPU test suite PASS"

