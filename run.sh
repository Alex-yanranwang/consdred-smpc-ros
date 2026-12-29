#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
if [ -n "${PYTHON:-}" ]; then
    py=$PYTHON
elif [ -x .venv/bin/python ]; then
    py=.venv/bin/python
elif [ -x ../.venv-consdred312/bin/python ]; then
    py=../.venv-consdred312/bin/python
else
    py=python3
fi
action=${1:-eval}
if [ "$#" -gt 0 ]; then shift; fi
case "$action" in
    eval) exec "$py" -m consdred_smpc_ros.evaluate "$@" ;;
    holdout) exec "$py" -m consdred_smpc_ros.holdout "$@" ;;
    timing) exec "$py" -m consdred_smpc_ros.timing "$@" ;;
    audit) exec "$py" -m consdred_smpc_ros.audit "$@" ;;
    train) exec "$py" -m consdred_smpc_ros.train "$@" ;;
    test) exec "$py" -m pytest -q "$@" ;;
    sensitivity) exec "$py" -m consdred_smpc_ros.sensitivity "$@" ;;
    stress) exec "$py" -m consdred_smpc_ros.stress "$@" ;;
    report) exec "$py" -m consdred_smpc_ros.report "$@" ;;
    reproduce) exec "$py" -m consdred_smpc_ros.reproduce "$@" ;;
    *) echo "Usage: ./run.sh [eval|holdout|timing|audit|train|test|stress|sensitivity|report|reproduce]" >&2; exit 2 ;;
esac
