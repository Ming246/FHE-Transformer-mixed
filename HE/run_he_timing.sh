#!/usr/bin/env bash
# HE e2e compute timing for one validation sample + a 48-d poly scheme.
# Prints to terminal and writes results/he_timing/*.log + *.json.
#
# Usage:
#   ./HE/run_he_timing.sh --dataset rte --sample 1 --preset selected
#   ./HE/run_he_timing.sh -d sst2 -s 0 -p all-high
#   ./HE/run_he_timing.sh -d mrpc -s 1 --scheme '[1,1,0,1,...]'
#
# --preset selected  → ** row in results/evolution_results/{dataset}_pareto_validation.csv
# --preset all-high  → 48 ones
# --scheme '...'     → overrides --preset
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET="mrpc"
SAMPLE=1
PRESET="selected"
SCHEME=""
RESULT_FILE=""
LOG_FILE=""

usage() {
  awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "$0"
  exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--dataset) DATASET="${2:?}"; shift 2 ;;
    -s|--sample)  SAMPLE="${2:?}"; shift 2 ;;
    -p|--preset)  PRESET="${2:?}"; shift 2 ;;
    --scheme)     SCHEME="${2:?}"; shift 2 ;;
    --result-file) RESULT_FILE="${2:?}"; shift 2 ;;
    --log-file)   LOG_FILE="${2:?}"; shift 2 ;;
    -h|--help)    usage 0 ;;
    *)
      echo "unknown arg: $1" >&2
      usage 1
      ;;
  esac
done

DATASET="$(echo "${DATASET}" | tr '[:upper:]' '[:lower:]')"
case "${DATASET}" in
  mrpc|rte|sst2|cola|qnli|mnli) ;;
  *)
    echo "unsupported dataset: ${DATASET} (mrpc|rte|sst2|cola|qnli|mnli)" >&2
    exit 1
    ;;
esac

if [[ -z "${SCHEME}" ]]; then
  case "${PRESET}" in
    selected|sel|mixed)
      CSV="results/evolution_results/${DATASET}_pareto_validation.csv"
      if [[ ! -f "${CSV}" ]]; then
        echo "missing Selected scheme CSV: ${CSV}" >&2
        exit 1
      fi
      SCHEME="$(python3 - "${CSV}" <<'PY'
import csv, io, sys
path = sys.argv[1]
lines = open(path, encoding="utf-8").read().splitlines()
hit = next((ln[2:] for ln in lines[1:] if ln.startswith("**")), None)
if hit is None:
    raise SystemExit(f"no ** Selected row in {path}")
row = next(csv.DictReader(io.StringIO(lines[0] + "\n" + hit)))
print(row["scheme"].strip().strip('"'))
PY
)"
      PRESET_TAG="selected"
      ;;
    all-high|allhigh|high)
      SCHEME='[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]'
      PRESET_TAG="allhigh"
      ;;
    all-low|alllow|low)
      SCHEME='[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]'
      PRESET_TAG="alllow"
      ;;
    *)
      echo "unknown --preset ${PRESET} (selected|all-high|all-low)" >&2
      exit 1
      ;;
  esac
else
  PRESET_TAG="custom"
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="results/he_timing"
mkdir -p "${OUT_DIR}"
BASE="${DATASET}_sample${SAMPLE}_${PRESET_TAG}_${STAMP}"
RESULT_FILE="${RESULT_FILE:-${OUT_DIR}/${BASE}.json}"
LOG_FILE="${LOG_FILE:-${OUT_DIR}/${BASE}.log}"

echo "HE timing: dataset=${DATASET} sample=${SAMPLE} (validation[${SAMPLE}]) preset=${PRESET_TAG}"
echo "scheme=${SCHEME}"
echo "log=${LOG_FILE}"
echo "result=${RESULT_FILE}"

python3 HE/HE_model_inference.py \
  --dataset "${DATASET}" \
  --sample "${SAMPLE}" \
  --scheme "${SCHEME}" \
  --result-file "${RESULT_FILE}" \
  --log-file "${LOG_FILE}"
