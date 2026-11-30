#!/usr/bin/env bash
# Backward-compatible wrapper. Prefer: ./HE/run_he_timing.sh ...
# Default: MRPC validation[1], Selected Mixed (** Pareto row).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
exec "${HERE}/run_he_timing.sh" --dataset mrpc --sample 1 --preset selected "$@"
