#!/usr/bin/env bash
#
# Run independent customer 90-day spend batch inference.
# Usage:
#   ./score.sh SNAPSHOT_DATE FEATURES_PARQUET MODEL_JOBLIB OUTPUT_DIRECTORY
#
# Example:
#   ./score.sh 2026-12-01 /tmp/features \
#     /tmp/model/customer_90d_spend_model.joblib /tmp/batch_scoring

set -euo pipefail

if [[ "$#" -lt 4 || "$#" -gt 5 ]]; then
    echo "Usage: $0 SNAPSHOT_DATE FEATURES_PARQUET MODEL_JOBLIB OUTPUT_DIRECTORY [MAX_PANDAS_ROWS]" >&2
    exit 2
fi

SNAPSHOT_DATE="$1"
FEATURES_PATH="$2"
MODEL_PATH="$3"
OUTPUT_DIR="$4"
MAX_PANDAS_ROWS="${5:-500000}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -e "$FEATURES_PATH" ]]; then
    echo "ERROR: Scoring features not found: $FEATURES_PATH" >&2
    exit 1
fi

if [[ ! -f "$MODEL_PATH" ]]; then
    echo "ERROR: Model artifact not found: $MODEL_PATH" >&2
    exit 1
fi

if ! [[ "$MAX_PANDAS_ROWS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: MAX_PANDAS_ROWS must be a positive integer." >&2
    exit 2
fi

echo "Starting customer 90-day spend batch inference..."
echo "Snapshot date: $SNAPSHOT_DATE"
echo "Features: $FEATURES_PATH"
echo "Model: $MODEL_PATH"
echo "Output directory: $OUTPUT_DIR"

python scoring.py \
    --snapshot-date "$SNAPSHOT_DATE" \
    --features-path "$FEATURES_PATH" \
    --model-path "$MODEL_PATH" \
    --output-dir "$OUTPUT_DIR" \
    --max-pandas-rows "$MAX_PANDAS_ROWS"

echo "Batch inference completed successfully."
