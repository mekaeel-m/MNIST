#!/usr/bin/env bash
# Downloads the 4 MNIST IDX files into data/ and gunzips them.
# Run from project root:  ./scripts/download_mnist.sh

set -euo pipefail

BASE_URL="https://ossci-datasets.s3.amazonaws.com/mnist"
FILES=(
    "train-images-idx3-ubyte.gz"
    "train-labels-idx1-ubyte.gz"
    "t10k-images-idx3-ubyte.gz"
    "t10k-labels-idx1-ubyte.gz"
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR/../data"
mkdir -p "$DATA_DIR"

for f in "${FILES[@]}"; do
    out="${DATA_DIR}/${f%.gz}"
    if [[ -f "$out" ]]; then
        echo "[skip] ${f%.gz} already extracted"
        continue
    fi
    echo "[get ] $BASE_URL/$f"
    curl -fsSL "$BASE_URL/$f" -o "$DATA_DIR/$f"
    echo "[gunzip] $f"
    gunzip -f "$DATA_DIR/$f"
done

echo "done. files in $DATA_DIR"
ls -la "$DATA_DIR"
