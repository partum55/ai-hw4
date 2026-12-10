#!/bin/sh
# Збирає код + val_ids у приватний Kaggle-датасет partum55/hw4-code (create або нова версія).
set -e
cd "$(dirname "$0")/.."
S=kaggle/_code; rm -rf $S; mkdir -p $S
cp -r src/hw4 $S/hw4; rm -rf $S/hw4/__pycache__ $S/hw4/*/__pycache__; cp data/val_ids.txt $S/
cat > $S/dataset-metadata.json <<J
{"title": "hw4-code", "id": "partum55/hw4-code", "licenses": [{"name": "CC0-1.0"}]}
J
kaggle datasets version -p $S -m "update" 2>/dev/null || kaggle datasets create -p $S
