#!/usr/bin/env bash
# Generate data, train + track, run tests, check drift, sample a prediction.
set -e
cd "$(dirname "$0")"

pip install -r requirements.txt
python3 src/generate_data.py
python3 src/train.py
python3 -m unittest discover -s tests -v
python3 src/drift.py
echo ""
echo "Sample prediction:"
python3 src/predict.py
echo ""
echo "Serve the API:   uvicorn api.main:app --port 8000"
echo "Or with Docker:  docker compose up --build"
