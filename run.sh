#!/bin/bash
cd "$(dirname "$0")"

if ! python3 -c "import streamlit, rdkit, xgboost, lightgbm, optuna" &> /dev/null; then
    echo "Installing dependencies..."
    python3 -m pip install -r requirements.txt
fi

python3 -m streamlit run app.py
