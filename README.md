# HHS Care Load Forecasting
Research prototype using the supplied daily HHS dataset. Extract the ZIP, open the folder containing app.py, and run:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

To regenerate results: `python analyze.py`. Upload extracted files including outputs/ to GitHub; deploy app.py on Streamlit Community Cloud. Forecast origin is December 21, 2025, not the present date. Missing dates are forward-filled only for model inputs; evaluation uses reported observations. Three rolling origins, 30 calendar days each, compare seven models. Empirical residual intervals are approximate and model selection uses the same backtest, not an independent final test. Capacity is illustrative. Net pressure is a separate forecast diagnostic, not a model input. No calibrated breach probability or stability index is claimed. Do not use for individual placement decisions or operational allocation without current data and validation.
