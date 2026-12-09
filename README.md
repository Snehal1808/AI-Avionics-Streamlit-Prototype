# AI-Based Avionics Fault Detection — Streamlit Prototype

## Run locally (Windows)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## What's included

- Synthetic telemetry for nominal, cooling, hydraulic, electrical and mechanical scenarios.
- Isolation Forest anomaly detector trained on nominal synthetic samples.
- Random Forest fault classifier.
- Streamlit dashboard with editable scenario inputs.
- Plotly charts, held-out classification metrics, confusion matrix and CSV download.

## Safety and data provenance

All telemetry and fault signatures are synthetic and illustrative. They are not real aircraft data, operating limits, or certified failure signatures. This app is an educational prototype and must not be used for flight operations or maintenance decisions. NASA C-MAPSS is a simulated turbofan degradation dataset, not avionics telemetry; integrate it as a separate engine-health/RUL experiment.
