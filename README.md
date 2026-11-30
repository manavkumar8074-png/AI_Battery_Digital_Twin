# AI-Powered Battery Digital Twins

## Project Overview

A software-based electric vehicle (EV) battery digital twin that simulates battery operating conditions, predicts State of Health (SOH) and Remaining Useful Life (RUL) using machine learning, and provides rule-based fault detection and predictive maintenance recommendations through an interactive Streamlit dashboard.

## Features

- Battery State of Charge (SOC), voltage, current and temperature monitoring
- Interactive battery discharge simulation
- AI-based SOH and RUL prediction
- Battery aging and degradation visualization
- Threshold-based fault detection and maintenance recommendations
- Model performance evaluation and CSV export

## System Workflow

User inputs → Battery simulation → Monitoring and visualization

Synthetic aging data → Model training → SOH and RUL prediction

Simulated measurements + AI predictions → Fault detection → Maintenance recommendations

## Technologies Used

Python, Streamlit, NumPy, Pandas, Scikit-learn, Plotly and Joblib.

## Project Structure

| File | Purpose |
|---|---|
| `app.py` | Main Streamlit application |
| `battery_simulator.py` | Battery operating simulation |
| `aging_model.py` | Synthetic dataset generation and model training |
| `maintenance.py` | Fault detection and maintenance rules |
| `test_project.py` | Automated functional tests |
| `requirements.txt` | Python dependencies |
| `battery_ai_models.joblib` | Saved trained models |
| `synthetic_battery_aging.csv` | Synthetic aging dataset |
| `model_metrics.csv` | Model evaluation results |
| `model_comparison.csv` | Candidate model comparison |

## Installation and Execution

Open Command Prompt in the project directory. Create a virtual environment if one does not already exist:

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Train the models and generate the dataset if the saved models are unavailable:

```cmd
.venv\Scripts\python.exe aging_model.py
```

Run the application:

```cmd
.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL displayed in the terminal (usually http://localhost:8501).

Run automated tests:

```cmd
.venv\Scripts\python.exe test_project.py
```

## Battery Specifications

The default virtual battery has a capacity of 100 Ah, an initial SOC of 90%, a discharge current of 20 A and a simulation duration of 120 minutes. At an assumed nominal voltage of 350 V, its estimated energy capacity is 35 kWh. No specific battery chemistry is calibrated in the simulation.

## Machine Learning Methodology

Random Forest and Gradient Boosting regression models were evaluated using synthetic battery aging data. The verified Version 2 implementation uses completed cycles, aging temperature, discharge C-rate and initial battery capacity as input features. Gradient Boosting was selected for both SOH and RUL. The dataset contains 240 synthetic battery profiles, with 180 reserved for development and 60 for held-out testing.

## Verified Results (Version 2)

| Target | MAE | RMSE | R² |
|---|---:|---:|---:|
| SOH (percentage points) | 2.408 | 3.135 | 0.758 |
| RUL (cycles) | 239.149 | 301.950 | 0.348 |

Example simulation results: final SOC 50.27%, voltage 348.82 V, current 20.41 A, temperature 26.45°C, predicted SOH 93.55% and predicted RUL 663 cycles.

All nine automated functional tests passed. This is not a measure of prediction accuracy. R² measures explained variation, not percentage accuracy.

## Future Scope

- Integration with real battery sensors and vehicle telemetry
- Training and validation using measured battery aging datasets
- Improved battery physics and prediction uncertainty estimation
- Cloud-based EV fleet monitoring

## Academic Details

- University: Presidency University
- School: School of Engineering
- Department: Electrical and Electronics Engineering
- Course: EEE3103 – Electric Vehicles and Battery Technologies
- Team: B-8
- Project Guide: Dr. D.P. Somasekhar

## Team Members

- M. Somasekhar Reddy
- K. Manav Kumar Reddy
- V. Jaswanth Reddy
- N. Abhinay Chowdary

## Disclaimer

This project is an educational software prototype using simulated battery measurements and synthetic training data. It has not been validated on physical EV batteries and is not a certified battery management or safety system.
