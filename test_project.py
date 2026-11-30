from pathlib import Path
import joblib
import pandas as pd
from battery_simulator import simulate_battery
from maintenance import assess_battery

root = Path(__file__).resolve().parent

def check(name, condition):
    if not condition:
        raise AssertionError(name)
    print(f"PASS: {name}")

data = simulate_battery(initial_soc=90, capacity_ah=100, current_a=20, steps=120, initial_temperature=30, ambient_temperature=25)
check("Simulation rows", len(data) == 120)
check("SOC bounds", data["SOC (%)"].between(0, 100).all())
check("SOC decreases", data["SOC (%)"].iloc[-1] < data["SOC (%)"].iloc[0])
check("Normal battery", assess_battery(95, 500, 70, 30, 380, 20)[0][0] == "Normal")
check("Overheating", any(a[0] == "Critical" for a in assess_battery(95, 500, 70, 50, 380, 20)))
check("Low charge", any("Low charge" in a[1] for a in assess_battery(95, 500, 10, 30, 380, 20)))
check("Degraded battery", any(a[0] == "Critical" for a in assess_battery(75, 50, 70, 30, 380, 20)))
bundle = joblib.load(root / "battery_ai_models.joblib")
features = pd.DataFrame([{"cycle": 300, "temperature_c": 30, "discharge_rate_c": 0.8, "initial_capacity_ah": 100, "diagnostic_fade": 0.020}])[bundle["features"]]
for target in ["soh_pct", "rul_cycles"]:
    value = float(bundle["models"][target].predict(features)[0])
    check(f"{target} finite prediction", pd.notna(value) and abs(value) < float("inf"))
print("All tests passed.")
