
import numpy as np
import pandas as pd
from pathlib import Path

def simulate_battery(
    initial_soc=90,
    capacity_ah=1000,
    current_a=20,
    steps=120,
    interval_seconds=60,
    initial_temperature=30,
    ambient_temperature=25,
    seed=42
):
    rng = np.random.default_rng(seed)
    soc = float(initial_soc)
    temperature = float(initial_temperature)
    records = []

    for step in range(steps):
        time_minutes = step * interval_seconds / 60

        if soc <= 0:
            current = 0.0
        else:
            current = max(0.0, current_a + rng.normal(0, 1.5))

        voltage = 300 + soc - 0.05 * current + rng.normal(0, 0.5)

        temperature += (
            0.002 * current
            - 0.03 * (temperature - ambient_temperature)
            + rng.normal(0, 0.08)
        )

        temperature = float(np.clip(temperature, -20, 90))

        records.append({
            "Time (min)": round(time_minutes, 2),
            "SOC (%)": round(soc, 2),
            "Voltage (V)": round(voltage, 2),
            "Current (A)": round(current, 2),
            "Temperature (C)": round(temperature, 2)
        })

        soc = max(
            0.0,
            soc - current * interval_seconds / (capacity_ah * 3600) * 100
        )

    return pd.DataFrame(records)


if __name__ == "__main__":
    data = simulate_battery()

    output_path = Path(__file__).resolve().parent / "battery_data.csv"
    data.to_csv(output_path, index=False)

    print(data.head(10))
    print()
    print("Battery simulation completed successfully.")
    print(f"Total records: {len(data)}")
    print(f"Dataset saved to: {output_path}")
