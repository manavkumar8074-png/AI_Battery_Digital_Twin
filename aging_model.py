from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
BASE_FEATURES = ["cycle", "temperature_c", "discharge_rate_c", "initial_capacity_ah"]

FEATURES = BASE_FEATURES + ["diagnostic_fade"]

def generate_aging_data(seed=42, batteries=240):
    rng = np.random.default_rng(seed)
    rows = []
    for battery in range(batteries):
        initial_capacity = rng.uniform(80, 120)
        temperature = rng.uniform(18, 43)
        rate = rng.uniform(0.3, 1.8)
        fade_per_cycle = rng.uniform(0.010, 0.025) * (1 + 0.018 * max(temperature - 25, 0)) * (1 + 0.13 * rate)
        diagnostic_fade = max(0.005, fade_per_cycle + rng.normal(0, 0.0015))
        max_cycles = int(np.ceil(22 / fade_per_cycle))
        for cycle in range(0, min(max_cycles + 1, 1601), 20):
            soh = max(0, 100 - cycle * fade_per_cycle)
            rul = max(0, int(np.ceil((20 / fade_per_cycle) - cycle)))
            rows.append({"battery_id": battery, "cycle": cycle, "temperature_c": round(temperature, 3), "discharge_rate_c": round(rate, 3), "initial_capacity_ah": round(initial_capacity, 3), "diagnostic_fade": diagnostic_fade, "soh_pct": round(soh, 4), "rul_cycles": rul})
    return pd.DataFrame(rows)

def train_models():
    data = generate_aging_data()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(data, groups=data["battery_id"]))
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=17)
    fit_idx, val_idx = next(inner.split(train, groups=train["battery_id"]))
    fit, val = train.iloc[fit_idx], train.iloc[val_idx]
    models, metrics, comparisons, baseline = {}, [], [], []
    for target in ["soh_pct", "rul_cycles"]:
        old = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=15, l2_regularization=2, random_state=42)
        old.fit(train[BASE_FEATURES], train[target])
        bp = old.predict(test[BASE_FEATURES])
        baseline.append({"Target": target, "MAE": mean_absolute_error(test[target], bp), "RMSE": np.sqrt(mean_squared_error(test[target], bp)), "R2": r2_score(test[target], bp)})
        candidates = {
            "Random Forest": RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=42, n_jobs=2),
            "Gradient Boosting": HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=15, l2_regularization=2, random_state=42)
        }
        scores = {}
        for name, model in candidates.items():
            model.fit(fit[FEATURES], fit[target])
            scores[name] = mean_absolute_error(val[target], model.predict(val[FEATURES]))
            comparisons.append({"Target": target, "Model": name, "Validation MAE": round(scores[name], 3)})
        winner = min(scores, key=scores.get)
        model = candidates[winner]
        model.fit(train[FEATURES], train[target])
        predictions = model.predict(test[FEATURES])
        models[target] = model
        metrics.append({"Target": target, "Model": winner, "MAE": round(mean_absolute_error(test[target], predictions), 3), "RMSE": round(float(np.sqrt(mean_squared_error(test[target], predictions))), 3), "R2": round(r2_score(test[target], predictions), 3)})
    joblib.dump({"models": models, "features": FEATURES, "source": "Synthetic linear aging profiles; demonstration only", "metrics": metrics}, ROOT / "battery_ai_models.joblib", compress=3)
    data.to_csv(ROOT / "synthetic_battery_aging.csv", index=False)
    pd.DataFrame(metrics).to_csv(ROOT / "model_metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(ROOT / "model_comparison.csv", index=False)
    pd.DataFrame(baseline).to_csv(ROOT / "baseline_metrics.csv", index=False)
    print("Four-feature baseline on identical test profiles:")
    print(pd.DataFrame(baseline).round(3).to_string(index=False))
    print(f"Training batteries: {train.battery_id.nunique()}, Test batteries: {test.battery_id.nunique()}")
    return pd.DataFrame(metrics)

if __name__ == "__main__":
    print(train_models().to_string(index=False))
    print("Saved trained models and synthetic dataset.")
