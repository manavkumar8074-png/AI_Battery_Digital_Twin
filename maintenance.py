def assess_battery(soh, rul, soc, temperature, voltage, current):
    alerts = []
    if temperature >= 45:
        alerts.append(("Critical", "High temperature", "Reduce load and inspect cooling; thresholds are illustrative."))
    elif temperature >= 40:
        alerts.append(("Warning", "Elevated temperature", "Inspect ventilation and monitor temperature."))
    if soc <= 15:
        alerts.append(("Warning", "Low charge", "Schedule charging before further discharge."))
    if voltage >= 420:
        alerts.append(("Warning", "High voltage", "Review pack voltage and charging configuration."))
    if current >= 90:
        alerts.append(("Warning", "High discharge current", "Reduce load or check current limits."))
    if soh < 80:
        alerts.append(("Critical", "Battery health below 80%", "Plan a qualified battery health inspection."))
    elif soh < 85:
        alerts.append(("Warning", "Battery degradation", "Increase health monitoring frequency."))
    if rul < 100:
        alerts.append(("Warning", "Low estimated remaining cycles", "Schedule a battery capacity test; estimate is synthetic."))
    if not alerts:
        alerts.append(("Normal", "No demo threshold exceeded", "Continue routine monitoring."))
    return alerts
