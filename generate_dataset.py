"""Generate a synthetic sensor dataset with a fixed seed."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("machine_data.csv")


def generate(path=DATA):
    rng = np.random.default_rng(42)
    n = 1500
    hours = rng.uniform(50, 9000, n)
    temp = np.clip(rng.normal(65 + hours / 900, 8, n), 35, 110)
    vibration = np.clip(rng.normal(2.4 + hours / 3500, 0.9, n), 0.3, 9)
    pressure = np.clip(rng.normal(100, 10, n), 65, 140)
    humidity = rng.uniform(25, 90, n)
    logit = (
        -1.0
        + 0.095 * (temp - 70)
        + 0.95 * (vibration - 3)
        + 0.00018 * (hours - 4500)
        + 0.045 * (100 - pressure)
        + 0.018 * (humidity - 55)
    )
    target = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    df = pd.DataFrame(
        {
            "temperature_c": temp.round(2),
            "vibration_mm_s": vibration.round(2),
            "pressure_kpa": pressure.round(2),
            "operating_hours": hours.round(1),
            "humidity_pct": humidity.round(2),
            "maintenance_required": target,
        }
    )
    for column in ["temperature_c", "vibration_mm_s", "pressure_kpa", "humidity_pct"]:
        df.loc[rng.choice(n, size=22, replace=False), column] = np.nan
    df.to_csv(path, index=False)


if __name__ == "__main__":
    generate()
