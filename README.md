# Predictive maintenance · Sensor classification

**How many false alarms would you accept to miss fewer maintenance cases?** I used a synthetic sensor dataset to compare alert thresholds before evaluating a logistic regression classifier on held-out observations.

## Threshold experiment

Each of the 1,200 training rows receives a probability from a model that did not train on that row. The [five-fold comparison](thresholds.py) keeps the 300 test rows out of threshold analysis.

| Alert threshold | False alarms | Missed cases | Recall |
| ---: | ---: | ---: | ---: |
| 0.30 | 263 | 64 | 88.1% |
| 0.40 | 189 | 99 | 81.6% |
| **0.50** | **125** | **144** | **73.2%** |
| 0.60 | 83 | 202 | 62.4% |
| 0.70 | 55 | 280 | 47.9% |

Lowering the threshold from 0.50 to 0.40 catches 45 more cases at the cost of 64 extra inspections in this simulation. Choosing a threshold for a real machine would require maintenance costs and real failure records.

## Held-out performance

At the default 0.50 threshold, the fitted model detected **104 of 134** maintenance cases and raised **31 false alarms**. Accuracy was 79.7%, precision was 77.0%, recall was 77.6% and F1 was 0.773.

## Run locally

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python generate_dataset.py
python thresholds.py
python main.py all
python -m pytest -q
```

[The generator](generate_dataset.py) uses seed 42 to create 1,500 observations with temperature, vibration, pressure, operating hours and humidity. It samples a binary maintenance label from a logistic function, then introduces 88 missing readings.

[The pipeline](model_pipeline.py) validates the schema, splits by class proportion, and fits imputation and scaling on training data. The CLI saves and reloads the entire pipeline before scoring. Load only trusted Joblib files.

The generator uses a logistic relationship, which favors this model family. The label describes a simulated need for maintenance, with no estimate of remaining equipment life.
