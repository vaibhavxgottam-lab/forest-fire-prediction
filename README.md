# Forest Fire Prediction

Estimates the probability of a forest fire from weather, vegetation and terrain readings.

## Highlights

- Inputs: temperature, humidity, wind, rainfall, vegetation index (NDVI), drought index and slope.
- Random forest classifier with accuracy, ROC AUC, a per-class report and top factors.
- Compares a hot dry windy day with a mild damp day.
- Synthetic data from 3,000 days built on a realistic fire-weather relationship.

## Run

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## How it works

`make_dataset()` derives fire probability from high temperature, low humidity, strong wind, low rainfall, dry vegetation and drought, then samples labels with noise. The forest learns the mapping and reports feature importance.

For real use, replace the generator with the Algerian Forest Fires or Forest Fires (Cortez and Morais) dataset using the same columns.

## Structure

```
main.py     data generation, training, evaluation, predictions
requirements.txt
```

## License

MIT
