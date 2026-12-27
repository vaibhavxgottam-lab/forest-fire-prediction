"""Forest fire risk prediction from weather, vegetation and terrain data.

Run:  python main.py
"""

import argparse
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = ["temperature_c", "humidity_pct", "wind_kmh", "rainfall_mm",
            "vegetation_index", "drought_index", "slope_deg"]


def make_dataset(n=3000, seed=67):
    rng = np.random.default_rng(seed)
    temp = rng.normal(31, 7, n)
    humidity = np.clip(rng.normal(52, 18, n), 8, 98)
    wind = np.clip(rng.normal(14, 7, n), 1, 55)
    rain = np.clip(rng.lognormal(0.2, 1.3, n) - 1, 0, None)
    ndvi = np.clip(rng.normal(0.45, 0.18, n), 0.05, 0.9)
    drought = np.clip(rng.normal(45, 22, n), 5, 95)
    slope = rng.uniform(0, 40, n)

    logit = (
        0.085 * (temp - 30)
        - 0.055 * (humidity - 50)
        + 0.045 * (wind - 14)
        - 0.42 * np.minimum(rain, 8)
        - 2.4 * (ndvi - 0.45)
        + 0.045 * (drought - 45)
        + 0.015 * (slope - 15)
        - 0.9
    )
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    x = np.column_stack([temp, humidity, wind, rain, ndvi, drought, slope])
    return x, y


def train_and_report(seed=42):
    x, y = make_dataset()
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    model.fit(x_tr, y_tr)
    proba = model.predict_proba(x_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print(f"Test accuracy: {accuracy_score(y_te, pred):.3f}   ROC AUC: {roc_auc_score(y_te, proba):.3f}")
    print(classification_report(y_te, pred, target_names=["no fire", "fire"], zero_division=0))
    order = np.argsort(model.feature_importances_)[::-1][:4]
    print("Top factors:", ", ".join(f"{FEATURES[i]} ({model.feature_importances_[i]:.2f})" for i in order))
    return model


def predict(model, values):
    return float(model.predict_proba(np.array([values]))[0, 1])


def main():
    parser = argparse.ArgumentParser(description="Forest fire risk prediction")
    args = parser.parse_args()
    model = train_and_report()

    dry_hot = predict(model, [41, 18, 32, 0.0, 0.22, 82, 24])
    wet_mild = predict(model, [24, 82, 6, 12.0, 0.72, 18, 8])
    print(f"Hot, dry, windy day (41C, 18% humidity, 32 km/h wind): fire risk {dry_hot:.1%}")
    print(f"Mild, damp day (24C, 82% humidity, 12 mm rain):       fire risk {wet_mild:.1%}")


if __name__ == "__main__":
    main()
