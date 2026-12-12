"""Validate the exported CNN study results without rerunning model training."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def read_csv(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def key(row):
    return (float(row["fraction"]), row["condition"])


def main():
    expected_files = {
        "experiment_settings.json", "experiment_results.csv",
        "training_history.csv", "augmentation_effect.csv",
        "augmentation_examples.png", "test_performance.png",
        "validation_curves.png", "confusion_matrices_25_percent.png",
    }
    missing = [name for name in expected_files if not (ROOT / name).is_file()]
    require(not missing, f"Missing result artifacts: {missing}")
    settings = json.loads((ROOT / "experiment_settings.json").read_text(encoding="utf-8"))
    fractions = [float(f) for f in settings["fractions"]]
    conditions = ["No augmentation", "Augmented"]
    expected_pairs = {(f, condition) for f in fractions for condition in conditions}
    epochs = int(settings["epochs"])
    results = read_csv("experiment_results.csv")
    history = read_csv("training_history.csv")
    effects = read_csv("augmentation_effect.csv")

    require(len(results) == len(expected_pairs), "Unexpected experiment count")
    require({key(row) for row in results} == expected_pairs, "Missing or extra conditions")
    require(len(history) == len(expected_pairs) * epochs, "Unexpected training-history count")
    require({key(row) for row in history} == expected_pairs, "Unexpected history conditions")
    require(len(effects) == len(fractions), "Unexpected effect row count")
    require({float(row["fraction"]) for row in effects} == set(fractions), "Incorrect effect fractions")

    indexed = {key(row): row for row in results}
    for row in results:
        f, condition = key(row)
        require(int(row["n_train"]) == round(f * settings["n_train_pool"]), f"Incorrect training size: {(f, condition)}")
        for metric in ["best_val_macro_f1", "test_accuracy", "test_macro_f1"]:
            require(0 <= float(row[metric]) <= 1, f"Invalid {metric}: {(f, condition)}")
        require(float(row["test_loss"]) >= 0 and float(row["training_seconds"]) > 0,
                f"Invalid loss or training time: {(f, condition)}")
        rows = sorted([h for h in history if key(h) == (f, condition)], key=lambda h: int(h["epoch"]))
        require([int(h["epoch"]) for h in rows] == list(range(1, epochs + 1)), f"Incorrect epochs: {(f, condition)}")
        for h in rows:
            for metric in ["val_accuracy", "val_macro_f1"]:
                require(0 <= float(h[metric]) <= 1, f"Invalid history {metric}: {(f, condition)}")
            require(float(h["train_loss"]) >= 0 and float(h["val_loss"]) >= 0,
                    f"Negative loss: {(f, condition)}")
        # max returns the earliest epoch in a tie, as does the notebook.
        best = max(rows, key=lambda h: float(h["val_macro_f1"]))
        require(int(row["best_epoch"]) == int(best["epoch"]), f"Incorrect checkpoint: {(f, condition)}")
        require(close(row["best_val_macro_f1"], best["val_macro_f1"]), f"Incorrect validation F1: {(f, condition)}")

    print("Augmentation effect (augmented - no augmentation, percentage points):")
    for effect in sorted(effects, key=lambda r: float(r["fraction"])):
        f = float(effect["fraction"])
        control = indexed[(f, "No augmentation")]
        augmented = indexed[(f, "Augmented")]
        accuracy_delta = 100 * (float(augmented["test_accuracy"]) - float(control["test_accuracy"]))
        f1_delta = 100 * (float(augmented["test_macro_f1"]) - float(control["test_macro_f1"]))
        require(close(effect["accuracy_delta_pp"], accuracy_delta), f"Incorrect accuracy delta: {f}")
        require(close(effect["macro_f1_delta_pp"], f1_delta), f"Incorrect macro-F1 delta: {f}")
        print(f"  {f:.0%}: accuracy {accuracy_delta:+.3f} pp; macro F1 {f1_delta:+.3f} pp")

    print(f"PASS: {len(results)} experiments, {len(history)} epoch records, "
          f"{len(effects)} paired effects, and {len(expected_files)} artifacts verified.")
    print("This consistency check does not independently retrain the CNN.")


if __name__ == "__main__":
    main()
