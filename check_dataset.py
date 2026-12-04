
from pathlib import Path
import pandas as pd

output_dir = Path("outputs")

print("\n========== CSV FILE INSPECTION ==========\n")

for file in output_dir.rglob("*.csv"):
    print("\n" + "=" * 75)
    print("FILE:", file)
    print("=" * 75)

    try:
        df = pd.read_csv(file)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nShape:", df.shape)

        print("\nFirst 5 rows:")
        print(df.head().to_string(index=False))

    except Exception as error:
        print("Could not read:", error)


print("\n========== THRESHOLD SUMMARY ==========\n")

threshold_dir = output_dir / "thresholds"

for file in threshold_dir.glob("*.npz"):
    data = __import__("numpy").load(file)

    thresholds = data["thresholds"]
    diseases = data["diseases"]

    print("\nMODEL:", file.stem)
    print("Minimum threshold:", round(float(thresholds.min()), 4))
    print("Maximum threshold:", round(float(thresholds.max()), 4))
    print("Mean threshold:", round(float(thresholds.mean()), 4))
    print("Median threshold:", round(float(__import__("numpy").median(thresholds)), 4))
    print("Disease count:", len(diseases))

