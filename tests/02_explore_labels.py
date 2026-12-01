import pandas as pd
from pathlib import Path

project_dir = Path(__file__).resolve().parents[1]

labels_path = project_dir / "data" / "labels.xlsx"

labels = pd.read_excel(labels_path)

print(labels.head())

print(f"The number of labled samples is: {labels.shape[0]}")

print(f"The column names are: {labels.columns.tolist()}")

unique_qualityclasses = labels["quality_class"].unique()
print(f"The unique quality classes are: {unique_qualityclasses}")

for qualityclass in unique_qualityclasses:
    num_class = (labels["quality_class"] == qualityclass).sum()
    print(f"The number of {qualityclass} samples found is: {num_class}")
      