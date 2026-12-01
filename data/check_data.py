
import pandas as pd

file_path = "data/india_dataset.csv"

try:
    df = pd.read_csv(
        file_path,
        sep=None,
        engine="python",
        encoding="utf-8-sig"
    )

    print("DATASET LOADED SUCCESSFULLY!")
    print("Shape:", df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst five rows:")
    print(df.head().to_string())

    print("\nAvailable crops:")
    print(df["Item"].dropna().unique()[:20])

except Exception as e:
    print("Error:", e)
