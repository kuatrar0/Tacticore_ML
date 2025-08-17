import pandas as pd

df = pd.read_csv("features_labeled.csv")
df.to_parquet("features_labeled.parquet", index=False)

print("✅ Listo: archivo 'features_labeled.parquet' generado correctamente.")
