
import os
import json
import pandas as pd
from awpy import Demo

# === CONFIGURACIÓN ===
DEMO_FILE = "imperial-vs-shinden-m1-mirage.dem"
OUTPUT_DIR = "parsed_output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# === PARSEAR DEMO ===
print(f"📥 Parseando demo: {DEMO_FILE}")
demo = Demo(DEMO_FILE)
demo.parse()

# === EXPORTAR TICKS ===
ticks_df = demo.ticks.to_pandas()
ticks_df.to_parquet(os.path.join(OUTPUT_DIR, "ticks.parquet"))
print(f"✅ ticks.parquet guardado ({len(ticks_df)} filas)")

# === EXPORTAR KILLS ===
kills_df = demo.kills.to_pandas()
kills_df.to_parquet(os.path.join(OUTPUT_DIR, "kills.parquet"))
print(f"✅ kills.parquet guardado ({len(kills_df)} filas)")

# === MOSTRAR INFO RESUMEN ===
print("\n📊 Resumen del demo:")
print(f"- Rondas: {len(demo.rounds)}")
print(f"- Eventos de muerte: {len(kills_df)}")
print(f"- Registros de ticks: {len(ticks_df)}")
