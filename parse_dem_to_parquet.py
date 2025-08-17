# parse_dem_to_parquet.py
# ------------------------------------------------------------
# Parser masivo de demos CS2 -> Parquet usando AWPy
# - Soporta archivo único o carpeta con muchos .dem
# - Intenta exportar todas las tablas disponibles
# - Manejo de versiones de AWPy (Polars/Pandas, propiedades opcionales)
# ------------------------------------------------------------

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from tqdm import tqdm

# AWPy puede exponer dataframes en Polars o Pandas, y a veces None / dicts.
# Vamos a importar aquí y manejar diferencias de versión.
try:
    from awpy import Demo
except Exception as e:
    raise SystemExit(
        f"❌ No pude importar awpy. Instalalo con:\n"
        f"   pip install --upgrade awpy\n\nDetalle: {e}"
    )

# -----------------------------
# Helpers
# -----------------------------

def to_pandas_maybe(obj: Any) -> Optional[pd.DataFrame]:
    """
    Normaliza distintos tipos a Pandas DataFrame:
    - Polars Lazy/DataFrame con .to_pandas()
    - Pandas DataFrame nativo
    - dict -> intenta pd.DataFrame(dict)
    - None -> None
    Devuelve None si no se puede normalizar o dataframe vacío.
    """
    if obj is None:
        return None

    # Polars o envoltorios que traen to_pandas
    for attr in ("to_pandas", "to_pandas_df", "to_pandas_lazy"):
        if hasattr(obj, attr):
            try:
                df = getattr(obj, attr)()
                return df if isinstance(df, pd.DataFrame) and not df.empty else None
            except Exception:
                pass

    # Ya es pandas
    if isinstance(obj, pd.DataFrame):
        return obj if not obj.empty else None

    # Algunos AWPy devuelven dict con "data"/"columns"
    if isinstance(obj, dict):
        try:
            df = pd.DataFrame(obj)
            return df if not df.empty else None
        except Exception:
            # dict con "columns" + "data" estilo records
            try:
                cols = obj.get("columns", None)
                data = obj.get("data", None)
                if cols and data:
                    df = pd.DataFrame(data, columns=cols)
                    return df if not df.empty else None
            except Exception:
                return None

    # List of dicts
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        try:
            df = pd.DataFrame(obj)
            return df if not df.empty else None
        except Exception:
            return None

    return None


def save_parquet(df: pd.DataFrame, path: Path) -> bool:
    """Guarda DataFrame a parquet con compresión. Devuelve True/False."""
    try:
        # Tipos básicos seguros
        for c in df.columns:
            if isinstance(df[c].dtype, pd.CategoricalDtype):
                df[c] = df[c].astype("string")

        df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")
        return True
    except Exception as e:
        print(f"  ⚠️  No pude guardar {path.name}: {e}")
        return False


def parse_one_demo(demopath: Path, out_root: Path) -> Dict[str, int]:
    """
    Parsea un .dem a múltiples parquet. Devuelve contador por entidad guardada.
    """
    out_dir = out_root / demopath.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"📥 Parseando: {demopath.name}")
    demo = Demo(str(demopath))

    # 1) Parseo "estándar" (ticks + estructura base)
    #    (AWPy versiones nuevas: demo.parse() suele bastar)
    demo.parse()

    # 2) Intentar asegurar eventos. Algunas versiones requieren parse_events.
    #    Si la propiedad .events NO existe o está incompleta, pedimos explícitamente.
    events_ok = hasattr(demo, "events") and isinstance(demo.events, dict) and len(demo.events) > 0
    if not events_ok:
        try:
            # Eventos más útiles para ML/etiquetado:
            event_list = [
                "player_death",
                "weapon_fire",
                "player_hurt",
                "grenade_thrown",
                "hegrenade_detonate",
                "flashbang_detonate",
                "smokegrenade_detonate",
                "inferno_startburn",
                "bomb_planted",
                "bomb_defused",
                "bomb_exploded",
            ]
            demo.parse_events(events_to_parse=event_list)
        except TypeError:
            # Fallback si la firma difiere; intentamos sin kwargs
            try:
                demo.parse_events()
            except Exception:
                pass

    saved_counts: Dict[str, int] = {}

    def try_save(name: str, obj: Any):
        df = to_pandas_maybe(obj)
        if df is not None and not df.empty:
            ok = save_parquet(df, out_dir / f"{name}.parquet")
            if ok:
                saved_counts[name] = len(df)

    # 3) Guardar lo disponible. Diferentes atributos según versión de AWPy.
    #    Ticks
    try_save("ticks", getattr(demo, "ticks", None))

    #    Kills
    try_save("kills", getattr(demo, "kills", None))

    #    Disparos (shots / weapon_fire)
    for cand in ("shots", "weapon_fires", "weapon_fire"):
        if cand not in saved_counts:
            try_save("shots", getattr(demo, cand, None))

    #    Daños (player_hurt)
    for cand in ("damages", "player_hurt"):
        if "damages" not in saved_counts:
            try_save("damages", getattr(demo, cand, None))

    #    Bomb events
    for cand in ("bomb", "bomb_events"):
        if "bomb" not in saved_counts:
            try_save("bomb", getattr(demo, cand, None))

    #    Grenades genéricas / throws
    for cand in ("grenades", "grenade_events", "throws"):
        if "grenades" not in saved_counts:
            try_save("grenades", getattr(demo, cand, None))

    #    Smokes / infernos (molotov)
    for out_name, candidates in {
        "smokes": ("smokes", "smokegrenade_detonate"),
        "infernos": ("infernos", "inferno", "inferno_startburn"),
    }.items():
        if out_name not in saved_counts:
            for cand in candidates:
                try_save(out_name, getattr(demo, cand, None))
                if out_name in saved_counts:
                    break

    #    Rounds si existe (depende versión)
    for cand in ("rounds", "rounds_df", "rounds_info"):
        if "rounds" not in saved_counts:
            try_save("rounds", getattr(demo, cand, None))

    # 4) Header/meta si existe
    header = getattr(demo, "header", None)
    map_name = None
    try:
        if header and isinstance(header, dict):
            map_name = header.get("map_name") or header.get("map")
    except Exception:
        pass

    meta = {
        "demo_file": demopath.name,
        "map": map_name,
        "saved": saved_counts,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return saved_counts


# -----------------------------
# Main CLI
# -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Parser CS2 .dem -> Parquet (AWPy)")
    ap.add_argument("--input", "-i", required=True, help="Ruta a archivo .dem o carpeta con .dem")
    ap.add_argument("--output", "-o", default="dataset", help="Carpeta de salida (default: dataset)")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    demos = []
    if in_path.is_dir():
        demos = sorted([p for p in in_path.glob("*.dem")])
    elif in_path.is_file() and in_path.suffix.lower() == ".dem":
        demos = [in_path]
    else:
        raise SystemExit("❌ --input debe ser un .dem o una carpeta con .dem")

    index_rows = []
    for dem in tqdm(demos, desc="Procesando demos"):
        saved = parse_one_demo(dem, out_root)
        index_rows.append({"demo": dem.stem, **saved})

    # índice global
    if index_rows:
        idx = pd.DataFrame(index_rows).fillna(0).astype(int, errors="ignore")
        idx.to_csv(out_root / "index.csv", index=False)
        print(f"\n📊 Resumen guardado en {out_root / 'index.csv'}")
    print("✅ Listo")


if __name__ == "__main__":
    main()
