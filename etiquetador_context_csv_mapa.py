# etiquetador_context_csv_mapa.py
# ------------------------------------------------------------
# Tacticore – Etiquetador de Kills con Contexto + Mapa + CSV
# ------------------------------------------------------------

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend sin GUI para Streamlit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import streamlit as st

# -----------------------------
# Configuración de página
# -----------------------------
st.set_page_config(page_title="Tacticore – Etiquetador con Contexto + Mapa", layout="wide")
st.title("🎯 Tacticore: Etiquetador de Kills con Contexto (Atacante/Víctima) + Mapa y Utilidad")

st.markdown("""
Subí tus archivos y configurá el mapa para ver el contexto:
- **kills.parquet**: columnas mínimas `tick`, `round_num`, `attacker_steamid`, `attacker_name`, `victim_steamid`, `victim_name`, `weapon` (y `headshot` si existe).
- **ticks.parquet**: columnas mínimas `tick`, `steamid`, `name`, `health`, `place`, `side`, `X`, `Y`, `Z`, `round_num`.
- **(Opcional) grenades.parquet**: columnas `tick`, `round_num`, `X`, `Y`, `Z` y `grenade_type` (o `weapon`).
- **map-data.json** + **imagen del mapa** (`.png`/`.jpg`) para mostrar posiciones.
""")

# -----------------------------
# Cargas / inputs
# -----------------------------
col_up1, col_up2, col_up3 = st.columns(3)
with col_up1:
    kills_file = st.file_uploader("📤 Subí kills.parquet", type=["parquet"], key="kills")
    grenades_file = st.file_uploader("📤 (Opcional) Subí grenades.parquet", type=["parquet"], key="grenades")

with col_up2:
    ticks_file = st.file_uploader("📤 Subí ticks.parquet", type=["parquet"], key="ticks")
    tickrate = st.number_input("⏱️ Tickrate (ticks/seg)", min_value=32, max_value=256, value=64, step=1)

with col_up3:
    map_image_path = st.text_input("🗺️ Ruta local de imagen del mapa (p.ej. ./maps/de_mirage.png)", value="maps/de_mirage.png")
    mapdata_file = st.file_uploader("📤 map-data.json", type=["json"], key="mapdata")

# Control de tamaño de mapa (para que no ocupe toda la pantalla)
map_size_in = st.slider("🔎 Tamaño del mapa (pulgadas equivalentes)", 3.0, 12.0, 5.0, 0.5)

# -----------------------------
# Helpers
# -----------------------------
def nearest_context(df_ticks: pd.DataFrame, steamid: int, target_tick: int):
    """Fila de ticks más cercana al target_tick para ese jugador (prioriza <=; si no, >=)."""
    sub = df_ticks[df_ticks["steamid"] == steamid]
    if sub.empty:
        return None
    sub = sub.sort_values("tick")
    prev = sub[sub["tick"] <= target_tick]
    if not prev.empty:
        return prev.iloc[-1]
    nxt = sub[sub["tick"] >= target_tick]
    if not nxt.empty:
        return nxt.iloc[0]
    return None

def world_to_map(x, y, map_cfg):
    """
    Conversión CS2 -> imagen:
    imageX = (x - pos_x) / scale
    imageY = (pos_y - y) / scale
    """
    return ( (x - map_cfg["pos_x"]) / map_cfg["scale"],
             (map_cfg["pos_y"] - y) / map_cfg["scale"] )

def compute_round_time(df_ticks, round_num, tick, tickrate):
    """Tiempo transcurrido estimado dentro de la ronda (seg) usando el mínimo tick de la ronda como inicio."""
    r = df_ticks[df_ticks["round_num"] == round_num]
    if r.empty:
        return None, None
    start_tick = int(r["tick"].min())
    elapsed_ticks = max(0, tick - start_tick)
    seconds = elapsed_ticks / float(tickrate)
    return start_tick, seconds

def angle_between(v1, v2):
    """Ángulo entre 2 vectores 2D en grados."""
    a = np.array(v1, dtype=float)
    b = np.array(v2, dtype=float)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return None
    cosang = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def approach_alignment(df_ticks, steamid, tick, target_xy, window=8):
    """
    Proxy de 'pre-aim' (sin view-angles):
    Compara el vector de movimiento reciente del jugador vs. vector hacia el objetivo.
    Devuelve grados (más chico ≈ más alineado).
    """
    sub = df_ticks[(df_ticks["steamid"] == steamid) & (df_ticks["tick"] <= tick)].sort_values("tick").tail(window)
    if len(sub) < 2:
        return None
    x1, y1 = float(sub.iloc[-2]["X"]), float(sub.iloc[-2]["Y"])
    x2, y2 = float(sub.iloc[-1]["X"]), float(sub.iloc[-1]["Y"])
    move_vec = (x2 - x1, y2 - y1)
    to_target = (float(target_xy[0]) - x2, float(target_xy[1]) - y2)
    return angle_between(move_vec, to_target)

def nearby_grenades(df_g, round_num, tick, x, y, radius=300.0, window_ticks=64):
    """
    Marca presencia de utilidad (flash/smoke/molotov/HE) cerca de (x,y) ±window_ticks.
    Retorna dict con flags.
    """
    if df_g is None or df_g.empty:
        return {}
    g = df_g[(df_g["round_num"] == round_num) & (df_g["tick"].between(tick - window_ticks, tick + window_ticks))]
    flags = {"flash_near": False, "smoke_near": False, "molotov_near": False, "he_near": False}
    if g.empty:
        return flags

    name_col = "grenade_type" if "grenade_type" in g.columns else ("weapon" if "weapon" in g.columns else None)
    xcol = "X" if "X" in g.columns else ("x" if "x" in g.columns else None)
    ycol = "Y" if "Y" in g.columns else ("y" if "y" in g.columns else None)
    if name_col is None or xcol is None or ycol is None:
        return flags

    for _, r in g.iterrows():
        dx = float(r[xcol]) - x
        dy = float(r[ycol]) - y
        dist = math.hypot(dx, dy)
        if dist <= radius:
            name = str(r[name_col]).lower()
            if "flash" in name:
                flags["flash_near"] = True
            elif "smoke" in name:
                flags["smoke_near"] = True
            elif "molotov" in name or "incendiary" in name:
                flags["molotov_near"] = True
            elif name == "he" or "frag" in name:
                flags["he_near"] = True
    return flags

# -----------------------------
# App principal
# -----------------------------
if kills_file and ticks_file:
    # Carga de datos
    try:
        df_kills = pd.read_parquet(kills_file)
        df_ticks = pd.read_parquet(ticks_file)
    except Exception as e:
        st.error(f"No pude leer los parquet: {e}")
        st.stop()

    df_gren = None
    if grenades_file:
        try:
            df_gren = pd.read_parquet(grenades_file)
        except Exception as e:
            st.warning(f"No pude leer grenades.parquet: {e}")
            df_gren = None

    required_kills = {"tick", "round_num", "attacker_steamid", "attacker_name", "victim_steamid", "victim_name"}
    required_ticks = {"tick", "steamid", "name", "health", "place", "side", "X", "Y", "Z", "round_num"}

    missing_k = required_kills - set(df_kills.columns)
    missing_t = required_ticks - set(df_ticks.columns)
    if missing_k:
        st.error(f"Faltan columnas en kills.parquet: {sorted(missing_k)}")
        st.stop()
    if missing_t:
        st.error(f"Faltan columnas en ticks.parquet: {sorted(missing_t)}")
        st.stop()

    st.success(
        "✅ Kills: {} | Ticks: {}{}".format(
            len(df_kills),
            len(df_ticks),
            f" | Grenades: {len(df_gren)}" if df_gren is not None else ""
        )
    )

    # map-data.json
    map_cfg_raw = None
    if mapdata_file:
        try:
            map_cfg_raw = json.load(mapdata_file)   # <- leer una vez
        except Exception as e:
            st.warning(f"map-data.json inválido: {e}")
            map_cfg_raw = None

    # imagen del mapa
    map_img = None
    if map_image_path:
        p = Path(map_image_path)
        if p.exists():
            try:
                map_img = Image.open(p).convert("RGBA")
            except Exception as e:
                st.warning(f"No pude abrir la imagen del mapa: {e}")
                map_img = None
        else:
            st.info("Ruta de imagen de mapa no encontrada.")

    # Navegación
    if "idx" not in st.session_state:
        st.session_state.idx = 0

    nav_prev, _, nav_next = st.columns([1, 6, 1])
    with nav_prev:
        if st.button("⬅️ Anterior") and st.session_state.idx > 0:
            st.session_state.idx -= 1
    with nav_next:
        if st.button("Siguiente ➡️") and st.session_state.idx < len(df_kills) - 1:
            st.session_state.idx += 1

    st.session_state.idx = st.slider("Ir a kill #", 0, len(df_kills) - 1, st.session_state.idx)

    if "labels" not in st.session_state:
        st.session_state.labels = {}

    # Kill seleccionada
    kill = df_kills.iloc[st.session_state.idx]
    tick = int(kill["tick"])
    rnd = int(kill["round_num"])
    att_id = int(kill["attacker_steamid"])
    vic_id = int(kill["victim_steamid"])

    st.subheader(f"🔫 Kill {st.session_state.idx + 1}/{len(df_kills)} – Ronda {rnd} – Tick {tick}")
    st.markdown(
        f"**Atacante:** {kill.get('attacker_name', '')} | "
        f"**Víctima:** {kill.get('victim_name', '')} | "
        f"**Arma:** {kill.get('weapon', '?')} | **HS:** {kill.get('headshot', 'n/a')}"
    )

    # Contexto cercano
    att_ctx = nearest_context(df_ticks, att_id, tick)
    vic_ctx = nearest_context(df_ticks, vic_id, tick)

    # Tiempo de ronda
    start_tick, seconds = compute_round_time(df_ticks, rnd, tick, tickrate)
    if seconds is not None:
        mm = int(seconds // 60)
        ss = int(seconds % 60)
        st.caption(f"⏱️ Tiempo estimado de ronda: {mm:02d}:{ss:02d} (tick inicio: {start_tick})")

    # Paneles de contexto + etiquetas
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 🟦 Atacante")
        if att_ctx is not None:
            st.write({
                "name": att_ctx["name"], "place": att_ctx["place"], "side": att_ctx["side"], "health": att_ctx["health"],
                "X": float(att_ctx["X"]), "Y": float(att_ctx["Y"]), "Z": float(att_ctx["Z"]), "tick_ctx": int(att_ctx["tick"])
            })
        else:
            st.warning("Sin contexto para atacante.")
        attacker_label = st.selectbox(
            "Etiqueta atacante",
            ["", "buena_decision", "mala_decision", "preciso", "impreciso", "buen_posicionamiento", "mal_posicionamiento", "otro"],
            key=f"att_label_{st.session_state.idx}"
        )

    with c2:
        st.markdown("### 🟥 Víctima")
        if vic_ctx is not None:
            st.write({
                "name": vic_ctx["name"], "place": vic_ctx["place"], "side": vic_ctx["side"], "health": vic_ctx["health"],
                "X": float(vic_ctx["X"]), "Y": float(vic_ctx["Y"]), "Z": float(vic_ctx["Z"]), "tick_ctx": int(vic_ctx["tick"])
            })
        else:
            st.warning("Sin contexto para víctima.")
        victim_label = st.selectbox(
            "Etiqueta víctima",
            ["", "expuesto", "sin_cobertura", "buena_posicion", "error", "otro"],
            key=f"vic_label_{st.session_state.idx}"
        )

    # Métricas extra
    with st.expander("🧠 Métricas (proxy pre-aim, distancia, utilidad cercana)"):
        if att_ctx is not None and vic_ctx is not None:
            dist_xy = math.hypot(float(att_ctx["X"]) - float(vic_ctx["X"]), float(att_ctx["Y"]) - float(vic_ctx["Y"]))
            st.write(f"📏 Distancia atacante-víctima (2D): {dist_xy:.1f} u")

            align_deg = approach_alignment(df_ticks, att_id, tick, (float(vic_ctx["X"]), float(vic_ctx["Y"])), window=8)
            if align_deg is None:
                st.write("🎯 Alineación de movimiento con objetivo (°): sin datos")
            else:
                st.write(f"🎯 Alineación de movimiento con objetivo (°): {align_deg:.1f} (menor es mejor)")

            util_att = nearby_grenades(df_gren, rnd, tick, float(att_ctx["X"]), float(att_ctx["Y"])) if df_gren is not None else {}
            util_vic = nearby_grenades(df_gren, rnd, tick, float(vic_ctx["X"]), float(vic_ctx["Y"])) if df_gren is not None else {}
            if util_att or util_vic:
                st.write("💥 Utilidad cercana (±1s, radio ~300u):")
                st.write({"attacker": util_att, "victim": util_vic})
            else:
                st.write("💥 Utilidad cercana: no disponible o sin eventos cargados.")
        else:
            st.info("Cargá contexto válido para ambas partes para ver métricas.")

    # Mapa
    st.markdown("---")
    st.markdown("### 🗺️ Mapa de posiciones")
    if (map_img is not None) and (map_cfg_raw is not None):
        # map-data.json acepta {pos_x,...} o {de_mirage:{pos_x,...}}
        cfg = map_cfg_raw if "pos_x" in map_cfg_raw else map_cfg_raw[next(iter(map_cfg_raw.keys()))]

        fig, ax = plt.subplots(figsize=(map_size_in, map_size_in), dpi=120)
        ax.imshow(map_img)

        pts, labels, colors = [], [], []

        if att_ctx is not None:
            ax_x, ax_y = world_to_map(float(att_ctx["X"]), float(att_ctx["Y"]), cfg)
            pts.append((ax_x, ax_y)); labels.append("Atacante"); colors.append("tab:blue")

        if vic_ctx is not None:
            vx, vy = world_to_map(float(vic_ctx["X"]), float(vic_ctx["Y"]), cfg)
            pts.append((vx, vy)); labels.append("Víctima"); colors.append("tab:red")

        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, s=100, c=colors, edgecolors="white", linewidths=1.2)
            for (x, y), lab in zip(pts, labels):
                ax.text(
                    x + 5, y - 5, lab, fontsize=9, color="white",
                    bbox=dict(facecolor="black", alpha=0.3, pad=2, edgecolor="none")
                )

        ax.axis("off")
        st.pyplot(fig, use_container_width=False)  # no estirar
    else:
        st.info("Cargá **map-data.json** y la **imagen del mapa** para ver las posiciones.")

    # Guardado de etiquetas
    if st.button("💾 Guardar etiquetas de esta kill"):
        entry = {
            "tick": tick,
            "round_num": rnd,
            "weapon": kill.get("weapon", ""),
            "headshot": kill.get("headshot", ""),
            "time_in_round_s": None if seconds is None else float(seconds),

            "attacker_label": attacker_label,
            "victim_label": victim_label,

            "attacker_steamid": att_id,
            "attacker_name": kill.get("attacker_name", ""),
            "attacker_health": None if att_ctx is None else float(att_ctx["health"]),
            "attacker_place": None if att_ctx is None else att_ctx["place"],
            "attacker_side": None if att_ctx is None else att_ctx["side"],
            "attacker_X": None if att_ctx is None else float(att_ctx["X"]),
            "attacker_Y": None if att_ctx is None else float(att_ctx["Y"]),
            "attacker_Z": None if att_ctx is None else float(att_ctx["Z"]),

            "victim_steamid": vic_id,
            "victim_name": kill.get("victim_name", ""),
            "victim_health": None if vic_ctx is None else float(vic_ctx["health"]),
            "victim_place": None if vic_ctx is None else vic_ctx["place"],
            "victim_side": None if vic_ctx is None else vic_ctx["side"],
            "victim_X": None if vic_ctx is None else float(vic_ctx["X"]),
            "victim_Y": None if vic_ctx is None else float(vic_ctx["Y"]),
            "victim_Z": None if vic_ctx is None else float(vic_ctx["Z"]),
        }

        if att_ctx is not None and vic_ctx is not None:
            entry["distance_xy"] = float(math.hypot(float(att_ctx["X"]) - float(vic_ctx["X"]),
                                                    float(att_ctx["Y"]) - float(vic_ctx["Y"])))
            align_deg = approach_alignment(df_ticks, att_id, tick, (float(vic_ctx["X"]), float(vic_ctx["Y"])), window=8)
            entry["approach_align_deg"] = None if align_deg is None else float(align_deg)
        else:
            entry["distance_xy"] = None
            entry["approach_align_deg"] = None

        if df_gren is not None and att_ctx is not None and vic_ctx is not None:
            util_att = nearby_grenades(df_gren, rnd, tick, float(att_ctx["X"]), float(att_ctx["Y"]))
            util_vic = nearby_grenades(df_gren, rnd, tick, float(vic_ctx["X"]), float(vic_ctx["Y"]))
            for k, v in util_att.items():
                entry[f"att_{k}"] = v
            for k, v in util_vic.items():
                entry[f"vic_{k}"] = v

        st.session_state.labels[st.session_state.idx] = entry
        st.success("✅ Etiquetas + contexto guardados para esta kill")

    st.markdown("---")
    if st.session_state.labels:
        st.markdown("### 🧾 Vista previa CSV de entrenamiento")
        df_out = pd.DataFrame.from_dict(st.session_state.labels, orient="index").sort_index()
        st.dataframe(df_out, use_container_width=True)
        st.download_button(
            "⬇️ Descargar CSV (features_labeled_context.csv)",
            data=df_out.to_csv(index=False).encode("utf-8"),
            file_name="features_labeled_context.csv",
            mime="text/csv"
        )
    else:
        st.info("Aún no guardaste etiquetas.")
else:
    st.info("👆 Subí **kills.parquet** y **ticks.parquet** para comenzar.")
