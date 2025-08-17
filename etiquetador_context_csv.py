import streamlit as st
import pandas as pd

st.set_page_config(page_title="Tacticore – Etiquetador con Contexto", layout="wide")
st.title("🎯 Tacticore: Etiquetador de Kills con Contexto (Atacante y Víctima)")

st.markdown("""
Subí **kills.parquet** y **ticks.parquet**.
- *kills.parquet* debe tener (al menos): `tick`, `round_num`, `attacker_steamid`, `attacker_name`, `victim_steamid`, `victim_name`, `weapon`, `headshot` (si está).
- *ticks.parquet* debe tener (al menos): `tick`, `steamid`, `name`, `health`, `place`, `side`, `X`, `Y`, `Z`, `round_num`.
""")

kills_file = st.file_uploader("📤 Subí kills.parquet", type=["parquet"], key="kills")
ticks_file = st.file_uploader("📤 Subí ticks.parquet", type=["parquet"], key="ticks")

# almacén temporal de etiquetas en sesión
if "labels" not in st.session_state:
    st.session_state.labels = {}  # key = index kill, value = dict con etiquetas y contexto

def nearest_context(df_ticks: pd.DataFrame, steamid: int, target_tick: int):
    """
    Devuelve la fila de ticks más cercana al tick objetivo (prioriza <= target_tick).
    Si no hay <=, devuelve la >= más cercana. Si no hay nada, None.
    """
    sub = df_ticks[df_ticks["steamid"] == steamid]
    if sub.empty:
        return None
    # Orden por tick para búsqueda eficiente
    sub = sub.sort_values("tick")
    # primero intentamos el último tick <= target
    prev = sub[sub["tick"] <= target_tick]
    if not prev.empty:
        return prev.iloc[-1]
    # sino, el primer tick >= target
    nxt = sub[sub["tick"] >= target_tick]
    if not nxt.empty:
        return nxt.iloc[0]
    return None

if kills_file and ticks_file:
    try:
        df_kills = pd.read_parquet(kills_file)
        df_ticks = pd.read_parquet(ticks_file)
    except Exception as e:
        st.error(f"No pude leer los parquet: {e}")
        st.stop()

    # Validación mínima de columnas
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

    st.success(f"✅ Cargadas {len(df_kills)} kills y {len(df_ticks)} filas de ticks.")
    st.write("Sugerencia: usá las flechas o el slider para navegar evento por evento.")

    # Navegación de kills
    if "idx" not in st.session_state:
        st.session_state.idx = 0

    cols_nav = st.columns([1, 6, 1])
    with cols_nav[0]:
        if st.button("⬅️ Anterior") and st.session_state.idx > 0:
            st.session_state.idx -= 1
    with cols_nav[2]:
        if st.button("Siguiente ➡️") and st.session_state.idx < len(df_kills) - 1:
            st.session_state.idx += 1

    st.session_state.idx = st.slider("Ir a kill #", 0, len(df_kills) - 1, st.session_state.idx)

    row = df_kills.iloc[st.session_state.idx]
    tick = int(row["tick"])
    rnd = int(row["round_num"])
    attacker_id = int(row["attacker_steamid"])
    victim_id = int(row["victim_steamid"])

    st.subheader(f"🔫 Kill {st.session_state.idx + 1}/{len(df_kills)} – Ronda {rnd} – Tick {tick}")
    st.markdown(f"**Atacante:** {row.get('attacker_name','')} | **Víctima:** {row.get('victim_name','')} | **Arma:** {row.get('weapon','?')} | **HS:** {row.get('headshot', 'n/a')}")

    # Buscar contexto cercano para atacante y víctima
    attacker_ctx = nearest_context(df_ticks, attacker_id, tick)
    victim_ctx   = nearest_context(df_ticks, victim_id,   tick)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 🟦 Atacante")
        if attacker_ctx is not None:
            st.write({
                "name": attacker_ctx["name"],
                "place": attacker_ctx["place"],
                "side": attacker_ctx["side"],
                "health": attacker_ctx["health"],
                "X": float(attacker_ctx["X"]),
                "Y": float(attacker_ctx["Y"]),
                "Z": float(attacker_ctx["Z"]),
                "tick_ctx": int(attacker_ctx["tick"]),
            })
        else:
            st.warning("Sin contexto para atacante (no se encontró tick cercano).")

        attacker_label = st.selectbox(
            "Etiqueta atacante",
            ["", "buena_decision", "mala_decision", "preciso", "impreciso", "buen_posicionamiento", "mal_posicionamiento", "otro"],
            key=f"att_label_{st.session_state.idx}"
        )

    with c2:
        st.markdown("### 🟥 Víctima")
        if victim_ctx is not None:
            st.write({
                "name": victim_ctx["name"],
                "place": victim_ctx["place"],
                "side": victim_ctx["side"],
                "health": victim_ctx["health"],
                "X": float(victim_ctx["X"]),
                "Y": float(victim_ctx["Y"]),
                "Z": float(victim_ctx["Z"]),
                "tick_ctx": int(victim_ctx["tick"]),
            })
        else:
            st.warning("Sin contexto para víctima (no se encontró tick cercano).")

        victim_label = st.selectbox(
            "Etiqueta víctima",
            ["", "expuesto", "sin_cobertura", "buena_posicion", "error", "otro"],
            key=f"vic_label_{st.session_state.idx}"
        )

    # Guardar etiquetas en memoria
    if st.button("💾 Guardar etiquetas de esta kill"):
        st.session_state.labels[st.session_state.idx] = {
            "tick": tick,
            "round_num": rnd,
            "weapon": row.get("weapon", ""),
            "headshot": row.get("headshot", ""),

            "attacker_steamid": attacker_id,
            "attacker_name": row.get("attacker_name", ""),
            "attacker_label": attacker_label,
            "attacker_health": (None if attacker_ctx is None else attacker_ctx["health"]),
            "attacker_place":  (None if attacker_ctx is None else attacker_ctx["place"]),
            "attacker_side":   (None if attacker_ctx is None else attacker_ctx["side"]),
            "attacker_X":      (None if attacker_ctx is None else float(attacker_ctx["X"])),
            "attacker_Y":      (None if attacker_ctx is None else float(attacker_ctx["Y"])),
            "attacker_Z":      (None if attacker_ctx is None else float(attacker_ctx["Z"])),

            "victim_steamid": victim_id,
            "victim_name": row.get("victim_name", ""),
            "victim_label": victim_label,
            "victim_health": (None if victim_ctx is None else victim_ctx["health"]),
            "victim_place":  (None if victim_ctx is None else victim_ctx["place"]),
            "victim_side":   (None if victim_ctx is None else victim_ctx["side"]),
            "victim_X":      (None if victim_ctx is None else float(victim_ctx["X"])),
            "victim_Y":      (None if victim_ctx is None else float(victim_ctx["Y"])),
            "victim_Z":      (None if victim_ctx is None else float(victim_ctx["Z"])),
        }
        st.success("Etiquetas guardadas para esta kill ✅")

    st.markdown("---")

    # Vista previa de lo etiquetado hasta ahora
    if st.session_state.labels:
        st.markdown("### 🧾 Etiquetas guardadas (vista previa)")
        df_labels = pd.DataFrame.from_dict(st.session_state.labels, orient="index").sort_index()
        st.dataframe(df_labels, use_container_width=True)
        st.download_button(
            "⬇️ Descargar CSV para entrenamiento (features_labeled_context.csv)",
            data=df_labels.to_csv(index=False).encode("utf-8"),
            file_name="features_labeled_context.csv",
            mime="text/csv"
        )
    else:
        st.info("Aún no guardaste etiquetas. Etiquetá una kill y tocá **Guardar etiquetas**.")
else:
    st.info("👆 Subí **kills.parquet** y **ticks.parquet** para comenzar.")
