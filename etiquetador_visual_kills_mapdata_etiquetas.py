import streamlit as st
import pandas as pd
import json
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

# Configuración de página
st.set_page_config(page_title="Etiquetador visual de jugadas - Tacticore", layout="centered")
st.title("🏷️ Etiquetador visual de jugadas - Tacticore")

# Cargar kills.parquet
uploaded_file = st.file_uploader("📁 Subí el archivo kills.parquet", type=["parquet"])

if uploaded_file:
    df = pd.read_parquet(uploaded_file)
    st.success(f"✅ Archivo cargado: {uploaded_file.name} – {len(df)} eventos")

    # Inicializar sesión si no está
    if "labels" not in st.session_state:
        st.session_state.labels = [""] * len(df)

    # Cargar mapa y coordenadas
    map_data_path = "maps/map-data.json"
    if os.path.exists(map_data_path):
        with open(map_data_path, "r") as f:
            map_data = json.load(f)
    else:
        st.warning("⚠️ No se encontró map-data.json, se usarán valores por defecto.")
        map_data = {}

    # Slider para elegir jugada
    index = st.number_input("Seleccioná el índice de la jugada", min_value=0, max_value=len(df)-1, value=0)

    # Obtener jugada actual
    row = df.iloc[index]
    map_name = "de_mirage"  # forzamos mapa por ahora
    attacker_x = row["attacker_X"]
    attacker_y = row["attacker_Y"]
    victim_x = row["victim_X"]
    victim_y = row["victim_Y"]

    # Obtener escala y offset del mapa
    try:
        scale = map_data[map_name]["scale"]
        offset_x = map_data[map_name]["pos_x"]
        offset_y = map_data[map_name]["pos_y"]
    except:
        scale = 5
        offset_x = -3000
        offset_y = 3000
        st.warning("⚠️ Error leyendo 'scale' u 'offset'. Usando valores por defecto.")

    # Cargar imagen del mapa
    map_image_path = f"maps/{map_name}.png"
    if not os.path.exists(map_image_path):
        st.error(f"❌ No se encontró la imagen del mapa: {map_image_path}")
    else:
        img = mpimg.imread(map_image_path)

        # Coordenadas transformadas
        def transform_coords(x, y):
            map_x = (x - offset_x) / scale
            map_y = (offset_y - y) / scale  # invertido
            return map_x, map_y

        att_x, att_y = transform_coords(attacker_x, attacker_y)
        vic_x, vic_y = transform_coords(victim_x, victim_y)

        # Título de jugada
        st.markdown(f"### Jugada #{index} – Mapa: <span style='color:lime'>{map_name}</span>", unsafe_allow_html=True)
        headshot_icon = "💀 (Headshot)" if row["headshot"] else ""
        st.markdown(f"🧠 <strong>{row['attacker_name']}</strong> mató a <strong>{row['victim_name']}</strong> con <strong>{row['weapon']}</strong> {headshot_icon}", unsafe_allow_html=True)

        # Gráfico
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(img, extent=[0, img.shape[1], img.shape[0], 0])
        ax.scatter(att_x, att_y, color="blue", s=100, label="Atacante")
        ax.scatter(vic_x, vic_y, color="red", s=100, label="Víctima")
        ax.legend()
        ax.set_xticks([])
        ax.set_yticks([])
        st.pyplot(fig)

        # Etiquetar jugada actual
        st.markdown("### 🏷️ Etiquetar esta jugada")
        label_options = ["", "good", "error_crosspeek", "error_nade_usage", "otro_error"]
        current_label = st.session_state.labels[index]

        new_label = st.selectbox("Seleccioná etiqueta:", label_options, index=label_options.index(current_label) if current_label in label_options else 0, key=f"label_select_{index}")
        st.session_state.labels[index] = new_label

        # Exportar CSV
        st.markdown("### 💾 Exportar jugadas etiquetadas")
        df["label"] = st.session_state.labels
        output_name = st.text_input("Nombre del archivo de salida", value="kills_etiquetadas.csv")

        if st.button("📤 Exportar CSV"):
            df.to_csv(output_name, index=False)
            st.success(f"Archivo exportado como {output_name}")
            st.download_button("⬇️ Descargar archivo", data=df.to_csv(index=False), file_name=output_name, mime="text/csv")
