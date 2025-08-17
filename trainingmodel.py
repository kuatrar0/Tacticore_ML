import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from lightgbm import LGBMClassifier
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Cargar datos
df = pd.read_parquet("features_labeled.parquet")
df["target"] = df["label"].apply(lambda x: 1 if "error" in x else 0)


# --- 2. Definir features
features = ['preaim_angle', 'velocity', 'enemy_visible', 'utility_used', 'distance_peek']
X = df[features]
y = df["target"]
print("📊 Verificando features y tipos:")
print(X.dtypes)
print(X.head())
print("✔️ Cantidad de datos:", len(X))

# --- 3. Dividir en entrenamiento y test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 4. Entrenar modelo
model = LGBMClassifier(n_estimators=100, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# --- 5. Evaluar
y_pred = model.predict(X_test)
print("\n🔍 Reporte de clasificación:\n")
print(classification_report(y_test, y_pred, digits=3))

# --- 6. Matriz de confusión
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Good", "Error"], yticklabels=["Good", "Error"])
plt.title("Matriz de Confusión")
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.savefig("confusion_matrix.png")
print("📸 Matriz de confusión guardada como confusion_matrix.png")

# --- 7. Guardar modelo
joblib.dump(model, "tacticore_model_v1.pkl")
print("✅ Modelo guardado como tacticore_model_v1.pkl")
input("Presioná ENTER para cerrar...")
