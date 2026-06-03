import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
import joblib
import os

print(" Leyendo archivo entrenamiento.csv...")
df = pd.read_csv('entrenamiento.csv', encoding='utf-8')
print(f" Datos cargados: {len(df)} ejemplos")

X = df['texto']
y = df['categoria']

print("Entrenando modelo SVM...")
# Corregido: quitamos stop_words o usamos None
modelo = make_pipeline(
    TfidfVectorizer(ngram_range=(1,2)),  # Sin stop_words para evitar error
    LinearSVC(C=1.0, class_weight='balanced', dual='auto')
)

modelo.fit(X, y)
print(" Modelo entrenado")

print(" Guardando modelo en modelo/clasificador_svm.pkl...")
os.makedirs('modelo', exist_ok=True)
joblib.dump(modelo, 'modelo/clasificador_svm.pkl')
print(" Modelo guardado exitosamente")

# Verificar que se guardó
if os.path.exists('modelo/clasificador_svm.pkl'):
    tamaño = os.path.getsize('modelo/clasificador_svm.pkl')
    print(f" Archivo creado: modelo/clasificador_svm.pkl ({tamaño} bytes)")
else:
    print(" Error: No se pudo guardar el archivo")

# Prueba rápida
test_text = "gasté 50 mil en cine"
pred = modelo.predict([test_text])[0]
print(f" Prueba: '{test_text}' → {pred}")

test_text2 = "hacer informe el viernes"
pred2 = modelo.predict([test_text2])[0]
print(f" Prueba: '{test_text2}' → {pred2}")
