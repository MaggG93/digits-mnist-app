import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ----------------------------------------------------------------------
# CONFIGURACIÓN: cambia aquí la ruta de tu modelo
# ----------------------------------------------------------------------
MODEL_PATH = "mnist_model.keras"
CLASES = [str(i) for i in range(10)]

st.set_page_config(page_title="Clasificador de dígitos", page_icon="🔢")


@st.cache_resource
def cargar_modelo(ruta):
    from tensorflow import keras
    # compile=False: solo necesitamos predecir, evita avisos del optimizador
    return keras.models.load_model(ruta, compile=False)


def preprocesar(img: Image.Image, input_shape):
    """Convierte la imagen subida al formato que espera el modelo."""
    # Tamaño y canales esperados según el modelo
    # input_shape ej.: (None, 28, 28, 1) o (None, 784)
    if len(input_shape) == 4:
        _, h, w, c = input_shape
    elif len(input_shape) == 2:
        h = w = int(np.sqrt(input_shape[1]))
        c = 1
    else:
        h, w, c = 28, 28, 1

    gris = ImageOps.grayscale(img)

    # MNIST: dígito blanco sobre fondo negro. Si la imagen es
    # fondo claro, la invertimos automáticamente.
    if np.array(gris).mean() > 127:
        gris = ImageOps.invert(gris)

    gris = gris.resize((w, h))
    arr = np.array(gris, dtype="float32") / 255.0

    if c == 3:
        arr = np.stack([arr] * 3, axis=-1)
    else:
        arr = arr[..., np.newaxis]

    if len(input_shape) == 2:
        arr = arr.reshape(1, -1)
    else:
        arr = arr[np.newaxis, ...]

    return arr, gris


def a_probabilidades(salida):
    """Si el modelo devuelve logits, aplica softmax."""
    salida = np.asarray(salida).flatten()
    if salida.min() < 0 or not np.isclose(salida.sum(), 1.0, atol=1e-3):
        e = np.exp(salida - salida.max())
        return e / e.sum()
    return salida


# ----------------------------------------------------------------------
# INTERFAZ
# ----------------------------------------------------------------------
st.title("🔢 Clasificador de dígitos")
st.write("Sube una imagen de un dígito y mira las confianzas del modelo.")

try:
    modelo = cargar_modelo(MODEL_PATH)
except Exception as e:
    st.error(f"No se pudo cargar el modelo en '{MODEL_PATH}': {e}")
    st.stop()

archivo = st.file_uploader("Sube la imagen del dígito", type=["png", "jpg", "jpeg", "bmp"])

if archivo is not None:
    imagen = Image.open(archivo)
    entrada, procesada = preprocesar(imagen, modelo.input_shape)

    col1, col2 = st.columns(2)
    col1.image(imagen, caption="Imagen original", use_container_width=True)
    col2.image(procesada, caption="Imagen preprocesada", use_container_width=True, clamp=True)

    probs = a_probabilidades(modelo.predict(entrada, verbose=0))
    pred = int(np.argmax(probs))

    st.subheader(f"Predicción: **{CLASES[pred]}**  ({probs[pred] * 100:.2f}% de confianza)")

    df = pd.DataFrame({"Dígito": CLASES, "Confianza": probs}).set_index("Dígito")
    st.bar_chart(df)

    with st.expander("Ver valores"):
        st.dataframe(df.style.format("{:.4f}"))