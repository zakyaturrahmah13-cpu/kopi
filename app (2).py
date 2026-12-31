import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Klasifikasi Kopi Arabika",
    page_icon="☕",
    layout="centered"
)

st.title("☕ Klasifikasi Cacat Biji Kopi Arabika")
st.write(
    "Sistem klasifikasi biji kopi Arabika normal "
    "dan cacat menggunakan metode CNN."
)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model_kopi_arabika.keras",
        compile=False
    )


@st.cache_data
def load_classes():
    with open("class_names.json", "r", encoding="utf-8") as f:
        return json.load(f)


try:
    model = load_model()
    class_names = load_classes()
except Exception as e:
    st.error("Gagal memuat model atau nama kelas.")
    st.exception(e)
    st.stop()


st.success("Model berhasil dimuat!")

file = st.file_uploader(
    "Upload gambar biji kopi Arabika",
    type=["jpg", "jpeg", "png"]
)

if file is not None:
    image = ImageOps.exif_transpose(
        Image.open(file)
    ).convert("RGB")

    st.image(
        image,
        caption="Gambar yang diunggah",
        use_container_width=True
    )

    img = np.array(image)
    img = tf.image.resize(img, (224, 224)).numpy()

    prediction = model.predict(
        np.expand_dims(img, axis=0),
        verbose=0
    )[0]

    index = int(np.argmax(prediction))

    st.subheader("Hasil Klasifikasi")

    if index == 0:
        st.error("Hasil: Arabica Cacat")
    else:
        st.success("Hasil: Arabica Normal")

    st.metric(
        "Tingkat Keyakinan",
        f"{prediction[index] * 100:.2f}%"
    )

    st.write("Detail hasil prediksi:")

    for name, value in zip(class_names, prediction):
        st.write(f"{name}: {value * 100:.2f}%")
