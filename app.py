import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD

try:
    from streamlit_drawable_canvas import st_canvas
    HAS_CANVAS = True
except Exception:
    HAS_CANVAS = False

st.set_page_config(page_title="MNIST Neural Network Designer", layout="wide")
np.random.seed(42)


@st.cache_data(show_spinner=False)
def load_data():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train_proc = x_train.reshape(-1, 784).astype("float32") / 255.0
    x_test_proc = x_test.reshape(-1, 784).astype("float32") / 255.0
    y_train_onehot = to_categorical(y_train, 10)
    y_test_onehot = to_categorical(y_test, 10)
    return (x_train, y_train, x_train_proc, y_train_onehot), (x_test, y_test, x_test_proc, y_test_onehot)


def build_model(n1: int, n2: int, n3: int, learning_rate: float) -> Sequential:
    model = Sequential(
        [
            Dense(n1, input_dim=784, activation="relu"),
            Dense(n2, activation="relu"),
            Dense(n3, activation="relu"),
            Dense(10, activation="softmax"),
        ]
    )
    model.compile(loss="mse", optimizer=SGD(learning_rate=learning_rate), metrics=["accuracy"])
    return model


def format_summary(model: Sequential) -> str:
    buffer = io.StringIO()
    model.summary(print_fn=lambda x: buffer.write(x + "\n"))
    return buffer.getvalue()


def predict_dataframe(model: Sequential, flat_image: np.ndarray) -> pd.DataFrame:
    probs = model.predict(flat_image, verbose=0)[0]
    labels = [str(i) for i in range(10)]
    return pd.DataFrame({"label": labels, "probability": probs})


def canvas_to_array(image_data) -> np.ndarray:
    if image_data is None:
        return None
    image = Image.fromarray(image_data.astype("uint8"))
    image = image.convert("L")
    image = ImageOps.invert(image)
    image = image.resize((28, 28), Image.LANCZOS)
    arr = np.array(image).reshape(1, 784) / 255.0
    return arr


def train_and_store(params, x_train, y_train):
    model = build_model(params["n1"], params["n2"], params["n3"], params["lr"])
    history = model.fit(
        x_train,
        y_train,
        validation_split=params["validation_split"],
        epochs=int(params["epochs"]),
        batch_size=int(params["batch_size"]),
        verbose=0,
    )
    st.session_state.model = model
    st.session_state.history = history.history


def ensure_state():
    if "model" not in st.session_state:
        st.session_state.model = None
    if "history" not in st.session_state:
        st.session_state.history = None


def main():
    ensure_state()
    st.title("Design your MNIST neural network (Streamlit)")
    st.write("A Streamlit recreation of the dense-network notebook: adjust the architecture, train, and test on MNIST.")

    (x_train_img, y_train_raw, x_train, y_train), (x_test_img, y_test_raw, x_test, y_test) = load_data()
    st.info(f"Training samples: {len(x_train)} | Test samples: {len(x_test)}")

    with st.sidebar:
        st.header("Network architecture")
        n1 = st.slider("Hidden layer 1 units", min_value=4, max_value=512, value=20, step=1)
        n2 = st.slider("Hidden layer 2 units", min_value=4, max_value=512, value=20, step=1)
        n3 = st.slider("Hidden layer 3 units", min_value=4, max_value=512, value=20, step=1)

        st.header("Training settings")
        lr = st.select_slider(
            "Learning rate",
            options=[0.001, 0.005, 0.01, 0.02, 0.05, 0.087, 0.1, 0.2, 0.3],
            value=0.087,
        )
        epochs = st.number_input("Epochs", min_value=1, max_value=50, value=10, step=1)
        batch_size = st.select_slider("Batch size", options=[32, 64, 100, 128, 256], value=100)
        validation_split = st.slider("Validation split", min_value=0.05, max_value=0.2, value=0.1, step=0.01)

        st.divider()
        train_btn = st.button("Train / retrain", type="primary")

    cols = st.columns(2)
    with cols[0]:
        st.subheader("Training sample preview")
        idx = st.slider("Choose a training image", min_value=0, max_value=len(x_train_img) - 1, value=0, key="train_idx")
        st.image(x_train_img[idx], width=200, clamp=True)
        st.caption(f"Label: {y_train_raw[idx]}")

    with cols[1]:
        st.subheader("Model summary")
        if st.session_state.model is not None:
            st.text(format_summary(st.session_state.model))
        else:
            st.info("Train a model to see the Keras summary.")

    if train_btn:
        params = {"n1": n1, "n2": n2, "n3": n3, "lr": float(lr), "epochs": epochs, "batch_size": batch_size, "validation_split": float(validation_split)}
        with st.spinner("Training model..."):
            train_and_store(params, x_train, y_train)
        st.success("Training complete.")

    model = st.session_state.model
    history = st.session_state.history

    if history:
        st.subheader("Training curves")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3))
        axes[0].plot(history.get("loss", []), label="loss")
        if "val_loss" in history:
            axes[0].plot(history["val_loss"], label="val_loss")
        axes[0].set_title("Loss")
        axes[0].legend()
        axes[1].plot(history.get("accuracy", []), label="accuracy")
        if "val_accuracy" in history:
            axes[1].plot(history["val_accuracy"], label="val_accuracy")
        axes[1].set_title("Accuracy")
        axes[1].legend()
        st.pyplot(fig)

    if model is not None:
        st.subheader("Evaluate on test set")
        loss, acc = model.evaluate(x_test, y_test, verbose=0)
        cols_eval = st.columns(3)
        cols_eval[0].metric("Test accuracy", f"{acc * 100:.2f}%")
        cols_eval[1].metric("Test loss", f"{loss:.4f}")
        cols_eval[2].write("")

        st.subheader("Try a test image")
        test_idx = st.slider("Pick a test image", min_value=0, max_value=len(x_test_img) - 1, value=0, key="test_idx")
        probs = predict_dataframe(model, x_test[test_idx : test_idx + 1])
        show_cols = st.columns([1, 2])
        with show_cols[0]:
            st.image(x_test_img[test_idx], width=200, clamp=True)
            st.caption(f"Ground truth: {y_test_raw[test_idx]}")
        with show_cols[1]:
            st.bar_chart(probs.set_index("label"))

        st.subheader("Draw a digit")
        if not HAS_CANVAS:
            st.info("Install streamlit-drawable-canvas to enable drawing (pip install streamlit-drawable-canvas).")
        else:
            canvas_result = st_canvas(
                fill_color="#000000",
                stroke_width=12,
                stroke_color="#ffffff",
                background_color="#000000",
                width=280,
                height=280,
                drawing_mode="freedraw",
                key="canvas",
            )
            if canvas_result.image_data is not None:
                draw_array = canvas_to_array(canvas_result.image_data)
                if draw_array is not None:
                    draw_probs = predict_dataframe(model, draw_array)
                    cols_draw = st.columns([1, 2])
                    with cols_draw[0]:
                        st.image(canvas_result.image_data.astype("uint8"), width=200, clamp=True)
                    with cols_draw[1]:
                        st.bar_chart(draw_probs.set_index("label"))
    else:
        st.warning("Set your parameters and train the model to start evaluating and predicting.")


if __name__ == "__main__":
    main()
