import gzip
import struct
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models, optimizers
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


np.random.seed(42)
tf.random.set_seed(42)

DATA_DIR = Path(__file__).resolve().parent / "Data"

def load_images(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        _, count, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(count, rows, cols)


def load_labels(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        _, count = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


try:
    # Load MNIST
    x_train = load_images("train-images-idx3-ubyte.gz")
    y_train = load_labels("train-labels-idx1-ubyte.gz")
    x_test = load_images("t10k-images-idx3-ubyte.gz")
    y_test = load_labels("t10k-labels-idx1-ubyte.gz")

    # Normalize data
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    print("Training data shape:", x_train.shape)
    print("Test data shape:", x_test.shape)

    # CNN_3L - Case 4
    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),

        # Layer 1: 8 filters, kernel 3, stride 3, padding 1
        layers.ZeroPadding2D(padding=1),
        layers.Conv2D(
            8,
            kernel_size=3,
            strides=3,
            dilation_rate=1,
            padding="valid",
            activation="relu"
        ),

        # Layer 2: 16 filters, kernel 3, stride 3, padding 1
        layers.ZeroPadding2D(padding=1),
        layers.Conv2D(
            16,
            kernel_size=3,
            strides=3,
            dilation_rate=1,
            padding="valid",
            activation="relu"
        ),

        # Layer 3: 32 filters, kernel 3, stride 3, padding 1
        layers.ZeroPadding2D(padding=1),
        layers.Conv2D(
            32,
            kernel_size=3,
            strides=3,
            dilation_rate=1,
            padding="valid",
            activation="relu"
        ),

        layers.Flatten(),
        layers.Dense(10, activation="softmax")
    ])

    # Compile
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.01),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # Train
    start_time = time.time()

    history = model.fit(
        x_train,
        y_train,
        epochs=4,
        batch_size=128,
        verbose=1
    )

    training_time = time.time() - start_time

    # Evaluate
    test_loss, test_accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=0
    )

    print("\n========== CASE 4 RESULTS ==========")
    print("Test Loss:", round(test_loss, 4))
    print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
    print("Training Time:", round(training_time, 2), "seconds")

    # Predictions and confusion matrix
    predictions = model.predict(x_test, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)

    cm = confusion_matrix(y_test, predicted_labels)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=range(10)
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title("CNN_3L Case 4 - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("case4_confusion_matrix.png", dpi=300)
    plt.show()

    # Handwritten digit samples
    plt.figure(figsize=(10, 4))

    for digit in range(10):
        index = np.where(y_test == digit)[0][0]
        plt.subplot(2, 5, digit + 1)
        plt.imshow(x_test[index].squeeze(), cmap="gray")
        plt.title(f"Digit: {digit}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("case4_handwritten_digits.png", dpi=300)
    plt.show()

    # Training accuracy
    plt.figure(figsize=(7, 5))
    plt.plot(history.history["accuracy"], marker="o")
    plt.title("CNN_3L Case 4 - Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("case4_training_accuracy.png", dpi=300)
    plt.show()

    # Training loss
    plt.figure(figsize=(7, 5))
    plt.plot(history.history["loss"], marker="o")
    plt.title("CNN_3L Case 4 - Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("case4_training_loss.png", dpi=300)
    plt.show()

    # Save model
    model.save("case4_cnn.keras")

    print("\nCase 4 model and plots saved successfully.")

except Exception as e:
    print("Error:", e)
