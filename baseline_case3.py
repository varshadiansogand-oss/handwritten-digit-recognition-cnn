import gzip
import struct
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models, optimizers
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# MNIST data folder
DATA_DIR = Path(__file__).resolve().parent / "Data"

# Load images
def load_images(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)

    return images.reshape(count, rows, cols)


# Load labels
def load_labels(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)

    return labels


try:
    # Step 1: Load MNIST
    x_train = load_images("train-images-idx3-ubyte.gz")
    y_train = load_labels("train-labels-idx1-ubyte.gz")

    x_test = load_images("t10k-images-idx3-ubyte.gz")
    y_test = load_labels("t10k-labels-idx1-ubyte.gz")

    print("MNIST loaded successfully.")
    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Test images:", x_test.shape)
    print("Test labels:", y_test.shape)

    # Step 2: Normalize images to [0, 1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    print("Normalized training shape:", x_train.shape)
    print("Normalized test shape:", x_test.shape)

    # Step 3: CNN_3L - Case 3
    # Feature maps: 12-24-32
    # Kernel: 5x5
    # Stride: 2
    # Dilation: 1
    # Padding: 2

    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),

        layers.ZeroPadding2D(padding=2),
        layers.Conv2D(
            12,
            kernel_size=5,
            strides=2,
            padding="valid",
            dilation_rate=1,
            activation="relu"
        ),

        layers.ZeroPadding2D(padding=2),
        layers.Conv2D(
            24,
            kernel_size=5,
            strides=2,
            padding="valid",
            dilation_rate=1,
            activation="relu"
        ),

        layers.ZeroPadding2D(padding=2),
        layers.Conv2D(
            32,
            kernel_size=5,
            strides=2,
            padding="valid",
            dilation_rate=1,
            activation="relu"
        ),

        layers.Flatten(),
        layers.Dense(10, activation="softmax")
    ])

    # Step 4: Compile model
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.01),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("\nCNN_3L Case 3 Model Summary:")
    model.summary()

    # Step 5: Train model
    # Batch size 128 is an implementation choice.
    # The paper specifies learning rate 0.01 and max epochs 4.

    print("\nStarting training...")

    start_time = time.perf_counter()

    history = model.fit(
        x_train,
        y_train,
        epochs=4,
        batch_size=128,
        verbose=1
    )

    training_time = time.perf_counter() - start_time

    # Step 6: Evaluate model
    print("\nEvaluating model on test data...")

    test_loss, test_accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=1
    )

    print("\nFinal Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Training Time: {training_time:.2f} seconds")

    # Step 7: Predict test images
    y_pred_prob = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Step 8: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(9, 9))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=np.arange(10)
    )

    display.plot(
        cmap="Blues",
        ax=ax,
        values_format="d"
    )

    plt.title("CNN_3L Case 3 - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("baseline_confusion_matrix.png", dpi=300)
    plt.show()

    # Step 9: Display handwritten digits
    fig, axes = plt.subplots(2, 5, figsize=(10, 5))

    for digit in range(10):
        index = np.where(y_train == digit)[0][0]

        axes.flat[digit].imshow(
            x_train[index].squeeze(),
            cmap="gray"
        )

        axes.flat[digit].set_title(f"Digit: {digit}")
        axes.flat[digit].axis("off")

    plt.suptitle("MNIST Handwritten Digits")
    plt.tight_layout()
    plt.savefig("mnist_handwritten_digits.png", dpi=300)
    plt.show()

    # Step 10: Training Accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["accuracy"],
        marker="o",
        label="Training Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN_3L Case 3 - Training Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("baseline_training_accuracy.png", dpi=300)
    plt.show()

    # Step 11: Training Loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        marker="o",
        label="Training Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CNN_3L Case 3 - Training Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("baseline_training_loss.png", dpi=300)
    plt.show()

    # Step 12: Save model
    model.save("baseline_cnn.keras")

    print("\nModel saved successfully.")
    print("All figures saved successfully.")

except FileNotFoundError as error:
    print("MNIST file not found!")
    print("Data folder:", DATA_DIR)
    print("Details:", error)

except Exception as error:
    print("Program error:")
    print(error)
