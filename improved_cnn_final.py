import gzip
import struct
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models, optimizers
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# ---------------------------------------
# 1. Load MNIST dataset
# ---------------------------------------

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


x_train = load_images("train-images-idx3-ubyte.gz")
y_train = load_labels("train-labels-idx1-ubyte.gz")
x_test = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")


# Normalize images to [0, 1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add channel dimension
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)


# ---------------------------------------
# 2. Build Improved CNN
# ---------------------------------------

model = models.Sequential([

    layers.Input(shape=(28, 28, 1)),

    # Convolution block 1
    layers.Conv2D(32, 3, padding="same"),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D(pool_size=2),

    # Convolution block 2
    layers.Conv2D(64, 3, padding="same"),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.MaxPooling2D(pool_size=2),

    # Convolution block 3
    layers.Conv2D(128, 3, padding="same"),
    layers.BatchNormalization(),
    layers.Activation("relu"),

    # Classification block
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(10, activation="softmax")
])


# ---------------------------------------
# 3. Compile model
# ---------------------------------------

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ---------------------------------------
# 4. Train model
# ---------------------------------------

start_time = time.time()

history = model.fit(
    x_train,
    y_train,
    epochs=4,
    batch_size=128,
    verbose=1
)

training_time = time.time() - start_time


# ---------------------------------------
# 5. Evaluate model
# ---------------------------------------

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("\nImproved CNN Results")
print("--------------------")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Training Time:", round(training_time, 2), "seconds")


# ---------------------------------------
# 6. Save model
# ---------------------------------------

model.save("improved_cnn.keras")


# ---------------------------------------
# 7. Predictions and confusion matrix
# ---------------------------------------

predictions = model.predict(x_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues", values_format="d")

plt.title("Improved CNN - Confusion Matrix")
plt.tight_layout()
plt.savefig("improved_confusion_matrix.png")
plt.show()


# ---------------------------------------
# 8. Handwritten digit predictions
# ---------------------------------------

plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].squeeze(), cmap="gray")
    plt.title(f"True: {y_test[i]}\nPred: {y_pred[i]}")
    plt.axis("off")

plt.suptitle("Improved CNN - Handwritten Digits")
plt.tight_layout()
plt.savefig("improved_handwritten_digits.png")
plt.show()


# ---------------------------------------
# 9. Training accuracy
# ---------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.title("Improved CNN - Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("improved_training_accuracy.png")
plt.show()


# ---------------------------------------
# 10. Training loss
# ---------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    marker="o",
    label="Training Loss"
)

plt.title("Improved CNN - Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("improved_training_loss.png")
plt.show()


print("\nAll Improved CNN plots have been saved.")
