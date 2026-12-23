import gzip
import struct
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras import layers, models, optimizers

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


# Load MNIST
x_train = load_images("train-images-idx3-ubyte.gz")
y_train = load_labels("train-labels-idx1-ubyte.gz")
x_test = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")

# Preprocessing
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

# CNN 4-layer - Case 1 (Table 3)
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.ZeroPadding2D(padding=1),
    layers.Conv2D(6, kernel_size=3, strides=2,
                  dilation_rate=1, padding="valid",
                  activation="relu"),

    layers.ZeroPadding2D(padding=1),
    layers.Conv2D(12, kernel_size=3, strides=2,
                  dilation_rate=1, padding="valid",
                  activation="relu"),

    layers.ZeroPadding2D(padding=1),
    layers.Conv2D(24, kernel_size=3, strides=2,
                  dilation_rate=1, padding="valid",
                  activation="relu"),

    layers.ZeroPadding2D(padding=1),
    layers.Conv2D(32, kernel_size=3, strides=2,
                  dilation_rate=1, padding="valid",
                  activation="relu"),

    layers.Flatten(),
    layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.01),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Training
start_time = time.time()

history = model.fit(
    x_train,
    y_train,
    epochs=4,
    batch_size=128,
    verbose=1
)

training_time = time.time() - start_time

# Evaluation
test_loss, test_accuracy = model.evaluate(
    x_test, y_test, verbose=0
)

print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Training Time:", round(training_time, 2), "seconds")

# Prediction
y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)

# Save model
model.save("cnn4l_case1.keras")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues", values_format="d")
plt.title("CNN 4L - Case 1 Confusion Matrix")
plt.tight_layout()
plt.savefig("cnn4l_case1_confusion_matrix.png")
plt.show()

# Handwritten digit samples
plt.figure(figsize=(10, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].squeeze(), cmap="gray")
    plt.title(f"Actual: {y_test[i]}\nPredicted: {y_pred[i]}")
    plt.axis("off")

plt.tight_layout()
plt.savefig("cnn4l_case1_handwritten_digits.png")
plt.show()

# Training Accuracy
plt.figure()
plt.plot(history.history["accuracy"])
plt.title("CNN 4L - Case 1 Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)
plt.tight_layout()
plt.savefig("cnn4l_case1_training_accuracy.png")
plt.show()

# Training Loss
plt.figure()
plt.plot(history.history["loss"])
plt.title("CNN 4L - Case 1 Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("cnn4l_case1_training_loss.png")
plt.show()
