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
# 2. Custom convolution layer
# Supports stride > 1 and dilation > 1
# ---------------------------------------

@tf.keras.utils.register_keras_serializable()
class CustomConv2D(layers.Layer):

    def __init__(
        self,
        filters,
        kernel_size,
        strides=1,
        dilation_rate=1,
        padding=0,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.dilation_rate = dilation_rate
        self.padding = padding

    def build(self, input_shape):

        input_channels = int(input_shape[-1])

        self.kernel = self.add_weight(
            name="kernel",
            shape=(
                self.kernel_size,
                self.kernel_size,
                input_channels,
                self.filters
            ),
            initializer="glorot_uniform",
            trainable=True
        )

        self.bias = self.add_weight(
            name="bias",
            shape=(self.filters,),
            initializer="zeros",
            trainable=True
        )

        super().build(input_shape)

    def call(self, inputs):

        p = self.padding

        if p > 0:
            inputs = tf.pad(
                inputs,
                [[0, 0], [p, p], [p, p], [0, 0]]
            )

        patches = tf.image.extract_patches(
            images=inputs,
            sizes=[1, self.kernel_size, self.kernel_size, 1],
            strides=[1, self.strides, self.strides, 1],
            rates=[1, self.dilation_rate, self.dilation_rate, 1],
            padding="VALID"
        )

        kernel_flat = tf.reshape(
            self.kernel,
            [-1, self.filters]
        )

        outputs = tf.matmul(patches, kernel_flat)
        outputs = tf.nn.bias_add(outputs, self.bias)

        return outputs

    def get_config(self):

        config = super().get_config()

        config.update({
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "strides": self.strides,
            "dilation_rate": self.dilation_rate,
            "padding": self.padding
        })

        return config


# ---------------------------------------
# 3. Build CNN_4L Case 5
# ---------------------------------------

model = models.Sequential([

    layers.Input(shape=(28, 28, 1)),

    # Layer 1: 6 filters, 5x5, stride 1,
    # dilation 2, padding 2
    CustomConv2D(
        filters=6,
        kernel_size=5,
        strides=1,
        dilation_rate=2,
        padding=2
    ),
    layers.ReLU(),

    # Layer 2: 12 filters, 5x5, stride 2,
    # dilation 1, padding 2
    layers.ZeroPadding2D(padding=2),
    layers.Conv2D(
        filters=12,
        kernel_size=5,
        strides=2,
        padding="valid",
        dilation_rate=1
    ),
    layers.ReLU(),

    # Layer 3: 24 filters, 3x3, stride 2,
    # dilation 1, padding 1
    layers.ZeroPadding2D(padding=1),
    layers.Conv2D(
        filters=24,
        kernel_size=3,
        strides=2,
        padding="valid",
        dilation_rate=1
    ),
    layers.ReLU(),

    # Layer 4: 32 filters, 3x3, stride 2,
    # dilation 1, padding 1
    layers.ZeroPadding2D(padding=1),
    layers.Conv2D(
        filters=32,
        kernel_size=3,
        strides=2,
        padding="valid",
        dilation_rate=1
    ),
    layers.ReLU(),

    # Classification
    layers.Flatten(),
    layers.Dense(10, activation="softmax")
])


# ---------------------------------------
# 4. Compile model
# ---------------------------------------

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.01),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ---------------------------------------
# 5. Train model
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
# 6. Evaluate model
# ---------------------------------------

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("\nCNN 4L - Case 5 Results")
print("-----------------------")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Training Time:", round(training_time, 2), "seconds")


# ---------------------------------------
# 7. Save trained model
# ---------------------------------------

model.save("cnn4l_case5.keras")


# ---------------------------------------
# 8. Predictions and confusion matrix
# ---------------------------------------

predictions = model.predict(x_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(cmap="Blues", values_format="d")
plt.title("CNN 4L Case 5 - Confusion Matrix")
plt.tight_layout()
plt.savefig("cnn4l_case5_confusion_matrix.png")
plt.show()


# ---------------------------------------
# 9. Display sample handwritten digits
# ---------------------------------------

plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].squeeze(), cmap="gray")
    plt.title(
        f"True: {y_test[i]}\nPred: {y_pred[i]}"
    )
    plt.axis("off")

plt.suptitle("CNN 4L Case 5 - Handwritten Digit Predictions")
plt.tight_layout()
plt.savefig("cnn4l_case5_handwritten_digits.png")
plt.show()


# ---------------------------------------
# 10. Training accuracy plot
# ---------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.title("CNN 4L Case 5 - Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("cnn4l_case5_training_accuracy.png")
plt.show()


# ---------------------------------------
# 11. Training loss plot
# ---------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    marker="o",
    label="Training Loss"
)

plt.title("CNN 4L Case 5 - Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("cnn4l_case5_training_loss.png")
plt.show()

print("\nAll Case 5 plots have been saved.")
