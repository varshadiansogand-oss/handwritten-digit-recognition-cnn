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

# Custom convolution supporting stride and dilation together
@tf.keras.utils.register_keras_serializable(package="Custom")
class CustomConv2D(layers.Layer):
    def __init__(self, filters, kernel_size, strides=1,
                 dilation_rate=1, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.dilation_rate = dilation_rate

    def build(self, input_shape):
        channels = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(
                self.kernel_size * self.kernel_size * channels,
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
        patches = tf.image.extract_patches(
            images=inputs,
            sizes=[1, self.kernel_size, self.kernel_size, 1],
            strides=[1, self.strides, self.strides, 1],
            rates=[1, self.dilation_rate, self.dilation_rate, 1],
            padding="VALID"
        )

        shape = tf.shape(patches)
        batch_size = shape[0]
        out_height = shape[1]
        out_width = shape[2]

        patches = tf.reshape(
            patches,
            [-1, self.kernel_size * self.kernel_size *
             int(inputs.shape[-1])]
        )

        outputs = tf.matmul(patches, self.kernel)
        outputs = tf.nn.bias_add(outputs, self.bias)

        outputs = tf.reshape(
            outputs,
            [batch_size, out_height, out_width, self.filters]
        )

        return tf.nn.relu(outputs)

    def get_config(self):
        config = super().get_config()
        config.update({
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "strides": self.strides,
            "dilation_rate": self.dilation_rate
        })
        return config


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


# CNN 4-layer - Case 2 (Table 3)
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),

    # Layer 1: kernel=3, stride=2, dilation=2, padding=2
    layers.ZeroPadding2D(padding=2),
    CustomConv2D(
        filters=6,
        kernel_size=3,
        strides=2,
        dilation_rate=2
    ),

    # Layer 2: kernel=3, stride=2, dilation=2, padding=2
    layers.ZeroPadding2D(padding=2),
    CustomConv2D(
        filters=12,
        kernel_size=3,
        strides=2,
        dilation_rate=2
    ),

    # Layer 3: kernel=3, stride=2, dilation=1, padding=1
    layers.ZeroPadding2D(padding=1),
    layers.Conv2D(
        24, kernel_size=3, strides=2,
        dilation_rate=1, padding="valid",
        activation="relu"
    ),

    # Layer 4: kernel=3, stride=2, dilation=1, padding=1
    layers.ZeroPadding2D(padding=1),
    layers.Conv2D(
        32, kernel_size=3, strides=2,
        dilation_rate=1, padding="valid",
        activation="relu"
    ),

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
model.save("cnn4l_case2.keras")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues", values_format="d")
plt.title("CNN 4L - Case 2 Confusion Matrix")
plt.tight_layout()
plt.savefig("cnn4l_case2_confusion_matrix.png")
plt.show()

# Handwritten digit samples
plt.figure(figsize=(10, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].squeeze(), cmap="gray")
    plt.title(f"Actual: {y_test[i]}\nPredicted: {y_pred[i]}")
    plt.axis("off")

plt.tight_layout()
plt.savefig("cnn4l_case2_handwritten_digits.png")
plt.show()

# Training Accuracy
plt.figure()
plt.plot(history.history["accuracy"])
plt.title("CNN 4L - Case 2 Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True)
plt.tight_layout()
plt.savefig("cnn4l_case2_training_accuracy.png")
plt.show()

# Training Loss
plt.figure()
plt.plot(history.history["loss"])
plt.title("CNN 4L - Case 2 Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("cnn4l_case2_training_loss.png")
plt.show()
