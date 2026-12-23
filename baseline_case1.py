import os
import gzip
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# -----------------------------
# 1. Load MNIST dataset
# -----------------------------

DATA_DIR = Path(__file__).resolve().parent / "Data"

def load_images(filename):
    path = os.path.join(DATA_DIR, filename)
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 28, 28)


def load_labels(filename):
    path = os.path.join(DATA_DIR, filename)
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8, offset=8)
    return data


x_train = load_images("train-images-idx3-ubyte.gz")
y_train = load_labels("train-labels-idx1-ubyte.gz")

x_test = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")

# Normalize images
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add channel dimension
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

print("Training data:", x_train.shape)
print("Testing data:", x_test.shape)


# -----------------------------
# 2. Custom convolution layer
# Supports stride and dilation together
# -----------------------------

@tf.keras.utils.register_keras_serializable()
class Case1Conv2D(layers.Layer):

    def __init__(self, filters, kernel_size, strides=1,
                 dilation_rate=1, **kwargs):
        super().__init__(**kwargs)

        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = strides
        self.dilation_rate = dilation_rate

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

        patches = tf.image.extract_patches(
            images=inputs,
            sizes=[
                1,
                self.kernel_size,
                self.kernel_size,
                1
            ],
            strides=[
                1,
                self.strides,
                self.strides,
                1
            ],
            rates=[
                1,
                self.dilation_rate,
                self.dilation_rate,
                1
            ],
            padding="VALID"
        )

        kernel_flat = tf.reshape(
            self.kernel,
            [-1, self.filters]
        )

        outputs = tf.tensordot(
            patches,
            kernel_flat,
            axes=[[-1], [0]]
        )

        outputs = tf.nn.bias_add(outputs, self.bias)

        return outputs

    def get_config(self):

        config = super().get_config()

        config.update({
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "strides": self.strides,
            "dilation_rate": self.dilation_rate
        })

        return config


# -----------------------------
# 3. Build CNN_3L Case 1
# -----------------------------

model = models.Sequential([

    layers.Input(shape=(28, 28, 1)),

    # Layer 1: kernel=5, stride=2, dilation=2, padding=2
    layers.ZeroPadding2D(padding=2),
    Case1Conv2D(
        filters=8,
        kernel_size=5,
        strides=2,
        dilation_rate=2
    ),
    layers.Activation("relu"),

    # Layer 2: kernel=5, stride=2, dilation=1, padding=2
    layers.ZeroPadding2D(padding=2),
    layers.Conv2D(
        filters=16,
        kernel_size=5,
        strides=2,
        padding="valid",
        activation="relu"
    ),

    # Layer 3: kernel=5, stride=2, dilation=1, padding=2
    layers.ZeroPadding2D(padding=2),
    layers.Conv2D(
        filters=32,
        kernel_size=5,
        strides=2,
        padding="valid",
        activation="relu"
    ),

    layers.Flatten(),

    layers.Dense(10, activation="softmax")
])


# -----------------------------
# 4. Compile model
# -----------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# -----------------------------
# 5. Train model
# -----------------------------

start_time = time.time()

history = model.fit(
    x_train,
    y_train,
    epochs=4,
    batch_size=128,
    verbose=1
)

training_time = time.time() - start_time


# -----------------------------
# 6. Evaluate model
# -----------------------------

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("\nTest Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("Training Time:", round(training_time, 2), "seconds")


# -----------------------------
# 7. Save trained model
# -----------------------------

model.save("case1_cnn.keras")


# -----------------------------
# 8. Predictions
# -----------------------------

predictions = model.predict(x_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)


# -----------------------------
# 9. Confusion Matrix
# -----------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(9, 7))
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=range(10)
)
disp.plot(cmap="Blues", values_format="d")
plt.title("CNN_3L Case 1 - Confusion Matrix")
plt.tight_layout()
plt.savefig("case1_confusion_matrix.png", dpi=300)
plt.show()


# -----------------------------
# 10. Handwritten Digit Samples
# -----------------------------

plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)

    plt.imshow(x_test[i].squeeze(), cmap="gray")

    plt.title(
        f"True: {y_test[i]}\nPred: {y_pred[i]}"
    )

    plt.axis("off")

plt.suptitle("CNN_3L Case 1 - Handwritten Digit Predictions")
plt.tight_layout()
plt.savefig("case1_handwritten_digits.png", dpi=300)
plt.show()


# -----------------------------
# 11. Training Accuracy
# -----------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.title("CNN_3L Case 1 - Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("case1_training_accuracy.png", dpi=300)
plt.show()


# -----------------------------
# 12. Training Loss
# -----------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    marker="o",
    label="Training Loss"
)

plt.title("CNN_3L Case 1 - Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("case1_training_loss.png", dpi=300)
plt.show()
