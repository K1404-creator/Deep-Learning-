import tensorflow as tf
import numpy as np

# 1. Load MNIST dataset
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# 2. Preprocess: Flatten 28x28 images to 784 features and normalize (0 to 1)
X_train = X_train.reshape(-1, 28 * 28) / 255.0
X_test = X_test.reshape(-1, 28 * 28) / 255.0

# 3. Build ANN Model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(784,)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

# 4. Compile & Train
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.1)

# 5. Evaluate & Predict
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Classification Accuracy: {test_acc * 100:.2f}%")

predictions = np.argmax(model.predict(X_test[:5]), axis=1)
print("Sample Predictions:", predictions)
print("Actual Labels:     ", y_test[:5])