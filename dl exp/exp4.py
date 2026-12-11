import numpy as np
import tensorflow as tf
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load Iris Dataset
iris = load_iris()
X = iris.data
y = tf.keras.utils.to_categorical(iris.target, num_classes=3) # One-hot encoding

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Scale Features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. Build Multiclass ANN
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(12, activation='relu'),
    tf.keras.layers.Dense(3, activation='softmax')
])

# 4. Compile & Train
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50, batch_size=8, verbose=0)

# 5. Evaluate & Predict
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Model Test Accuracy: {acc * 100:.2f}%")

preds = np.argmax(model.predict(X_test[:5]), axis=1)
actuals = np.argmax(y_test[:5], axis=1)
print("Predicted Species:", [iris.target_names[i] for i in preds])
print("Actual Species:   ", [iris.target_names[i] for i in actuals])