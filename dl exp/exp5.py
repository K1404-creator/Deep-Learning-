import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load & Scale Data
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Helper function to build different architectures
def build_and_train(hidden_units, lr, batch_size, epochs, dropout_rate=0.0):
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(X_train.shape[1],))])
    for units in hidden_units:
        model.add(tf.keras.layers.Dense(units, activation='relu'))
        if dropout_rate > 0:
            model.add(tf.keras.layers.Dropout(dropout_rate))
    model.add(tf.keras.layers.Dense(1, activation='sigmoid'))
    
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                loss='binary_crossentropy',
                metrics=['accuracy'])
    return model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
                    validation_data=(X_test, y_test), verbose=0)

# 2. Train 3 Configurations
# Config A: Underfitting (Too small, low learning rate, few epochs)
hist_under = build_and_train(hidden_units=[4], lr=0.0001, batch_size=64, epochs=30)

# Config B: Overfitting (Too large/deep, no dropout, many epochs)
hist_over = build_and_train(hidden_units=[256, 128, 64], lr=0.01, batch_size=16, epochs=100)

# Config C: Balanced with Dropout
hist_good = build_and_train(hidden_units=[64, 32], lr=0.001, batch_size=32, epochs=50, dropout_rate=0.3)

# 3. Plot Loss & Accuracy Curves
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
configs = [
    ("Underfitting (Small Net, Low LR)", hist_under),
    ("Overfitting (Deep Net, No Dropout)", hist_over),
    ("Balanced (Dropout = 0.3)", hist_good)
]

for ax, (title, hist) in zip(axes, configs):
    ax.plot(hist.history['loss'], label='Train Loss')
    ax.plot(hist.history['val_loss'], label='Val Loss')
    ax.set_title(title)
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.legend()

plt.tight_layout()
plt.show()