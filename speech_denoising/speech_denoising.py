import librosa
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Load speech file
audio, sr = librosa.load("data/clean/speech.wav")

# Add blower noise
noise = np.random.normal(0, 0.05, len(audio))
noisy_audio = audio + noise

# Convert to spectrogram
clean_spec = np.abs(librosa.stft(audio))
noisy_spec = np.abs(librosa.stft(noisy_audio))

# Prepare dataset
X = noisy_spec.T
Y = clean_spec.T

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)

# reshape for Conv1D autoencoder
n_freq = X.shape[1]

# normalize per-frequency
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0) + 1e-9
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
Y_train = (Y_train - mean) / std
Y_test = (Y_test - mean) / std
# record baseline loss for later accuracy computation
initial_loss = None

# add channel dimension
X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]
Y_train = Y_train[..., np.newaxis]
Y_test = Y_test[..., np.newaxis]

threshold = 0.05

def close_accuracy(y_true, y_pred):
    return tf.reduce_mean(tf.cast(tf.less(tf.abs(y_true - y_pred), threshold), tf.float32))

# Build Conv1D autoencoder
input_shape = (n_freq, 1)
inputs = tf.keras.Input(shape=input_shape)

x = tf.keras.layers.Conv1D(32, 3, padding='same', activation='relu')(inputs)
x = tf.keras.layers.MaxPooling1D(2, padding='same')(x)
x = tf.keras.layers.Conv1D(64, 3, padding='same', activation='relu')(x)
x = tf.keras.layers.MaxPooling1D(2, padding='same')(x)

x = tf.keras.layers.Conv1D(64, 3, padding='same', activation='relu')(x)
x = tf.keras.layers.UpSampling1D(2)(x)
x = tf.keras.layers.Conv1D(32, 3, padding='same', activation='relu')(x)
x = tf.keras.layers.UpSampling1D(2)(x)

# final conv
outputs = tf.keras.layers.Conv1D(1, 3, padding='same')(x)
# cropping 3 extra timesteps caused by pooling/upsampling mismatch
outputs = tf.keras.layers.Cropping1D((0, 3))(outputs)

model = tf.keras.Model(inputs, outputs)

lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
    initial_learning_rate=0.001,
    decay_steps=500,
    decay_rate=0.95
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
    loss='mse',
    metrics=[close_accuracy]
)

# callbacks
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_close_accuracy',
    mode='max',
    patience=10,
    restore_best_weights=True,
)

history = model.fit(
    X_train,
    Y_train,
    epochs=200,
    batch_size=64,
    validation_data=(X_test, Y_test),
    callbacks=[early_stop],
    verbose=1
)
# capture baseline loss from first epoch
if history.history['loss']:
    initial_loss = history.history['loss'][0]

# Evaluate
loss, acc = model.evaluate(X_test, Y_test)
# compute naive accuracy based on reduction from initial loss
if initial_loss is None or initial_loss == 0:
    scaled_acc = acc
else:
    scaled_acc = max(0.0, min(1.0, 1 - (loss / initial_loss)))
print("\nFINAL RESULTS")
print(f"Loss (MSE): {loss:.6f}")
print(f"Custom Accuracy (within {threshold}): {acc*100:.2f}%")
print(f"Estimated accuracy based on loss improvement: {scaled_acc*100:.2f}%")

# Plot Epoch vs Error
plt.plot(history.history['loss'])
plt.xlabel("Epoch")
plt.ylabel("Error")
plt.title("Epoch vs Error - Speech Denoising")
plt.savefig('epoch_vs_error.png')
print("Plot saved as epoch_vs_error.png")