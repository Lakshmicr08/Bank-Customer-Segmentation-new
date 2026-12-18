"""Autoencoder (TensorFlow / Keras): 17 -> 12 -> 8 -> 5 -> 8 -> 12 -> 17."""
from . import config


def build_autoencoder(n_features=config.N_FEATURES):
    """Return (autoencoder, encoder). The encoder shares weights with the autoencoder."""
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(config.SEED)

    inp = keras.Input(shape=(n_features,), name="input_17")
    x = layers.Dense(12, activation="relu", name="encoder_dense_12")(inp)
    x = layers.Dense(8, activation="relu", name="encoder_dense_8")(x)
    latent = layers.Dense(config.LATENT_DIM, activation="relu", name="bottleneck_5")(x)
    x = layers.Dense(8, activation="relu", name="decoder_dense_8")(latent)
    x = layers.Dense(12, activation="relu", name="decoder_dense_12")(x)
    out = layers.Dense(n_features, activation="linear", name="output_17")(x)

    autoencoder = keras.Model(inp, out, name="autoencoder")
    encoder = keras.Model(inp, latent, name="encoder")
    autoencoder.compile(optimizer=keras.optimizers.Adam(), loss="mean_squared_error")
    return autoencoder, encoder


def train_autoencoder(autoencoder, X_train, X_val, max_epochs=config.MAX_EPOCHS,
                      patience=config.PATIENCE, batch_size=config.BATCH_SIZE,
                      on_epoch=None):
    """Really train the network. `on_epoch(epoch, max_epochs, logs)` is called after
    every genuine epoch so the UI can show true progress."""
    from tensorflow import keras

    class EpochReporter(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if on_epoch is not None:
                on_epoch(epoch, max_epochs, {k: float(v) for k, v in (logs or {}).items()})

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True)

    hist = autoencoder.fit(
        X_train, X_train,
        validation_data=(X_val, X_val),
        epochs=max_epochs, batch_size=batch_size,
        shuffle=True, verbose=0,
        callbacks=[early_stop, EpochReporter()],
    )
    return {k: [float(v) for v in vals] for k, vals in hist.history.items()}


def save_keras(model, path):
    model.save(str(path))


def load_keras(path):
    from tensorflow import keras
    return keras.models.load_model(str(path), compile=False)


def layer_table(autoencoder):
    """Rows describing every layer (used by the UI)."""
    rows = []
    for layer in autoencoder.layers:
        if layer.__class__.__name__ == "InputLayer":
            continue
        act = getattr(layer, "activation", None)
        rows.append({
            "Layer": layer.name,
            "Units": layer.units,
            "Activation": getattr(act, "__name__", str(act)),
            "Parameters": layer.count_params(),
        })
    return rows
