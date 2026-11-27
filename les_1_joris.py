"""
Fashion-MNIST classificatie met TensorFlow / Keras
--------------------------------------------------
Stappen:
  1. Data inladen        (keras.datasets.fashion_mnist)
  2. Data prepareren     (normaliseren, reshapen, tf.data pipelines)
  3. Visualiseren        (voorbeeldbeelden + klasseverdeling)
  4. Splitsen            (train / validatie / test)
  5. Trainen             (CNN met data-augmentatie en early stopping)
  6. Voorspellen         (op de testset)
  7. Evalueren           (accuracy, confusion matrix, classification report)

Benodigd:  pip install tensorflow matplotlib numpy scikit-learn
Gebruik:   python fashion_mnist_classifier.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

# ------------------------------------------------------------------
# Instellingen
# ------------------------------------------------------------------
SEED = 42
BATCH_SIZE = 128
EPOCHS = 20
VALIDATIE_FRACTIE = 0.1
OUTPUT_DIR = "output/les_1_joris"

KLASSEN = [
    "T-shirt/top", "Broek", "Trui", "Jurk", "Jas",
    "Sandaal", "Overhemd", "Sneaker", "Tas", "Enkellaars",
]

tf.random.set_seed(SEED)
np.random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------------
# 1. Data inladen
# ------------------------------------------------------------------
def laad_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    print(f"Train: {x_train.shape}, labels: {y_train.shape}")
    print(f"Test:  {x_test.shape}, labels: {y_test.shape}")
    return x_train, y_train, x_test, y_test


# ------------------------------------------------------------------
# 3. Visualiseren
# ------------------------------------------------------------------
def visualiseer_voorbeelden(x, y, n=25, bestandsnaam="voorbeelden.png"):
    plt.figure(figsize=(8, 8))
    for i in range(n):
        plt.subplot(5, 5, i + 1)
        plt.imshow(x[i].squeeze(), cmap="gray")
        plt.title(KLASSEN[y[i]], fontsize=8)
        plt.axis("off")
    plt.suptitle("Voorbeelden uit Fashion-MNIST")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, bestandsnaam), dpi=120)
    plt.show()


def visualiseer_klasseverdeling(y_train, y_test):
    fig, ax = plt.subplots(figsize=(10, 4))
    breedte = 0.4
    idx = np.arange(len(KLASSEN))
    ax.bar(idx - breedte / 2, np.bincount(y_train, minlength=10), breedte, label="Train")
    ax.bar(idx + breedte / 2, np.bincount(y_test, minlength=10), breedte, label="Test")
    ax.set_xticks(idx)
    ax.set_xticklabels(KLASSEN, rotation=45, ha="right")
    ax.set_ylabel("Aantal afbeeldingen")
    ax.set_title("Klasseverdeling")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "klasseverdeling.png"), dpi=120)
    plt.show()


# ------------------------------------------------------------------
# 2 + 4. Prepareren en splitsen
# ------------------------------------------------------------------
def prepareer(x):
    """Schaal pixels naar [0, 1] en voeg een kanaal-dimensie toe: (28, 28) -> (28, 28, 1)."""
    x = tf.cast(x, tf.float32) / 255.0
    return tf.expand_dims(x, axis=-1).numpy()


def splits_train_validatie(x, y, fractie=VALIDATIE_FRACTIE):
    """Willekeurige, gestratificeerde split zodat elke klasse evenredig verdeeld is."""
    rng = np.random.default_rng(SEED)
    train_idx, val_idx = [], []
    for k in np.unique(y):
        idx = rng.permutation(np.where(y == k)[0])
        n_val = int(len(idx) * fractie)
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    train_idx, val_idx = rng.permutation(train_idx), rng.permutation(val_idx)
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def maak_dataset(x, y, train=False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if train:
        ds = ds.shuffle(10_000, seed=SEED)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ------------------------------------------------------------------
# 5. Model bouwen en trainen
# ------------------------------------------------------------------
def bouw_model():
    augmentatie = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomTranslation(0.1, 0.1),
        ],
        name="augmentatie",
    )

    model = keras.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            augmentatie,  # alleen actief tijdens training

            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),

            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),

            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(len(KLASSEN), activation="softmax"),
        ],
        name="fashion_cnn",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(model, train_ds, val_ds):
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        ),
        keras.callbacks.ModelCheckpoint(
            os.path.join(OUTPUT_DIR, "beste_model.keras"), save_best_only=True
        ),
    ]
    return model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks
    )


def plot_trainingsverloop(history):
    h = history.history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(h["loss"], label="Train")
    ax1.plot(h["val_loss"], label="Validatie")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax2.plot(h["accuracy"], label="Train")
    ax2.plot(h["val_accuracy"], label="Validatie")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "trainingsverloop.png"), dpi=120)
    plt.show()


# ------------------------------------------------------------------
# 6 + 7. Voorspellen en evalueren
# ------------------------------------------------------------------
def evalueer(model, test_ds, x_test, y_test):
    loss, acc = model.evaluate(test_ds, verbose=0)
    print(f"\nTest loss:     {loss:.4f}")
    print(f"Test accuracy: {acc:.4f}")

    kansen = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(kansen, axis=1)

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=KLASSEN, digits=4))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(KLASSEN, rotation=45, ha="right")
    ax.set_yticklabels(KLASSEN)
    ax.set_xlabel("Voorspeld")
    ax.set_ylabel("Werkelijk")
    ax.set_title("Confusion matrix (testset)")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=120)
    plt.show()

    toon_voorspellingen(x_test, y_test, y_pred, kansen)
    return y_pred


def toon_voorspellingen(x, y_true, y_pred, kansen, n=20):
    """Toon willekeurige testbeelden; groen = goed, rood = fout."""
    idx = np.random.choice(len(x), n, replace=False)
    plt.figure(figsize=(12, 6))
    for i, k in enumerate(idx):
        plt.subplot(4, 5, i + 1)
        plt.imshow(x[k].squeeze(), cmap="gray")
        kleur = "green" if y_pred[k] == y_true[k] else "red"
        plt.title(
            f"{KLASSEN[y_pred[k]]} ({kansen[k].max():.0%})\nechte: {KLASSEN[y_true[k]]}",
            fontsize=8, color=kleur,
        )
        plt.axis("off")
    plt.suptitle("Voorspellingen op de testset")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "voorspellingen.png"), dpi=120)
    plt.show()


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    # Inladen
    x_train_raw, y_train_raw, x_test_raw, y_test = laad_data()

    #
    visualiseer_voorbeelden(x_train_raw, y_train_raw)
    visualiseer_klasseverdeling(y_train_raw, y_test)

    # Prepareren
    x_train_all = prepareer(x_train_raw)
    x_test = prepareer(x_test_raw)

    # Splitsen: train -> train + validatie (test blijft apart)
    x_train, y_train, x_val, y_val = splits_train_validatie(x_train_all, y_train_raw)
    print(f"\nNa split -> train: {len(x_train)}, validatie: {len(x_val)}, test: {len(x_test)}")

    train_ds = maak_dataset(x_train, y_train, train=True)
    val_ds = maak_dataset(x_val, y_val)
    test_ds = maak_dataset(x_test, y_test)

    # Trainen
    model = bouw_model()
    model.summary()
    history = train(model, train_ds, val_ds)
    plot_trainingsverloop(history)

    # Voorspellen en evalueren
    evalueer(model, test_ds, x_test, y_test)

    model.save(os.path.join(OUTPUT_DIR, "fashion_mnist_model.keras"))
    print(f"\nModel en figuren opgeslagen in '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()