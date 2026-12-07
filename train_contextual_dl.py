"""Context-aware CNN/BiLSTM candidates using the active dataset and grouped split."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight

from context_features import contextual_inputs

BASE = Path(__file__).resolve().parent
SEED = 42
tf.keras.utils.set_random_seed(SEED)
OUT = BASE / "results" / "contextual"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE / "data" / "misconceptions.csv").fillna("")
X_text = np.asarray(contextual_inputs(df), dtype=str)
labels = sorted(df.label.astype(str).unique())
label_to_id = {label: index for index, label in enumerate(labels)}
y = df.label.map(label_to_id).to_numpy()
groups = df.base_id.astype(str).to_numpy()
folds = [test for _, test in StratifiedGroupKFold(
    n_splits=5, shuffle=True, random_state=SEED
).split(X_text, y, groups)]
test_idx, val_idx = folds[0], folds[1]
train_idx = np.concatenate(folds[2:])
assert not set(groups[train_idx]) & set(groups[val_idx])
assert not set(groups[train_idx]) & set(groups[test_idx])
assert not set(groups[val_idx]) & set(groups[test_idx])

VOCAB, MAXLEN, EMB = 5000, 96, 64
vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=VOCAB, output_sequence_length=MAXLEN
)
vectorizer.adapt(X_text[train_idx])  # train split only
X = vectorizer(tf.constant(X_text)).numpy()
weights = compute_class_weight("balanced", classes=np.arange(len(labels)), y=y[train_idx])
class_weights = dict(enumerate(weights))


def build(kind):
    inputs = tf.keras.Input(shape=(MAXLEN,), dtype="int64")
    x = tf.keras.layers.Embedding(VOCAB, EMB, mask_zero=(kind == "BiLSTM"))(inputs)
    if kind == "CNN":
        x = tf.keras.layers.Conv1D(128, 3, activation="relu")(x)
        x = tf.keras.layers.GlobalMaxPooling1D()(x)
    else:
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64))(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(len(labels), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


rows = []
for kind in ("CNN", "BiLSTM"):
    model = build(kind)
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    model.fit(
        X[train_idx], y[train_idx],
        validation_data=(X[val_idx], y[val_idx]),
        epochs=60, batch_size=32, class_weight=class_weights,
        callbacks=[early_stop], verbose=0,
    )
    val_pred = model.predict(X[val_idx], verbose=0).argmax(axis=1)
    test_pred = model.predict(X[test_idx], verbose=0).argmax(axis=1)
    rows.append({
        "model": f"{kind}_context",
        "validation_accuracy": accuracy_score(y[val_idx], val_pred),
        "validation_macro_f1": f1_score(y[val_idx], val_pred, labels=np.arange(len(labels)), average="macro", zero_division=0),
        "test_accuracy": accuracy_score(y[test_idx], test_pred),
        "test_macro_f1": f1_score(y[test_idx], test_pred, labels=np.arange(len(labels)), average="macro", zero_division=0),
    })

pd.DataFrame(rows).to_csv(OUT / "dl_benchmark.csv", index=False)
(OUT / "dl_run_metadata.json").write_text(json.dumps({
    "seed": SEED, "rows": len(df), "classes": labels,
    "split_unit": "base_id", "input_fields": ["concept", "question", "student_answer"],
    "vocabulary_adapted_on": "train_only", "production_model_replaced": False,
}, indent=2), encoding="utf-8")
print(pd.DataFrame(rows).to_string(index=False))
