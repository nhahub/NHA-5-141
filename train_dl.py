"""
train_dl.py - CNN and BiLSTM text classifiers (Keras) for misconception diagnosis.
Uses the SAME group-aware split as train_ml.py so the comparison is fair.
Outputs -> results/dl_benchmark.csv
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
tf.keras.utils.set_random_seed(SEED)
os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/misconceptions.csv")
labels = sorted(df.label.unique())
y_all = df.label.map({l: i for i, l in enumerate(labels)}).values

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = [te for _, te in sgkf.split(df, df.label, groups=df.base_id)]
te_i, va_i, tr_i = folds[0], folds[1], np.concatenate(folds[2:])

VOCAB, MAXLEN, EMB = 3000, 48, 64
vec = tf.keras.layers.TextVectorization(max_tokens=VOCAB, output_sequence_length=MAXLEN)
vec.adapt(df.student_answer.iloc[tr_i].values)  # vocabulary from TRAIN only


def ds(idx):
    return vec(tf.constant(df.student_answer.iloc[idx].values)).numpy(), y_all[idx]


Xtr, ytr = ds(tr_i); Xva, yva = ds(va_i); Xte, yte = ds(te_i)
cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(len(labels)), y=ytr)))


def build(kind):
    inp = tf.keras.Input(shape=(MAXLEN,), dtype="int64")
    x = tf.keras.layers.Embedding(VOCAB, EMB, mask_zero=(kind == "BiLSTM"))(inp)
    if kind == "CNN":
        x = tf.keras.layers.Conv1D(128, 3, activation="relu")(x)
        x = tf.keras.layers.GlobalMaxPooling1D()(x)
    else:
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64))(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    out = tf.keras.layers.Dense(len(labels), activation="softmax")(x)
    m = tf.keras.Model(inp, out)
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


rows = []
for kind in ("CNN", "BiLSTM"):
    m = build(kind)
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=60, batch_size=32,
          class_weight=cw, callbacks=[es], verbose=0)
    pv, pt = m.predict(Xva, verbose=0).argmax(1), m.predict(Xte, verbose=0).argmax(1)
    rows.append(dict(model=kind, val_macro_f1=f1_score(yva, pv, average="macro"),
                     test_accuracy=accuracy_score(yte, pt), test_macro_f1=f1_score(yte, pt, average="macro")))
    print(rows[-1])

res = pd.DataFrame(rows).round(3)
res.to_csv("results/dl_benchmark.csv", index=False)
print(res.to_string(index=False))
