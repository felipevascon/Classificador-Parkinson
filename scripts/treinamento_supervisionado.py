# ================================================================
# pip install pandas numpy scipy scikit-learn joblib
#
# Lê um CSV ROTULADO (timestamp, ax, ay, az, label), extrai features
# por janela, avalia com GroupKFold (evita vazamento de janelas
# contíguas), treina RandomForest e salva modelo + configs.
# ================================================================

import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy import signal, stats

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump

# ====== CAMINHOS (ajuste conforme seu projeto) ======
CSV_TREINO = r"C:\Users\felip\Classificador-DP\saida_rotulada.csv"   # timestamp,ax,ay,az,label
MODEL_OUT  = r"C:\Users\felip\Classificador-DP\modelo.joblib"
CONF_OUT   = r"C:\Users\felip\Classificador-DP\config.json"
LABELS_OUT = r"C:\Users\felip\Classificador-DP\labels.json"

# ====== PARÂMETROS DE SINAL/JANELAS ======
FS_TARGET = 100        # Hz de processamento
BANDPASS = (2.0, 12.0) # Hz (típico de tremor)
WIN_SEC = 3.0          # s (janelas maiores → espectro mais estável)
OVERLAP = 0.75         # fração de sobreposição (0.75 = 75%)

# ====== MODELO (ajustáveis) ======
RF_TREES = 400
RF_MAX_DEPTH = None    # ou um número (ex.: 12) para limitar profundidade
RF_CLASS_WEIGHT = "balanced"  # lida melhor com desbalanceamento

# ----------------------------------------------------
# 1) Leitura + reindex por timestamp
# ----------------------------------------------------
def read_csv_labeled(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"timestamp","ax","ay","az","label_pred"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV precisa conter colunas: {required}")
    # timestamp pode ser ms numérico ou ISO
    ts = df["timestamp"]
    if np.issubdtype(ts.dtype, np.number):
        idx = pd.to_datetime(ts, unit="ms", errors="coerce")
    else:
        idx = pd.to_datetime(ts, errors="coerce")
    df = df[["ax","ay","az","label_pred"]].copy()
    df.index = idx
    return df.sort_index()

# ----------------------------------------------------
# 2) Pré-processamento (detrend + bandpass + magnitude)
# ----------------------------------------------------
def bandpass_filter(x, fs, low, high, order=4):
    nyq = 0.5*fs
    b, a = signal.butter(order, [low/nyq, high/nyq], btype="band")
    return signal.filtfilt(b, a, x)

def preprocess(df, fs=FS_TARGET, band=BANDPASS):
    out = df.copy()
    for c in ["ax","ay","az"]:
        out[c] = signal.detrend(out[c].values)
        out[c] = bandpass_filter(out[c].values, fs, band[0], band[1])
    out["amag"] = np.sqrt(out["ax"]**2 + out["ay"]**2 + out["az"]**2)
    return out

# ----------------------------------------------------
# 3) Janelamento (índices início/fim)
# ----------------------------------------------------
def window_indices(n, win_size, step):
    starts = np.arange(0, n - win_size + 1, step, dtype=int)
    return [(s, s + win_size) for s in starts]

def window_and_label(df, fs, win_sec, overlap):
    win_size = int(win_sec * fs)
    step = int(max(1, win_size * (1 - overlap)))
    idxs = window_indices(len(df), win_size, step)

    X_wins, y_wins = [], []
    for s, e in idxs:
        seg = df.iloc[s:e]
        # rótulo da janela = modo dos rótulos amostrais dentro da janela
        y = seg["label_pred"].mode().iloc[0]
        X_wins.append(seg[["ax","ay","az","amag"]].values)
        y_wins.append(y)
    return X_wins, y_wins, idxs

# ----------------------------------------------------
# 4) Features (tempo + frequência) — mesmas do baseline
# ----------------------------------------------------
def spectral_features(x, fs):
    f, Pxx = signal.welch(x, fs=fs, nperseg=min(len(x), 256))
    f_dom = f[np.argmax(Pxx)]
    p = Pxx / (np.sum(Pxx) + 1e-12)
    spec_entropy = -np.sum(p*np.log2(p+1e-12))
    b36  = (f>=3)&(f<6);  b69  = (f>=6)&(f<9);  b912 = (f>=9)&(f<=12)
    return dict(f_dom=f_dom,
                spec_entropy=spec_entropy,
                p_band_3_6=Pxx[b36].sum(),
                p_band_6_9=Pxx[b69].sum(),
                p_band_9_12=Pxx[b912].sum())

def time_features(x):
    return dict(mean=np.mean(x),
                std=np.std(x),
                rms=np.sqrt(np.mean(x**2)),
                ptp=np.ptp(x),
                skew=stats.skew(x),
                kurt=stats.kurtosis(x),
                zcr=((x[:-1]*x[1:])<0).mean())

def extract_features(X_wins, fs):
    feats = []
    for win in X_wins:
        feat = {}
        for i, name in enumerate(["ax","ay","az","amag"]):
            x = win[:, i]
            tf = {f"{name}_{k}": v for k,v in time_features(x).items()}
            sf = {f"{name}_{k}": v for k,v in spectral_features(x, fs).items()}
            feat.update(tf); feat.update(sf)
        feats.append(feat)
    return pd.DataFrame(feats)

# ----------------------------------------------------
# 5) Treino + avaliação (GroupKFold para reduzir vazamento)
# ----------------------------------------------------
def main():
    df = read_csv_labeled(CSV_TREINO)
    df_prep = preprocess(df, FS_TARGET, BANDPASS)

    # janelamento
    X_wins, y_wins, idxs = window_and_label(df_prep, FS_TARGET, WIN_SEC, OVERLAP)
    X = extract_features(X_wins, FS_TARGET)

    # encode de rótulos
    le = LabelEncoder()
    y = le.fit_transform(pd.Series(y_wins).astype(str).values)

    # grupos por blocos contíguos para o GroupKFold (evita janelas muito parecidas em folds diferentes)
    block = 20  # ~20 janelas por bloco; ajuste se quiser mais isolação
    groups = (pd.Series(range(len(y))) // block).values

    # modelo
    rf = RandomForestClassifier(
        n_estimators=RF_TREES,
        max_depth=RF_MAX_DEPTH,
        random_state=42,
        class_weight=RF_CLASS_WEIGHT,
        n_jobs=-1
    )

    # Cross‑validation (F1 ponderado)
    gkf = GroupKFold(n_splits=5 if len(np.unique(groups)) >= 5 else max(2, len(np.unique(groups))))
    scores = cross_val_score(rf, X, y, cv=gkf.split(X, y, groups=groups), scoring="f1_weighted", n_jobs=-1)
    print(f"CV (GroupKFold) F1w: {scores.mean():.3f} ± {scores.std():.3f}  [{', '.join(f'{s:.3f}' for s in scores)}]")

    # Holdout para relatório rápido
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    rf.fit(Xtr, ytr)
    ypred = rf.predict(Xte)

    print("\n=== Holdout (RandomForest) ===")
    print(classification_report(yte, ypred, digits=3, target_names=list(le.classes_)))
    print("Matriz de confusão (ordem dos labels):", list(le.classes_))
    print(confusion_matrix(yte, ypred))

    # Salva modelo e metadados
    dump(rf, MODEL_OUT)
    Path(CONF_OUT).write_text(json.dumps({
        "FS_TARGET": FS_TARGET,
        "BANDPASS": BANDPASS,
        "WIN_SEC": WIN_SEC,
        "OVERLAP": OVERLAP,
        "feature_space": list(X.columns)  # útil para depuração
    }, indent=2), encoding="utf-8")

    Path(LABELS_OUT).write_text(json.dumps({
        "classes": list(le.classes_)  # mapeia índices → nomes
    }, indent=2), encoding="utf-8")

    print(f"\nModelo salvo em: {MODEL_OUT}")
    print(f"Config salva em: {CONF_OUT}")
    print(f"Labels salvos em: {LABELS_OUT}")

if __name__ == "__main__":
    main()
