# ================================================================
# pip install pandas numpy scipy scikit-learn joblib
#
# Lê um CSV SEM rótulo (timestamp, ax, ay, az), aplica o mesmo
# pipeline de features do treino e gera UM único CSV igual ao de
# entrada acrescido da coluna "label_pred". Se o modelo tiver
# predict_proba, salva também colunas de probabilidade por classe
# (opcional, desative em PROBS=False).
# ================================================================

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal, stats
from joblib import load

# ====== CAMINHOS ======
CSV_IN   = r"C:\Users\felip\Classificador-DP\entrada_sem_label.csv"   # timestamp,ax,ay,az
MODEL_IN = r"C:\Users\felip\Classificador-DP\modelo.joblib"
CONF_IN  = r"C:\Users\felip\Classificador-DP\config.json"
LABELS_IN= r"C:\Users\felip\Classificador-DP\labels.json"
CSV_OUT  = r"C:\Users\felip\Classificador-DP\saida_rotulada_ml.csv"      # único CSV com label_pred (+ probs opcionais)

# ====== OPCIONAL ======
PROBS = True  # se True e o modelo suportar predict_proba, adiciona colunas prob_<classe>

# ---------- funções (iguais às do treino) ----------
def read_csv_unlabeled(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    req = {"timestamp","ax","ay","az"}
    if not req.issubset(df.columns):
        raise ValueError(f"CSV precisa conter colunas: {req}")
    ts = df["timestamp"]
    idx = pd.to_datetime(ts, unit="ms", errors="coerce") if np.issubdtype(ts.dtype, np.number) else pd.to_datetime(ts, errors="coerce")
    df = df[["ax","ay","az"]].copy()
    df.index = idx
    return df.sort_index()

def bandpass_filter(x, fs, low, high, order=4):
    nyq = 0.5*fs
    b, a = signal.butter(order, [low/nyq, high/nyq], btype="band")
    return signal.filtfilt(b, a, x)

def preprocess(df, fs, band):
    out = df.copy()
    for c in ["ax","ay","az"]:
        out[c] = signal.detrend(out[c].values)
        out[c] = bandpass_filter(out[c].values, fs, band[0], band[1])
    out["amag"] = np.sqrt(out["ax"]**2 + out["ay"]**2 + out["az"]**2)
    return out

def window_indices(n, win_size, step):
    starts = np.arange(0, n - win_size + 1, step, dtype=int)
    return [(s, s + win_size) for s in starts]

def spectral_features(x, fs):
    f, Pxx = signal.welch(x, fs=fs, nperseg=min(len(x), 256))
    f_dom = f[np.argmax(Pxx)]
    p = Pxx / (np.sum(Pxx) + 1e-12)
    spec_entropy = -np.sum(p*np.log2(p+1e-12))
    b36 = (f>=3)&(f<6); b69 = (f>=6)&(f<9); b912 = (f>=9)&(f<=12)
    return dict(f_dom=f_dom,
                spec_entropy=spec_entropy,
                p_band_3_6=Pxx[b36].sum(),
                p_band_6_9=Pxx[b69].sum(),
                p_band_9_12=Pxx[b912].sum())

def time_features(x):
    return dict(mean=np.mean(x), std=np.std(x), rms=np.sqrt(np.mean(x**2)),
                ptp=np.ptp(x), skew=stats.skew(x), kurt=stats.kurtosis(x),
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

# ---------- predição ----------
def main():
    # Carrega configs e rótulos do treino
    conf = json.loads(Path(CONF_IN).read_text(encoding="utf-8"))
    classes = json.loads(Path(LABELS_IN).read_text(encoding="utf-8"))["classes"]

    FS_TARGET = conf["FS_TARGET"]
    BANDPASS  = tuple(conf["BANDPASS"])
    WIN_SEC   = float(conf["WIN_SEC"])
    OVERLAP   = float(conf["OVERLAP"])

    # Lê dados sem rótulo e pré-processa
    df_raw = read_csv_unlabeled(CSV_IN)
    df_prep = preprocess(df_raw.copy(), FS_TARGET, BANDPASS)

    # Janelamento e features
    n = len(df_prep)
    win_size = int(WIN_SEC * FS_TARGET)
    step = int(max(1, win_size * (1 - OVERLAP)))
    idxs = window_indices(n, win_size, step)
    if not idxs:
        raise ValueError("Sinal curto demais para a janela escolhida. Reduza WIN_SEC.")

    X_wins = [df_prep.iloc[s:e][["ax","ay","az","amag"]].values for s,e in idxs]
    X = extract_features(X_wins, FS_TARGET)

    # Carrega modelo
    clf = load(MODEL_IN)

    # Predição por janela
    y_idx = clf.predict(X)
    # Notas:
    # - Se o modelo for RF treinado aqui, y_idx já é inteiro de classe;
    # - Se você usar um pipeline com LabelEncoder, ajuste conforme necessário.

    # Mapeia índice → nome da classe
    idx_to_name = {i: name for i, name in enumerate(classes)}
    y_labels = [idx_to_name[int(k)] for k in y_idx]

    # (Opcional) probabilidades
    proba_cols = []
    proba_vals = None
    if PROBS and hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X)
        proba_cols = [f"prob_{c}" for c in classes]
        proba_vals = [dict(zip(proba_cols, row)) for row in proba]

    # Expande rótulos por amostra
    label_per_sample = pd.Series(index=df_raw.index, dtype=object)
    for (s,e), lbl in zip(idxs, y_labels):
        label_per_sample.iloc[s:e] = lbl

    # Monta CSV de saída: igual ao de entrada + label_pred (+ probs opcionais agregadas por janela)
    out_df = df_raw.copy()
    out_df.insert(len(out_df.columns), "label_pred", label_per_sample.values)

    # Se quiser também anexar prob por janela às amostras, pode repetir os valores por janela:
    if proba_cols:
        for col in proba_cols:
            out_df[col] = None
        for (s,e), p in zip(idxs, proba_vals):
            for col, val in p.items():
                out_df.iloc[s:e, out_df.columns.get_loc(col)] = float(val)

    Path(CSV_OUT).parent.mkdir(parents=True, exist_ok=True)
    out_df.reset_index().rename(columns={"index":"timestamp"}).to_csv(CSV_OUT, index=False, encoding="utf-8")

    print("\nPredição concluída.")
    print(f"Arquivo gerado: {CSV_OUT}")

if __name__ == "__main__":
    main()
