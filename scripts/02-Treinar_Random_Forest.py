# =================================================================================================
# 02-Treinar_Random_Forest.py
# -------------------------------------------------------------------------------------------------
# PROPÓSITO (VISÃO GERAL)
#   Treinar um classificador supervisionado (Random Forest) para distinguir:
#       - tremor_parkinsoniano (TP) ~ 4–6 Hz
#       - tremor_essencial     (TE) ~ 7–10 Hz
#       - sem_tremor_patologico (SP) ~ ausência de tremor patológico
#
#   O script:
#     1) Lê um CSV *rotulado* gerado pelo simulador (timestamp, ax, ay, az, contexto, label_true).
#     2) Estima a Fs, pré-processa (detrend + bandpass 2–12 Hz) e calcula magnitude |a|.
#     3) Divide em janelas (WIN_SEG, OVERLAP_FRAC) e extrai *features* espectrais (Welch) por janela.
#     4) Colapsa o rótulo por janela (maioria de label_true na janela).
#     5) Treina RandomForest (com class_weight="balanced") e avalia (hold-out).
#     6) Salva: modelo .joblib, mapeamento de rótulos e um CSV de features para auditoria.
#     7) (NOVO) Gera *plots* de diagnóstico (distribuição, matriz de confusão, importâncias).
#
# NOTAS ACADÊMICAS
#   • Por que magnitude |a|? Reduz dependência de orientação do sensor e agrega energia tri-axial.
#   • Por que Welch? Estimativa robusta de densidade espectral de potência para janelas curtas.
#   • Por que Random Forest? Forte baseline, não requer normalização pesada e lida bem com
#     *features* heterogêneas.
# =================================================================================================

from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from scipy import signal

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import json

# ======== (NOVO) — bibliotecas apenas para a parte de plotagem ========
import matplotlib.pyplot as plt
# ======================================================================


# ============================== CAMINHOS ==============================
CSV_IN       = r"C:\Users\felip\Classificador-DP\Data\Raw\simulacao_rotulada.csv"   # do simulador
FEATURES_CSV = r"C:\Users\felip\Classificador-DP\Data\Processed\treino_features_janelas.csv"
MODEL_OUT    = r"C:\Users\felip\Classificador-DP\Models\modelo.joblib"
LABELS_JSON  = r"C:\Users\felip\Classificador-DP\Models\labels.json"

# (NOVO) Controle da plotagem
PLOTAR     = True
PLOTS_DIR  = r"C:\Users\felip\Classificador-DP\Data\Plots\Treino"

# ======================= PARÂMETROS DE SINAL =========================
WIN_SEG       = 4.0        # duração da janela (s)
OVERLAP_FRAC  = 0.75       # sobreposição [0–1]
BANDPASS      = (2.0, 12.0)

# Diagnóstico
PRINT_DIAG    = True

# ------------------ Rótulos padronizados ----------------
LBL_TP   = "tremor_parkinsoniano"
LBL_TE   = "tremor_essencial"
LBL_NONE = "sem_tremor_patologico"


# =====================================================================
# Utilidades de IO e Sinal
# =====================================================================
def detectar_fs_por_timestamp(idx) -> float:
    """Estima Fs (Hz) a partir do índice temporal (ms numérico ou datetime)."""
    s = pd.Series(idx).dropna()
    if np.issubdtype(s.dtype, np.datetime64):
        # .view -> .astype para evitar FutureWarning
        t_ms = s.astype("int64") / 1e6
    else:
        t_ms = s.astype("float64").values
    diffs = np.diff(t_ms)
    diffs = diffs[diffs > 0]
    med_ms = np.median(diffs) if diffs.size else np.nan
    if not np.isfinite(med_ms) or med_ms <= 0:
        return 50.0
    return 1000.0 / med_ms


def read_csv_labeled(csv_path: str) -> pd.DataFrame:
    """
    Lê CSV rotulado do simulador:
      timestamp, ax, ay, az, contexto, label_true
    Retorna DataFrame indexado por datetime.
    """
    df = pd.read_csv(csv_path)
    req = {"timestamp", "ax", "ay", "az", "label_true"}
    if not req.issubset(df.columns):
        raise ValueError(f"CSV precisa conter colunas: {req}")

    ts = df["timestamp"]
    if np.issubdtype(ts.dtype, np.number):
        idx = pd.to_datetime(ts, unit="ms", errors="coerce")
    else:
        idx = pd.to_datetime(ts, errors="coerce")

    out = df[["ax", "ay", "az", "contexto", "label_true"]].copy()
    out.index = idx
    out = out.sort_index()

    # normaliza contexto/labels
    out["contexto"] = out.get("contexto", "desconhecido").astype(str).str.lower().str.strip()
    out.loc[~out["contexto"].isin(["repouso", "acao"]), "contexto"] = "desconhecido"
    out["label_true"] = out["label_true"].astype(str).str.lower().str.strip()
    return out


def bandpass_filter(x: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    lown, highn = max(low/nyq, 1e-6), min(high/nyq, 0.99999)
    b, a = signal.butter(order, [lown, highn], btype="band")
    return signal.filtfilt(b, a, x)


def preprocess(df: pd.DataFrame, fs: float, band: Tuple[float, float]) -> pd.DataFrame:
    """Detrend + filtro passa-faixa por eixo + magnitude |a|."""
    out = df.copy()
    for c in ["ax", "ay", "az"]:
        out[c] = signal.detrend(out[c].values)
        out[c] = bandpass_filter(out[c].values, fs, band[0], band[1])
    out["amag"] = np.sqrt(out["ax"]**2 + out["ay"]**2 + out["az"]**2)
    return out


def window_indices(n: int, win_size: int, step: int) -> List[Tuple[int, int]]:
    """Retorna (início, fim) de janelas com passo 'step' (amostras)."""
    starts = np.arange(0, max(n - win_size + 1, 0), step, dtype=int)
    return [(s, s + win_size) for s in starts]


def spectral_features_mag(mag: np.ndarray, fs: float) -> Dict[str, float]:
    """
    Features espectrais (Welch) da magnitude |a|.
    Inclui energia por sub-bandas, pico dominante, entropia espectral, SNR e "nitidez".
    """
    f, Pxx = signal.welch(mag, fs=fs, nperseg=min(len(mag), 256))

    # Sub-bandas clássicas para tremor
    mask_3_12 = (f >= 3) & (f <= 12)
    mask_3_6  = (f >= 3) & (f <  6)
    mask_6_9  = (f >= 6) & (f <  9)
    mask_9_12 = (f >= 9) & (f <= 12)

    p_total = float(Pxx[mask_3_12].sum())
    p36  = float(Pxx[mask_3_6].sum())
    p69  = float(Pxx[mask_6_9].sum())
    p912 = float(Pxx[mask_9_12].sum())

    f_dom   = float(f[np.argmax(Pxx)])
    pk_i  = int(np.argmax(Pxx))
    neigh = (f >= f_dom - 0.5) & (f <= f_dom + 0.5)
    sharp = float((Pxx[pk_i] + 1e-12) / (np.mean(Pxx[neigh]) + 1e-12))

    snr = float((Pxx.max() + 1e-12) / (np.median(Pxx) + 1e-12))
    p = Pxx / (np.sum(Pxx) + 1e-12)
    spec_entropy = float(-np.sum(p * np.log2(p + 1e-12)))

    trem_frac = float((p36 + p69) / (p36 + p69 + p912 + 1e-12))
    dom_band = int(np.argmax([p36, p69, p912]))
    ratio_tp_te = float((p36 + 1e-12) / (p69 + 1e-12))
    ratio_te_tp = float((p69 + 1e-12) / (p36 + 1e-12))

    return dict(
        f_dom=f_dom, p_total=p_total, spec_entropy=spec_entropy,
        p_3_6=p36, p_6_9=p69, p_9_12=p912, snr=snr, peak_sharpness=sharp,
        dom_band=dom_band, ratio_tp_te=ratio_tp_te, ratio_te_tp=ratio_te_tp,
        trem_frac=trem_frac
    )


# =====================================================================
# Pipeline: extração de features por janela
# =====================================================================
def extrair_dataset_de_janelas(csv_in: str) -> Tuple[pd.DataFrame, float]:
    df = read_csv_labeled(csv_in)
    fs = int(round(detectar_fs_por_timestamp(df.index)))
    if PRINT_DIAG:
        print(f"[diag] Fs detectada ≈ {fs} Hz | amostras={len(df)}")

    prep = preprocess(df[["ax", "ay", "az"]], fs, BANDPASS)

    win_size = int(WIN_SEG * fs)
    step = int(max(1, win_size * (1 - OVERLAP_FRAC)))
    idxs = window_indices(len(prep), win_size, step)
    if PRINT_DIAG:
        print(f"[diag] janelas={len(idxs)}  (win={WIN_SEG:.2f}s, overlap={OVERLAP_FRAC*100:.0f}%)")

    rows = []
    for (s, e) in idxs:
        mag = prep.iloc[s:e]["amag"].values
        feats = spectral_features_mag(mag, fs)
        # rótulo por janela = maioria do label_true dentro da janela
        lbl = df.iloc[s:e]["label_true"].mode()
        label_win = lbl.iloc[0] if len(lbl) else LBL_NONE
        feats["label_true"] = label_win
        rows.append(feats)

    feat_df = pd.DataFrame(rows)
    return feat_df, fs


# =====================================================================
# Treino / Avaliação / Salvamento + PLOTS
# =====================================================================
def _plot_distribuicao(labels_series: pd.Series, outdir: Path):
    """Barras da contagem de janelas por classe."""
    outdir.mkdir(parents=True, exist_ok=True)
    vc = labels_series.value_counts()
    plt.figure(figsize=(6,4))
    vc.plot(kind="bar")
    plt.title("Distribuição de janelas por classe")
    plt.ylabel("Contagem")
    plt.tight_layout()
    plt.savefig(outdir / "01_distribuicao_janelas.png", dpi=160)
    plt.show()


def _plot_confusion(cm: np.ndarray, class_names: list, outdir: Path):
    """Heatmap simples da matriz de confusão."""
    plt.figure(figsize=(6.2,5.2))
    im = plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Matriz de confusão (hold-out)")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=30, ha="right")
    plt.yticks(tick_marks, class_names)
    # anotações
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel("Verdadeiro")
    plt.xlabel("Predito")
    plt.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    plt.savefig(outdir / "02_matriz_confusao.png", dpi=160)
    plt.show()


def _plot_feature_importances(model: RandomForestClassifier, feat_names: list, outdir: Path, top_k: int = 20):
    """Gráfico de barras com as top-k importâncias das *features*."""
    imps = model.feature_importances_
    order = np.argsort(imps)[::-1][:top_k]
    plt.figure(figsize=(8,5))
    plt.barh(np.array(feat_names)[order][::-1], imps[order][::-1])
    plt.title(f"Importâncias das features (top {top_k})")
    plt.xlabel("Importância (Gini)")
    plt.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    plt.savefig(outdir / "03_importancias_features.png", dpi=160)
    plt.show()


def run_train(csv_in: str = CSV_IN):
    feats, fs = extrair_dataset_de_janelas(csv_in)

    # salva features para auditoria/curiosidade
    Path(FEATURES_CSV).parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(FEATURES_CSV, index=False)
    if PRINT_DIAG:
        print("[diag] features salvas em:", FEATURES_CSV)
        print("[diag] distribuição por janela:")
        print(feats["label_true"].value_counts())

    # plot 1 — distribuição
    if PLOTAR:
        _plot_distribuicao(feats["label_true"], Path(PLOTS_DIR))

    # monta X, y
    y = feats["label_true"].values
    X = feats.drop(columns=["label_true"]).values

    # mapeia rótulos -> inteiros (persistido para predição)
    labels = sorted(pd.Series(y).unique().tolist())
    lbl2id = {lbl: i for i, lbl in enumerate(labels)}
    y_id = np.array([lbl2id[v] for v in y], dtype=int)

    # split hold-out estratificado
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_id, test_size=0.25, random_state=42, stratify=y_id
    )

    # Random Forest (baseline forte)
    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)

    # avaliação
    y_pred = clf.predict(X_te)
    print("\n=== RELATÓRIO (hold-out) ===")
    print(classification_report(y_te, y_pred, target_names=labels, digits=4))
    cm = confusion_matrix(y_te, y_pred)
    print("Matriz de confusão:\n", cm)

    # plot 2 — matriz de confusão
    if PLOTAR:
        _plot_confusion(cm, labels, Path(PLOTS_DIR))

    # plot 3 — importâncias
    if PLOTAR:
        _plot_feature_importances(clf, list(feats.drop(columns=['label_true']).columns), Path(PLOTS_DIR), top_k=20)

    # salvamento
    Path(MODEL_OUT).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=clf, fs=fs, features=list(feats.drop(columns=['label_true']).columns)), MODEL_OUT)
    with open(LABELS_JSON, "w", encoding="utf-8") as f:
        json.dump(dict(labels=labels, lbl2id=lbl2id), f, ensure_ascii=False, indent=2)

    print("\n[ok] Modelo salvo em:", MODEL_OUT)
    print("[ok] Labels salvos em:", LABELS_JSON)


if __name__ == "__main__":
    run_train()