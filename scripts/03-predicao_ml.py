# =================================================================================================
# 03-predicao_ml.py
# -------------------------------------------------------------------------------------------------
# PROPÓSITO (VISÃO GERAL)
#   Aplica um classificador supervisionado (Random Forest, treinado previamente) para rotular
#   janelas de um CSV *sem rótulos* contendo acelerometria tri-axial (ax, ay, az). O fluxo replica
#   o preparo do treinamento: pré-processamento, janelamento, extração de *features* espectrais e
#   predição por janela, com suavização temporal.
#
#   (1) Leitura do CSV (timestamp, ax, ay, az[, contexto]).
#   (2) Estimação da Fs a partir do timestamp; se divergir da Fs do treino, reamostra (anti-alias).
#   (3) Pré-processamento: detrend + bandpass (2–12 Hz) + |a| (magnit.)
#   (4) Janelamento e *features* (Welch): f_dom, SNR, potência por sub-bandas, entropia, etc.
#   (5) Alinhamento de colunas de *features* conforme o treino.
#   (6) Predição por janela (uso correto da ordem de clf.classes_) + suavização temporal (votação).
#   (7) Expansão das predições para amostras; CSV final com label_pred (+ probabilidades).
#   (8) Plots diagnósticos opcionais.
#
# NOTAS ACADÊMICAS (motivação das *features*):
#   • Welch (PSD): menor variância que FFT direta, estável em janelas curtas.
#   • f_dom: TP (~4–6 Hz) e TE (~7–10 Hz) ocupam faixas parcialmente distintas.
#   • p_3_6, p_6_9, p_9_12 e razões (p_3_6/p_6_9 etc.) reforçam a localização espectral do tremor.
#   • Entropia espectral alta sugere ausência de tremor patológico (energia mais “espalhada”).
#   • SNR e “peak_sharpness” quantificam a “nitidez” do pico do tremor.
#
# FORMATO DE ENTRADA/SAÍDA (resumo)
#   IN : CSV com colunas obrigatórias timestamp, ax, ay, az (e opcional 'contexto').
#        • timestamp: inteiro em ms (Unix ms) ou string parseável por pandas.to_datetime.
#   OUT: (1) simulacao_predita.csv — colunas de entrada + label_pred (+ proba_*)
#        (2) predicoes_por_janela.csv — features e predições por janela (depuração).
#
# PRÁTICAS DE SEGURANÇA/ROBUSTEZ
#   • Estimativa de Fs robusta (range global + modo dos deltas).
#   • Reamostragem “segura” quando Fs_in ≠ Fs_treino (anti-alias + resample_poly).
#   • Falhas/avisos com mensagens acionáveis (o que checar/ajustar).
# -------------------------------------------------------------------------------------------------
# REQUISITOS
#   pip install numpy pandas scipy scikit-learn joblib matplotlib
# =================================================================================================

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt

# =================================== CAMINHOS / CONFIG ===================================

CSV_IN   = r"C:\Users\felip\Classificador-DP\Data\Raw\simulacao_ctx_90min.csv"         # entrada
CSV_OUT  = r"C:\Users\felip\Classificador-DP\Data\Processed\pred_simulacao_ctx.csv"     # saída por amostra
WIN_CSV  = r"C:\Users\felip\Classificador-DP\Data\Processed\pred_por_janela.csv"       # OUT depuração

MODEL_PATH   = r"C:\Users\felip\Classificador-DP\Models\modelo.joblib"
LABELS_JSON  = r"C:\Users\felip\Classificador-DP\Models\labels.json"

# Parâmetros de janelamento (devem coincidir com o treino)
WIN_SEG      = 4.0
OVERLAP_FRAC = 0.75

# Pré-processamento (mesmos do treino)
BANDPASS     = (2.0, 12.0)  # Hz

# Saída
SAVE_PROBAS_PER_SAMPLE = True

# Suavização temporal (votação deslizante)
SMOOTH_K = 5  # ímpar; 1 = sem suavização

# Plots
PLOTAR = True
PLOTS_DIR = r"C:\Users\felip\Classificador-DP\Data\Plots\Predições"

# ============================== UTILIDADES DE SINAL / FEATURES ==============================

def detectar_fs_por_timestamp(idx) -> float:
    """
    Estima a frequência de amostragem (Fs, em Hz) a partir do índice temporal (ms numérico
    ou datetime), de forma **robusta** a jitter/rounding.

    Estratégia:
      1) Converte timestamp para milissegundos como *array NumPy*.
      2) Calcula Fs_range = (N-1) / (Δt_total em segundos) — estável globalmente.
      3) Calcula Fs_mode  = 1000 / modo(deltas_ms arredondados) — capta o passo efetivo.
      4) Escolhe um candidato plausível e “clampa” para 10–200 Hz.

    Parâmetros
    ----------
    idx : array-like/datetime index
        Índice temporal a partir do qual Fs será estimada.

    Retorna
    -------
    float
        Fs estimada em Hz.

    Observações
    -----------
    • Em séries muito curtas (<3 pontos) retorna 50.0 Hz como fallback neutro.
    • O clamp 10–200 Hz evita números absurdos em caso de ruído severo.
    """
    s = pd.Series(idx).dropna()
    if np.issubdtype(s.dtype, np.datetime64):
        t_ms = s.astype("int64").to_numpy() / 1e6  # ns -> ms
    else:
        t_ms = s.astype("float64").to_numpy()

    if t_ms.size < 3:
        return 50.0

    dt_total_ms = t_ms[-1] - t_ms[0]
    fs_range = (t_ms.size - 1) / (dt_total_ms / 1000.0) if dt_total_ms > 0 else np.nan

    diffs = np.diff(t_ms)
    diffs = diffs[diffs > 0]
    if diffs.size:
        diffs_rounded = np.round(diffs)
        vals, counts = np.unique(diffs_rounded, return_counts=True)
        dt_mode_ms = float(vals[np.argmax(counts)])
        fs_mode = 1000.0 / dt_mode_ms if dt_mode_ms > 0 else np.nan
    else:
        fs_mode = np.nan

    fs_candidates = [x for x in (fs_mode, fs_range) if np.isfinite(x)]
    fs_est = fs_candidates[0] if fs_candidates else 50.0
    return float(np.clip(fs_est, 10.0, 200.0))


def bandpass_filter(x: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    """Filtro Butterworth passa-faixa [low, high] Hz para focar em 2–12 Hz e reduzir LF/HF."""
    nyq = 0.5 * fs
    lown, highn = max(low/nyq, 1e-6), min(high/nyq, 0.99999)
    b, a = signal.butter(order, [lown, highn], btype="band")
    return signal.filtfilt(b, a, x)


def preprocess(df: pd.DataFrame, fs: float, band: Tuple[float, float]) -> pd.DataFrame:
    """
    Remove tendência (detrend) por eixo, aplica o passa-faixa e computa a magnitude |a|.

    Parâmetros
    ----------
    df : DataFrame
        Colunas obrigatórias: 'ax', 'ay', 'az'. Outras colunas são preservadas.
    fs : float
        Frequência de amostragem, em Hz.
    band : (float, float)
        Par (low, high) de corte do filtro Butterworth (Hz).

    Retorna
    -------
    DataFrame
        Mesmo shape de entrada + coluna 'amag' (magnitude).
    """
    out = df.copy()
    for c in ["ax", "ay", "az"]:
        out[c] = signal.detrend(out[c].values)
        out[c] = bandpass_filter(out[c].values, fs, band[0], band[1])
    out["amag"] = np.sqrt(out["ax"]**2 + out["ay"]**2 + out["az"]**2)
    return out


def window_indices(n: int, win_size: int, step: int) -> List[Tuple[int, int]]:
    """
    Calcula pares (início, fim) de janelas semi-sobrepostas.

    Parâmetros
    ----------
    n : int
        Número total de amostras.
    win_size : int
        Tamanho da janela (amostras).
    step : int
        Passo entre janelas (amostras).

    Retorna
    -------
    list[tuple[int,int]]
        Lista de (start, end) inclusivo-exclusivo.
    """
    starts = np.arange(0, max(n - win_size + 1, 0), step, dtype=int)
    return [(s, s + win_size) for s in starts]


def spectral_features_mag(mag: np.ndarray, fs: float) -> Dict[str, float]:
    """
    Extrai *features* espectrais a partir de |a| em uma janela (Welch, nperseg<=256).

    Métricas
    --------
    • f_dom: frequência do pico do PSD.
    • p_3_6, p_6_9, p_9_12: potências por sub-bandas (Hz).
    • trem_frac: fração da energia 3–9 Hz.
    • snr: pico / mediana do PSD (robusto).
    • spec_entropy: entropia de potência (p log p).
    • peak_sharpness: pico / média local ±0.5 Hz.
    • dom_band: índice da banda dominante (0/1/2).
    • ratio_tp_te, ratio_te_tp: razões de faixas.
    • rms: amplitude RMS na janela.

    Retorna
    -------
    dict
        Dicionário com todas as métricas listadas.
    """
    f, Pxx = signal.welch(mag, fs=fs, nperseg=min(len(mag), 256))

    mask_3_12 = (f >= 3) & (f <= 12)
    mask_3_6  = (f >= 3) & (f <  6)
    mask_6_9  = (f >= 6) & (f <  9)
    mask_9_12 = (f >= 9) & (f <= 12)

    p_total = Pxx[mask_3_12].sum()
    f_dom   = f[np.argmax(Pxx)]

    p = Pxx / (np.sum(Pxx) + 1e-12)
    spec_entropy = -np.sum(p * np.log2(p + 1e-12))

    p36  = Pxx[mask_3_6].sum()  + 1e-12
    p69  = Pxx[mask_6_9].sum()  + 1e-12
    p912 = Pxx[mask_9_12].sum() + 1e-12

    trem_frac = (p36 + p69) / (p36 + p69 + p912 + 1e-12)
    snr = (Pxx.max() + 1e-12) / (np.median(Pxx) + 1e-12)

    pk_i  = int(np.argmax(Pxx))
    neigh = (f >= f_dom - 0.5) & (f <= f_dom + 0.5)
    peak_sharpness = (Pxx[pk_i] + 1e-12) / (np.mean(Pxx[neigh]) + 1e-12)

    bands = np.array([p36, p69, p912])
    dom_band = int(np.argmax(bands))  # 0=3–6 | 1=6–9 | 2=9–12

    ratio_tp_te = p36 / p69
    ratio_te_tp = p69 / p36
    rms = float(np.sqrt(np.mean(mag**2)))

    return dict(
        f_dom=f_dom, p_total=p_total, spec_entropy=spec_entropy,
        p_3_6=p36, p_6_9=p69, p_9_12=p912, snr=snr, peak_sharpness=peak_sharpness,
        dom_band=dom_band, ratio_tp_te=ratio_tp_te, ratio_te_tp=ratio_te_tp,
        trem_frac=trem_frac, rms=rms
    )


def extract_features(df_prep: pd.DataFrame, fs: float) -> Tuple[pd.DataFrame, List[Tuple[int,int]]]:
    """
    Realiza janelamento e extrai *features* por janela.

    Parâmetros
    ----------
    df_prep : DataFrame
        Sinal já pré-processado (colunas 'ax','ay','az' e 'amag').
    fs : float
        Fs em Hz.

    Retorna
    -------
    (DataFrame, list[tuple[int,int]])
        DataFrame de *features* (linhas=janelas) e lista de índices (start, end) por janela.

    Levanta
    -------
    ValueError
        Se a série for muito curta para gerar ao menos uma janela.
    """
    n = len(df_prep)
    win_size = int(WIN_SEG * fs)
    step = int(max(1, win_size * (1 - OVERLAP_FRAC)))
    idxs = window_indices(n, win_size, step)
    if not idxs:
        raise ValueError("Série muito curta para os parâmetros de janela.")

    feats = []
    amag = df_prep["amag"].values
    for (s, e) in idxs:
        feats.append(spectral_features_mag(amag[s:e], fs))
    feats_df = pd.DataFrame(feats)
    return feats_df, idxs


def majority_vote(labels: List[int], k: int = 5) -> List[int]:
    """
    Suaviza rótulos com votação deslizante de comprimento k (k ímpar).

    Parâmetros
    ----------
    labels : list[int]
        Sequência de rótulos inteiros (p. ex., códigos categóricos).
    k : int
        Tamanho da janela de votação. Ímpar; k=1 desabilita.

    Retorna
    -------
    list[int]
        Sequência suavizada.
    """
    if k < 3 or k % 2 == 0:
        return labels
    from collections import Counter
    half = k // 2
    out = []
    for i in range(len(labels)):
        a, b = max(0, i - half), min(len(labels), i + half + 1)
        win = labels[a:b]
        c = Counter(win)
        out.append(c.most_common(1)[0][0])
    return out

# ===================================== I/O / MODELO / RESAMPLE ============================

def read_csv_unlabeled(csv_path: str) -> pd.DataFrame:
    """
    Lê CSV (timestamp, ax, ay, az[, contexto]) e define índice datetime.

    Comportamento
    -------------
    • Aceita 'timestamp' inteiro em ms (Unix ms) ou string parseável.
    • Ordena por timestamp e remove duplicatas mantendo a primeira ocorrência
      (duplicatas podem surgir de merges/loggers diferentes).

    Retorna
    -------
    DataFrame
        Colunas ['ax','ay','az'] (+ 'contexto' se existir), index datetime.
    """
    df = pd.read_csv(csv_path)
    req = {"timestamp", "ax", "ay", "az"}
    if not req.issubset(df.columns):
        raise ValueError(f"CSV precisa conter colunas: {req}")

    ts = df["timestamp"]
    if np.issubdtype(ts.dtype, np.number):
        idx = pd.to_datetime(ts, unit="ms", errors="coerce")
    else:
        idx = pd.to_datetime(ts, errors="coerce")

    cols = ["ax", "ay", "az"] + (["contexto"] if "contexto" in df.columns else [])
    out = df[cols].copy()
    out.index = idx
    out.sort_index(inplace=True)
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="first")]
    return out


def _to_int_scalar(x) -> int:
    """Converte x em inteiro escalar (aceita 2, 2.0, '2', [2], np.int64...)."""
    if isinstance(x, (list, tuple, np.ndarray)) and len(x) == 1:
        x = x[0]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float,)):
        return int(round(x))
    if isinstance(x, (int,)):
        return x
    if isinstance(x, (str,)):
        return int(x.strip())
    return int(x)


def _normalize_label_mapping(label_obj) -> Dict[int, str]:
    """
    Normaliza mapeamentos comuns para {idx:int -> nome:str}.

    Aceita
    ------
    • {nome: idx}  |  {idx: nome}
    • {"labels": {...}} / {"label_map": {...}}
    • {"labels": [lista_de_nomes]} -> idx = posição
    """
    if isinstance(label_obj, dict) and ("labels" in label_obj or "label_map" in label_obj):
        inner = label_obj.get("labels", label_obj.get("label_map"))
        label_obj = inner

    inv: Dict[int, str] = {}

    if isinstance(label_obj, list):
        for i, name in enumerate(label_obj):
            inv[int(i)] = str(name)
        return inv

    if isinstance(label_obj, dict):
        if not label_obj:
            return inv
        sample_key = next(iter(label_obj.keys()))
        if isinstance(sample_key, str) and not sample_key.isdigit():
            for name, idx in label_obj.items():   # {nome: idx}
                inv[_to_int_scalar(idx)] = str(name)
        else:
            for idx, name in label_obj.items():   # {idx: nome}
                inv[_to_int_scalar(idx)] = str(name)
        return inv

    raise ValueError("Formato de mapeamento de rótulos não reconhecido.")


def load_model_and_labels(model_path: str, labels_json_fallback: str):
    """
    Carrega artefato do modelo.

    Formatos suportados
    -------------------
    A) classificador puro (ex.: RandomForestClassifier)
    B) dict {"model","label_map","features","fs","win_seg","overlap"}

    Retorna
    -------
    (clf, inv_label_map, feature_order, meta)
        clf : estimador scikit-learn.
        inv_label_map : dict[int->str] com nomes humanos por índice/label do modelo.
        feature_order : ordem de colunas esperada (ou None).
        meta : metadados opcionais do treino (fs, win_seg, overlap).
    """
    obj = joblib.load(model_path)

    clf = obj
    label_map_obj = None
    feat_order = None
    meta = {}

    if isinstance(obj, dict):
        clf = obj.get("model", clf)
        label_map_obj = obj.get("label_map", None)
        feat_order = list(obj["features"]) if "features" in obj else None
        for k in ("fs", "win_seg", "overlap"):
            if k in obj:
                meta[k] = obj[k]

    if label_map_obj is None and Path(labels_json_fallback).exists():
        with open(labels_json_fallback, "r", encoding="utf-8") as f:
            label_map_obj = json.load(f)

    if label_map_obj is not None:
        inv_label_map = _normalize_label_mapping(label_map_obj)
    else:
        if hasattr(clf, "classes_"):
            # classes_ pode conter nomes (strings) ou inteiros; preservamos a ordem
            inv_label_map = {int(i): str(c) for i, c in enumerate(clf.classes_)}
        else:
            raise ValueError("Não foi possível determinar o mapeamento de rótulos.")

    return clf, inv_label_map, feat_order, meta


def align_feature_columns(df_feats: pd.DataFrame, expected_order: List[str] | None) -> pd.DataFrame:
    """
    Garante que a ordem/nomes de *features* batem com o treino.

    Comportamento
    -------------
    • Se expected_order é None, devolve uma cópia de df_feats.
    • Caso contrário, cria colunas faltantes com 0.0 e reordena exatamente.
    """
    if expected_order is None:
        return df_feats.copy()
    out = df_feats.copy()
    for col in expected_order:
        if col not in out.columns:
            out[col] = 0.0
    return out[expected_order]


def resample_to_fs(df_in: pd.DataFrame, fs_out: float) -> pd.DataFrame:
    """
    Reamostra o dataframe (index datetime) para uma Fs alvo usando anti-alias + `resample_poly`.

    Passos
    ------
    1) Interpola para um eixo equiespaçado (em s) — ameniza irregularidades.
    2) Aplica filtro passa-baixa de segurança e `resample_poly` (p/q inteiros aproximados).
    3) Reconstrói índice datetime regular em fs_out e reatribui 'contexto' por forward-fill.

    Observação
    ----------
    • Preserva conteúdo < ~0.45*min(fs_in, fs_out), reduzindo riscos de aliasing.
    """
    if not np.issubdtype(df_in.index.dtype, np.datetime64):
        raise ValueError("Index deve ser datetime para reamostrar.")

    # Fs de entrada (média pelo range)
    t = df_in.index.view("int64").astype(np.float64) / 1e9  # segundos unix
    fs_in = (len(t) - 1) / (t[-1] - t[0])
    if not np.isfinite(fs_in) or fs_in <= 0:
        raise ValueError("Não foi possível estimar Fs de entrada para reamostragem.")

    cols_num = ["ax", "ay", "az"]
    cols_ctx = [c for c in df_in.columns if c not in cols_num]

    # Sinais numéricos como arrays equiespaçados por interp linear
    t_uniform_in = np.linspace(t[0], t[-1], len(t))
    X = np.vstack([np.interp(t_uniform_in, t, df_in[c].to_numpy()) for c in cols_num])

    # Razões inteiras aproximadas para resample_poly
    ratio = fs_out / fs_in
    q = max(1, int(round(100 / max(ratio, 1e-9))))
    p = max(1, int(round(ratio * q)))

    # Anti-alias extra (corte 0.45*min(fs_in, fs_out))
    fc = 0.45 * min(fs_in, fs_out)
    b, a = signal.butter(4, fc / (0.5 * fs_in))
    X_f = signal.filtfilt(b, a, X, axis=1)

    X_rs = signal.resample_poly(X_f, p, q, axis=1)
    n_out = X_rs.shape[1]

    # Novo índice datetime regular em fs_out
    dt = 1.0 / fs_out
    t_uniform_out = np.arange(n_out) * dt + t_uniform_in[0]
    new_index = pd.to_datetime(t_uniform_out, unit="s")

    df_num = pd.DataFrame(X_rs.T, index=new_index, columns=cols_num)

    # contexto por forward fill no novo índice
    if cols_ctx:
        ctx = df_in[cols_ctx].reindex(df_num.index, method="ffill")
        out = pd.concat([df_num, ctx], axis=1)
    else:
        out = df_num

    return out

# ======================================== PLOTS ========================================

def plot_distribuicao_janelas(y_pred_names: List[str], out_dir: Path):
    """Salva/mostra histograma de contagem de janelas por classe (diagnóstico)."""
    vc = pd.Series(y_pred_names).value_counts().sort_index()
    plt.figure(figsize=(7,4))
    vc.plot(kind="bar")
    plt.ylabel("Contagem")
    plt.title("Distribuição de janelas por classe")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "pred_janelas_distribuicao.png", dpi=140)
    plt.show()


def plot_linha_tempo_classes(idxs: List[Tuple[int,int]], y_pred_names: List[str], fs: float, out_dir: Path):
    """Linha do tempo (step) de classes por janela; útil para checar estabilidade temporal."""
    t_centers = [((s+e)/2)/fs for (s,e) in idxs]
    classes = pd.Categorical(y_pred_names).codes
    plt.figure(figsize=(10,2.8))
    plt.step(t_centers, classes, where="mid")
    plt.yticks(range(len(set(classes))), sorted(set(y_pred_names)))
    plt.xlabel("Tempo (s)")
    plt.title("Linha do tempo de classes (por janela)")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "pred_linha_tempo.png", dpi=140)
    plt.show()

# ======================================== PIPELINE ========================================

def run_predict(csv_in: str = CSV_IN, csv_out: str = CSV_OUT):
    """
    Executa a pipeline completa de inferência no CSV dado e salva as saídas.

    Passos principais
    -----------------
    1) Leitura + estimativa de Fs (e reamostragem se necessário/indicado pelos metadados).
    2) Pré-processamento, janelamento e extração de features.
    3) Alinhamento de features e predição por janela (respeitando clf.classes_).
    4) Suavização temporal, expansão por amostra, CSVs e plots de diagnóstico.
    """
    # ---------------- (1) Ler CSV e estimar Fs ----------------
    df_raw = read_csv_unlabeled(csv_in)
    fs_detect = float(detectar_fs_por_timestamp(df_raw.index))
    print(f"[diag] Fs detectada ≈ {fs_detect:.1f} Hz | amostras={len(df_raw)}")

    # ---------------- (2) Carregar modelo/labels/metadados ----------------
    clf, inv_label_map, feat_order, meta = load_model_and_labels(MODEL_PATH, LABELS_JSON)

    fs = fs_detect
    fs_model = meta.get("fs", None)
    if fs_model is not None:
        fs_model = float(fs_model)
        if abs(fs_detect - fs_model) / max(fs_model, 1e-9) > 0.05:
            print(f"[warn] Fs detectada ({fs_detect:.1f} Hz) difere da Fs do treino ({fs_model:.1f} Hz). "
                  f"Reamostrando para {fs_model:.1f} Hz...")
            df_raw = resample_to_fs(df_raw, fs_model)
            fs = fs_model
        else:
            fs = fs_model

    # Adaptar janela/overlap a metadados do treino (se existirem)
    global WIN_SEG, OVERLAP_FRAC
    WIN_SEG = float(meta.get("win_seg", WIN_SEG))
    OVERLAP_FRAC = float(meta.get("overlap", OVERLAP_FRAC))

    # ---------------- (3) Pré-processar ----------------
    df_prep = preprocess(df_raw[["ax","ay","az"]], fs, BANDPASS)

    # ---------------- (4) Janelar + features ----------------
    df_feats, idxs = extract_features(df_prep, fs)
    print(f"[diag] janelas={len(df_feats)}  (win={WIN_SEG:.2f}s, overlap={int(OVERLAP_FRAC*100)}%)")

    # Diagnóstico rápido de features (sanidade)
    for col in ["f_dom", "snr", "spec_entropy", "p_3_6", "p_6_9", "p_9_12"]:
        if col in df_feats.columns:
            med = float(np.median(df_feats[col]))
            print(f"[diag] mediana {col}: {med:.3f}")

    # ---------------- (5) Alinhar colunas de features ----------------
    if feat_order is not None:
        missing = [c for c in feat_order if c not in df_feats.columns]
        if len(missing) > 0.2 * len(feat_order):
            raise RuntimeError("Inconsistência de features: muitas colunas esperadas estão ausentes. "
                               f"Faltando: {missing}")
    df_feats_aligned = align_feature_columns(df_feats, feat_order)

    # ---------------- (6) Predizer por janela (usando clf.classes_) ----------------
    # MUITO IMPORTANTE:
    #   y_proba[:, j] corresponde à classe clf.classes_[j].
    #   Portanto, o índice “ganhador” é uma POSIÇÃO, e o rótulo correto é classes_[pos].
    class_order = getattr(clf, "classes_", None)
    if hasattr(clf, "predict_proba"):
        y_proba = clf.predict_proba(df_feats_aligned.values)
        y_pos   = np.argmax(y_proba, axis=1)  # posição no vetor de classes
        if class_order is not None:
            y_raw = np.array(class_order)[y_pos]  # rótulo bruto na convenção do modelo
        else:
            y_raw = y_pos  # fallback improvável
    else:
        y_raw = clf.predict(df_feats_aligned.values)
        y_proba = None
        y_pos = None

    # Converte y_raw (que pode ser int ou string) para nomes humanos via inv_label_map
    # - se for numérico: tenta mapear como índice
    # - se for string: usa diretamente
    y_pred_names = []
    for r in y_raw:
        if isinstance(r, (int, np.integer)):
            y_pred_names.append(inv_label_map.get(int(r), f"classe_{int(r)}"))
        else:
            y_pred_names.append(str(r))

    # Suavização temporal
    # (se as classes forem strings, convertemos para códigos categóricos e suavizamos nesses códigos)
    if SMOOTH_K >= 3 and SMOOTH_K % 2 == 1:
        cats = pd.Categorical(y_pred_names)
        smooth_codes = majority_vote(cats.codes.tolist(), k=SMOOTH_K)
        y_pred_names = [cats.categories[c] for c in smooth_codes]

    # Diagnóstico: ordem das classes do modelo e medianas de probas
    if class_order is not None:
        print(f"[diag] ordem de classes do modelo: {list(map(str, class_order))}")
        if y_proba is not None:
            meds = {str(class_order[j]): float(np.median(y_proba[:, j])) for j in range(y_proba.shape[1])}
            print(f"[diag] medianas de probas por classe: {meds}")

    # ---------------- (7) Salvar CSV por janela (depuração) ----------------
    win_df = df_feats.copy()
    win_df.insert(0, "label_pred", y_pred_names)
    if y_proba is not None and class_order is not None:
        # nomear as colunas estritamente na ordem de clf.classes_
        proba_cols = [f"proba_{str(c)}" for c in class_order]
        for j, col in enumerate(proba_cols):
            win_df[col] = y_proba[:, j]
    Path(WIN_CSV).parent.mkdir(parents=True, exist_ok=True)
    win_df.to_csv(WIN_CSV, index=False, encoding="utf-8")
    print(f"[diag] features salvas em: {WIN_CSV}")

    # ---------------- (8) Espalhar rótulo/probas para cada amostra ----------------
    label_per_sample = pd.Series(index=df_raw.index, dtype=object)
    proba_per_sample = None
    if SAVE_PROBAS_PER_SAMPLE and (y_proba is not None) and (class_order is not None):
        proba_per_sample = {str(class_order[j]): pd.Series(0.0, index=df_raw.index)
                            for j in range(y_proba.shape[1])}

    for (s_e, lbl, i_win) in zip(extract_features(df_prep, fs)[1], y_pred_names, range(len(y_pred_names))):
        s, e = s_e
        label_per_sample.iloc[s:e] = lbl
        if proba_per_sample is not None:
            for j in range(y_proba.shape[1]):
                cname = str(class_order[j])
                proba_per_sample[cname].iloc[s:e] = float(y_proba[i_win, j])

    # ---------------- (9) Escrever CSV final ----------------
    out_df = df_raw.copy()
    out_df.insert(len(out_df.columns), "label_pred", label_per_sample.values)
    if proba_per_sample is not None:
        for cname, ser in proba_per_sample.items():
            out_df.insert(len(out_df.columns), f"proba_{cname}", ser.values)

    Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
    out_df.reset_index().rename(columns={"index": "timestamp"}).to_csv(csv_out, index=False, encoding="utf-8")

    # ---------------- (10) Relato + plots ----------------
    print("\n=== RELATÓRIO (inferência) ===")
    print(f"Entrada : {csv_in}")
    print(f"Saída   : {csv_out}")
    print(f"Janelas : {len(y_pred_names):5d}  |  Fs usada: {fs:.2f} Hz  |  Janela: {WIN_SEG:.2f}s  Overlap: {int(OVERLAP_FRAC*100)}%")

    print("\nDistribuição de janelas por classe:")
    print(pd.Series(y_pred_names).value_counts())

    if PLOTAR:
        out_dir = Path(PLOTS_DIR)
        plot_distribuicao_janelas(y_pred_names, out_dir)
        # para o eixo de tempo dos plots usamos 'fs' já validada
        feats_tmp, idxs_tmp = df_feats, extract_features(df_prep, fs)[1]
        plot_linha_tempo_classes(idxs_tmp, y_pred_names, fs, out_dir)

    print("\n[ok] Inferência concluída com sucesso.")


# Execução direta
if __name__ == "__main__":
    import sys, traceback
    try:
        print(">>> Iniciando 03-predicao_ml.py ...", flush=True)
        run_predict(CSV_IN)
    except Exception as e:
        print("\n!! ERRO durante a execução:", e, file=sys.stderr, flush=True)
        traceback.print_exc()
    print(">>> Fim.")
