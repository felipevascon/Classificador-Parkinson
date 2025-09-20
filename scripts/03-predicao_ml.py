# =================================================================================================
# 03-Predicao_ML.py
# -------------------------------------------------------------------------------------------------
# PROPÓSITO (VISÃO GERAL)
#   Aplicar um classificador (Random Forest) previamente treinado para rotular janelas de um CSV
#   *sem rótulos* contendo acelerometria tri-axial (ax, ay, az). O fluxo replica fielmente o
#   preparo do treinamento: pré-processamento, janelamento, extração de *features* espectrais e
#   predição por janela, com opção de suavização temporal.
#
#   (1) Leitura do CSV (timestamp, ax, ay, az[, contexto]).
#   (2) Estimação da Fs a partir do timestamp; se divergir da Fs do treino, reamostra (anti-alias).
#   (3) Pré-processamento: detrend + bandpass (2–12 Hz) + |a| (magnitude).
#   (4) Janelamento e *features* (Welch): f_dom, SNR, potências por sub-bandas, entropia, etc.
#   (5) Alinhamento de colunas conforme o treino.
#   (6) Predição (respeitando a ordem de clf.classes_) + suavização por votação deslizante.
#   (7) Expansão das predições para amostras; CSV final com label_pred (+ probabilidades).
#   (8) Plots e tabela-resumo PNG opcionais.
#
# NOTAS ACADÊMICAS (motivação das *features*):
#   • Welch (PSD): menor variância que FFT “simples”, estável com janelas curtas (segundos).
#   • f_dom: TP (~4–6 Hz) e TE (~7–10 Hz) ocupam faixas distintas → discriminatividade.
#   • p_3_6, p_6_9, p_9_12 e razões entre bandas (p_3_6/p_6_9 etc.) explicitam “onde” está a energia.
#   • Entropia espectral: energia mais espalhada (maior entropia) costuma indicar ausência de tremor
#     patológico; picos “finos” (baixa entropia + SNR alto) favorecem TP/TE.
#
# ENTRADA/SAÍDA
#   IN : CSV com colunas obrigatórias timestamp, ax, ay, az (e opcional 'contexto').
#        • timestamp: inteiro em ms (Unix ms) ou string parseável por pandas.to_datetime.
#   OUT: (1) Data/Processed/pred_simulacao_ctx.csv — amostra-a-amostra, com label_pred (+ prob_*).
#        (2) Data/Processed/pred_por_janela.csv     — features e predições por janela (debug/auditoria).
#        (3) Data/Processed/pred_resumo.csv         — contagens por classe + total de amostras.
#        (4) Data/Plots/Predições/pred_resumo.png   — mesma tabela em PNG para slides.
#
# ROBUSTEZ
#   • Estimativa de Fs robusta a jitter (range global + modo dos deltas).
#   • Reamostragem segura (anti-alias + resample_poly) quando Fs_in ≠ Fs_treino.
#   • Decodificação robusta de classes (tokens -> nomes humanos), preservando a ordem de predict_proba.
# =================================================================================================

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import signal

# ====== Backend headless para salvar figuras sem abrir janelas (execução por CLI) ======
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# =======================================================================================


# =================================== CAMINHOS / CONFIG ===================================

# Entrada/saídas
CSV_IN   = r"C:\Users\felip\Classificador-DP\Data\Raw\simulacao_teste_sintetico.csv"          # entrada (sem rótulos)
CSV_OUT  = r"C:\Users\felip\Classificador-DP\Data\Processed\pred_simulacao_ctx.csv"      # saída por amostra
WIN_CSV  = r"C:\Users\felip\Classificador-DP\Data\Processed\pred_por_janela.csv"         # saída por janela (debug)
RESUMO_CSV = r"C:\Users\felip\Classificador-DP\Data\Processed\pred_resumo.csv"

# >>> Usar o modelo OTIMIZADO (melhor desempenho no hold-out)
MODEL_PATH   = r"C:\Users\felip\Classificador-DP\Models\modelo_otimizado.joblib"
LABELS_JSON  = r"C:\Users\felip\Classificador-DP\Models\labels.json"

# Parâmetros de janelamento (serão sobrescritos se existirem no artefato)
WIN_SEG      = 4.0
OVERLAP_FRAC = 0.75

# Pré-processamento (mesmos do treino)
BANDPASS     = (2.0, 12.0)  # Hz

# Controle de saída
SAVE_PROBAS_PER_SAMPLE = True
SMOOTH_K = 5  # suavização temporal por votação deslizante (ímpar; 1 desliga)

# Plots / Tabelas (para slides)
PLOTAR = True
PLOTS_DIR = r"C:\Users\felip\Classificador-DP\Data\Plots\Predições"


# ============================== UTILIDADES DE SINAL / FEATURES ==============================

def detectar_fs_por_timestamp(idx) -> float:
    """Estima Fs (Hz) a partir do índice temporal, robusta a jitter/rounding."""
    s = pd.Series(idx).dropna()
    if np.issubdtype(s.dtype, np.datetime64):
        t_ms = s.astype("int64").to_numpy() / 1e6  # ns → ms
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
    """Filtro Butterworth passa-faixa [low, high] Hz (remove LF/HF e foca 2–12 Hz)."""
    nyq = 0.5 * fs
    lown, highn = max(low/nyq, 1e-6), min(high/nyq, 0.99999)
    b, a = signal.butter(order, [lown, highn], btype="band")
    return signal.filtfilt(b, a, x)


def preprocess(df: pd.DataFrame, fs: float, band: Tuple[float, float]) -> pd.DataFrame:
    """Detrend por eixo + passa-faixa + magnitude |a| (robusta à orientação do sensor)."""
    out = df.copy()
    for c in ["ax", "ay", "az"]:
        out[c] = signal.detrend(out[c].values)
        out[c] = bandpass_filter(out[c].values, fs, band[0], band[1])
    out["amag"] = np.sqrt(out["ax"]**2 + out["ay"]**2 + out["az"]**2)
    return out


def window_indices(n: int, win_size: int, step: int) -> List[Tuple[int, int]]:
    """Gera pares (início, fim) de janelas semi-sobrepostas (intervalo [s,e))."""
    starts = np.arange(0, max(n - win_size + 1, 0), step, dtype=int)
    return [(s, s + win_size) for s in starts]


def spectral_features_mag(mag: np.ndarray, fs: float) -> Dict[str, float]:
    """
    *Features* espectrais a partir de |a| numa janela via Welch (nperseg ≤ 256):
    - f_dom (Hz), p_total (3–12 Hz), p_3_6, p_6_9, p_9_12, trem_frac (3–9 / (3–12)),
      snr (pico/mediana), spec_entropy (Shannon), peak_sharpness (pico / média local ±0.5 Hz),
      dom_band (0/1/2), razões inter-bandas (ratio_tp_te, ratio_te_tp), rms.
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
    """Janelamento + *features* por janela. Lança ValueError se não houver ao menos uma janela."""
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
    """Suavização por votação deslizante de tamanho k (impõe consistência temporal)."""
    if k < 3 or k % 2 == 0:
        return labels
    from collections import Counter
    half = k // 2
    out = []
    for i in range(len(labels)):
        a, b = max(0, i - half), min(len(labels), i + half + 1)
        c = Counter(labels[a:b])
        out.append(c.most_common(1)[0][0])
    return out


# ===================================== I/O / MODELO / RESAMPLE ============================

def read_csv_unlabeled(csv_path: str) -> pd.DataFrame:
    """Lê CSV (timestamp, ax, ay, az[, contexto]), define índice datetime, ordena e remove duplicatas."""
    df = pd.read_csv(csv_path)
    req = {"timestamp", "ax", "ay", "az"}
    if not req.issubset(df.columns):
        raise ValueError(f"CSV precisa conter colunas: {req}")
    ts = df["timestamp"]
    idx = pd.to_datetime(ts, unit="ms", errors="coerce") if np.issubdtype(ts.dtype, np.number) \
          else pd.to_datetime(ts, errors="coerce")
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
    if isinstance(x, float):
        return int(round(x))
    if isinstance(x, int):
        return x
    if isinstance(x, str):
        return int(x.strip())
    return int(x)


def _normalize_label_mapping(label_obj) -> Dict[int, str]:
    """
    Normaliza mapeamentos para {idx:int -> nome:str}.
    Aceita:
      • {nome: idx}  |  {idx: nome}
      • {"labels": {...}} / {"label_map": {...}}
      • {"labels": [lista_de_nomes]} → idx = posição
    """
    if isinstance(label_obj, dict) and ("labels" in label_obj or "label_map" in label_obj):
        label_obj = label_obj.get("labels", label_obj.get("label_map"))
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
    Formatos suportados:
      A) Estimador scikit-learn
      B) dict {"model","label_map","features","fs","win_seg","overlap"}
    Retorna (clf, inv_label_map, feature_order, meta).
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
            inv_label_map = {int(i): str(c) for i, c in enumerate(clf.classes_)}
        else:
            raise ValueError("Não foi possível determinar o mapeamento de rótulos.")
    return clf, inv_label_map, feat_order, meta


def align_feature_columns(df_feats: pd.DataFrame, expected_order: List[str] | None) -> pd.DataFrame:
    """Garante que a ordem/nomes de *features* batem com o treino. Cria faltantes com 0.0 e reordena."""
    if expected_order is None:
        return df_feats.copy()
    out = df_feats.copy()
    for col in expected_order:
        if col not in out.columns:
            out[col] = 0.0
    # reporta *extras* (não usadas) — apenas informativo
    extras = [c for c in out.columns if c not in expected_order]
    if extras:
        print(f"[info] {len(extras)} features extras presentes (serão ignoradas).")
    return out[expected_order]


def resample_to_fs(df_in: pd.DataFrame, fs_out: float) -> pd.DataFrame:
    """Reamostra (index datetime) para Fs alvo com anti-alias + resample_poly. Preserva conteúdo útil."""
    if not np.issubdtype(df_in.index.dtype, np.datetime64):
        raise ValueError("Index deve ser datetime para reamostrar.")
    t = df_in.index.view("int64").astype(np.float64) / 1e9  # segundos
    fs_in = (len(t) - 1) / (t[-1] - t[0])
    if not np.isfinite(fs_in) or fs_in <= 0:
        raise ValueError("Não foi possível estimar Fs de entrada.")
    cols_num = ["ax", "ay", "az"]
    cols_ctx = [c for c in df_in.columns if c not in cols_num]
    t_uniform_in = np.linspace(t[0], t[-1], len(t))
    X = np.vstack([np.interp(t_uniform_in, t, df_in[c].to_numpy()) for c in cols_num])
    ratio = fs_out / fs_in
    q = max(1, int(round(100 / max(ratio, 1e-9))))
    p = max(1, int(round(ratio * q)))
    fc = 0.45 * min(fs_in, fs_out)
    b, a = signal.butter(4, fc / (0.5 * fs_in))
    X_f = signal.filtfilt(b, a, X, axis=1)
    X_rs = signal.resample_poly(X_f, p, q, axis=1)
    n_out = X_rs.shape[1]
    dt = 1.0 / fs_out
    t_uniform_out = np.arange(n_out) * dt + t_uniform_in[0]
    new_index = pd.to_datetime(t_uniform_out, unit="s")
    df_num = pd.DataFrame(X_rs.T, index=new_index, columns=cols_num)
    if cols_ctx:
        ctx = df_in[cols_ctx].reindex(df_num.index, method="ffill")
        out = pd.concat([df_num, ctx], axis=1)
    else:
        out = df_num
    return out


# ======================================== PLOTS / TABELA PNG ========================================

def _short_tag(class_name: str) -> str:
    """
    Gera tags curtas para nomes humanos:
      - contém "parkinson" -> TP
      - contém "essencial" -> TE
      - contém "sem_tremor" ou "sem tremor" -> SemTremorPatologico (STP)
      - fallback: remove espaços/acentos e retorna string compacta
    """
    n = class_name.lower()
    if "parkinson" in n:
        return "TP"
    if "essencial" in n:
        return "TE"
    if ("sem_tremor" in n) or ("sem tremor" in n):
        return "SemTremorPatologico"
    # fallback seguro
    return "".join(ch for ch in class_name if ch.isalnum() or ch == "_")


def plot_distribuicao_janelas(y_pred_names: List[str], out_dir: Path):
    """Histograma de janelas por classe (diagnóstico de balanceamento da predição)."""
    vc = pd.Series(y_pred_names).value_counts().sort_index()
    plt.figure(figsize=(7,4))
    vc.plot(kind="bar")
    plt.ylabel("Contagem")
    plt.title("Distribuição de janelas por classe")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "pred_janelas_distribuicao.png", dpi=160)
    plt.close()


def plot_linha_tempo_classes(idxs: List[Tuple[int,int]], y_pred_names: List[str], fs: float, out_dir: Path):
    """Linha do tempo de classes por janela (centro da janela) — inspeciona estabilidade temporal."""
    t_centers = [((s+e)/2)/fs for (s,e) in idxs]
    classes = pd.Categorical(y_pred_names).codes
    plt.figure(figsize=(10,2.8))
    plt.step(t_centers, classes, where="mid")
    plt.yticks(range(len(set(classes))), sorted(set(y_pred_names)))
    plt.xlabel("Tempo (s)")
    plt.title("Linha do tempo de classes (por janela)")
    plt.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "pred_linha_tempo.png", dpi=160)
    plt.close()


def salvar_tabela_resumo_png(contagens: Dict[str, int], total_amostras: int, out_png: Path, title: str):
    """
    Renderiza uma tabela-resumo (PNG + SVG) contendo:
      - colunas: Classe | Janelas | %
      - rodapé: Total de amostras do CSV não rotulado (amostra-a-amostra)
    """
    df = pd.DataFrame(
        {"Classe": list(contagens.keys()),
         "Janelas": list(contagens.values())}
    )
    df["%"] = (df["Janelas"] / max(1, df["Janelas"].sum())) * 100.0

    # formatação amigável, evitando conversões de strings indevidas
    df_fmt = df.copy()
    df_fmt["Janelas"] = df_fmt["Janelas"].astype(int).astype(str)
    df_fmt["%"] = df["%"].map(lambda x: f"{x:.1f}")

    # ===== renderização =====
    fig_w, fig_h = 7.8, 3.2
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.axis("off")
    ax.set_title(title, fontsize=13, pad=12)

    table = ax.table(
        cellText=df_fmt[["Classe", "Janelas", "%"]].values,
        colLabels=["Classe", "Janelas", "%"],
        loc="center",
        cellLoc="center",
        rowLoc="center",
    )

    # estilo
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    table.scale(1.0, 1.25)
    header_color = "#E6E6E6"
    edge_color   = "#B3B3B3"
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(edge_color)
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_weight("bold")

    # rodapé com total de amostras (texto abaixo da tabela)
    ax.text(0.5, 0.02, f"Total de amostras no CSV (amostra-a-amostra): {int(total_amostras):d}",
            ha="center", va="bottom", fontsize=10, transform=ax.transAxes)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.5)
    try:
        plt.savefig(out_png.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.5)
    except Exception:
        pass
    plt.close(fig)


# ======================================== PIPELINE ========================================

def run_predict(csv_in: str = CSV_IN, csv_out: str = CSV_OUT):
    """
    Pipeline completa de inferência: leitura, Fs/reamostragem, pré-processamento,
    *features*, alinhamento, predição (com suavização opcional), salvamento de CSVs, plots e tabela PNG.
    """
    # ---------------- (1) Leitura + Fs ----------------
    df_raw = read_csv_unlabeled(csv_in)
    fs_detect = float(detectar_fs_por_timestamp(df_raw.index))
    print(f">>> Iniciando 03-Predicao_ML.py ...")
    print(f"[diag] Fs detectada ≈ {fs_detect:.1f} Hz | amostras={len(df_raw)}")

    # ---------------- (2) Modelo/labels/metadados ----------------
    clf, inv_label_map, feat_order, meta = load_model_and_labels(MODEL_PATH, LABELS_JSON)
    print(f"[diag] inv_label_map (idx->nome): {inv_label_map}")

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

    # Herdar janela/overlap do treino, se presentes no artefato
    global WIN_SEG, OVERLAP_FRAC
    WIN_SEG = float(meta.get("win_seg", WIN_SEG))
    OVERLAP_FRAC = float(meta.get("overlap", OVERLAP_FRAC))

    # ---------------- (3) Pré-processamento ----------------
    df_prep = preprocess(df_raw[["ax","ay","az"]], fs, BANDPASS)

    # ---------------- (4) Janelamento + features ----------------
    df_feats, idxs = extract_features(df_prep, fs)
    print(f"[diag] janelas={len(df_feats)}  (win={WIN_SEG:.2f}s, overlap={int(OVERLAP_FRAC*100)}%)")

    # Diagnóstico rápido de sanidade
    for col in ["f_dom", "snr", "spec_entropy", "p_3_6", "p_6_9", "p_9_12"]:
        if col in df_feats.columns:
            med = float(np.median(df_feats[col]))
            print(f"[diag] mediana {col}: {med:.3f}")

    # ---------------- (4b) Regra simples (diagnóstico opcional) ----------------
    try:
        rule_labels = []
        for i, row in df_feats.iterrows():
            fdom = float(row.get("f_dom", np.nan))
            if not np.isfinite(fdom):
                rule_labels.append("desconhecido")
            elif 4.0 <= fdom < 6.5:
                rule_labels.append("tremor_parkinsoniano")
            elif 6.5 <= fdom <= 10.5:
                rule_labels.append("tremor_essencial")
            else:
                rule_labels.append("sem_tremor_patologico")
        rule_series = pd.Series(rule_labels, name="regra")

    except Exception:
        rule_series = None

    # ---------------- (5) Alinhar *features* com o treino ----------------
    df_feats_aligned = align_feature_columns(df_feats, feat_order)

    # ---------------- (6) Predição por janela (decodificação robusta) ----------------
    class_tokens = list(getattr(clf, "classes_", []))  # ex.: ['0','1','2'] (strings)
    token2name = {}
    for pos, tok in enumerate(class_tokens):
        try:
            idx = int(tok)  # se o token representa um inteiro (ex.: '0','1','2')
        except Exception:
            idx = pos       # caso contrário, usamos a posição como índice
        token2name[str(tok)] = inv_label_map.get(idx, str(tok))

    if hasattr(clf, "predict_proba"):
        y_proba = clf.predict_proba(df_feats_aligned.values)
        y_pos   = np.argmax(y_proba, axis=1)
        y_tok   = np.array(class_tokens)[y_pos]        # tokens na MESMA ordem de predict_proba
    else:
        y_tok   = clf.predict(df_feats_aligned.values) # pode vir token diretamente
        y_proba = None

    # nomes humanos garantidos
    y_pred_names = [token2name[str(t)] for t in y_tok]

    # suavização temporal (opcional)
    if SMOOTH_K >= 3 and SMOOTH_K % 2 == 1:
        cats = pd.Categorical(y_pred_names)
        smooth_codes = majority_vote(cats.codes.tolist(), k=SMOOTH_K)
        y_pred_names = [cats.categories[c] for c in smooth_codes]

    # diagnóstico de probas (em nomes humanos)
    if class_tokens:
        meds = None
        if y_proba is not None:
            meds = { token2name[str(class_tokens[j])]: float(np.median(y_proba[:, j]))
                     for j in range(y_proba.shape[1]) }
        print(f"[diag] ordem de classes do modelo: {class_tokens}")
        if meds is not None:
            print(f"[diag] medianas de probas por classe: {meds}")

    # ---------------- (7) CSV por janela (debug/auditoria) ----------------
    win_df = df_feats.copy()
    win_df.insert(0, "label_pred", y_pred_names)
    if y_proba is not None and class_tokens:
        # nomes consistentes e curtos para prob_*
        prob_cols = []
        for tok in class_tokens:
            human = token2name[str(tok)]
            tag = _short_tag(human)
            prob_cols.append(f"prob_{tag}")
        for j, col in enumerate(prob_cols):
            win_df[col] = y_proba[:, j]
    Path(WIN_CSV).parent.mkdir(parents=True, exist_ok=True)
    win_df.to_csv(WIN_CSV, index=False, encoding="utf-8")
    print(f"[diag] features/janelas salvas em: {WIN_CSV}")

    # ---------------- (8) Espalhar rótulos/probas para cada amostra ----------------
    label_per_sample = pd.Series(index=df_raw.index, dtype=object)
    proba_per_sample = None
    if SAVE_PROBAS_PER_SAMPLE and (y_proba is not None) and class_tokens:
        proba_per_sample = {}
        for j, tok in enumerate(class_tokens):
            human = token2name[str(tok)]
            tag = _short_tag(human)
            proba_per_sample[tag] = pd.Series(0.0, index=df_raw.index)

    for i_win, (s, e) in enumerate(idxs):
        label_per_sample.iloc[s:e] = y_pred_names[i_win]
        if proba_per_sample is not None:
            for j, tok in enumerate(class_tokens):
                tag = _short_tag(token2name[str(tok)])
                proba_per_sample[tag].iloc[s:e] = float(y_proba[i_win, j])

    # ---------------- (9) Escrever CSV final por amostra ----------------
    out_df = df_raw.copy()
    out_df.insert(len(out_df.columns), "label_pred", label_per_sample.values)
    if proba_per_sample is not None:
        for tag, ser in proba_per_sample.items():
            out_df.insert(len(out_df.columns), f"prob_{tag}", ser.values)

    Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
    out_df.reset_index().rename(columns={"index": "timestamp"}).to_csv(csv_out, index=False, encoding="utf-8")

    # ---------------- (10) Resumo (CSV + PNG) ----------------
    contagens = pd.Series(y_pred_names).value_counts().sort_index()
    contagens.to_csv(RESUMO_CSV, header=["count"])
    print(f"[ok] Resumo salvo em: {RESUMO_CSV}")

    if PLOTAR:
        out_dir = Path(PLOTS_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        salvar_tabela_resumo_png(
            contagens.to_dict(),
            total_amostras=len(out_df),
            out_png=out_dir / "pred_resumo.png",
            title="Predições por classe (janelas) + total de amostras"
        )
        print(f"[ok] Tabela-resumo PNG: {out_dir / 'pred_resumo.png'}")

    # ---------------- (11) Diagnósticos/alertas + Plots ----------------
    if (contagens.sum() > 0) and (contagens.max() / contagens.sum() > 0.95):
        print("\n[alert] >95% das janelas caíram na mesma classe.")
        print("        Verifique: (a) Fs usada vs Fs do treino (campo 'fs' no artefato),")
        print("                   (b) alinhamento de features (nomes/ordem e tipos numéricos),")
        print("                   (c) banda do filtro (2–12 Hz) e a qualidade do sinal de entrada),")
        print("                   (d) se o arquivo realmente contém apenas um tipo de tremor).")

    # crosstab com regra simples (se disponível)
    if rule_series is not None:
        try:
            ct = pd.crosstab(rule_series, pd.Series(y_pred_names, name="modelo"))
            print("\n[debug] Crosstab (regra simples vs. modelo RF):")
            print(ct)
        except Exception:
            pass

    print("\n=== RELATÓRIO (inferência) ===")
    print(f"Entrada : {csv_in}")
    print(f"Saída   : {csv_out}")
    print(f"Janelas : {len(y_pred_names):5d}  |  Fs usada: {fs:.2f} Hz  |  Janela: {WIN_SEG:.2f}s  Overlap: {int(OVERLAP_FRAC*100)}%")
    print("\nDistribuição de janelas por classe:")
    print(contagens)

    if PLOTAR:
        out_dir = Path(PLOTS_DIR)
        plot_distribuicao_janelas(y_pred_names, out_dir)
        plot_linha_tempo_classes(idxs, y_pred_names, fs, out_dir)

    print("\n[ok] Inferência concluída com sucesso.")
    print(">>> Fim.")


# Execução direta
if __name__ == "__main__":
    import sys, traceback
    try:
        run_predict(CSV_IN)
    except Exception as e:
        print("\n!! ERRO durante a execução:", e, file=sys.stderr, flush=True)
        traceback.print_exc()
        print(">>> Fim com erros.")
