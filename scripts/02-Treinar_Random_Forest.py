# =================================================================================================
# 02-Treinar_Random_Forest.py
# -------------------------------------------------------------------------------------------------
# PROPÓSITO (VISÃO GERAL)
#   Treinar e avaliar um classificador supervisionado (Random Forest) para distinguir:
#       - tremor_parkinsoniano (TP) ~ 4–6 Hz
#       - tremor_essencial     (TE) ~ 7–10 Hz
#       - sem_tremor_patologico (SP) ~ ausência de tremor patológico
#
#   Pipeline científico (reprodutível):
#     1) Leitura de um CSV rotulado (timestamp, ax, ay, az, contexto, label_true).
#     2) Estimativa da Fs a partir do timestamp; pré-processamento (detrend + bandpass 2–12 Hz).
#     3) Cálculo da magnitude |a| para reduzir dependência da orientação do sensor.
#     4) Segmentação temporal em janelas (WIN_SEG, OVERLAP_FRAC) → aproxima “quase-estacionariedade”.
#     5) Extração de *features* espectrais via Welch (PSD) e derivados em sub-bandas 3–6/6–9/9–12 Hz.
#     6) Rotulagem da janela por maioria de label_true no intervalo (reduz ruído de anotações pontuais).
#     7) Partição hold-out estratificada (garante proporções de classe em treino/teste).
#     8) Treino do RandomForest (class_weight="balanced") e avaliação com métricas clássicas.
#     9) Salvamento de artefatos (modelo .joblib, labels.json, CSV de *features*, métricas JSON).
#    10) Geração de *plots* (distribuição, matriz de confusão, **curvas ROC**) e **tabela PNG/SVG** do relatório.
#
#   Observação didática: este script serve como *baseline* explicável e reprodutível. As escolhas
#   aqui priorizam robustez e clareza (ex.: RF dispensa padronização de escala e lida bem com
#   *features* heterogêneas). Extensões naturais incluem SVM/KNN/XGBoost, validação cruzada e
#   calibração de probabilidades.
#
# NOTAS ACADÊMICAS (justificativas de design):
#   • Magnitude |a|: agrega energia tri-axial e reduz a sensibilidade à orientação do relógio.
#   • Filtro Butterworth 4ª ordem (2–12 Hz): foca na banda típica de tremores de interesse e remove
#     deriva/quebras de base (low-freq) e ruído de alta frequência.
#   • Welch (PSD): estimativa com menor variância que a FFT “simples” para amostras curtas, ao custo
#     de leve perda de resolução espectral — adequado para janelas de segundos.
#   • Sub-bandas (3–6, 6–9, 9–12 Hz): mapeiam regiões associadas a TP/TE, permitindo *features* de
#     potência relativa e razões inter-bandas (*biomarcadores* simples e interpretáveis).
#   • Hold-out estratificado: separa amostras preservando a distribuição de classes → avaliação mais
#     estável quando há desbalanceamentos.
#   • class_weight="balanced" no RF: compensa classes menos frequentes durante o treino.
# =================================================================================================

from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from scipy import signal

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
    roc_curve, roc_auc_score,               # (novo) ROC/ROC-AUC
)
from sklearn.preprocessing import label_binarize  # (novo) um-vs-rest para ROC
import joblib
import json

# ======== Somente para a parte de plotagem/relato (figuras para o slide) ========
# Importante em scripts batch/CLI: usar backend não interativo para evitar Tkinter/GUI.
import matplotlib
matplotlib.use("Agg")  # garante renderização off-screen (salva PNG/SVG sem abrir janelas)
import matplotlib.pyplot as plt
# ===============================================================================


# ============================== CAMINHOS (I/O) =================================
# Observação: manter caminhos absolutos ajuda no início; para distribuição,
# prefira caminhos relativos ao projeto (ex.: Path(__file__).resolve().parents[...]).
CSV_IN       = r"C:\Users\felip\Classificador-DP\Data\Raw\simulacao_rotulada.csv"   # entrada do simulador
FEATURES_CSV = r"C:\Users\felip\Classificador-DP\Data\Processed\treino_features_janelas.csv"
MODEL_OUT    = r"C:\Users\felip\Classificador-DP\Models\modelo.joblib"
LABELS_JSON  = r"C:\Users\felip\Classificador-DP\Models\labels.json"
METRICS_JSON = r"C:\Users\felip\Classificador-DP\Models\avaliacao_holdout.json"     # relatório de métricas (para tabelas/figuras)

# Controle da plotagem (figuras para documentação/apresentação)
PLOTAR     = True
PLOTS_DIR  = r"C:\Users\felip\Classificador-DP\Data\Plots\Treino"

# ======================= PARÂMETROS DE SINAL (domínio do tempo) ================
WIN_SEG       = 4.0        # duração da janela (s) — compromisso entre resolução em frequência e estacionariedade
OVERLAP_FRAC  = 0.75       # sobreposição [0–1] — aumenta nº de amostras efetivas (dependência entre janelas é esperada)
BANDPASS      = (2.0, 12.0)# banda de interesse para tremores TP/TE (literatura clínica típica)

# Impressões auxiliares (diagnóstico reprodutível)
PRINT_DIAG    = True

# ------------------ Rótulos padronizados (estética/consistência) ----------------
LBL_TP   = "tremor_parkinsoniano"
LBL_TE   = "tremor_essencial"
LBL_NONE = "sem_tremor_patologico"

# ---- (NOVO) Abreviações usadas APENAS nos GRÁFICOS (mantém dados/relatórios intatos) ----
NAME_MAP = {
    LBL_NONE: "SP",   # sem_tremor_patologico
    LBL_TE:   "TE",   # tremor_essencial
    LBL_TP:   "TP",   # tremor_parkinsoniano
}
def short_name(name: str) -> str:
    """Retorna a abreviação (SP/TE/TP) se existir; caso contrário devolve o próprio nome."""
    return NAME_MAP.get(str(name), str(name))

def map_labels_to_short(labels):
    """Mapeia uma sequência/Series de rótulos para as abreviações (SP/TE/TP)."""
    if isinstance(labels, pd.Series):
        return labels.astype(str).map(short_name)
    return [short_name(x) for x in labels]


# =====================================================================
# Utilidades de IO e Sinal
# =====================================================================
def detectar_fs_por_timestamp(idx) -> float:
    """
    Estima a frequência de amostragem Fs (Hz) a partir do índice temporal.
    • Usa a mediana do delta temporal (robusto a *outliers*).
    • Aceita timestamp em ms numérico (int/float) ou datetime.
    • Retorna 50 Hz caso os deltas não sejam válidos (fallback conservador).
    """
    s = pd.Series(idx).dropna()
    if np.issubdtype(s.dtype, np.datetime64):
        # .astype("int64") dá nanos; convertendo para ms:
        t_ms = s.astype("int64") / 1e6
    else:
        t_ms = s.astype("float64").values
    diffs = np.diff(t_ms)
    diffs = diffs[diffs > 0]  # remove zeros/negativos (reordenamentos/erros)
    med_ms = np.median(diffs) if diffs.size else np.nan
    if not np.isfinite(med_ms) or med_ms <= 0:
        return 50.0
    return 1000.0 / med_ms


def read_csv_labeled(csv_path: str) -> pd.DataFrame:
    """
    Lê um CSV rotulado do simulador com as colunas mínimas requeridas.
    Retorna DataFrame com índice datetime (facilita janelamento/ordenação).
    Normaliza grafias de 'contexto' e 'label_true' para reduzir ruídos.
    """
    df = pd.read_csv(csv_path)
    req = {"timestamp", "ax", "ay", "az", "label_true"}
    if not req.issubset(df.columns):
        raise ValueError(f"CSV precisa conter colunas: {req}")

    ts = df["timestamp"]
    # Aceita tanto ms numérico como string/time ISO
    if np.issubdtype(ts.dtype, np.number):
        idx = pd.to_datetime(ts, unit="ms", errors="coerce")
    else:
        idx = pd.to_datetime(ts, errors="coerce")

    out = df[["ax", "ay", "az", "contexto", "label_true"]].copy()
    out.index = idx
    out = out.sort_index()  # importante para janelamento coerente

    # Normalização (evita inconsistências de grafia)
    out["contexto"] = out.get("contexto", "desconhecido").astype(str).str.lower().str.strip()
    out.loc[~out["contexto"].isin(["repouso", "acao"]), "contexto"] = "desconhecido"
    out["label_true"] = out["label_true"].astype(str).str.lower().str.strip()
    return out


def bandpass_filter(x: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    """
    Filtro Butterworth passa-faixa [low, high] Hz.
    • remove deriva/baixa-freq (ex.: componente gravitacional/movimentos lentos)
    • remove HF ruidosa
    • foca a análise na banda típica de tremor (2–12 Hz).
    """
    nyq = 0.5 * fs
    lown, highn = max(low/nyq, 1e-6), min(high/nyq, 0.99999)
    b, a = signal.butter(order, [lown, highn], btype="band")
    return signal.filtfilt(b, a, x)  # filtra sem defasar (aplica ida/volta)


def preprocess(df: pd.DataFrame, fs: float, band: Tuple[float, float]) -> pd.DataFrame:
    """
    Pré-processamento básico por eixo:
    • detrend: remove tendências lentas (flattening do baseline).
    • bandpass: restringe à banda de interesse.
    • magnitude |a|: agrega energia tri-axial.
    """
    out = df.copy()
    for c in ["ax", "ay", "az"]:
        out[c] = signal.detrend(out[c].values)
        out[c] = bandpass_filter(out[c].values, fs, band[0], band[1])
    out["amag"] = np.sqrt(out["ax"]**2 + out["ay"]**2 + out["az"]**2)
    return out


def window_indices(n: int, win_size: int, step: int) -> List[Tuple[int, int]]:
    """
    Gera índices (início, fim) de janelas com passo 'step' (amostras).
    • A sobreposição aumenta o nº de amostras janelares para treino.
    • Atenção: janelas sobrepostas não são independentes (trade-off desejado).
    """
    starts = np.arange(0, max(n - win_size + 1, 0), step, dtype=int)
    return [(s, s + win_size) for s in starts]


def spectral_features_mag(mag: np.ndarray, fs: float) -> Dict[str, float]:
    """
    *Features* espectrais baseadas na PSD de Welch calculada sobre a magnitude |a|.
    Retorna um dicionário com:
      • Potência total na banda 3–12 Hz e potências parciais nas sub-bandas 3–6, 6–9, 9–12 Hz.
      • Frequência dominante e uma medida de “nitidez” do pico (peak_sharpness).
      • SNR simples (pico/mediana do espectro), entropia espectral.
      • Razões entre sub-bandas (ex.: ratio_tp_te, ratio_te_tp) e fração de potência “tremor-like”.
    """
    # Welch com nperseg limitado pelo comprimento (evita warning em janelas curtas)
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

    f_dom   = float(f[np.argmax(Pxx)])       # frequência do maior pico
    pk_i  = int(np.argmax(Pxx))
    neigh = (f >= f_dom - 0.5) & (f <= f_dom + 0.5)  # janela ±0.5 Hz ao redor do pico
    sharp = float((Pxx[pk_i] + 1e-12) / (np.mean(Pxx[neigh]) + 1e-12))

    snr = float((Pxx.max() + 1e-12) / (np.median(Pxx) + 1e-12))
    p = Pxx / (np.sum(Pxx) + 1e-12)
    spec_entropy = float(-np.sum(p * np.log2(p + 1e-12)))  # entropia de Shannon do espectro

    trem_frac = float((p36 + p69) / (p36 + p69 + p912 + 1e-12))  # fração “tremor” vs 9–12 Hz
    dom_band = int(np.argmax([p36, p69, p912]))                  # banda com maior potência
    ratio_tp_te = float((p36 + 1e-12) / (p69 + 1e-12))           # proxy TP/TE
    ratio_te_tp = float((p69 + 1e-12) / (p36 + 1e-12))

    return dict(
        f_dom=f_dom, p_total=p_total, spec_entropy=spec_entropy,
        p_3_6=p36, p_6_9=p69, p_9_12=p912, snr=snr, peak_sharpness=sharp,
        dom_band=dom_band, ratio_tp_te=ratio_tp_te, ratio_te_tp=ratio_te_tp,
        trem_frac=trem_frac
    )


# =====================================================================
# Plotagem / Relato visual (figuras para o slide)
# =====================================================================
def _plot_distribuicao(labels_series: pd.Series, outdir: Path):
    """
    Histograma de contagem de janelas por classe.
    • Útil para verificar desbalanceamento antes do treino.
    • (Novo) Eixo X com abreviações SP/TE/TP para slides.
    """
    outdir.mkdir(parents=True, exist_ok=True)

    # Converte rótulos completos → abreviações para exibir no gráfico
    vc = map_labels_to_short(labels_series).value_counts()

    # Ordena opcionalmente como SP, TE, TP (se existirem)
    desired = [NAME_MAP.get(LBL_NONE), NAME_MAP.get(LBL_TE), NAME_MAP.get(LBL_TP)]
    order = [c for c in desired if c in vc.index] + [c for c in vc.index if c not in desired]
    vc = vc.reindex(order)

    plt.figure(figsize=(6, 4))
    vc.plot(kind="bar")
    plt.title("Distribuição de janelas por classe")
    plt.ylabel("Contagem")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(outdir / "01_distribuicao_janelas.png", dpi=160)
    plt.close()  # script batch: fecha a figura e não abre GUI


def _plot_confusion(cm: np.ndarray, class_names: list, outdir: Path):
    """
    Heatmap da matriz de confusão (contagens absolutas).
    • Linhas = verdade; colunas = predito.
    • Visualmente, diagonais altas indicam boa exatidão por classe.
    • (Novo) Ticks com abreviações SP/TE/TP.
    """
    class_names_short = map_labels_to_short(class_names)

    plt.figure(figsize=(6.4,5.2))
    im = plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Matriz de confusão (hold-out)")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(class_names_short))
    plt.xticks(tick_marks, class_names_short, rotation=30, ha="right")
    plt.yticks(tick_marks, class_names_short)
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
    plt.close()


def _plot_multiclass_roc(y_true_id: np.ndarray, y_proba: np.ndarray, class_names: list, outdir: Path):
    """
    Curvas ROC em esquema um-vs-rest para problema multiclasses.
    • Cada classe é tratada como "positiva" contra as demais.
    • AUC por classe e AUC macro são úteis para comparar discriminabilidade.
    • (Novo) Legenda com abreviações SP/TE/TP.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    n_classes = len(class_names)

    # Binariza rótulos (one-vs-rest)
    y_true_bin = label_binarize(y_true_id, classes=np.arange(n_classes))

    class_names_short = map_labels_to_short(class_names)

    plt.figure(figsize=(7.2, 5.2))
    for i, name in enumerate(class_names_short):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
        auc_i = roc_auc_score(y_true_bin[:, i], y_proba[:, i])
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc_i:.3f})")

    # Linha de referência
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)

    plt.title("Curvas ROC (Receiver Operator Characteristic) – hold-out")
    plt.xlabel("Taxa Falsos Positivos (1-Especificidade)")
    plt.ylabel("Taxa Verdadeiros Positivos (Sensibilidade)")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(Path(outdir) / "03_curva_ROC.png", dpi=200)
    plt.close()


def _plot_feature_importances(model: RandomForestClassifier, feat_names: list, outdir: Path, top_k: int = 20):
    """
    Barras horizontais com as top-k importâncias (Gini) reportadas pelo RandomForest.
    • Renomeia as features para descrições legíveis no eixo Y (ambiente acadêmico).
    • Dá noção de quais *features* o modelo explorou mais para separar as classes.
    • Interpretabilidade limitada (Gini ≠ causalidade), mas útil como *screening*.
    • Agora inclui também o percentual (%) ao lado de cada barra para facilitar leitura em slides.
    """
    # Mapeamento → descrições amigáveis (mantém o nome original caso não mapeado)
    name_map = {
        "spec_entropy":   "Entropia espectral (Shannon)",
        "p_total":        "Potência total (3–12 Hz)",
        "p_3_6":          "Potência 3–6 Hz (faixa TP)",
        "p_6_9":          "Potência 6–9 Hz (faixa TE)",
        "p_9_12":         "Potência 9–12 Hz",
        "snr":            "Relação sinal-ruído (pico/mediana)",
        "peak_sharpness": "Nitidez do pico espectral",
        "f_dom":          "Frequência dominante (Hz)",
        "trem_frac":      "Fração tremor (3–9 vs 9–12 Hz)",
        "ratio_tp_te":    "Razão (3–6)/(6–9) Hz",
        "ratio_te_tp":    "Razão (6–9)/(3–6) Hz",
        "dom_band":       "Banda dominante (índice)"
    }

    imps = model.feature_importances_
    order = np.argsort(imps)[::-1][:top_k]

    # Nomes para exibição (aplica o mapeamento sem perder a ordem)
    feat_names_arr = np.array(feat_names)
    display_names = [name_map.get(n, n) for n in feat_names_arr[order]]
    values_plot = imps[order][::-1]

    plt.figure(figsize=(9, 5.2))
    bars = plt.barh(display_names[::-1], values_plot)
    plt.title(f"Importâncias das features (top {top_k})")
    plt.xlabel("Importância (Gini)")
    plt.ylabel("Feature (descrição)")

    # Adiciona o percentual ao lado de cada barra
    for bar, val in zip(bars, values_plot):
        plt.text(
            val - 0.005,                           # deslocamento à direita da barra
            bar.get_y() + bar.get_height()/2,      # centraliza no eixo Y
            f"{val*100:.1f}%",                     # valor em percentual
            va="center", ha="right", color="white", fontsize=9, fontweight="bold"
        )

    plt.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    plt.savefig(outdir / "04_importancias_features.png", dpi=160)
    plt.close()

# ======================= Tabela de métricas para apresentação =======================
def _build_report_dataframe(
    y_true_id: np.ndarray,
    y_pred_id: np.ndarray,
    y_proba: np.ndarray,
    target_names=None,
    digits: int = 3,
) -> pd.DataFrame:
    """
    Constrói DataFrame para apresentação:
      • Linhas POR CLASSE (precision, recall, f1-score, roc_auc, support).
      • Linha final **macro avg** (média macro) com todos os campos + accuracy global.
    """
    rep = classification_report(
        y_true_id, y_pred_id, target_names=target_names, output_dict=True, digits=digits
    )

    # accuracy global (escala única)
    acc_global = float(rep.get("accuracy", float("nan")))
    # métricas macro do sklearn (precision/recall/f1 e support total)
    macro_skl = rep.get("macro avg", {})

    # monta DF apenas com classes (na ordem desejada)
    df = pd.DataFrame(rep).T
    cols = ["precision", "recall", "f1-score", "support"]
    df = df.loc[target_names, cols] if target_names is not None else df[cols]

    # ROC-AUC por classe (um-vs-rest)
    n_classes = len(df)
    y_true_bin = label_binarize(y_true_id, classes=np.arange(n_classes))
    roc_aucs = []
    for i in range(n_classes):
        auc_i = roc_auc_score(y_true_bin[:, i], y_proba[:, i])
        roc_aucs.append(auc_i)
    df["roc_auc"] = pd.Series(roc_aucs, index=df.index)

    # coluna de accuracy (não se aplica por classe → ficará NaN e será renderizada como '-')
    df["accuracy"] = pd.NA

    # ===== Linha final: macro avg =====
    macro_row = pd.Series(
        {
            "precision": float(macro_skl.get("precision", np.nan)),
            "recall":    float(macro_skl.get("recall", np.nan)),
            "f1-score":  float(macro_skl.get("f1-score", np.nan)),
            "roc_auc":   float(np.mean(roc_aucs)),
            "accuracy":  round(acc_global, digits) if np.isfinite(acc_global) else np.nan,
            "support":   int(pd.to_numeric(df["support"], errors="coerce").sum()),
        },
        name="macro avg",
    )

    df = pd.concat([df, macro_row.to_frame().T], axis=0)

    # Ordena colunas na estética do slide
    desired_cols = ["precision", "recall", "f1-score", "roc_auc", "accuracy", "support"]
    for c in desired_cols:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[desired_cols]

    # Arredondamentos
    for c in ["precision", "recall", "f1-score", "roc_auc", "accuracy"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").round(digits)
    df["support"] = pd.to_numeric(df["support"], errors="coerce").round(0).astype("Int64")

    return df


def _save_report_table_png(
    df: pd.DataFrame,
    out_png: Path,
    title: str = "Relatório de Métricas – Random Forest (teste hold-out 75/25)",
    save_svg: bool = True
):
    """
    Renderiza o DataFrame como uma figura com estética adequada a slides/artigos:
      - Cabeçalho com fundo cinza claro e texto em negrito
      - Listras 'zebra' nas linhas para legibilidade
      - Bordas discretas e alinhamento central
      - Fonte maior que o padrão
      - Linha 'macro avg' destacada em negrito
      - Células vazias de 'accuracy' substituídas por traço "–" (não aplicável)
    """
    # Garante que a pasta de saída exista
    out_png.parent.mkdir(parents=True, exist_ok=True)

    # === Pré-processamento dos dados para exibição ===
    df_disp = df.copy()

    # Renomeia índices (labels das linhas) para exibição mais intuitiva nos slides
    rename_map = {
        "sem_tremor_patologico": "Sem tremor Patológico (SP)",
        "tremor_essencial": "Tremor Essencial (TE)",
        "tremor_parkinsoniano": "Tremor Parkinsoniano (TP)",
        "macro avg": "Média global"
    }
    df_disp.index = df_disp.index.map(lambda x: rename_map.get(x, x))

    # Para métricas numéricas → arredonda para 3 casas decimais
    # Se o valor for NaN, substitui por "–" (traço), exceto no "support"
    for c in ["precision", "recall", "f1-score", "roc_auc", "accuracy"]:
        if c in df_disp.columns:
            df_disp[c] = df_disp[c].apply(
                lambda x: "–" if pd.isna(x) else f"{float(x):.3f}"
            )

    # Para a coluna "support" → mantém apenas inteiros, vazio se NaN
    if "support" in df_disp.columns:
        df_disp["support"] = df_disp["support"].apply(
            lambda x: "" if pd.isna(x) else f"{int(x)}"
        )

    # === Ajuste do tamanho da figura em função do nº de linhas/colunas ===
    n_rows, n_cols = df_disp.shape
    fig_w = max(8.0, n_cols * 1.8)   # largura mínima 8.0
    fig_h = max(3.8, n_rows * 0.6)   # altura proporcional ao nº de linhas

    # Cria figura/matriz de plotagem
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.axis("off")  # esconde eixos (só a tabela será exibida)

    # Título acima da tabela
    if title:
        ax.set_title(title, fontsize=14, pad=14)

    # ---- Rótulos de colunas mais sugestivos para o slide ----
    col_ren = {
        "precision":  "Precisão \n(PPV)",
        "recall":     "Sensibilidade \n(Recall)",
        "f1-score":   "F1-score \n(Avg PPV~Recall)",
        "roc_auc":    "Curva ROC \n(RecallxEspecif)",
        "accuracy":   "Acurácia \n(global)",
        "support":    "Amostras",
    }
    df_disp.rename(columns={k: v for k, v in col_ren.items() if k in df_disp.columns},
                   inplace=True)

    # === Criação da tabela ===
    table = ax.table(
        cellText=df_disp.values,     # valores das células
        rowLabels=df_disp.index,     # rótulos das linhas (ex.: classes, macro avg)
        colLabels=df_disp.columns,   # cabeçalho das colunas
        loc="center",
        cellLoc="center",
        rowLoc="center"
    )

    # === Estilo visual da tabela ===
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)  # tamanho fixo de fonte
    table.scale(1.0, 1.6)    # escala horizontal/vertical

    # Definições de cores
    header_color = "#E6E6E6"   # cinza claro no cabeçalho
    stripe_color = "#F7F7F7"   # listras zebra
    edge_color = "#B3B3B3"     # bordas discretas

    # Loop por todas as células para aplicar estilos
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(edge_color)
        cell.set_linewidth(0.6)

        # Primeira linha = cabeçalho
        if row == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_weight("bold")

        # Zebra stripes (aplica cor de fundo em linhas pares, exceto cabeçalho)
        elif row >= 1 and (row % 2) == 0:
            cell.set_facecolor(stripe_color)

        # Destaca a linha "Média global" (antigo "macro avg")
        if row > 0 and df_disp.index[row-1] == "Média global":
            cell.get_text().set_weight("bold")

    # === Salvamento da tabela em arquivos ===
    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.6)
    if save_svg:
        out_svg = out_png.with_suffix(".svg")
        plt.savefig(out_svg, bbox_inches="tight", pad_inches=0.6)
    plt.close()


# =====================================================================
# Pipeline: extração de features por janela
# =====================================================================
def extrair_dataset_de_janelas(csv_in: str) -> Tuple[pd.DataFrame, float]:
    """
    Executa o pipeline de dados brutos → *features* por janela.
    Retorna (DataFrame de *features* por janela, Fs detectada).
    """
    # 1) Carrega e ordena por tempo
    df = read_csv_labeled(csv_in)

    # 2) Estima Fs a partir do timestamp (robusto a jitter moderado)
    fs = int(round(detectar_fs_por_timestamp(df.index)))
    if PRINT_DIAG:
        print(f"[diag] Fs detectada ≈ {fs} Hz | amostras={len(df)}")

    # 3) Pré-processa cada eixo e computa a magnitude |a|
    prep = preprocess(df[["ax", "ay", "az"]], fs, BANDPASS)

    # 4) Janelamento com sobreposição
    win_size = int(WIN_SEG * fs)                             # amostras por janela
    step = int(max(1, win_size * (1 - OVERLAP_FRAC)))        # passo entre janelas
    idxs = window_indices(len(prep), win_size, step)
    if PRINT_DIAG:
        print(f"[diag] janelas={len(idxs)}  (win={WIN_SEG:.2f}s, overlap={OVERLAP_FRAC*100:.0f}%)")

    # 5) Para cada janela: extrai *features* espectrais e rotula por maioria
    rows = []
    for (s, e) in idxs:
        mag = prep.iloc[s:e]["amag"].values
        feats = spectral_features_mag(mag, fs)

        # Rótulo por maioria dentro da janela — reduz sensibilidade a oscilações pontuais
        lbl = df.iloc[s:e]["label_true"].mode()
        label_win = lbl.iloc[0] if len(lbl) else LBL_NONE
        feats["label_true"] = label_win
        rows.append(feats)

    feat_df = pd.DataFrame(rows)
    return feat_df, fs


# =====================================================================
# Treino / Avaliação / Salvamento
# =====================================================================
def run_train(csv_in: str = CSV_IN):
    # ---------- (A) Preparar dataset de janelas ----------
    feats, fs = extrair_dataset_de_janelas(csv_in)

    # Persistir *features* (auditoria/reprodutibilidade)
    Path(FEATURES_CSV).parent.mkdir(parents=True, exist_ok=True)
    feats.to_csv(FEATURES_CSV, index=False)
    if PRINT_DIAG:
        print("[diag] features salvas em:", FEATURES_CSV)
        print("[diag] distribuição por janela:")
        print(feats["label_true"].value_counts())

    # Plot 1 — distribuição de janelas (diagnóstico de balanceamento)
    if PLOTAR:
        _plot_distribuicao(feats["label_true"], Path(PLOTS_DIR))

    # ---------- (B) Montar X (features) e y (rótulos) ----------
    y = feats["label_true"].values
    X = feats.drop(columns=["label_true"]).values

    # Mapear rótulos textuais → inteiros (necessário para sklearn)
    labels = sorted(pd.Series(y).unique().tolist())
    lbl2id = {lbl: i for i, lbl in enumerate(labels)}
    y_id = np.array([lbl2id[v] for v in y], dtype=int)

    # Hold-out estratificado (25% teste) — mantém proporção de classes
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_id, test_size=0.25, random_state=42, stratify=y_id
    )

    # ---------- (C) Treinar Random Forest ----------
    # Hiperparâmetros iniciais:
    #  • n_estimators=400 → florestas maiores tendem a estabilizar variância.
    #  • class_weight="balanced" → compensa desbalanceamento de classes.
    #  • max_depth=None, min_samples_* default → baseline razoável (tunar depois).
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

    # ---------- (D) Avaliação em hold-out ----------
    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)  # necessário para ROC/AUC

    # 1) Relatório padrão do sklearn (por classe)
    print("\n=== RELATÓRIO (hold-out) ===")
    print(classification_report(y_te, y_pred, target_names=labels, digits=4))

    # ===== (NOVO) Tabela de métricas (precision/recall/F1/ROC-AUC) e PNG/SVG =====
    df_report = _build_report_dataframe(
        y_true_id=y_te, y_pred_id=y_pred, y_proba=y_proba,
        target_names=labels, digits=3
    )
    _save_report_table_png(
        df_report,
        out_png=Path(PLOTS_DIR) / "00_relatorio_metricas.png",
        title="Relatório de Métricas – Random Forest (teste hold-out 75/25)",
        save_svg=True
    )
    print("[ok] Tabela salva em PNG/SVG:", Path(PLOTS_DIR) / "00_relatorio_metricas.png")
    # ====================================================================

    # 2) Matriz de confusão (contagens absolutas)
    cm = confusion_matrix(y_te, y_pred)
    print("Matriz de confusão:\n", cm)
    if PLOTAR:
        _plot_confusion(cm, labels, Path(PLOTS_DIR))

    # 3) (NOVO) Curvas ROC por classe
    if PLOTAR:
        _plot_multiclass_roc(y_true_id=y_te, y_proba=y_proba, class_names=labels, outdir=Path(PLOTS_DIR))

    # 4) Importâncias de *features*
    if PLOTAR:
        _plot_feature_importances(clf, list(feats.drop(columns=['label_true']).columns), Path(PLOTS_DIR), top_k=20)

    # ---------- (E) Salvamento do modelo e metadados ----------
    # Observação: salvar também a ordem/nomes das *features* garante compatibilidade na inferência.
    Path(MODEL_OUT).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        dict(
            model=clf,
            fs=fs,
            features=list(feats.drop(columns=['label_true']).columns),
            label_map={lbl: i for i, lbl in enumerate(labels)},  # redundante com labels.json, mas útil localmente
        ),
        MODEL_OUT
    )
    with open(LABELS_JSON, "w", encoding="utf-8") as f:
        json.dump(dict(labels=labels, lbl2id=lbl2id), f, ensure_ascii=False, indent=2)

    # ---------- (F) Salvamento das métricas (JSON) ----------
    # Inclui também ROC-AUC por classe (útil para relatório posterior)
    # Este JSON permite reconstruir tabelas/figuras sem reexecutar o treino.
    acc = float(accuracy_score(y_te, y_pred))
    prec_pcls, rec_pcls, f1_pcls, support = precision_recall_fscore_support(y_te, y_pred, average=None, zero_division=0)

    # ROC-AUC por classe
    y_true_bin = label_binarize(y_te, classes=np.arange(len(labels)))
    auc_per_class = {labels[i]: float(roc_auc_score(y_true_bin[:, i], y_proba[:, i])) for i in range(len(labels))}

    metrics_payload = {
        "labels_order": labels,
        "holdout": {
            "accuracy": acc,
            "per_class": {
                labels[i]: {
                    "precision": float(prec_pcls[i]),
                    "recall":    float(rec_pcls[i]),
                    "f1":        float(f1_pcls[i]),
                    "roc_auc":   auc_per_class[labels[i]],
                    "support":   int(support[i]),
                }
                for i in range(len(labels))
            },
            "confusion_matrix": cm.tolist(),
            "n_train": int(len(y_tr)),
            "n_test":  int(len(y_te)),
            "fs_hz":   float(fs),
            "win_sec": float(WIN_SEG),
            "overlap": float(OVERLAP_FRAC),
        }
    }
    Path(METRICS_JSON).parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    # ---------- (G) Mensagens finais ----------
    print("\n[ok] Modelo salvo em:", MODEL_OUT)
    print("[ok] Labels salvos em:", LABELS_JSON)
    print("[ok] Métricas (hold-out) salvas em:", METRICS_JSON)


if __name__ == "__main__":
    # Ponto único de entrada → facilita testes/linters e futura CLInterface
    run_train()
