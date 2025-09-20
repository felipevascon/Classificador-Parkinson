# =================================================================================================
# 02c-Comparar_Modelos.py
# -------------------------------------------------------------------------------------------------
# PROPÓSITO
#   Comparar visualmente o Random Forest baseline vs. Random Forest otimizado
#   avaliando ambos no MESMO hold-out (stratified, random_state=42, test_size=0.25).
#
# SAÍDAS (Data/Plots/Comparacao/):
#   - 00_tabela_metricas_globais.{png,svg}
#   - 01_f1_por_classe_barras.png
#   - 02_curvas_ROC_comparadas.png
#
#   Isto permite decidir, de forma justa, se o modelo otimizado deve substituir o baseline
#   antes de avançarmos para a etapa de predição.
# =================================================================================================

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    roc_auc_score,
    roc_curve,
    classification_report,
)
from sklearn.preprocessing import label_binarize

# ======== Backend "headless" para evitar Tkinter/GUI em execução por CLI ========
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# ===============================================================================


# ============================== CAMINHOS (I/O) =================================
BASE_DIR      = Path(r"C:\Users\felip\Classificador-DP")
FEATURES_CSV  = BASE_DIR / r"Data\Processed\treino_features_janelas.csv"
MODEL_BASE    = BASE_DIR / r"Models\modelo.joblib"
MODEL_OPT     = BASE_DIR / r"Models\modelo_otimizado.joblib"

# >>> Ajuste pedido: salvar gráficos na pasta de comparação <<<
OUT_DIR       = BASE_DIR / r"Data\Plots\Comparacao"
OUT_DIR.mkdir(parents=True, exist_ok=True)
# ===============================================================================


# ====================== Utilidades de exibição (abreviações) ====================
# Mapeamento estável dos rótulos “crus” → abreviações amigáveis no slide
_SHORT_MAP = {
    "sem_tremor_patologico": "SP",
    "tremor_essencial": "TE",
    "tremor_parkinsoniano": "TP",
}
def _short_labels(labels: list) -> list:
    """
    Converte nomes de classes do dataset (ex.: 'tremor_essencial')
    para abreviações do slide (ex.: 'TE'). Se encontrar um rótulo
    desconhecido, mantém o original.
    """
    return [_SHORT_MAP.get(lbl, lbl) for lbl in labels]
# ===============================================================================


def _split_holdout(df: pd.DataFrame):
    """
    Recria o MESMO hold-out do script de treino:
      - 25% teste, estratificado, random_state=42.
    Mantemos a mesma engenharia de rótulos usada no treino.
    """
    y_series = df["label_true"].astype(str)
    labels = sorted(y_series.unique().tolist())
    lbl2id = {lbl: i for i, lbl in enumerate(labels)}

    X = df.drop(columns=["label_true"]).values
    y = y_series.map(lbl2id).values.astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    return (X_tr, X_te, y_tr, y_te, labels)


def _eval_on_holdout(model, X_te, y_te, labels):
    """
    Avalia um modelo no hold-out, retornando:
      - métricas por classe (precision/recall/f1/support)
      - métricas globais (accuracy, precision_macro, recall_macro, f1_macro, roc_auc_macro)
      - probabilidades (para ROC) e relatório textual (classification_report)
    """
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)

    # por classe
    prec_c, rec_c, f1_c, support = precision_recall_fscore_support(
        y_te, y_pred, average=None, zero_division=0
    )

    # globais (macro = média simples entre classes)
    acc           = float(accuracy_score(y_te, y_pred))
    precision_mac = float(np.mean(prec_c))
    recall_mac    = float(np.mean(rec_c))
    f1_macro      = float(np.mean(f1_c))

    # ROC-AUC um-vs-rest por classe + macro
    y_bin = label_binarize(y_te, classes=np.arange(len(labels)))
    aucs  = [roc_auc_score(y_bin[:, i], y_proba[:, i]) for i in range(len(labels))]
    auc_macro = float(np.mean(aucs))

    rep = classification_report(y_te, y_pred, target_names=labels, digits=3)

    per_class = pd.DataFrame(
        {
            "precision": prec_c,
            "recall": rec_c,
            "f1": f1_c,
            "support": support.astype(int),
        },
        index=labels,
    )

    globals_dict = dict(
        accuracy=acc,
        precision_macro=precision_mac,
        recall_macro=recall_mac,
        f1_macro=f1_macro,
        roc_auc_macro=auc_macro,
    )

    return per_class, globals_dict, y_pred, y_proba, rep


# ============================ PLOT – Tabela compacta ============================
def _save_table_globals(globals_base, globals_opt, out_png: Path, title: str):
    """
    Tabela compacta (PNG + SVG) com métricas globais:
    Accuracy, Precision-macro, Recall-macro, F1-macro, ROC-AUC-macro.
    """
    # Garante ordem amigável de linhas
    idx_order = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro"]
    globals_base = {k: globals_base[k] for k in idx_order}
    globals_opt  = {k: globals_opt[k]  for k in idx_order}

    df = pd.DataFrame(
        {
            "Baseline RF": globals_base,
            "RF Otimizado": globals_opt,
        }
    )
    df_fmt = df.applymap(lambda x: f"{x:.3f}")

    # ===== renderização =====
    fig_w, fig_h = 8.8, 3.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.axis("off")
    ax.set_title(title, fontsize=14, pad=14)

    table = ax.table(
        cellText=df_fmt.values,
        rowLabels=[r.replace("_", " ") for r in df_fmt.index],
        colLabels=df_fmt.columns,
        loc="center",
        cellLoc="center",
        rowLoc="center",
    )
    # estilo
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.3)

    header_color = "#E6E6E6"
    edge_color   = "#B3B3B3"
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(edge_color)
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_weight("bold")

    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.6)
    plt.savefig(out_png.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.6)
    plt.close(fig)


# ============================ PLOT – F1 por classe =============================
def _save_bar_f1_per_class(per_base: pd.DataFrame, per_opt: pd.DataFrame, out_png: Path, labels: list):
    """
    Barras lado-a-lado com F1 por classe para os dois modelos.
    >>> Legenda foi movida para fora do gráfico (direita) para não invadir as barras.
    >>> Eixo X usa abreviações (SP/TE/TP) para ficar mais limpo no slide.
    """
    # Usa as mesmas classes/ordem do hold-out, apenas exibindo abreviações
    short = _short_labels(labels)

    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=180)
    ax.bar(x - w/2, per_base.loc[labels, "f1"], width=w, label="Baseline RF")
    ax.bar(x + w/2, per_opt.loc[labels, "f1"],  width=w, label="RF Otimizado")

    ax.set_title("F1-score por classe (hold-out)")
    ax.set_xticks(x, short, rotation=0, ha="center")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.25)

    # Legenda externa à direita
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    # Reserva espaço à direita para a legenda
    plt.subplots_adjust(right=0.78)

    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.4)
    plt.close(fig)


# =============================== PLOT – ROC OVR ================================
def _save_overlay_roc(y_te, proba_base, proba_opt, labels: list, out_png: Path):
    """
    Curvas ROC um-vs-rest para cada classe, comparando baseline vs otimizado.
    >>> Legendas separadas (baseline à esquerda; otimizado à direita), ambas FORA do gráfico.
    >>> Linhas: baseline = contínua; otimizado = tracejada.
    >>> Classes abreviadas nas legendas (SP/TE/TP) para o slide.
    """
    y_bin = label_binarize(y_te, classes=np.arange(len(labels)))
    short = _short_labels(labels)

    fig, ax = plt.subplots(figsize=(6.2, 6.2), dpi=220)

    baseline_lines = []
    optimized_lines = []
    baseline_labels = []
    optimized_labels = []

    # Plota as curvas e acumula os "handles" para duas legendas
    for i, (name_long, name_short) in enumerate(zip(labels, short)):
        # baseline (contínuo)
        fpr_b, tpr_b, _ = roc_curve(y_bin[:, i], proba_base[:, i])
        auc_b = roc_auc_score(y_bin[:, i], proba_base[:, i])
        (line_b,) = ax.plot(fpr_b, tpr_b, linestyle="-", linewidth=2)
        baseline_lines.append(line_b)
        baseline_labels.append(f"{name_short} – Base (AUC={auc_b:.3f})")

        # otimizado (tracejado)
        fpr_o, tpr_o, _ = roc_curve(y_bin[:, i], proba_opt[:, i])
        auc_o = roc_auc_score(y_bin[:, i], proba_opt[:, i])
        (line_o,) = ax.plot(fpr_o, tpr_o, linestyle="--", linewidth=2)
        optimized_lines.append(line_o)
        optimized_labels.append(f"{name_short} – Otim. (AUC={auc_o:.3f})")

    # Linha de referência (azar)
    ax.plot([0, 1], [0, 1], linestyle=":", color="k", linewidth=1)

    ax.set_title("Curvas ROC (Receiver Operator Characteristic) – hold-out")
    ax.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (Sensibilidade)")
    ax.grid(alpha=0.2)

    # >>> Duas legendas EXTERNAS, sem invadir a área plotada
    leg1 = ax.legend(baseline_lines, baseline_labels, title="Baseline (—)",
                     loc="upper left", bbox_to_anchor=(-0.01, -0.17),
                     frameon=True, ncol=1, fontsize=9, title_fontsize=10)

    leg2 = ax.legend(optimized_lines, optimized_labels, title="Otimizado (--)",
                     loc="upper right", bbox_to_anchor=(1.01, -0.17),
                     frameon=True, ncol=1, fontsize=9, title_fontsize=10)

    ax.add_artist(leg1)  # mantém a primeira legenda ao adicionar a segunda
    # Reserva espaço inferior para as legendas
    plt.subplots_adjust(bottom=0.32)

    plt.savefig(out_png, bbox_inches="tight", pad_inches=0.5)
    plt.close(fig)


# ================================== MAIN ======================================
def compare_models():
    # ---------- (A) Carregar dataset de features ----------
    df = pd.read_csv(FEATURES_CSV)

    # ---------- (B) Recriar o hold-out do treino ----------
    X_tr, X_te, y_tr, y_te, labels = _split_holdout(df)

    # ---------- (C) Carregar modelos ----------
    base_pack = joblib.load(MODEL_BASE)      # dict(model=..., features=[...], ...)
    opt_pack  = joblib.load(MODEL_OPT)       # idem

    model_base = base_pack["model"]
    model_opt  = opt_pack["model"]

    # ---------- (D) Avaliar ambos no mesmo hold-out ----------
    per_base, globals_base, _, proba_base, rep_base = _eval_on_holdout(model_base, X_te, y_te, labels)
    per_opt,  globals_opt,  _, proba_opt,  rep_opt  = _eval_on_holdout(model_opt,  X_te, y_te, labels)

    # ---------- (E) Tabela de métricas globais ----------
    _save_table_globals(
        globals_base, globals_opt,
        OUT_DIR / "00_tabela_metricas_globais.png",
        title="Métricas globais no hold-out (Baseline vs Otimizado)"
    )

    # ---------- (F) Barras F1 por classe ----------
    _save_bar_f1_per_class(per_base, per_opt, OUT_DIR / "01_f1_por_classe_barras.png", labels)

    # ---------- (G) Curvas ROC comparadas ----------
    _save_overlay_roc(y_te, proba_base, proba_opt, labels, OUT_DIR / "02_curvas_ROC_comparadas.png")

    # ---------- (H) Salvar um JSON resumo (opcional/útil para relatório) ----------
    resumo = {
        "labels": labels,
        "baseline": {
            "globals": {k: float(v) for k, v in globals_base.items()},
            "per_class": per_base.round(4).to_dict(orient="index"),
            "report": rep_base
        },
        "optimized": {
            "globals": {k: float(v) for k, v in globals_opt.items()},
            "per_class": per_opt.round(4).to_dict(orient="index"),
            "report": rep_opt
        }
    }
    with open(OUT_DIR / "comparacao_resumo.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2)

    print("[ok] Comparação concluída.")
    print("[ok] Tabela globais:", OUT_DIR / "00_tabela_metricas_globais.png")
    print("[ok] F1 por classe:", OUT_DIR / "01_f1_por_classe_barras.png")
    print("[ok] ROC comparadas:", OUT_DIR / "02_curvas_ROC_comparadas.png")
    print("[ok] Resumo JSON:",  OUT_DIR / "comparacao_resumo.json")


if __name__ == "__main__":
    compare_models()
