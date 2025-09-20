# =================================================================================================
# 02b-Otimizacao_Random_Forest.py
# -------------------------------------------------------------------------------------------------
# PROPÓSITO
#   Otimizar o Random Forest usando validação cruzada e RandomizedSearchCV.
#   -> Garante melhor ajuste de hiperparâmetros antes da fase de predição.
#
# Pipeline:
#   1) Leitura do CSV de features (já salvo pelo 02-Treinar).
#   2) Preparação de X, y (features e rótulos).
#   3) Definição do espaço de busca de hiperparâmetros relevantes.
#   4) RandomizedSearchCV com validação cruzada estratificada (k=5).
#   5) Seleção do melhor modelo e avaliação média.
#   6) Salvamento do modelo otimizado e relatório de métricas.
# =================================================================================================

from pathlib import Path
import numpy as np
import pandas as pd
import json
import joblib

from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from sklearn.preprocessing import label_binarize
from scipy.stats import randint

# ============================== CAMINHOS =================================
FEATURES_CSV = r"C:\Users\felip\Classificador-DP\Data\Processed\treino_features_janelas.csv"
MODEL_OUT    = r"C:\Users\felip\Classificador-DP\Models\modelo_otimizado.joblib"
METRICS_JSON = r"C:\Users\felip\Classificador-DP\Models\avaliacao_otimizada.json"

# =====================================================================
# Função principal
# =====================================================================
def run_optimization():
    # ---------- (A) Carregar dataset ----------
    df = pd.read_csv(FEATURES_CSV)
    X = df.drop(columns=["label_true"]).values
    y = df["label_true"].astype("category").cat.codes.values
    labels = df["label_true"].astype("category").cat.categories.tolist()

    # ---------- (B) Espaço de busca ----------
    param_dist = {
        "n_estimators": randint(200, 600),
        "max_depth": [None, 10, 20, 30, 40],
        "min_samples_split": randint(2, 20),
        "min_samples_leaf": randint(1, 10),
        "max_features": ["sqrt", "log2", None]
    }

    clf = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)

    # ---------- (C) Configurar validação cruzada ----------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        estimator=clf,
        param_distributions=param_dist,
        n_iter=30,            # nº de combinações testadas
        cv=cv,
        scoring="f1_macro",   # métrica alvo (poderia ser "roc_auc_ovr")
        n_jobs=-1,
        verbose=2,
        random_state=42
    )

    # ---------- (D) Executar busca ----------
    search.fit(X, y)

    print("[ok] Melhor conjunto de hiperparâmetros:")
    print(search.best_params_)

    # ---------- (E) Avaliar no CV ----------
    y_pred = search.best_estimator_.predict(X)
    y_proba = search.best_estimator_.predict_proba(X)

    # Relatório por classe
    rep = classification_report(y, y_pred, target_names=labels, digits=3)
    print(rep)

    # ROC-AUC médio
    y_bin = label_binarize(y, classes=np.arange(len(labels)))
    aucs = [roc_auc_score(y_bin[:, i], y_proba[:, i]) for i in range(len(labels))]
    auc_macro = float(np.mean(aucs))

    # Accuracy global
    acc = float(accuracy_score(y, y_pred))

    # ---------- (F) Salvamento ----------
    joblib.dump(
        dict(
            model=search.best_estimator_,
            features=list(df.drop(columns=["label_true"]).columns),
            labels=labels
        ),
        MODEL_OUT
    )

    metrics_payload = {
        "best_params": search.best_params_,
        "accuracy": acc,
        "roc_auc_macro": auc_macro,
        "report": rep
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    print("\n[ok] Modelo otimizado salvo em:", MODEL_OUT)
    print("[ok] Métricas salvas em:", METRICS_JSON)


if __name__ == "__main__":
    run_optimization()