# Classificador-DP

Projeto para classificação de sinais de tremores associados à Doença de Parkinson (DP) e Tremor Essencial (TE), a partir de dados de acelerômetro (eixos X, Y, Z). O objetivo é automatizar a diferenciação entre **Tremor Parkinsoniano (TP)**, **Tremor Essencial (TE)**, **Discinesia** e condições de **Sem tremor/Bradicinesia**.

---

## 📂 Estrutura de Pastas

```
Classificador-DP/
├─ scripts/          # códigos Python (.py)
├─ data/
│  ├─ raw/           # CSVs originais (sem rótulo)
│  └─ processed/     # CSVs rotulados (heurística ou ML)
├─ models/           # modelos treinados (.joblib, .json)
├─ reports/          # relatórios e gráficos (opcional)
└─ notebooks/        # análises exploratórias (opcional)
```

---

## ⚙️ Pipeline de uso

1. **Gerar CSV sem label**  
   Executa `scripts/gerar_csv_sem_label.py`  
   → cria `data/raw/entrada_sem_label.csv`

2. **Rotular por regras (Heurísticas)**  
   Executa `scripts/classificador_regras.py`  
   → gera `data/processed/saida_rotulada.csv` com coluna `label_pred`

3. **Treinar modelo supervisionado (Machine Learning)**  
   Executa `scripts/treinamento_supervisionado.py`  
   → salva `models/modelo.joblib`, `models/config.json`, `models/labels.json`

4. **Predizer em novos dados (ML supervisionado)**  
   Executa `scripts/predicao_ml.py`  
   → gera `data/processed/saida_rotulada_ml.csv` com classificação pelo modelo

---

## 🤖 Técnicas de Machine Learning aplicadas

### 1. **Heurísticas baseadas em regras**
- Utilizam análise espectral (transformada de Welch).
- Extração de **faixas de frequência características**:
  - TP: 3,5–6,5 Hz  
  - TE: 6,5–10,5 Hz  
- Cálculo de **SNR (Signal-to-Noise Ratio)**, **entropia espectral** e **nitidez de pico**.
- Regras clínicas simplificadas definem a classe por janela de tempo.

### 2. **Modelo supervisionado**
- Algoritmo: **Random Forest Classifier** (árvores de decisão em conjunto).
- Treinado a partir dos CSVs rotulados pelas heurísticas.
- Entradas: features extraídas do sinal (`f_dom`, potência, entropia, sub-bandas, SNR, sharpness etc.).
- Saída: predição de `tremor_parkinsoniano`, `tremor_essencial`, `discinesia` ou `sem_tremor/bradicinesia`.

> A lógica é:  
> - As **regras heurísticas** garantem uma primeira rotulagem automática de dados crus.  
> - O **modelo supervisionado** aprende esses padrões e tende a generalizar melhor em novos pacientes/situações, refinando a acurácia.  

---

## 🖥️ Como rodar

### Criar ambiente virtual (opcional, recomendado)
```bash
python -m venv .venv
.\.venv\Scripts\activate   # Windows PowerShell
# source .venv/bin/activate   # Linux/Mac
```

### Instalar dependências
```bash
pip install -r requirements.txt
```

### Executar pipeline
Na raiz do projeto:

```bash
python scripts/gerar_csv_sem_label.py
python scripts/classificador_regras.py
python scripts/treinamento_supervisionado.py
python scripts/predicao_ml.py
```

---

## 📌 Observações
- Caminhos já configurados para usar `data/` e `models/`.  
- Rodar sempre os scripts a partir da **raiz do projeto**.  
- É possível ajustar parâmetros de classificação no início do arquivo `classificador_regras.py` (comentados no código).  
