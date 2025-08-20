# ================================================================
# classificador_regras_unico.py
# ------------------------------------------------
# Dependências: 
#   pip install pandas numpy scipy
#
# Objetivo:
#   - Ler um CSV de entrada **sem rótulos** contendo:
#       timestamp, ax, ay, az   (eixos do acelerômetro)
#   - Pré-processar o sinal (remoção de tendência, filtragem, magnitude)
#   - Dividir o sinal em janelas temporais
#   - Extrair **features espectrais** de cada janela
#   - Classificar cada janela por **regras simples**:
#         Tremor Parkinsoniano (TP), Tremor Essencial (TE),
#         Discinesia, Sem Tremor/Bradicinesia, ou Indefinido
#   - Gerar **um único CSV de saída** igual ao de entrada,
#     acrescido da coluna "label_pred" (rótulo predito).
# ================================================================

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import signal

# ================================================================
# CONFIGURAÇÕES GERAIS
# ================================================================
CSV_IN  = r"C:\Users\felip\Classificador-DP\Data\Raw\entrada_sem_label.csv"   # Caminho do CSV de entrada (sem label)
CSV_OUT = r"C:\Users\felip\Classificador-DP\Data\Processed\saida_rotulada.csv"      # Caminho do CSV de saída (com label_pred)

FS_TARGET = 100     # Frequência de amostragem (Hz) usada no processamento
WIN_SEC = 3.0       # Duração da janela em segundos (quanto maior, mais estável, mas menos responsiva)
OVERLAP = 0.75      # Sobreposição entre janelas (75% = boa suavização)

# Faixa de frequência típica de tremores (usada no filtro passa-faixa)
BANDPASS = (2.0, 12.0)  # Hz

# ================================================================
# PARÂMETROS DE CLASSIFICAÇÃO (AJUSTÁVEIS)
# ------------------------------------------------
# Estes são os parâmetros principais que podem ser ajustados
# para aumentar a sensibilidade ou especificidade do classificador.
# ================================================================

PK_RANGE = (3.5, 6.5)   # Faixa típica de pico do Tremor Parkinsoniano (~4–6 Hz)
TE_RANGE = (6.5, 10.5)  # Faixa típica de pico do Tremor Essencial (~7–10 Hz)

MIN_SNR = 1.8           # Relação sinal/ruído mínima (quanto menor, mais sensível)
POWER_Q = 15            # Percentil usado para definir o limiar dinâmico de potência
                        # (quanto menor, mais permissivo → detecta mais tremores)
ENTROPY_DISC = 4.2      # Limiar de entropia espectral para identificar discinesia
PEAK_SHARPNESS_MIN = 2.5 # Nitidez mínima do pico espectral (quanto menor, mais tolerante)

# ================================================================
# 1) Leitura do CSV sem label
# ================================================================
def read_csv_unlabeled(csv_path: str) -> pd.DataFrame:
    """
    Lê o CSV de entrada e garante que contenha as colunas necessárias.
    Converte 'timestamp' em índice temporal.
    """
    df = pd.read_csv(csv_path)
    if "timestamp" not in df.columns or not all(c in df.columns for c in ["ax","ay","az"]):
        raise ValueError("CSV deve conter colunas: timestamp, ax, ay, az")

    # Se timestamp for numérico → interpreta como milissegundos
    ts = df["timestamp"]
    if np.issubdtype(ts.dtype, np.number):
        idx = pd.to_datetime(ts, unit="ms", errors="coerce")
    else:
        idx = pd.to_datetime(ts, errors="coerce")

    df = df[["ax","ay","az"]].copy()
    df.index = idx
    return df.sort_index()

# ================================================================
# 2) Pré-processamento do sinal
# ================================================================
def bandpass_filter(x, fs, low, high, order=4):
    """Aplica filtro passa-faixa (Butterworth) entre low–high Hz"""
    nyq = 0.5*fs
    b, a = signal.butter(order, [low/nyq, high/nyq], btype="band")
    return signal.filtfilt(b, a, x)

def preprocess(df, fs=FS_TARGET, band=BANDPASS):
    """Remove tendência, aplica filtro passa-faixa e calcula magnitude"""
    for col in ['ax','ay','az']:
        df[col] = signal.detrend(df[col].values)
        df[col] = bandpass_filter(df[col].values, fs, band[0], band[1])
    df['amag'] = np.sqrt(df['ax']**2 + df['ay']**2 + df['az']**2)  # magnitude combinada
    return df

# ================================================================
# 3) Segmentação em janelas
# ================================================================
def window_indices(n, win_size, step):
    """Gera índices de início e fim para cada janela"""
    starts = np.arange(0, n - win_size + 1, step, dtype=int)
    return [(s, s + win_size) for s in starts]

# ================================================================
# 4) Extração de features espectrais
# ================================================================
def spectral_features_mag(mag, fs):
    """
    Extrai features do sinal de magnitude:
      - potência total na faixa 3-12 Hz
      - frequência dominante
      - entropia espectral
      - potências nas sub-bandas (3-6, 6-9, 9-12 Hz)
      - SNR
      - nitidez do pico espectral
    """
    f, Pxx = signal.welch(mag, fs=fs, nperseg=min(len(mag), 256))
    p_total = Pxx[(f>=3)&(f<=12)].sum()
    f_dom = f[np.argmax(Pxx)]

    # Entropia espectral
    p = Pxx / (np.sum(Pxx) + 1e-12)
    spec_entropy = -np.sum(p*np.log2(p+1e-12))

    # Potência nas sub-bandas
    p36 = Pxx[(f>=3)&(f<6)].sum()
    p69 = Pxx[(f>=6)&(f<9)].sum()
    p912= Pxx[(f>=9)&(f<=12)].sum()

    # Relação sinal-ruído (SNR)
    snr = (Pxx.max()+1e-12)/(np.median(Pxx)+1e-12)

    # Nitidez do pico dominante
    pk_i = int(np.argmax(Pxx))
    neigh = (f >= f_dom-0.5) & (f <= f_dom+0.5)
    sharp = (Pxx[pk_i]+1e-12)/(np.mean(Pxx[neigh])+1e-12)

    return dict(f_dom=f_dom,p_total=p_total,spec_entropy=spec_entropy,
                p_3_6=p36,p_6_9=p69,p_9_12=p912,snr=snr,peak_sharpness=sharp)

# ================================================================
# 5) Classificação baseada em regras
# ================================================================
def classify_rule(r, p_thresh):
    """
    Regras simplificadas para classificar o tremor:
      1) Se potência e SNR baixos → "sem_tremor_ou_bradicinesia"
      2) Se pico nítido dentro das faixas → "tremor_parkinsoniano" ou "tremor_essencial"
      3) Se potência alta, usa a banda dominante como fallback
      4) Se entropia alta → "discinesia"
      5) Caso contrário → "indefinido"
    """
    if (r["p_total"] < p_thresh) or (r["snr"] < MIN_SNR):
        return "sem_tremor_ou_bradicinesia"

    band_max = max(r["p_3_6"], r["p_6_9"], r["p_9_12"])
    peak_is_sharp = (r["peak_sharpness"] >= PEAK_SHARPNESS_MIN)

    if peak_is_sharp and (PK_RANGE[0] <= r["f_dom"] <= PK_RANGE[1]) and (r["p_3_6"] == band_max):
        return "tremor_parkinsoniano"
    if peak_is_sharp and (TE_RANGE[0] <= r["f_dom"] <= TE_RANGE[1]) and (r["p_6_9"] == band_max):
        return "tremor_essencial"

    if band_max > 0:
        if r["p_3_6"] == band_max:
            return "tremor_parkinsoniano"
        if r["p_6_9"] == band_max:
            return "tremor_essencial"

    if r["spec_entropy"] >= ENTROPY_DISC:
        return "discinesia"

    return "indefinido"

# ================================================================
# 6) Suavização temporal (votação deslizante)
# ================================================================
def smooth_labels(labels, k=5):
    """
    Aplica uma votação deslizante para suavizar os rótulos ao longo do tempo.
    k = tamanho da janela (ímpar). Ex.: k=5 → cada janela recebe
    o rótulo mais frequente entre ela e 2 vizinhas de cada lado.
    """
    if k < 3 or k % 2 == 0:
        return labels
    from collections import Counter
    half = k // 2
    out = []
    for i in range(len(labels)):
        a = max(0, i - half)
        b = min(len(labels), i + half + 1)
        win = labels[a:b]
        counts = Counter(win)
        # Desfavorece "indefinido" em caso de empate
        if "indefinido" in counts:
            counts["indefinido"] -= 0.01
        out.append(counts.most_common(1)[0][0])
    return out

# ================================================================
# 7) Pipeline principal
# ================================================================
def run(csv_in=CSV_IN, csv_out=CSV_OUT):
    df_raw = read_csv_unlabeled(csv_in)
    fs = FS_TARGET  

    # Pré-processamento
    df_prep = preprocess(df_raw.copy(), fs, BANDPASS)
    n = len(df_prep)
    win_size = int(WIN_SEC*fs)
    step = int(max(1, win_size*(1-OVERLAP)))
    idxs = window_indices(n, win_size, step)
    if not idxs:
        raise ValueError("Arquivo muito curto para a janela escolhida.")

    # Extração de features
    feats = [spectral_features_mag(df_prep.iloc[s:e]["amag"].values, fs) for s,e in idxs]

    # Limiar dinâmico de potência
    p_thresh = max(1e-9, np.percentile([f["p_total"] for f in feats], POWER_Q)*0.8)

    # Classificação e suavização
    labels = [classify_rule(r, p_thresh) for r in feats]
    labels = smooth_labels(labels, k=5)

    # Expansão dos rótulos para cada amostra
    label_per_sample = pd.Series(index=df_raw.index, dtype=object)
    for (s,e), lbl in zip(idxs, labels):
        label_per_sample.iloc[s:e] = lbl

    # Montagem do CSV de saída
    out_df = df_raw.copy()
    out_df.insert(len(out_df.columns),"label_pred",label_per_sample.values)
    Path(csv_out).parent.mkdir(parents=True, exist_ok=True)
    out_df.reset_index().rename(columns={"index":"timestamp"}).to_csv(csv_out,index=False,encoding="utf-8")

    # Resumo no terminal
    print("\n================= RESUMO =================")
    print(f"Arquivo de entrada : {csv_in}")
    print(f"Arquivo de saída   : {csv_out}")
    print(f"Amostras           : {len(out_df)}")
    print(f"Janela             : {WIN_SEC:.2f}s | overlap: {OVERLAP*100:.0f}% | janelas: {len(labels)}")
    print("Distribuição (por janela):")
    print(pd.Series(labels).value_counts().sort_index())

if __name__=="__main__":
    run()
