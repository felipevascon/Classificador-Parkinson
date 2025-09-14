# =================================================================================================
# 01-simulador_rotina_csv.py
# -------------------------------------------------------------------------------------------------
# PROPÓSITO (VISÃO GERAL)
#   Gerar séries de acelerometria tri-axial (ax, ay, az) *rotuladas* para treinar modelos
#   supervisionados (ex.: Random Forest) nas três classes:
#       - "tremor_parkinsoniano"  (TP) ~ 4–6 Hz
#       - "tremor_essencial"      (TE) ~ 7–10 Hz
#       - "sem_tremor_patologico" (SP) ~ ausência de tremor patológico (repouso/ação/ambíguo)
#
#   O simulador busca realismo acadêmico-didático incorporando:
#     • Gravidade projetada pela orientação do sensor (com deriva lenta).
#     • Tremor com jitter de frequência, envoltória (liga/desliga), harmônicos fracos e eixo dominante.
#     • Ruído branco + ruído 1/f leve; "micro-movimentos" de ação (baixa frequência 0.3–2 Hz).
#     • Alternância de blocos rotulados com durações aleatórias e contexto coerente.
#
# -------------------------------------------------------------------------------------------------
# FORMATO DE SAÍDA
#   CSV com colunas:
#     timestamp (ms), ax, ay, az, contexto, label_true
#   (Opcional) Geração de gráficos ilustrativos das classes simuladas.
#
# -------------------------------------------------------------------------------------------------
# USO
#   python simulador_rotina_csv.py
#   (ajuste os parâmetros na seção CONFIG, especialmente caminhos e durações)
#
# -------------------------------------------------------------------------------------------------
# REQUISITOS
#   pip install numpy scipy pandas matplotlib
#
# -------------------------------------------------------------------------------------------------
# NOTAS ACADÊMICAS (resumo)
#   • Em acelerometria de punho, a gravidade (≈9.81 m/s²) é medida e se projeta nos eixos conforme a
#     orientação. Uma simples soma de senoides ao "eixo Z" é pouco realista.
#   • Tremores patológicos tendem a apresentar um pico espectral *estreito* (mas não infinitamente
#     fino), portanto modelamos uma frequência central com jitter gaussiano por amostra, além de uma
#     envoltória lenta (AM) representando ativação intermitente.
#   • Para “ação”, modelamos movimentos voluntários lentos (0.3–2 Hz) que poluem a faixa 3–12 Hz de
#     maneira moderada, além de variação da orientação (drift) e ruído de sensores.
#   • A plotagem opcional permite inspeção visual (tempo + espectrograma) de segmentos curtos, útil
#     para validar que o conteúdo espectral está coerente com o rótulo.
# =================================================================================================

from __future__ import annotations
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy import signal

# ======== (NOVO) — bibliotecas apenas para a parte de plotagem ========
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
# ======================================================================

# ================================== CONFIG (edite aqui) ==================================

# Caminhos
CSV_OUT = r"C:\Users\felip\Classificador-DP\Data\Raw\simulacao_rotulada.csv"

# (NOVO) Controle da plotagem
PLOTAR      = True  # Se True, plota e salva PNGs com exemplos de cada classe
PLOTS_DIR   = r"C:\Users\felip\Classificador-DP\Data\Plots\Simulações"
PLOT_DUR_S  = 10    # Duração (em segundos) do trecho ilustrativo por classe

# Duração total e amostragem
DURACAO_MIN = 90           # duração total (min)
FS            = 50         # Hz (50 amostras/segundo)
SEED          = 42         # semente p/ reprodutibilidade (None = aleatório)

# Distribuição-alvo das classes ao longo do tempo (aproximada)
PCT_TP  = 0.30
PCT_TE  = 0.30
PCT_SP  = 0.40

# Duração aleatória de blocos (cada bloco tem um rótulo fixo)
BLOCO_MIN_S = 20
BLOCO_MAX_S = 120

# Contexto: prob. do contexto "natural" por classe
# (TP costuma aparecer em repouso; TE em ação; SP é misto)
CTX_PROB = dict(
    tremor_parkinsoniano=0.75,  # prob. de "repouso" quando TP
    tremor_essencial=0.30,      # prob. de "repouso" quando TE (=> 70% ação)
    sem_tremor_patologico=0.50  # prob. de "repouso" quando SP
)

# Faixas espectrais-alvo
TP_FC_HZ = (4.0, 6.0)   # frequência central TP
TE_FC_HZ = (7.0, 10.0)  # frequência central TE

# Amplitudes (m/s²) por classe (médias aproximadas + variação aleatória)
# (ajuste fino para deixar as bandas patológicas claramente dominantes)
AMP_TP = (2.5, 4.0)     # TP mais visível em 4–6 Hz
AMP_TE = (1.8, 3.5)     # TE mais visível em 7–10 Hz
AMP_SP = (0.0, 0.3)     # SP sem tremor patológico (apenas ruído + baixa freq.)

# Contaminações e realismo
JITTER_STD_FRAC = 0.02  # jitter de frequência relativo (TP/TE um pouco mais estável)
HARMONIC_FRAC   = 0.12  # fração de amplitude no 2º harmônico (reforça característica de tremor)
ENVELOPE_TIME_S = (1.5, 6.0)  # tempo de meia-vida da envoltória AM (liga/desliga gradual)

# Gravidade e orientação
G = 9.81                 # m/s²
ORIENT_DRIFT_DEG_S = 0.2 # velocidade típica do drift (graus/s) por eixo (pequena)
ORIENT_JITTER_DEG  = 1.0 # jitter instantâneo pequeno (graus)

# Ruído (separado por classe para melhor contraste visual)
NOISE_WHITE_STD_TREMOR = 0.10  # ruído branco mais baixo em TP/TE
NOISE_WHITE_STD_SP     = 0.20  # ruído branco mais alto em SP (normalidade)
NOISE_1F_STD           = 0.08  # ruído 1/f leve (todas as classes)

# “Ação” (movimentos voluntários de baixa frequência)
ACTION_LF_BAND = (0.3, 2.0)  # Hz
ACTION_LF_STD  = 0.8         # intensidade base (m/s²)

# =========================================================================================

# ----------------------------- utilidades matemáticas simples ----------------------------
def hz_jitter_series(fc: float, n: int, fs: float, jitter_frac: float, rng: np.random.Generator):
    """Fase progressiva com *jitter* de frequência (random walk pequeno)."""
    dt = 1.0 / fs
    eps = rng.normal(0.0, jitter_frac, size=n)                  # variação relativa por amostra (gaussiana)
    f_inst = fc * (1.0 + eps).clip(0.2, 5.0)                    # evita aberrações
    phase = 2*np.pi*np.cumsum(f_inst*dt)
    return np.sin(phase)

def smooth_envelope(n: int, fs: float, rng: np.random.Generator, t_half_range: Tuple[float,float]):
    """
    Envoltória lenta 0–1–0 com transições suaves.
    Modela ativação parcial do tremor dentro de um bloco.
    """
    t = np.arange(n)/fs
    t_half = rng.uniform(*t_half_range)
    # Sobe e desce com logística; pico ~1 no meio
    center = t[-1]/2
    k = np.log(3)/t_half  # controla "inclinação"
    env = 1/(1+np.exp(-k*(t-center))) * (1/(1+np.exp(k*(t-center))))
    env /= env.max() + 1e-12
    return env

def random_unit_vector(rng: np.random.Generator):
    """Vetor unitário 3D aleatório (direção dominante do tremor)."""
    v = rng.normal(size=3)
    v /= np.linalg.norm(v) + 1e-12
    return v

def deg2rad(x): return x*np.pi/180

def rotate_vec(v: np.ndarray, angles_deg: np.ndarray):
    """
    Rotação sequencial por ângulos de Euler (XYZ) — pequena e suficiente
    para drift/jitter de orientação.
    """
    ax, ay, az = deg2rad(angles_deg)
    Rx = np.array([[1,0,0],[0,np.cos(ax),-np.sin(ax)],[0,np.sin(ax),np.cos(ax)]])
    Ry = np.array([[np.cos(ay),0,np.sin(ay)],[0,1,0],[-np.sin(ay),0,np.cos(ay)]])
    Rz = np.array([[np.cos(az),-np.sin(az),0],[np.sin(az),np.cos(az),0],[0,0,1]])
    R = Rz @ Ry @ Rx
    return R @ v

def colored_noise_1f(n: int, std: float, rng: np.random.Generator):
    """Ruído 1/f leve via filtro passa-baixa + normalização de desvio."""
    w = rng.normal(size=n)
    b,a = signal.butter(2, 0.05)     # baixa frequência (normalizado para Nyquist)
    x = signal.filtfilt(b,a,w)
    x = x/ (x.std()+1e-12) * std
    return x

def band_limited_noise(n: int, fs: float, band: Tuple[float,float], std: float, rng: np.random.Generator):
    """Ruído/movimento band-limitado (p/ 'ação'): ruído branco -> filtro passa-faixa."""
    w = rng.normal(size=n)
    low, high = np.array(band)/ (0.5*fs)
    b,a = signal.butter(2, [low, high], btype='band')
    x = signal.filtfilt(b,a,w)
    x = x/(x.std()+1e-12) * std
    return x

# ------------------------------------- classes ------------------------------------------
@dataclass
class Bloco:
    label: str        # "tremor_parkinsoniano" | "tremor_essencial" | "sem_tremor_patologico"
    contexto: str     # "repouso" | "acao"
    n: int            # nº de amostras no bloco

# --------------------------------- construção de blocos ---------------------------------
def construir_blocos(total_amostras: int, fs: float, rng: np.random.Generator) -> List[Bloco]:
    """
    Divide a linha do tempo em blocos rotulados. Durações aleatórias dentro de [BLOCO_MIN_S, BLOCO_MAX_S].
    Proporções aproximadas PCT_TP / PCT_TE / PCT_SP.
    """
    alvo = dict(
        tremor_parkinsoniano  = int(total_amostras*PCT_TP),
        tremor_essencial      = int(total_amostras*PCT_TE),
        sem_tremor_patologico = total_amostras  # restante será SP
    )
    usados = dict(tremor_parkinsoniano=0, tremor_essencial=0, sem_tremor_patologico=0)
    blocos: List[Bloco] = []
    restante = total_amostras

    # escolhe a próxima classe buscando aproximar os alvos
    def next_label():
        deficits = {
            "tremor_parkinsoniano": max(0, alvo["tremor_parkinsoniano"]-usados["tremor_parkinsoniano"]),
            "tremor_essencial":     max(0, alvo["tremor_essencial"]    -usados["tremor_essencial"]),
        }
        if sum(deficits.values()) == 0:
            return "sem_tremor_patologico"
        return max(deficits, key=deficits.get)

    while restante > 0:
        dur_s = rng.integers(BLOCO_MIN_S, BLOCO_MAX_S+1)
        n = int(min(restante, dur_s*fs))
        if n <= 0: break
        lb = next_label()
        usados[lb] += n
        restante -= n

        # contexto coerente (com chance de "quebrar a regra")
        p_repouso = CTX_PROB[lb]
        ctx = "repouso" if rng.random() < p_repouso else "acao"

        blocos.append(Bloco(label=lb, contexto=ctx, n=n))

    # se sobrou orçamento “alvo” por redondeza, deixe como está (SP completa o resto)
    return blocos

# ---------------------- sintetizadores por bloco (sinal tri-axial) ----------------------
def sintetizar_bloco(bloco: Bloco, fs: float, rng: np.random.Generator) -> Tuple[np.ndarray,np.ndarray,np.ndarray]:
    """Gera (ax, ay, az) para um bloco com rótulo e contexto específicos."""
    n = bloco.n

    # 1) orientação inicial + drift + jitter
    #    começamos com gravidade alinhada ao -Z do sensor e vamos rotacionando
    g_vec_world = np.array([0, 0, -G])  # gravidade "mundo"
    base_angles = rng.uniform(-10,10,size=3)                             # orientação inicial (graus)
    drift_rate  = rng.normal(0, ORIENT_DRIFT_DEG_S, size=(n,3))          # drift por amostra (graus/s)
    drift = np.cumsum(drift_rate*(1/fs), axis=0)
    jitter = rng.normal(0, ORIENT_JITTER_DEG, size=(n,3))

    # 2) direção dominante do tremor (vetor unitário no espaço do sensor)
    trem_dir = random_unit_vector(rng)

    # 3) parâmetros por classe
    trem_sig = None  # definido conforme classe
    noise_white_std = NOISE_WHITE_STD_TREMOR  # padrão

    if bloco.label == "tremor_parkinsoniano":
        fc  = rng.uniform(*TP_FC_HZ)
        amp = rng.uniform(*AMP_TP)
        trem = hz_jitter_series(fc, n, fs, JITTER_STD_FRAC, rng)
        env  = smooth_envelope(n, fs, rng, ENVELOPE_TIME_S)
        harm = hz_jitter_series(2*fc, n, fs, JITTER_STD_FRAC, rng) if HARMONIC_FRAC>0 else np.zeros(n)
        trem_sig = amp*(env*(trem + HARMONIC_FRAC*harm))

    elif bloco.label == "tremor_essencial":
        fc  = rng.uniform(*TE_FC_HZ)
        amp = rng.uniform(*AMP_TE)
        trem = hz_jitter_series(fc, n, fs, JITTER_STD_FRAC, rng)
        env  = smooth_envelope(n, fs, rng, ENVELOPE_TIME_S)
        harm = hz_jitter_series(2*fc, n, fs, JITTER_STD_FRAC, rng) if HARMONIC_FRAC>0 else np.zeros(n)
        trem_sig = amp*(env*(trem + HARMONIC_FRAC*harm))

    else:
        # -------- SP (Sem Tremor Patológico) -----------
        # Nenhuma componente em 4–10 Hz é injetada.
        # Apenas ruído branco + 1/f leve e movimentos de baixa frequência (0.3–2 Hz).
        trem_sig = np.zeros(n)
        noise_white_std = NOICE_SP = NOISE_WHITE_STD_SP  # ruído branco um pouco maior

    # 4) micro-movimentos de ação (baixa frequência)
    #    - Para TP/TE: só quando contexto é "acao".
    #    - Para SP: sempre adicionamos baixa frequência (repouso: fraco; ação: mais forte).
    action = np.zeros((n,3))
    if bloco.label == "sem_tremor_patologico":
        gain = 0.6 if bloco.contexto == "repouso" else 1.0
        for k in range(3):
            action[:,k] = band_limited_noise(n, fs, ACTION_LF_BAND, ACTION_LF_STD*gain, rng)
    else:
        if bloco.contexto == "acao":
            for k in range(3):
                action[:,k] = band_limited_noise(n, fs, ACTION_LF_BAND, ACTION_LF_STD, rng)

    # 5) ruído de sensor: branco + 1/f leve
    noise_white = rng.normal(0, noise_white_std, size=(n,3))
    noise_1f    = np.column_stack([colored_noise_1f(n, NOISE_1F_STD, rng) for _ in range(3)])

    # 6) compor sinal tri-axial amarrando tremor à direção dominante
    #    para cada amostra, rotacionamos a gravidade e somamos as contribuições
    axes = np.zeros((n,3))
    for i in range(n):
        ang = base_angles + drift[i] + jitter[i]
        g_sens  = rotate_vec(g_vec_world, ang)      # gravidade projetada nos eixos do sensor
        trem_vec = trem_sig[i] * trem_dir           # tremor alinhado a "trem_dir" (aproximado)
        axes[i] = g_sens + trem_vec + action[i] + noise_white[i] + noise_1f[i]

    return axes[:,0], axes[:,1], axes[:,2]

# --------------------------- (NOVO) — utilidades de plotagem ---------------------------
def _plot_segment_time(ax_sig, ay_sig, az_sig, fs, titulo, save_path=None):
    """
    Plota série temporal tri-axial de um segmento curto.
    • Exibe os três eixos (ax, ay, az) no tempo.
    • Útil para observar diretamente a oscilação periódica do tremor
      e a modulação da envoltória (liga/desliga).
    """
    t = np.arange(len(ax_sig))/fs
    plt.figure(figsize=(12,4))
    plt.plot(t, ax_sig, label='ax')
    plt.plot(t, ay_sig, label='ay', alpha=0.85)
    plt.plot(t, az_sig, label='az', alpha=0.85)
    plt.xlabel('Tempo (s)')
    plt.ylabel('a (m/s²)')
    plt.title(titulo)
    plt.legend()
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=140)
    plt.show()

def _plot_segment_spectrogram(sig, fs, titulo, save_path=None):
    """
    Plota espectrograma de um único eixo (escolhemos 'ax').
    • O espectrograma revela linhas horizontais para componentes periódicos
      (ex.: ~4–6 Hz em TP; ~7–10 Hz em TE). Em SP, esperamos energia difusa.
    """
    nper = min(256, len(sig))
    nover = int(0.5*nper)
    f, t, Sxx = spectrogram(sig, fs=fs, nperseg=nper, noverlap=nover)
    plt.figure(figsize=(12,4))
    plt.pcolormesh(t, f, 10*np.log10(Sxx+1e-12), shading='gouraud')
    plt.ylim(0, 15)
    plt.xlabel('Tempo (s)')
    plt.ylabel('Frequência (Hz)')
    plt.colorbar(label='PSD (dB)')
    plt.title(titulo)
    plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=140)
    plt.show()

def plotar_exemplos_por_classe(df: pd.DataFrame, fs: int, out_dir: Path, dur_s: int = 10):
    """
    Seleciona até 'dur_s' segundos de cada classe e plota:
      (1) Série temporal tri-axial (ax, ay, az).
      (2) Espectrograma (domínio da frequência) para o eixo ax.
    • Gera visualizações interativas (plt.show) e também salva PNGs em 'out_dir'.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    nwin = max(1, int(dur_s*fs))

    for label in ["tremor_parkinsoniano", "tremor_essencial", "sem_tremor_patologico"]:
        seg = df[df["label_true"] == label].head(nwin)
        if len(seg) < max(16, int(0.5*fs)):  # ignora se não houver janela suficiente
            continue
        titulo_base = f"{label} — {len(seg)/fs:.1f}s"
        # série temporal
        _plot_segment_time(
            seg["ax"].values, seg["ay"].values, seg["az"].values, fs,
            f"Série temporal • {titulo_base}",
            save_path=str(out_dir / f"time_{label}.png"))
        # espectrograma
        _plot_segment_spectrogram(
            seg["ax"].values, fs,
            f"Espectrograma (ax) • {titulo_base}",
            save_path=str(out_dir / f"spec_{label}.png"))

# ----------------------------------------- MAIN -----------------------------------------
def gerar_csv_rotulado():
    # Gerador pseudo-aleatório (reprodutibilidade controlada)
    rng = np.random.default_rng(SEED) if SEED is not None else np.random.default_rng()

    total_seg = int(DURACAO_MIN*60)
    total_amostras = total_seg*FS

    # 1) Planejamento de blocos (rótulos + contexto)
    blocos = construir_blocos(total_amostras, FS, rng)

    # 2) Buffers para acumular cada bloco
    ax_list, ay_list, az_list, ctx_list, lb_list = [], [], [], [], []

    print(f"[sim] duração total: {DURACAO_MIN} min | fs={FS} Hz | amostras={total_amostras}")
    print(f"[sim] nº de blocos: {len(blocos)} (dur {BLOCO_MIN_S}-{BLOCO_MAX_S}s)")
    print(f"[sim] alvos (%) ~ TP={int(PCT_TP*100)} TE={int(PCT_TE*100)} SP={int(PCT_SP*100)}")
    print("[sim] primeira meia dúzia de blocos:")
    for b in blocos[:6]:
        print(f"   - {b.label:23s}  ctx={b.contexto:7s}  n={b.n}")

    # 3) Síntese bloco a bloco
    for b in blocos:
        ax, ay, az = sintetizar_bloco(b, FS, rng)
        ax_list.append(ax); ay_list.append(ay); az_list.append(az)
        ctx_list.extend([b.contexto]*b.n)
        lb_list.extend([b.label]*b.n)

    # 4) Concatenação final
    ax = np.concatenate(ax_list); ay = np.concatenate(ay_list); az = np.concatenate(az_list)
    contexto = np.array(ctx_list, dtype=object)
    label_true = np.array(lb_list, dtype=object)

    # 5) Timestamps (ms) a partir de "agora"
    t0_ms = int(time.time()*1000)
    ts = t0_ms + (np.arange(len(ax))/FS*1000).astype(np.int64)

    # 6) DataFrame e escrita em CSV
    out = pd.DataFrame(dict(
        timestamp=ts, ax=ax, ay=ay, az=az, contexto=contexto, label_true=label_true
    ))
    Path(CSV_OUT).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(CSV_OUT, index=False, float_format="%.6f", encoding="utf-8")

    # 7) Resumo descritivo
    print("\n[sim] arquivo salvo:", CSV_OUT)
    print("[sim] distribuição por label:")
    print(out["label_true"].value_counts())
    print("\n[sim] distribuição por contexto:")
    print(out["contexto"].value_counts())

    # 8) (NOVO) Plotagem opcional de exemplos por classe
    if PLOTAR:
        print("\n[sim] Plotando exemplos por classe (e salvando PNGs)...")
        plotar_exemplos_por_classe(out, FS, Path(PLOTS_DIR), dur_s=PLOT_DUR_S)

# Execução direta
if __name__ == "__main__":
    gerar_csv_rotulado()