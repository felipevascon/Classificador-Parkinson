# Gera um CSV artificial:
# colunas: timestamp, ax, ay, az (eixos acelerômetro)

#Uso terminal: python gerar_csv_sem_label.py --saida "C:\Users\felip\Classificador-DP\Data\Raw\entrada_sem_label.csv" --fs 100 --duracao-total-s 180

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def gen_tremor_segment(n, fs, freq_hz, phase_shift=0.0, drift_amp=0.1, noise=0.08, harm=0.2):
    t = np.arange(n) / fs
    base = np.sin(2*np.pi*freq_hz*t + phase_shift)
    harmc = harm * np.sin(2*np.pi*2*freq_hz*t + phase_shift/2)
    slow = drift_amp * np.sin(2*np.pi*0.1*t)
    return base + harmc + slow + noise*np.random.randn(n)

def gen_sem_tremor_segment(n, fs, drift_amp=0.15, noise=0.05):
    t = np.arange(n) / fs
    slow = drift_amp * np.sin(2*np.pi*0.3*t)
    return slow + noise*np.random.randn(n)

def gerar_csv_sem_label(saida: Path, fs: int, duracao_total_s: int, seed: int = 7):
    np.random.seed(seed)
    n = fs * duracao_total_s

    # Mistura simples: 1/3 parkinsoniano (~5 Hz), 1/3 essencial (~8 Hz), 1/3 sem tremor
    n3 = n // 3
    ax = np.concatenate([
        gen_tremor_segment(n3, fs, 5.0, phase_shift=0.0, drift_amp=0.10, noise=0.08),
        gen_tremor_segment(n3, fs, 8.0, phase_shift=0.2, drift_amp=0.08, noise=0.08),
        gen_sem_tremor_segment(n - 2*n3, fs)
    ])
    ay = np.concatenate([
        gen_tremor_segment(n3, fs, 5.0, phase_shift=np.pi/6, drift_amp=0.10, noise=0.08),
        gen_tremor_segment(n3, fs, 8.0, phase_shift=0.4, drift_amp=0.08, noise=0.08),
        gen_sem_tremor_segment(n - 2*n3, fs)
    ])
    az = np.concatenate([
        gen_tremor_segment(n3, fs, 5.0, phase_shift=np.pi/3, drift_amp=0.10, noise=0.08),
        gen_tremor_segment(n3, fs, 8.0, phase_shift=0.6, drift_amp=0.08, noise=0.08),
        gen_sem_tremor_segment(n - 2*n3, fs)
    ])

    timestamps = pd.date_range("2025-01-01", periods=n, freq=f"{int(1000/fs)}ms")
    df = pd.DataFrame({"timestamp": timestamps, "ax": ax, "ay": ay, "az": az})

    saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida, index=False, encoding="utf-8")
    print(f"CSV sem label gerado: {saida} | linhas: {len(df):,} | fs={fs} Hz | duração {duracao_total_s}s")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Gera CSV sintético SEM label (timestamp, ax, ay, az).")
    ap.add_argument("--saida", required=True, type=str, help="Caminho do CSV de saída.")
    ap.add_argument("--fs", type=int, default=100, help="Taxa de amostragem (Hz). Padrão: 100.")
    ap.add_argument("--duracao-total-s", type=int, default=180, help="Duração total em segundos. Padrão: 180s.")
    ap.add_argument("--seed", type=int, default=7, help="Seed do RNG.")
    args = ap.parse_args()
    gerar_csv_sem_label(Path(args.saida), fs=args.fs, duracao_total_s=args.duracao_total_s, seed=args.seed)