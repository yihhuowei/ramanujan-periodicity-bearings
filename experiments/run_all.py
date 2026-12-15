"""Regenerate every figure and number in the README (a few minutes on a laptop CPU)."""
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ramanujan.bearing import FAULT_PERIOD, FS_ENV, Indicators, envelope, simulate
from ramanujan.core import NestedPeriodicDictionary, euler_phi, fourier_period_energy, strongest_periods

PRIMES = [3, 5, 7, 11, 13, 17, 19, 23]
P_MAX = 30
MU, POWER = 1.0, 1.0
OUT = {}
T0 = time.time()


def two_period_signal(L, periods, snr_db, rng):
    x = np.zeros(L)
    for P in periods:
        c = rng.standard_normal(P)
        c -= c.mean()
        c /= np.sqrt(np.mean(c**2))
        x += np.tile(c, L // P + 1)[:L]
    return x + rng.standard_normal(L) * np.sqrt(len(periods) / 10 ** (snr_db / 10))


def detect(x, D, phi):
    F = fourier_period_energy(x, P_MAX)
    return (strongest_periods(D.period_energy(x), 2), strongest_periods(F, 2), strongest_periods(F / phi, 2))


def mc_success(L, snr_db, trials, rng):
    D = NestedPeriodicDictionary(L, P_MAX, mu=MU, penalty_power=POWER)
    phi = np.array([euler_phi(q) for q in range(1, P_MAX + 1)], float)
    hits = np.zeros(3)
    for _ in range(trials):
        p = sorted(rng.choice(PRIMES, 2, replace=False).tolist())
        hits += [r == p for r in detect(two_period_signal(L, p, snr_db, rng), D, phi)]
    return (hits / trials).tolist()


def validation_table():
    """Penalty settings compared on a separate seed (L = 60, 0 dB); the test runs use other seeds."""
    rows = []
    for mu in [1e-6, 1e-4, 1e-2, 1.0]:
        for pw in [1.0, 2.0]:
            rng = np.random.default_rng(99)
            D = NestedPeriodicDictionary(60, P_MAX, mu=mu, penalty_power=pw)
            hit = 0
            for _ in range(150):
                p = sorted(rng.choice(PRIMES, 2, replace=False).tolist())
                hit += strongest_periods(D.period_energy(two_period_signal(60, p, 0.0, rng)), 2) == p
            rows.append(dict(mu=mu, penalty_power=pw, success=hit / 150))
    return rows


def main():
    OUT["validation"] = validation_table()
    print("validation", f"{time.time() - T0:.0f}s")

    rng = np.random.default_rng(2026)
    Ls = [30, 45, 60, 90, 120, 180]
    snrs = [-6, -3, 0, 3, 6, 10]
    OUT["mc"] = {"trials": 300, "lengths": Ls, "snr_db": snrs, "methods": ["ramanujan_dictionary", "fourier", "fourier_per_dim"],
                 "success_vs_length_0dB": [mc_success(L, 0.0, 300, rng) for L in Ls],
                 "success_vs_snr_L60": [mc_success(60, s, 300, rng) for s in snrs]}
    print("mc", f"{time.time() - T0:.0f}s")

    # Illustration: period 7 + period 12, L = 84
    x = two_period_signal(84, [7, 12], 10.0, np.random.default_rng(3))
    D = NestedPeriodicDictionary(84, P_MAX, mu=MU, penalty_power=POWER)
    E_demo, F_demo = D.period_energy(x), fourier_period_energy(x, P_MAX)
    X_demo = np.abs(np.fft.rfft(x)) ** 2

    # Bearing study
    bear = {}
    for dur in [0.05, 0.1]:
        n_env = len(envelope(simulate(dur, 0, rng)))
        ind = Indicators(n_env)
        amps = [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
        per_amp = {}
        for a in amps:
            per_amp[a] = [ind(simulate(dur, a, rng)) for _ in range(200)]
        healthy = per_amp[0.0]
        auc, blind = {}, {}
        for a in amps[1:]:
            y = [0] * len(healthy) + [1] * len(per_amp[a])
            auc[a] = {k: roc_auc_score(y, [h[k] for h in healthy] + [f[k] for f in per_amp[a]])
                      for k in ["rms", "kurtosis", "envelope_spectrum_at_bpfo", "fourier_period_fraction", "ramanujan_period_fraction"]}
            blind[a] = {k: float(np.mean([f[k] == FAULT_PERIOD for f in per_amp[a]]))
                        for k in ["blind_period_ramanujan", "blind_period_fourier", "blind_period_fourier_per_dim"]}
        bear[dur] = dict(n_env_samples=n_env, auc=auc, blind_period_correct=blind)
        print("bearing", dur, f"{time.time() - T0:.0f}s")
    OUT["bearing"] = bear

    # Sliding-window Ramanujan analysis of a 1.5 s record, fault appears at 0.75 s
    xr = simulate(1.5, 1.5, np.random.default_rng(11), onset=0.75)
    env = envelope(xr)
    win, hop = 63, 4
    Dw = NestedPeriodicDictionary(win, 12, mu=MU, penalty_power=POWER)
    starts = np.arange(0, len(env) - win, hop)
    Ew = Dw.period_energy(np.stack([env[s:s + win] - env[s:s + win].mean() for s in starts]))
    TP = (Ew[:, 1:] / Ew[:, 1:].sum(axis=1, keepdims=True)).T  # periods 2..12, energy fraction per window
    t_mid = (starts + win / 2) / FS_ENV
    frac5 = TP[FAULT_PERIOD - 2]
    OUT["sliding_window"] = {"window_samples": win, "hop": hop,
                             "mean_period5_fraction_before_onset": float(frac5[t_mid < 0.75 - win / FS_ENV / 2].mean()),
                             "mean_period5_fraction_after_onset": float(frac5[t_mid > 0.75 + win / FS_ENV / 2].mean())}
    OUT["runtime_s"] = round(time.time() - T0, 1)
    (ROOT / "results" / "summary.json").write_text(json.dumps(OUT, indent=2, default=float))

    # Figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].bar(range(1, P_MAX + 1), E_demo / E_demo.max())
    ax[0].set(xlabel="period q", ylabel="normalised energy", title="Ramanujan dictionary: periods 7 + 12, 84 samples")
    for q in [2, 3, 4, 6, 7, 12]:
        ax[0].annotate(str(q), (q, E_demo[q - 1] / E_demo.max()), ha="center", va="bottom", fontsize=8)
    ax[1].bar(range(1, P_MAX + 1), F_demo / F_demo.max(), color="C1")
    ax[1].set(xlabel="period q", title="Fourier energy at primitive frequencies of q")
    ax[2].plot(np.arange(len(X_demo)) / 84, X_demo / X_demo.max(), color="C2")
    ax[2].set(xlabel="frequency (cycles/sample)", title="DFT power spectrum")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "period_energy_demo.png", dpi=150)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    names = ["Ramanujan dictionary (l2-penalised)", "Fourier energy", "Fourier energy / phi(q)"]
    for i, nm in enumerate(names):
        ax[0].plot(Ls, np.array(OUT["mc"]["success_vs_length_0dB"])[:, i], "o-", label=nm)
        ax[1].plot(snrs, np.array(OUT["mc"]["success_vs_snr_L60"])[:, i], "o-", label=nm)
    ax[0].set(xlabel="record length L (samples)", ylabel="P(both periods correct)", title="Two hidden prime periods, SNR 0 dB")
    ax[1].set(xlabel="SNR (dB)", title="Two hidden prime periods, L = 60")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "monte_carlo.png", dpi=150)

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
    for j, dur in enumerate([0.05, 0.1]):
        b = bear[dur]
        a_list = list(b["blind_period_correct"].keys())
        for k, lab in [("blind_period_ramanujan", "Ramanujan dictionary"), ("blind_period_fourier", "Fourier energy"),
                       ("blind_period_fourier_per_dim", "Fourier / phi(q)")]:
            ax[j].plot(a_list, [b["blind_period_correct"][a][k] for a in a_list], "o-", label=lab)
        ax[j].set(xlabel="fault burst amplitude (noise std = 1)", ylabel="P(strongest period = fault period)",
                  title=f"Blind period identification\n{int(dur * 1000)} ms records ({b['n_env_samples']} envelope samples)")
        ax[j].legend(fontsize=8)
    im = ax[2].imshow(TP, aspect="auto", origin="lower", cmap="magma", extent=[t_mid[0], t_mid[-1], 1.5, 12.5])
    ax[2].axvline(0.75, color="w", ls="--", lw=1)
    ax[2].set(xlabel="window centre (s)", ylabel="period (envelope samples)",
              title=f"Sliding Ramanujan dictionary (100 ms windows)\nfault with period {FAULT_PERIOD} switches on at 0.75 s")
    fig.colorbar(im, ax=ax[2])
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "bearing.png", dpi=150)
    print(json.dumps({k: v for k, v in OUT.items()}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
