"""Synthetic rolling-element bearing vibration and envelope-domain fault indicators.

The signal model follows the usual description of a localized outer-race fault (Randall &
Antoni, MSSP 25 (2011) 485-520): each time a rolling element passes the defect it excites
a structural resonance, giving a train of decaying bursts. The spacing carries a small
random slip (~1%), so the signal is cyclostationary rather than strictly periodic.
Shaft-speed harmonics and broadband noise are added.

Ramanujan methods look for integer periods. The envelope is therefore resampled to
21 samples per shaft revolution (630 Hz at 1800 rpm), the discrete-time analogue of order
tracking. With BPFO = 4.2 x shaft speed the fault period becomes exactly 5 samples.
"""
import numpy as np
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt
from scipy.stats import kurtosis

from .core import NestedPeriodicDictionary, euler_phi, fourier_period_energy

FS = 25_600            # Hz, same sampling rate as the PRONOSTIA / PHM 2012 accelerometers
SHAFT = 30.0           # Hz (1800 rpm)
BPFO = 4.2 * SHAFT     # Hz, outer-race ball-pass frequency (126 Hz)
RESONANCE = 5_000.0    # Hz
DAMPING = 900.0        # 1/s
SAMPLES_PER_REV = 21   # envelope rate = 21 * 30 Hz = 630 Hz (resample factor 63/2560)
FS_ENV = SAMPLES_PER_REV * SHAFT
FAULT_PERIOD = int(round(FS_ENV / BPFO))  # 5 samples


def simulate(duration, fault_amp, rng, slip=0.01, noise=1.0, shaft_amp=2.0, onset=0.0):
    """Raw accelerometer signal. The fault bursts start at time `onset`."""
    n = int(round(duration * FS))
    t = np.arange(n) / FS
    x = shaft_amp * (np.sin(2 * np.pi * SHAFT * t + rng.uniform(0, 2 * np.pi))
                     + 0.5 * np.sin(4 * np.pi * SHAFT * t + rng.uniform(0, 2 * np.pi)))
    x += noise * rng.standard_normal(n)
    if fault_amp > 0:
        bt = np.arange(int(0.006 * FS)) / FS
        burst = np.exp(-DAMPING * bt) * np.sin(2 * np.pi * RESONANCE * bt)
        tk = onset + rng.uniform(0, 1 / BPFO)
        while tk < duration:
            k = int(tk * FS)
            seg = burst[: n - k]
            x[k:k + len(seg)] += fault_amp * rng.uniform(0.8, 1.2) * seg
            tk += (1 / BPFO) * (1 + slip * rng.standard_normal())
    return x


_SOS_BP = butter(4, [RESONANCE - 1500, RESONANCE + 1500], btype="bandpass", fs=FS, output="sos")


def envelope(x):
    """Band-pass around the resonance, Hilbert envelope, resample to FS_ENV, remove mean.
    resample_poly applies its own anti-aliasing filter."""
    env = np.abs(hilbert(sosfiltfilt(_SOS_BP, x)))
    env = resample_poly(env, 63, 2560)  # 25600 Hz * 63 / 2560 = 630 Hz
    return env - env.mean()


class Indicators:
    """Fault indicators for one record length. Larger value = more fault-like."""

    def __init__(self, n_env, p_max=20, mu=1.0, penalty_power=1.0):
        self.D = NestedPeriodicDictionary(n_env, p_max, mu=mu, penalty_power=penalty_power)
        self.p_max = p_max
        self.phi = np.array([euler_phi(q) for q in range(1, p_max + 1)], float)

    def periods(self, env):
        E = self.D.period_energy(env)
        F = fourier_period_energy(env, self.p_max)
        return E, F, F / self.phi

    def __call__(self, x):
        env = envelope(x)
        n = np.arange(len(env))
        E, F, Fn = self.periods(env)
        k = FAULT_PERIOD - 1
        blind = lambda S: int(np.argmax(S[1:]) + 2)
        return {
            "rms": float(np.sqrt(np.mean(x**2))),
            "kurtosis": float(kurtosis(x)),
            "envelope_spectrum_at_bpfo": float(sum(np.abs(np.dot(env, np.exp(-2j * np.pi * h * BPFO / FS_ENV * n)))
                                                   for h in (1, 2)) / len(env)),
            "fourier_period_fraction": float(F[k] / F[1:].sum()),
            "ramanujan_period_fraction": float(E[k] / E[1:].sum()),
            "blind_period_ramanujan": blind(E),
            "blind_period_fourier": blind(F),
            "blind_period_fourier_per_dim": blind(Fn),
        }
