# Ramanujan-sum periodicity analysis for short, noisy records, with bearing-fault data

> **AI-assisted self-study reproduction.** Most of the code, figures and text here were written by AI coding assistants (Claude and Codex) as a learning exercise. It reproduces published results on a small scale and is not independent research.

Fourier analysis asks *which frequencies* are present. Ramanujan-sum methods (Vaidyanathan 2014; Tenneti & Vaidyanathan 2015) ask *which integer periods* are present. They decompose a signal into **Ramanujan subspaces** $\mathcal S_q$, each spanned by shifts of the integer sequence

$$c_q(n)=\sum_{\substack{1\le k\le q\\ \gcd(k,q)=1}}\cos\!\left(\frac{2\pi k n}{q}\right).$$

A period-$P$ signal lives in $\bigoplus_{q\mid P}\mathcal S_q$, so energy shows up at $P$ and its divisors. Over a full common period the subspaces are orthogonal. For short records they are not, and that is where a least-squares dictionary approach should help.

This repository implements Ramanujan sums, Ramanujan subspaces, an $\ell_2$-penalised nested periodic dictionary and a Ramanujan filter bank from scratch. It then tests two questions:

1. With **short records and several hidden periods**, does the dictionary identify periods better than Fourier energy computed on the same subspaces?
2. Is the method useful for **rolling-element bearing diagnostics**, where faults produce periodic impulse trains in the vibration envelope? *When* is it useful, and when is ordinary envelope analysis better?

## 1. Two hidden periods in a short record

![demo](figures/period_energy_demo.png)

The test signal is a period-7 sequence plus a period-12 sequence, 84 samples, SNR 10 dB. The dictionary puts energy at 7 and at divisors of 12 (3, 4, 6, 2, 12). Fourier energy on the same primitive frequencies leaks into large periods such as 23, 26 and 30, because for a finite record those exponentials are not orthogonal.

**Monte Carlo:** two random distinct prime periods from {3, …, 23}, Gaussian random patterns, white noise, 300 trials per point. A trial counts as a success when the two strongest periods (ignoring divisors of an already chosen period) are exactly right.

![mc](figures/monte_carlo.png)

| record length L (0 dB) | 30 | 45 | 60 | 90 | 120 | 180 |
|---|---|---|---|---|---|---|
| Ramanujan dictionary | **0.19** | **0.33** | **0.47** | **0.83** | **0.98** | **1.00** |
| Fourier energy | 0.00 | 0.02 | 0.09 | 0.44 | 0.81 | 1.00 |
| Fourier energy / φ(q) | 0.06 | 0.12 | 0.19 | 0.45 | 0.70 | 0.93 |

The advantage is largest exactly where Fourier methods struggle: at L = 60, about three cycles of the longest period, the dictionary is right 47% of the time and Fourier energy 9% of the time. By L = 180 every method works. The SNR sweep at L = 60 shows the same ordering at every noise level, from −6 to +10 dB (`results/summary.json`).

**Choosing the penalty.** The dictionary minimises $\|y-Ax\|^2+\mu\|Hx\|^2$ with $H=\mathrm{diag}(q^p)$. Settings were compared on a *separate* random seed. $\mu=1,\ p=1$ was best there (0.56 success, versus 0.07–0.31 for the other settings) and is used everywhere else. The full table is in `results/summary.json["validation"]`.

### Why short records need the dictionary

![The cosine of the smallest principal angle reaches zero at 84 and 168 samples](figures/subspace_overlap.png)

The primitive frequencies $k/7$ and $m/12$ are distinct, so each cross term sums to zero over a full 84-sample cycle. At $L=120$, the window covers ten periods of 12 but leaves 36 samples after the first common cycle, giving an overlap of 0.235. We measure overlap with the cosine of the smallest principal angle because even the closest pair of directions must be perpendicular for the subspaces to be orthogonal. With nonzero overlap, projecting onto each subspace separately can count part of the same signal twice. The dictionary fits all periods together by penalised least squares, so each component has to improve the fit enough to justify its penalty.

Run `python3 experiments/subspace_angles.py` to regenerate the plot.

## 2. Bearing faults

A synthetic outer-race fault is simulated at the PRONOSTIA sampling rate (25.6 kHz). Every ball pass excites a 5 kHz resonance, and the pass times carry 1% random slip. Added on top are shaft harmonics at 30 and 60 Hz and white noise (std 1). The processing chain is the standard one: band-pass around the resonance, Hilbert envelope. Because Ramanujan methods need **integer** periods, the envelope is then resampled to 21 samples per shaft revolution (the discrete analogue of order tracking). With BPFO = 4.2 × shaft speed, the fault period is exactly 5 samples.

![bearing](figures/bearing.png)

**Blind period identification** (left, centre). Here the fault period is *not* given to the method; the question is whether the strongest period found is 5. 200 records per amplitude:

| burst amplitude | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| Ramanujan, 50 ms | **0.30** | **0.47** | **0.67** | **0.77** | **0.89** | 0.91 |
| Fourier / φ(q), 50 ms | 0.14 | 0.19 | 0.41 | 0.74 | 0.86 | **0.99** |
| Fourier, 50 ms | 0.00 | 0.01 | 0.01 | 0.07 | 0.26 | 0.67 |

On 50 ms records, about 6 fault periods, the dictionary finds the right period much more often at weak and moderate fault levels. At the strongest level the per-dimension Fourier score is slightly better (0.99 vs 0.91). On 100 ms records the dictionary and the per-dimension Fourier score are close, and both beat raw Fourier energy.

**Detection when the fault frequency is known.** Here the method *is* told BPFO, and the question is how well each indicator separates healthy from faulty records (ROC AUC):

| 50 ms records, amplitude 1.0 | AUC |
|---|---|
| envelope spectrum at BPFO and 2×BPFO | **0.879** |
| Fourier period-5 energy fraction | 0.809 |
| Ramanujan period-5 energy fraction | 0.797 |
| kurtosis of the raw signal | 0.540 |
| RMS of the raw signal | 0.511 |

This is the honest negative result. **When the fault frequency is known, the classical envelope spectrum is the better detector.** It is a matched filter at the right frequency, and it does not need the period to be an integer. Ramanujan analysis earns its place in the *blind* setting: an unknown or unexpected periodicity, or several periodicities at once in short records.

**Tracking onset** (right). A sliding 100 ms dictionary over a 1.5 s record in which the fault switches on at 0.75 s. The period-5 share of the non-DC energy goes from 0.09 before onset to 0.62 after.

## Code

```
ramanujan/core.py      Ramanujan sums, subspace bases, nested periodic dictionary, filter bank, Fourier baseline
ramanujan/bearing.py   bearing vibration simulator, envelope + order resampling, fault indicators
experiments/run_all.py all experiments, figures and results/summary.json (~1 minute)
tests/test_core.py     known c_q(n) values, subspace rank and orthogonality, two-period recovery, filter bank
```

```bash
pip install -r requirements.txt
python -m pytest -q
python experiments/run_all.py
```

## Limitations and next steps

* The bearing data is simulated. The next step is the real PRONOSTIA run-to-failure records (used in an [ADSP course project on bearing RUL](https://github.com/yihhuowei/ADSP_Final_Project)), where the fault frequencies have to be computed from bearing geometry and the speed is not perfectly constant.
* Integer periods need resampling. Real speed fluctuations would require proper angular resampling from a tachometer signal, or a period estimate that tolerates non-integer periods.
* The Monte Carlo uses prime periods so that each component lies in exactly one Ramanujan subspace and success is unambiguous. With composite periods, a decision rule is needed for grouping divisors (e.g. the lcm of the strong periods).

## References

1. P. P. Vaidyanathan, *Ramanujan sums in the context of signal processing — Part I: Fundamentals; Part II: FIR representations and applications*, IEEE Trans. Signal Process. 62, 4145–4172 (2014).
2. S. V. Tenneti, P. P. Vaidyanathan, *Nested periodic matrices and dictionaries: new signal representations for period estimation*, IEEE Trans. Signal Process. 63, 3736–3750 (2015).
3. S. V. Tenneti, P. P. Vaidyanathan, *Ramanujan filter banks for estimation and tracking of periodicities*, ICASSP (2015).
4. P. P. Vaidyanathan, S. Tenneti, *Srinivasa Ramanujan and signal-processing problems*, Phil. Trans. R. Soc. A 378, 20180446 (2020).
5. R. B. Randall, J. Antoni, *Rolling element bearing diagnostics — a tutorial*, Mech. Syst. Signal Process. 25, 485–520 (2011).
