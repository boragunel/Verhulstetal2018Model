#!/usr/bin/env python3
"""
FMPI analysis of the model ABR

Every section of fmpi.ipynb is one function below, calculated in memory (nothing is saved).

Model -> sweeps: frequency_runner / level_runner of ExampleSimulation run model2018 once per value and put the
output through abr_convolution_split (one stimulus, no noise). The waveform of every stage (wave I, III = III+ + III-,
V = V+ + V- and the ABR = their sum, the Wave_func) is repeated n_sweeps times as a continuous recording, independent
Gaussian noise of every wave (ExampleSimulation.Gaussian) is added and the recording is cleaned as in fmpi.ipynb
(downsample -> band-pass -> 20 ms sweeps). For every runner value and stage the SNR and the FMPI p-value are shown
as two colour-mapped tables side by side.

Usage: py model_fmpi_stats.py      (2 x 8 model runs, ~15 s each)
"""

from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, LogNorm
from scipy import signal, stats
from ExampleSimulation import Gaussian, frequency_runner, level_runner


# ---------------------------------------------------------------------------------------------------------------------
# Cleaning data
# ---------------------------------------------------------------------------------------------------------------------

def downsample(amp, fs, fs_new=8000):
    """Step 1: resample to fs_new [Hz], anti-aliased and zero phase. Integer ratios (the 48 kHz recordings) use
    decimate as in fmpi.ipynb, other ratios (the 220 kHz of abr_convolution_split) resample_poly."""
    if fs % fs_new == 0:
        return signal.decimate(amp, int(fs // fs_new), ftype='fir', zero_phase=True), fs_new
    r = Fraction(int(round(fs_new)), int(round(fs)))
    return signal.resample_poly(amp, r.numerator, r.denominator), fs_new


def bandpass(x, fs, lo=68, hi=1350, atten=65, width=1.0):
    """Step 2: Kaiser linear-phase band-pass lo-hi [Hz] (atten dB stop band, width Hz transition)."""
    numtaps, beta = signal.kaiserord(atten, width / (fs / 2))
    numtaps += (numtaps % 2 == 0)                  # odd length
    h = signal.firwin(numtaps, [lo, hi], pass_zero=False, window=('kaiser', beta), fs=fs)
    return signal.fftconvolve(x, h, mode='same')   # linear phase, delay compensated


def sweep(x, fs, period=2002 / 48000, dur=0.020):
    """Step 3: cut the recording into dur [s] sweeps, one at the start of every period [s] = one stimulus (2002 samples
    at 48 kHz for the recordings). Returns (n_sweeps, L) and the time axis [ms]."""
    n = int(np.floor(len(x) / (period * fs) + 1e-9))
    starts = np.round(np.arange(n) * period * fs).astype(int)
    L = int(round(dur * fs))
    starts = starts[starts + L <= len(x)]
    return np.stack([x[s:s + L] for s in starts]), np.arange(L) / fs * 1000


# ---------------------------------------------------------------------------------------------------------------------
# FMPI, one function per section of fmpi.ipynb; sweeps = (N, P) array of one condition
# ---------------------------------------------------------------------------------------------------------------------

def mean_sweep(sweeps):
    """Mean over sweeps: one value per time step."""
    return sweeps.mean(axis=0, dtype=np.float64)


def noise(sweeps):
    """Within group variance, noise: every sweep minus the mean sweep of its condition."""
    return sweeps - mean_sweep(sweeps)


def sweep_variance(eta):
    """Within group variance: σ_i² of every noise sweep, own time mean removed, squares summed over time / (P-1)."""
    dev = eta - eta.mean(axis=1, keepdims=True)
    return (dev**2).sum(axis=1) / (eta.shape[1] - 1)


def weights(var):
    """Weight vector, Eq. 5: w_i = (1/σ_i²) / Σ_j (1/σ_j²)."""
    return (1 / var) / (1 / var).sum()


def weighted_mean(w, sweeps):
    """Average sweep: Σ_i w_i y_i(t), shape (P,)."""
    return w @ sweeps


def signal_variance(y_w, t_ms, win=(2, 17)):
    """Between group variance, Eq. S56: σ²_y of the weighted mean sweep in the analysis window T' (2-17 ms):
    time mean subtracted, squared, summed, / (P'-1)."""
    y = y_w[(t_ms >= win[0]) & (t_ms < win[1])]
    return ((y - y.mean())**2).sum() / (len(y) - 1)


def residual_noise_variance(w, var):
    """Within group variance of the average, Eq. 4: σ²_RN = Σ_i w_i² σ_i²."""
    return (w**2 * var).sum()


def f_statistic(var_y, var_rn):
    """F-statistic, Eq. 1: F = σ²_y / σ²_RN."""
    return var_y / var_rn


def noise_psd(eta, w, fs):
    """PSD of the noise, Eq. 8: G(f) = (2/T) Σ_i w_i |H_i(f)|², H_i = dt * DFT of noise sweep i (whole sweep,
    no taper, Eq. S38). Shape (P//2 + 1,) [V^2/Hz]."""
    T = eta.shape[1] / fs
    H = np.fft.rfft(eta, axis=1) / fs
    return w @ ((2 / T) * np.abs(H)**2)


def degrees_of_freedom(G, w, T_full=0.020, T_win=0.015):
    """Degrees of freedom: v = 2(ΣG)²/ΣG² (Eq. 7), Ne = (Σw)²/Σw², v_RN = v*Ne (Eq. 6), v_y = v*T'/T (Eq. 9)."""
    v = 2 * G.sum()**2 / (G**2).sum()
    Ne = w.sum()**2 / (w**2).sum()
    return {'v': v, 'Ne': Ne, 'v_y': v * T_win / T_full, 'v_RN': v * Ne}


def p_value(F, v_y, v_rn):
    """P-statistics, Eq. 2: p = 1 - CDF_F(F; v_y, v_RN)."""
    return stats.f.sf(F, v_y, v_rn)


def fmpi(sweeps, t_ms, win=(2, 17)):
    """All sections in a row for one condition: dict with F, p and the values in between."""
    fs = 1000 / (t_ms[1] - t_ms[0])
    eta = noise(sweeps)
    var = sweep_variance(eta)
    w = weights(var)
    var_y = signal_variance(weighted_mean(w, sweeps), t_ms, win)
    var_rn = residual_noise_variance(w, var)
    F = f_statistic(var_y, var_rn)
    dof = degrees_of_freedom(noise_psd(eta, w, fs), w, T_full=len(t_ms) / fs, T_win=(win[1] - win[0]) / 1000)
    return {'F': F, 'p': p_value(F, dof['v_y'], dof['v_RN']), 'var_y': var_y, 'var_RN': var_rn, **dof}


def snr(sweeps, t_ms, win=(2, 17)):
    """SNR = RMS(x) / RMS(y) in the analysis window: x = waveform average, y = residual noise of that average from
    the deviations of the sweeps, σ²(t) = Σ_i (mean(t) - x_i(t))² / (n-1), noise of the average = σ²(t) / n."""
    x = sweeps[:, (t_ms >= win[0]) & (t_ms < win[1])]
    n = len(x)
    mean = x.mean(axis=0)
    var = ((mean - x)**2).sum(axis=0) / (n - 1)
    return np.sqrt(np.mean(mean**2) / np.mean(var / n))


# ---------------------------------------------------------------------------------------------------------------------
# Model through frequency_runner / level_runner
# ---------------------------------------------------------------------------------------------------------------------

STAGES = {'I': ['I'], 'III': ['III+', 'III-'], 'V': ['V+', 'V-']}      # abr_convolution_split components per stage


def simulate(runner='level', stim='click', values=None, **runner_kw):
    """
    Runs the model through ExampleSimulation.frequency_runner or level_runner (each value = one model2018 run put
    through abr_convolution_split: one stimulus, no noise). runner_kw go to the runner (latencies, dur, stim_kwargs, ...).

    Returns values, {stage: len(values) x n clean waveforms [V]} for 'I', 'III', 'V' and 'ABR' (= Wave_func) and fs [Hz]
    """
    run = {'frequency': frequency_runner, 'level': level_runner}[runner]
    out = run(stim, values, show_plots=False, noise_var=None, **runner_kw)
    res = out['results']
    clean = {s: np.array([sum(r['convolved'][c][1] for c in comps) for r in res]) for s, comps in STAGES.items()}
    clean['ABR'] = out['curves']
    return out['values'], clean, res[0]['fs']


def model_sweeps(clean, fs, noise_var=(0.03**2 / 3,) * 3, n_sweeps=2000, seed=42, fs_new=8000, dur=0.020):
    """
    Recording of ONE runner value: the clean waveform of every stage repeated n_sweeps times (one per period = its
    length) + independent Gaussian noise of wave I, III and V (the ABR gets their sum), cleaned as in fmpi.ipynb:
    downsample -> band-pass -> sweeps.

    noise_var : (var_w1, var_w3, var_w5) [uV^2], residual noise of the AVERAGE as in ExampleSimulation, so one sweep
        gets noise_var * n_sweeps
    Returns {stage: (n_sweeps, P) sweeps [V]} and the time axis [ms]
    """
    sig = {s: downsample(x, fs, fs_new)[0] for s, x in clean.items()}
    L = len(sig['ABR'])
    eta = Gaussian(L * n_sweeps, fs_new, *(np.asarray(noise_var) * n_sweeps), seed=seed)
    eta = {'I': eta[0], 'III': eta[1], 'V': eta[2], 'ABR': eta.sum(axis=0)}
    sweeps = {}
    for s, x in sig.items():
        sweeps[s], t_ms = sweep(bandpass(np.tile(x, n_sweeps) + eta[s], fs_new), fs_new, period=L / fs_new, dur=dur)
    return sweeps, t_ms


def plot_fmpi(p, S, title, snr_lim=(1, 10), p_lim=(1e-3, 1)):
    """
    Two colour-mapped tables side by side, SNR (blue) and FMPI p-value (orange): rows = runner values, columns =
    stages, the value printed in every cell. Log colour scales with fixed limits (snr_lim, p_lim; values outside get
    the end colour), so the figures of different runners compare directly. Dark = strong response in both (high SNR,
    low p); p < 0.05 in bold, and the line on the p colour bar marks 0.05.
    """
    def ramp(name):                                     # one-hue ramp, near-white start cut so every cell is tinted
        return ListedColormap(plt.get_cmap(name)(np.linspace(0.12, 1, 256)))

    panels = [(S, snr_lim, ramp('Blues'), 'SNR', lambda v: f'{v:.2f}',
               [1, 1.5, 2, 3, 5, 10], ['1', '1.5', '2', '3', '5', '≥10']),
              (p, p_lim, ramp('Oranges').reversed(), 'p-value (FMPI)', lambda v: '<0.001' if v < 1e-3 else f'{v:.3f}',
               [1e-3, 0.01, 0.05, 0.1, 1], ['≤0.001', '0.01', '0.05', '0.1', '1'])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(S) + 1.8), constrained_layout=True)
    for k, (ax, (df, lim, cmap, name, fmt, ticks, labels)) in enumerate(zip(axes, panels)):
        norm = LogNorm(*lim, clip=True)
        vals = np.clip(df.values.astype(float), *lim)
        mesh = ax.pcolormesh(vals, norm=norm, cmap=cmap, edgecolors='white', linewidth=2)
        for (i, j), v in np.ndenumerate(df.values):
            r, g, b, _ = cmap(norm(vals[i, j]))
            ax.text(j + 0.5, i + 0.5, fmt(v), ha='center', va='center', fontsize=9,
                    color='white' if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else '#0b0b0b',
                    fontweight='bold' if k == 1 and v < 0.05 else 'normal')
        ax.set_xticks(np.arange(df.shape[1]) + 0.5, df.columns)
        ax.set_yticks(np.arange(df.shape[0]) + 0.5, [f'{v:g}' for v in df.index])
        ax.invert_yaxis()                               # first runner value on top, as in a table
        ax.xaxis.tick_top()
        ax.tick_params(length=0)
        ax.set_ylabel(df.index.name)
        ax.set_title(name)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(mesh, ax=ax)
        cb.set_ticks(ticks, labels=labels)
        cb.ax.minorticks_off()
        cb.outline.set_visible(False)
    cb.ax.axhline(0.05, color='#0b0b0b', linewidth=1.5)  # p = 0.05 on the p colour bar
    fig.suptitle(title)
    return fig


def model_fmpi(runner='level', stim='click', values=None, noise_var=(0.03**2 / 3,) * 3, n_sweeps=2000, seed=42,
               **runner_kw):
    """
    FMPI p-value and SNR of every stage for every value of frequency_runner / level_runner. Prints the SNR matrix
    and plots the SNR and p-value tables side by side as colour maps (plot_fmpi, saved as
    'fmpi_<runner>_runner_<stim>.png'). The same noise (seed) for every value.

    Returns dict with 'p', 'F', 'snr' (DataFrames, rows = values, columns = stages) and 'fig'
    """
    values, clean, fs = simulate(runner, stim, values, **runner_kw)
    if runner == 'level':
        index = pd.Index(values, name='level (dB SPL)')
    elif stim == 'click':
        index = pd.Index(np.round(values * 1e6, 2), name='click_dur (us)')
    else:
        index = pd.Index(values, name='fMod (Hz)')

    rows = []
    for i in range(len(values)):
        sweeps, t_ms = model_sweeps({s: x[i] for s, x in clean.items()}, fs, noise_var, n_sweeps, seed)
        rows.append({s: {**fmpi(x, t_ms), 'SNR': snr(x, t_ms)} for s, x in sweeps.items()})
    p, F, S = (pd.DataFrame([[r[s][k] for s in clean] for r in rows], index=index, columns=list(clean))
               for k in ('p', 'F', 'SNR'))

    title = f'{runner}_runner, {stim}'
    print(f'\nSNR matrix ({title})\n{S.round(2).to_string()}')
    print(f'Spearman rho(SNR, p) = {stats.spearmanr(S.values.ravel(), p.values.ravel())[0]:.2f}')
    fig = plot_fmpi(p, S, title)
    fig.savefig(f'fmpi_{runner}_runner_{stim}.png', dpi=150, bbox_inches='tight')
    print(f"Plot saved as 'fmpi_{runner}_runner_{stim}.png'")
    return {'p': p, 'F': F, 'snr': S, 'fig': fig}


if __name__ == '__main__':
    # same runner settings as the main of ExampleSimulation
    freq = model_fmpi('frequency', 'click', np.linspace(20e-6, 160e-6, 8), noise_var=(0.035**2 / 3,) * 3,
                      latencies=(0.0, 5e-3, 10e-3, 15e-3), click_onset=0.03, dur=0.1)
    level = model_fmpi('level', 'chirp', np.linspace(30, 100, 8),
                       noise_var=(0.045**2 / 3, 0.035**2 / 3, 0.035**2 / 3))
    plt.show()
