#!/usr/bin/env python3
"""
3-D visualiser of the wave_stats matrices

Plots a matrix saved by model_fmpi_stats.model_fmpi_grid ('{type}_{analysis}_{wave_num}_{var_magnitude}.csv', rows =
level [dB SPL], columns = click_dur [us] or fMod [Hz]) as a 3-D heatmap: one bar per cell, height and colour = the
value. Same colours and limits as the 2-D tables of model_fmpi_stats:
- snr: blue, height = SNR, colour on a log scale 1-10 (>= 10 gets the darkest blue)
- p:   orange, height = -log10(p) so a higher bar = more significant; height and colour stop at p = 0.001 (the
       '<=0.001' of the 2-D tables). The z axis is labelled in p and the grey plane marks p = 0.05
Every plot is saved next to its .csv as a .png.

Usage: py "3-D visualiser.py"      (every type x analysis x wave in directory, see the bottom of the file)
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, LogNorm

WAVES = {'1': 'I', '3': 'III', '5': 'V'}
SNR_LIM, P_LIM = (1, 10), (1e-3, 1)


def ramp(name):
    """One-hue ramp, near-white start cut so every bar is tinted (as in plot_grid)."""
    return ListedColormap(plt.get_cmap(name)(np.linspace(0.12, 1, 256)))


def parse_name(path):
    """'{type}_{analysis}_{wave_num}_{var_magnitude}(.csv)' -> dict of the four parts (None where the name has none)."""
    parts = os.path.splitext(os.path.basename(path))[0].split('_', 3)
    return dict(zip(('type', 'analysis', 'wave_num', 'var_magnitude'), parts + [None] * (4 - len(parts))))


def plot_3d(matrix, name=None):
    """
    3-D heatmap of one matrix.

    matrix : path of a .csv saved in wave_stats, or a DataFrame (rows = levels, columns = freqs)
    name   : '{type}_{analysis}_{wave_num}_{var_magnitude}', sets the title, axis labels and colours; None = the file
        name of matrix (needed when matrix is a DataFrame, otherwise it is drawn as an SNR matrix)
    Returns the figure
    """
    if isinstance(matrix, pd.DataFrame):
        df = matrix
    else:
        df = pd.read_csv(matrix, index_col=0)
        name = name or matrix
    info = parse_name(name or '')
    is_p = info['analysis'] == 'p'

    Z = df.values.astype(float)
    n_lev, n_freq = Z.shape
    if is_p:
        lim, cmap, label = P_LIM, ramp('Oranges').reversed(), 'p-value (FMPI)'
        ticks, labels = [1e-3, 0.01, 0.05, 0.1, 1], ['≤0.001', '0.01', '0.05', '0.1', '1']
        vals = np.clip(Z, *lim)
        height = -np.log10(vals)                        # 0 at p = 1, 3 at p <= 0.001
    else:
        lim, cmap, label = SNR_LIM, ramp('Blues'), 'SNR'
        ticks, labels = [1, 1.5, 2, 3, 5, 10], ['1', '1.5', '2', '3', '5', '≥10']
        vals = np.clip(Z, *lim)                         # the colour stops at the limits, the height does not
        height = Z
    norm = LogNorm(*lim)

    fig = plt.figure(figsize=(10, 7.5))                 # no constrained_layout: it collapses 3-D axes
    ax = fig.add_subplot(projection='3d')
    x, y = np.meshgrid(np.arange(n_freq), np.arange(n_lev))   # one bar per cell, x = frequency, y = level
    ax.bar3d(x.ravel() - 0.35, y.ravel() - 0.35, 0, 0.7, 0.7, height.ravel(),
             color=cmap(norm(vals.ravel())), edgecolor='white', linewidth=0.3, shade=True)

    ax.set_xticks(np.arange(n_freq))
    ax.set_xticklabels([f'{float(v):g}' for v in df.columns])
    ax.set_yticks(np.arange(n_lev))
    ax.set_yticklabels([f'{float(v):g}' for v in df.index])
    ax.set_xlabel(df.columns.name or {'click': 'click_dur (us)'}.get(info['type'], 'fMod (Hz)'), labelpad=10)
    ax.set_ylabel(df.index.name or 'level (dB SPL)', labelpad=10)
    if is_p:
        ax.set_zlim(0, -np.log10(lim[0]))
        ax.set_zticks(-np.log10(ticks))
        ax.set_zticklabels(labels)
        gx, gy = np.meshgrid([-0.5, n_freq - 0.5], [-0.5, n_lev - 0.5])   # plane at p = 0.05
        ax.plot_surface(gx, gy, np.full(gx.shape, -np.log10(0.05)), color='0.45', alpha=0.25, shade=False)
    ax.view_init(elev=28, azim=-60)

    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6)
    cb.set_ticks(ticks, labels=labels)
    cb.ax.minorticks_off()
    cb.outline.set_visible(False)
    cb.set_label(label)
    if is_p:
        cb.ax.axhline(0.05, color='#0b0b0b', linewidth=1.5)   # p = 0.05 on the colour bar

    title = f"Wave {WAVES.get(info['wave_num'], info['wave_num'])} {label}" if info['wave_num'] else label
    if info['type']:
        title += f", {info['type']}"
    if info['var_magnitude']:
        title += f", noise var {info['var_magnitude']} uV²"
    ax.set_title(title)
    return fig


if __name__ == '__main__':
    directory = os.path.dirname(os.path.abspath(__file__))     # folder of the matrices (wave_stats)
    var = '7.5e-05'                                             # var_magnitude in the file names
    for t in ['click', 'chirp', 'pip']:
        for analysis in ['snr', 'p']:
            for wave in [1, 3, 5]:
                path = os.path.join(directory, f'{t}_{analysis}_{wave}_{var}.csv')
                plot_3d(path).savefig(path[:-4] + '.png', dpi=150, bbox_inches='tight')
    plt.show()


