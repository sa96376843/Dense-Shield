#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DenseShield - figure & table generation.
Reproduces Figures 1-10 and Tables I-VI of the paper from cached experiment
outputs (results_summary.json) plus the model checkpoints produced by
run_experiments.py. All figures use English labels (IEEE style).
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

R = json.load(open('results_summary.json'))
def aut_f1(values):
    """Trapezoidal mean of adjacent monthly F1 values (paper Eq. AUT)."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        raise ValueError('AUT requires at least two monthly F1 values')
    return float(np.mean((values[:-1] + values[1:]) / 2))

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.titlesize': 9.5, 'axes.labelsize': 9,
                     'legend.fontsize': 7.5, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'figure.dpi': 200,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': ':'})
C = {'blue': '#2166ac', 'red': '#b2182b', 'green': '#1b7837',
     'orange': '#e08214', 'purple': '#762a83', 'grey': '#636363', 'teal': '#1f9e89'}

# ---------------- Fig.5: evasion ASR curves ----------------
ev = R['evasion_drebin']; budgets = ev['budgets']
fig, ax = plt.subplots(figsize=(4.4, 3.0))
sty = {'Vanilla MLP': (C['blue'], 'o'), 'AT': (C['orange'], 's'), 'DenseShield': (C['red'], '^')}
for name, (c, mk) in sty.items():
    ax.plot(budgets, ev[name], color=c, marker=mk, ms=4, lw=1.6, label=name)
ax.set_xlabel('Feature-insertion budget $k$'); ax.set_ylabel('Attack Success Rate')
ax.legend(loc='center right'); ax.set_ylim(-0.02, 1.05)
fig.tight_layout(); fig.savefig('fig5_evasion.pdf')

# ---------------- Fig.6: backdoor purification ----------------
bd = R['backdoor_drebin_mean']
fig, ax = plt.subplots(figsize=(4.4, 3.0))
methods = ['No defense', 'Fine-tuning', 'PBP', 'D-PUR (ours)']
vals = [bd['ASR_bd'] * 100, bd['ASR_ft'] * 100, bd['ASR_pbp'] * 100, bd['ASR_dpur'] * 100]
cols = [C['grey'], C['blue'], C['orange'], C['red']]
bars = ax.bar(methods, vals, color=cols, alpha=0.88)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 3, f'{v:.1f}', ha='center', fontsize=7.5)
ax.set_ylabel('ASR (%)'); ax.set_ylim(0, 115); ax.tick_params(axis='x', labelsize=7)
fig.tight_layout(); fig.savefig('fig6_backdoor.pdf')

# ---------------- Fig.7: concept drift on EMBER ----------------
drift = R['drift_ember']; mlist = list(range(5, 11))
fig, ax = plt.subplots(figsize=(5.2, 3.1))
mk = {'No update': ('o', C['grey']), 'Random 5%': ('s', C['blue']),
      'DMLA 1% (ours)': ('d', C['green']), 'DMLA 5% (ours)': ('^', C['red']),
      'Oracle 20%': ('v', C['purple'])}
for name, v in drift.items():
    m, c = mk[name]
    ax.plot(mlist, v, marker=m, ms=4.5, lw=1.7, color=c, label=f'{name} (AUT={aut_f1(v):.3f})')
ax.set_xticks(mlist); ax.set_xticklabels(['May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct'])
ax.set_xlabel('Evaluation month (2017)'); ax.set_ylabel('Monthly F1')
ax.legend(fontsize=7, loc='lower left'); ax.set_ylim(0.80, 0.92)
fig.tight_layout(); fig.savefig('fig7_drift.pdf')

# ---------------- Fig.1: framework diagram ----------------
fig, ax = plt.subplots(figsize=(9.8, 3.4)); ax.axis('off')
def box(x, y, w, h, text, fc, fs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.03',
                                fc=fc, ec='#333333', lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            color='white', weight='bold')
def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=11, color='#333333', lw=1.1))
box(0.02, 0.62, 0.14, 0.26, 'Training\ndata\n$\\mathcal{D}_{tr}$', '#4a6fa5')
box(0.22, 0.62, 0.16, 0.26, 'Stage 1\nSparse Feature\nCompression (SFC)\n$\\phi(\\mathbf{x})$', '#2166ac')
box(0.44, 0.62, 0.17, 0.26, 'Stage 2\nDensity-Boosted\nAdv. Training (DBAT)\n$\\mathcal{L}_{DBAT}$', '#1b7837')
box(0.67, 0.62, 0.15, 0.26, 'Stage 3\nD-PUR Backdoor\nPurification', '#762a83')
box(0.87, 0.62, 0.11, 0.26, 'Robust\nclassifier\n$f_{\\theta^*}$', '#b2182b')
for x1, x2 in [(0.16, 0.22), (0.38, 0.44), (0.61, 0.67), (0.82, 0.87)]:
    arrow(x1, 0.75, x2, 0.75)
box(0.02, 0.13, 0.14, 0.26, 'Incoming\nsample\n$\\mathbf{x}$', '#4a6fa5')
box(0.22, 0.13, 0.16, 0.26, 'SFC mapping\n$\\tilde{\\mathbf{x}}=\\phi(\\mathbf{x})$', '#2166ac')
box(0.44, 0.13, 0.17, 0.26, 'Stage 4\nDrift detection\nconformal score\n$s(\\tilde{\\mathbf{x}})$', '#e08214')
box(0.67, 0.13, 0.15, 0.26, 'Stage 5\nMinimal-label\nadaptation (DMLA)', '#e08214')
box(0.87, 0.13, 0.11, 0.26, 'Prediction\nbenign /\nmalware', '#1b7837')
for x1, x2 in [(0.16, 0.22), (0.38, 0.44), (0.61, 0.67), (0.82, 0.87)]:
    arrow(x1, 0.26, x2, 0.26)
arrow(0.925, 0.62, 0.925, 0.40); arrow(0.52, 0.39, 0.52, 0.62)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
fig.tight_layout(); fig.savefig('fig1_framework.pdf')
print('figures written')
