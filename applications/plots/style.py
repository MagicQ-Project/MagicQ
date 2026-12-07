"""Reusable SWSSB plotting defaults; no data processing or external files."""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

COLORS = dict(PDS=(.839, .455, .114), MMIS=(.247, .580, .380),
              GHZ=(.208, .431, .698))
GUIDE = dict(color='.35', lw=4, ls=(0, (4, 2)), zorder=10)


def style_context(usetex=True):
    return mpl.rc_context({'text.usetex': usetex,
        'font.family': 'Helvetica' if usetex else 'serif',
        'mathtext.fontset': 'cm', 'font.size': 24, 'axes.labelsize': 28,
        'axes.linewidth': 1.2, 'axes.grid': False, 'lines.linewidth': 2,
        'lines.markersize': 9, 'lines.markeredgewidth': 1.2,
        'legend.fontsize': 19, 'legend.frameon': True,
        'legend.fancybox': False, 'legend.framealpha': 1,
        'legend.facecolor': 'white', 'legend.edgecolor': '.35',
        'legend.handlelength': 1, 'xtick.direction': 'out',
        'ytick.direction': 'out', 'xtick.top': False, 'ytick.right': False,
        'xtick.major.size': 6, 'ytick.major.size': 6,
        'xtick.minor.size': 3.5, 'ytick.minor.size': 3.5})


def make_pair(wspace=.18, height=3):
    fig, axes = plt.subplots(1, 2, figsize=(7, height), dpi=200)
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99,
                        wspace=wspace)
    return fig, axes


def decorate(ax, letter, ylabel, xlabel, panel_x=-.24, xlabel_size=28):
    ax.set_ylabel('')
    ax.text(0, 1.05, ylabel, transform=ax.transAxes, fontsize=28,
            ha='left', va='bottom', clip_on=False)
    ax.text(panel_x, 1.05, f'$({letter})$', transform=ax.transAxes,
            fontsize=24, ha='left', va='bottom', clip_on=False)
    ax.set_xlabel(xlabel, fontsize=xlabel_size)
    ax.xaxis.set_label_coords(.95, -.08)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
    ax.tick_params(which='both', direction='out', top=False, right=False)


def align_xlabels(fig, axes, x=.95):
    """Align a row's x labels to one visible tick's absolute vertical center."""
    axes = list(axes)
    fig.canvas.draw()
    renderer = (fig.canvas.get_renderer() if hasattr(fig.canvas, 'get_renderer')
                else fig._get_renderer())
    ax0 = axes[0]
    ticks = [tick for tick, value in zip(ax0.get_xticklabels(), ax0.get_xticks())
             if tick.get_visible() and tick.get_text()
             and min(ax0.get_xlim()) <= value <= max(ax0.get_xlim())]
    if not ticks:
        raise ValueError('Set visible x ticks before aligning labels.')
    box = ticks[0].get_window_extent(renderer)
    center = (box.y0 + box.y1) / 2
    for ax in axes:
        y = ax.transAxes.inverted().transform((0, center))[1]
        ax.xaxis.set_label_coords(x, y)
        ax.xaxis.label.set_verticalalignment('center')


def save(fig, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    extra = [artist for ax in fig.axes
             for artist in (*ax.texts, ax.xaxis.label, ax.yaxis.label)]
    extra.extend(ax.get_legend() for ax in fig.axes if ax.get_legend() is not None)
    extra.extend(fig.legends)
    for suffix in ('.pdf', '.png'):
        fig.savefig(stem.with_suffix(suffix), bbox_inches='tight',
                    pad_inches=.02, bbox_extra_artists=extra, dpi=200)
