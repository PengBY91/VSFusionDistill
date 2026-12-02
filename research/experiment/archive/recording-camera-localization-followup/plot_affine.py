"""Plot matched actual-raw AP trajectories for the two continuation seeds."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


FONT = 'C:/Windows/Fonts/msyh.ttc'


def load(path):
    return json.loads(path.read_bytes())


def main(root, out):
    first = load(root / 'summary.json')
    repeats = load(root / 'seed1-summary.json')
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=FONT).get_name(), 'axes.unicode_minus': False})
    bg, ink, subtle = '#fbfaf6', '#26322f', '#d9dfd6'
    colors = {'control': '#756b64', 'affine': '#127b70'}
    keys = [None, '100lbs_aircraft_bomb', 'mortar_shell', 'incindiary_grenade']
    names = ['整体 mAP', '航空炸弹 AP', '迫击炮 AP', '燃烧弹 AP']
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), facecolor=bg)
    fig.subplots_adjust(left=.095, right=.965, top=.81, bottom=.13, wspace=.26, hspace=.43)
    fig.text(.095, .944, '轻量几何增广在固定 Val1045 的逐类结果', fontsize=18, color=ink)
    fig.text(.095, .897, '同一第 50 轮权重起训 · actual raw · AP@[.50:.95]', fontsize=10.5, color=ink)
    for ax, category, title in zip(axes.flat, keys, names):
        ax.set_facecolor(bg)
        ax.set_title(title, loc='left', fontsize=12, color=ink, pad=8)
        ax.set_ylim(.74, .97)
        ax.set_yticks([.75, .80, .85, .90, .95])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks([0, 484, 968, 1452, 1936])
        ax.tick_params(colors=ink, labelsize=9, length=0)
        ax.grid(axis='y', color=subtle, linewidth=.8)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color(subtle)
        ax.axhline(.9,color='#a98238',linestyle=(0,(2,3)),linewidth=1.1,zorder=1)
        def metric(row):
            return (row['per_class'][category] if category else row['pooled'])['mAP']
        for ex, ls, width, opacity in ((first, '--', 1.4, .6),(repeats, '-', 2.1, 1.)):
            for arm, color in colors.items():
                vals = ex['arms'][arm]['epochs']
                x = [0] + [int(k) * 484 for k in vals]
                y = [metric(first['initialization'])] + [metric(v) for v in vals.values()]
                ax.plot(x,y,ls=ls,lw=width,color=color,marker='o',ms=4,alpha=opacity)
    fig.text(.51,.073,'相同的优化器步数',ha='center',color=ink,fontsize=10)
    legend = [Line2D([0],[0],color=colors['control'],label='原配方'),
              Line2D([0],[0],color=colors['affine'],label='轻量几何增广'),
              Line2D([0],[0],color=ink,linestyle='--',label='seed 0'),
              Line2D([0],[0],color=ink,label='seed 1'),
              Line2D([0],[0],color='#a98238',linestyle=':',label='90% 目标')]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.52,.014),ncol=5,frameon=False,fontsize=9)
    assert not out.exists()
    fig.savefig(out,dpi=180,facecolor=bg)
    plt.close(fig)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
