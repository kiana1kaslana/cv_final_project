"""Publication figures derived exclusively from measured logs and audited labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from summarize_experiments import collect,VARIANTS
from plot_logs import plot

COLORS=['#263D56','#247F91','#B96D29','#7957A0']
CLASSES=['other','buildings','water','trees']

def save(fig,path):
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix',choices=['pilot','full'],default='pilot')
    p.add_argument('--runs',default='runs')
    p.add_argument('--output',default='docs/figures')
    p.add_argument('--audit',default='data/syntheworld/audit.json')
    a=p.parse_args(); root=Path(a.runs); out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    results=collect(root,a.prefix)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12 if a.prefix=='full' else 10,
                         'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,3.3),layout='constrained')
    for name,color in zip(VARIANTS,COLORS):
        run=root/f'{a.prefix}_{name}';plot(run)
        entries=[json.loads(l) for l in (run/'epochs.jsonl').read_text().splitlines()]
        for ax,key in zip(axes,['macro_dice','boundary_f1']):
            ax.plot([r['epoch'] for r in entries],[r['validation'][key]*100 for r in entries],
                    label=name,color=color,marker='o' if a.prefix=='pilot' else None)
            ax.set_xlabel('Epoch');ax.grid(alpha=.18)
    axes[0].set_ylabel('Validation macro Dice (%)'); axes[1].set_ylabel('Boundary F1 (%)')
    axes[0].legend(frameon=False);fig.suptitle('Pilot: 512 train / 128 validation, 256 px, 5 epochs' if a.prefix=='pilot' else 'Full-data validation learning curves')
    save(fig,out/f'{a.prefix}_learning')
    fig,ax=plt.subplots(figsize=(8.4,3.5),layout='constrained'); x=np.arange(4);width=.19
    for i,(r,color) in enumerate(zip(results,COLORS)):
        values=[r[f'{c}_dice']*100 for c in CLASSES]
        ax.bar(x+(i-1.5)*width,values,width,label=r['variant'],color=color)
    ax.set_xticks(x,CLASSES);ax.set_ylim(0,100);ax.set_ylabel('Class Dice (%)');ax.legend(ncol=4,loc='upper center',frameon=False)
    ax.set_title('Pilot validation: minority-class failure is hidden by accuracy' if a.prefix=='pilot' else 'Full-data classwise validation performance')
    save(fig,out/f'{a.prefix}_class_dice')
    audit=json.loads(Path(a.audit).read_text());fig,ax=plt.subplots(figsize=(7.6,3.2),layout='constrained')
    for i,(name,split) in enumerate(audit['splits'].items()):
        v=np.asarray(split['class_pixels']);percent=100*v/v.sum(); bars=ax.bar(x+(i-.5)*.34,percent,.34,label=name,color=COLORS[i])
        ax.bar_label(bars,fmt='%.2f%%',fontsize=9,padding=3)
    ax.set_xticks(x,CLASSES);ax.set_ylabel('Share of valid pixels (%)');ax.set_ylim(0,50)
    ax.legend(frameon=False);ax.set_title('Official full dataset: 24,080 train / 6,020 validation')
    save(fig,out/'class_distribution')

if __name__=='__main__':
    main()
