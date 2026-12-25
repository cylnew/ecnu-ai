import json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path('results')
scores = json.loads((out/'metrics.json').read_text())
fig,axes = plt.subplots(1,2,figsize=(9,3.2),sharey=True,layout='constrained')
for ax,(kind,s) in zip(axes,scores.items()):
    for name in sorted(s['runs']):
        color = '#146298' if name == s['best'] else '#bd5929'
        with (out/(name+'.csv')).open() as f:
            rows = list(csv.DictReader(f))
        epochs = [int(r['epoch']) for r in rows]
        for field,style in [('train','--'),('val','-')]:
            ax.plot(epochs,[float(r[field+'_ce']) for r in rows],style,color=color,
                    label=name.split('-')[1]+' '+field)
    best = s['runs'][s['best']]
    ax.scatter(best['epoch'],best['ce'],s=44,color='#146298',zorder=5)
    ax.set(title='GRU' if kind=='gru3' else 'Transformer',xlabel='Epoch',xticks=[1,4,7,10,13,15])
    ax.grid(alpha=.2)
    ax.legend(fontsize=9,frameon=False)
axes[0].set_ylabel('Cross-entropy (nats/token)')
fig.savefig(out/'curves.png',dpi=225)
