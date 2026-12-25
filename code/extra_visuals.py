"""Plot recorded gradients and trace greedy generation on the first test example."""
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate import Seq, data, detok, device, out, select, torch


def plot_gradients():
    fig, axes = plt.subplots(1,2,figsize=(9,3.3),layout='constrained')
    for name, file in [('GRU','gru-grad-0.003'),('Post-LN','manual-post-0.001'),
                       ('Pre-LN','manual-pre-0.001')]:
        with (out/(file+'.csv')).open() as stream:
            rows = list(csv.DictReader(stream))
        epochs = [int(row['epoch']) for row in rows]
        axes[0].plot(epochs,[float(row['mean_grad_norm']) for row in rows],label=name)
        axes[1].plot(epochs,[100*float(row['clipped_fraction']) for row in rows],label=name)
    for ax, title in zip(axes,('Mean gradient norm before clipping','Steps clipped at norm 1 (%)')):
        ax.set(title=title,xlabel='Epoch')
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(out/'gradients.png',dpi=200)
    plt.close(fig)


@torch.inference_mode()
def trace():
    vocabs, splits = data()
    en = list(vocabs[1])
    name, _ = select('transformer')
    model = Seq('transformer',list(map(len,vocabs))).to(device).eval()
    model.load_state_dict(torch.load(out/(name+'.pt'),map_location='cpu',weights_only=True))
    source = splits['test'][0][0].unsqueeze(0).to(device)
    state = model.encode(source)
    prefix = source.new_ones((1,1))
    steps = []
    for _ in range(50):
        logits,_ = model.decode(prefix,state)
        logits = logits[0,-1]
        logits[:2] = -torch.inf
        probs, ids = logits.softmax(-1).topk(3)
        token = ids[0].item()
        steps.append(dict(prefix=detok([en[i] for i in prefix[0,1:].tolist()]),
                          candidates=[dict(token=en[i],p=p) for i,p in zip(ids.tolist(),probs.tolist())]))
        prefix = torch.cat((prefix,ids[:1].view(1,1)),dim=1)
        if token==2:
            break
    (out/'generation-trace.json').write_text(json.dumps(steps,indent=2,ensure_ascii=False),'utf8')


    return steps


def plot_generation(steps):
    action = next((i for i, step in enumerate(steps)
                   if step['candidates'][0]['token'] == 'welding'), len(steps)//2)
    indices = sorted({0, 1, action, len(steps)-1})
    fig, axes = plt.subplots(2, 2, figsize=(10, 5), layout='constrained')
    for ax, i in zip(axes.flat, indices):
        step = steps[i]
        candidates = step['candidates']
        ax.barh([x['token'] for x in candidates], [x['p'] for x in candidates],
                color=['#146298', '#a0b5c5', '#a0b5c5'])
        ax.invert_yaxis()
        ax.set(xlim=(0, 1), xlabel='Next-token probability',
               title=f"Step {i+1}: {step['prefix'] or '<bos>'}")
    for ax in list(axes.flat)[len(indices):]:
        ax.set_visible(False)
    fig.savefig(out/'generation-trace.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    plot_gradients()
    plot_generation(trace())

