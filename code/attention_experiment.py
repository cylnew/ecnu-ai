"""Train or evaluate the attention variant and plot two fixed test examples."""
import argparse
from attention import AttentionGRU
from train import train, tokens
from evaluate import (BLEU, RougeScorer, batches, data, detok, device, json,
                      model2layers, np, out, score, select, torch, translate)


@torch.inference_mode()
def plot_examples(model, rows, raw, words, predictions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    source, _ = next(batches(rows))
    state = model.encode(source)
    previous = source.new_full((len(source), 1), 1)
    histories = [([], []), ([], [])]
    finished = [False, False]
    for _ in range(50):
        logits, state, attention = model.decode_with_attention(previous, state)
        logits[..., :2] = -torch.inf
        previous = logits.argmax(-1)
        for index, (labels, weights) in enumerate(histories):
            if finished[index]:
                continue
            token = previous[index].item()
            if token == 2:
                finished[index] = True
                continue
            labels.append(words[token])
            weights.append(attention[index, 0, :len(rows[index][0])].cpu().numpy())
        if all(finished):
            break
    for index, (labels, weights) in enumerate(histories):
        assert detok(labels) == predictions[index]
        if not weights:
            continue
        columns = ['<bos>', *tokens(raw[index]['de']), '<eos>']
        matrix = np.stack(weights)
        assert matrix.shape == (len(labels), len(columns))
        np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-5)
        np.save(out / f'attention-example-{index + 1}.npy', matrix)
        fig, ax = plt.subplots(figsize=(max(7, len(columns)*.55), max(3, len(labels)*.28+1.8)),
                               layout='constrained')
        heatmap = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(columns)), columns, rotation=55, ha='right')
        ax.set_yticks(range(len(labels)), labels)
        ax.set(xlabel='German source token', ylabel='Generated English token',
               title=f'Bahdanau attention | Multi30k test example {index + 1}')
        fig.colorbar(heatmap, ax=ax, label='Attention weight')
        fig.savefig(out / f'attention-example-{index + 1}.png', dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', help='Train before evaluating')
    args = parser.parse_args()
    vocabs, splits = data()
    if args.train:
        train('attention', .003, vocabs, splits, model_class=AttentionGRU)
    name, runs = select('attention')
    model = AttentionGRU(list(map(len, vocabs)))
    model.load_state_dict(torch.load(out / (name + '.pt'), map_location='cpu', weights_only=True))
    model.to(device).eval()
    words = list(vocabs[1])
    rows = [json.loads(line) for line in (out/'translations.jsonl').read_text('utf8').splitlines()]
    refs = [r['en'].lower() for r in rows]
    predictions = translate(model, splits['test'], words)
    assert len(predictions) == len(rows) == 1000
    plot_examples(model, splits['test'], rows, words, predictions)
    del model
    rouge = RougeScorer(['rougeL'])
    for row, reference, prediction in zip(rows, refs, predictions):
        row['attention'] = prediction
        row['attention_rouge'] = rouge.score(reference, prediction)['rougeL'].fmeasure
    backbone = 'microsoft/deberta-large-mnli'
    local = 'data/deberta'
    options = {'model_type': backbone}
    if (out.parent / local / 'pytorch_model.bin').is_file():
        options = {'model_type': local, 'num_layers': model2layers[backbone]}
    _, _, f1 = score(predictions, refs, lang='en', **options)
    result = dict(best=name, runs=runs,
                  rougeL=float(np.mean([row['attention_rouge'] for row in rows])),
                  bleu=[BLEU(max_ngram_order=n).corpus_score(predictions, [refs]).score
                        for n in (1, 2, 4)], bertF1=f1.mean().item())
    (out/'attention-metrics.json').write_text(json.dumps(result, indent=2), 'utf8')
    (out/'attention-translations.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows), 'utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

