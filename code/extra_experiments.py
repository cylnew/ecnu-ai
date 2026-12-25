"""Score extra Transformer experiments with the unchanged test references."""
from beam_search import main as run_beam
from evaluate import (BLEU, RougeScorer, data, device, json, model2layers, np,
                      out, score, select, torch, translate)
from manual_transformer import ManualTransformer


def main():
    run_beam()
    vocabs, splits = data()
    beam = json.loads((out/'beam-results.json').read_text('utf8'))
    rows = [json.loads(line) for line in (out/'translations.jsonl').read_text('utf8').splitlines()]
    refs = [row['en'].lower() for row in rows]
    results, predictions = {}, {}
    for kind, pre in [('manual-post',False), ('manual-pre',True)]:
        checkpoint, runs = select(kind)
        model = ManualTransformer(list(map(len,vocabs)),pre=pre).to(device)
        model.load_state_dict(torch.load(out/(checkpoint+'.pt'),map_location='cpu',weights_only=True))
        predictions[kind] = translate(model.eval(),splits['test'],list(vocabs[1]))
        results[kind] = runs[checkpoint]
        del model
    for width, row in beam['test'].items():
        key = 'beam-'+width
        predictions[key] = row['hyp']
        results[key] = dict(seconds=row['seconds'])
    backbone = 'microsoft/deberta-large-mnli'
    local = out.parent/'data'/'deberta'
    options = dict(model_type=backbone)
    if (local/'pytorch_model.bin').is_file():
        options = dict(model_type=str(local),num_layers=model2layers[backbone])
    _,_,f1 = score([x for hypotheses in predictions.values() for x in hypotheses],
                   refs*len(predictions),lang='en',**options)
    rouge = RougeScorer(['rougeL'])
    for (key,hyp), values in zip(predictions.items(),f1.split(len(refs))):
        results[key].update(
            bleu=[BLEU(max_ngram_order=n).corpus_score(hyp,[refs]).score for n in (1,2,4)],
            rougeL=float(np.mean([rouge.score(r,h)['rougeL'].fmeasure for r,h in zip(refs,hyp)])),
            bertF1=values.mean().item())
    for i,row in enumerate(rows):
        row.update({key:hyp[i] for key,hyp in predictions.items()})
    payload = dict(validation=beam['validation'], width=beam['width'], scores=results)
    (out/'extra-metrics.json').write_text(json.dumps(payload,indent=2),'utf8')
    (out/'extra-translations.jsonl').write_text(
        ''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),'utf8')
    print(json.dumps(payload,indent=2))


if __name__ == '__main__':
    main()
