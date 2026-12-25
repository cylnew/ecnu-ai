"""Evaluate the validation-selected checkpoints, with no reference input to decoding."""
import os
from train import Seq, batches, data, device, torch, out, Path, json, csv, np
os.environ.setdefault("HF_HOME", str(Path("data/hf").resolve()))
from sacrebleu.metrics import BLEU
from rouge_score.rouge_scorer import RougeScorer
from bert_score import score
from bert_score.utils import model2layers
from nltk.tokenize.treebank import TreebankWordDetokenizer

detok = TreebankWordDetokenizer().detokenize

def select(kind):
    runs = {}
    for path in sorted(out.glob(kind+'-*.csv')):
        with path.open() as f:
            rows = list(csv.DictReader(f))
        best = min(rows,key=lambda r:float(r['val_ce']))
        runs[path.stem] = dict(epoch=int(best['epoch']),ce=float(best['val_ce']),
                               seconds=sum(float(r['train_seconds']) for r in rows),
                               params=int(best['params']))
    return min(runs,key=lambda n:runs[n]['ce']),runs

@torch.inference_mode()
def translate(model,rows,words):
    hypotheses = []
    for x,_ in batches(rows):
        state = model.encode(x)
        y = x.new_ones((len(x),1))
        done = y[:,0].eq(2)
        for _ in range(50):
            logits,state = model.decode(y if model.kind=='transformer' else y[:,-1:],state)
            logits[:,-1,:2] = -torch.inf
            pred = logits[:,-1].argmax(-1)
            y = torch.cat([y,pred[:,None]],1)
            done |= pred.eq(2)
            if done.all():
                break
        for ids in y[:,1:].tolist():
            if 2 in ids:
                ids = ids[:ids.index(2)]
            hypotheses.append(detok([words[i] for i in ids]))
    return hypotheses

def main():
    v,s = data()
    raw = [json.loads(line) for line in Path('data/test.jsonl').read_text('utf8').splitlines()]
    refs = [row['en'].lower() for row in raw]
    result = {}
    rouge = RougeScorer(['rougeL'])
    candidates = []
    for kind in ['gru3','transformer']:
        name,runs = select(kind)
        model = Seq(kind,list(map(len,v)))
        model.load_state_dict(torch.load(out/(name+'.pt'),map_location='cpu',weights_only=True))
        hyp = translate(model.to(device).eval(),s['test'],list(v[1]))
        del model
        candidates.extend(hyp)
        rl = [rouge.score(r,h)['rougeL'].fmeasure for r,h in zip(refs,hyp)]
        for row,h,f in zip(raw,hyp,rl):
            row[kind] = h
            row[kind+'_rouge'] = f
        result[kind] = dict(best=name,runs=runs,rougeL=float(np.mean(rl)),
            bleu=[BLEU(max_ngram_order=n).corpus_score(hyp,[refs]).score for n in [1,2,4]])
        print(kind,result[kind],flush=True)
    (out/'translations.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in raw),'utf8')
    backbone = 'microsoft/deberta-large-mnli'
    local = Path('data/deberta')
    options = dict(model_type=backbone)
    if (local/'pytorch_model.bin').is_file():
        # A local path is not a key in BERTScore's default-layer dictionary.
        options = dict(model_type=str(local),num_layers=model2layers[backbone])
    _,_,f1 = score(candidates,refs*2,lang='en',**options)
    for kind,values in zip(result,f1.chunk(2)):
        result[kind]['bertF1'] = values.mean().item()
    (out/'metrics.json').write_text(json.dumps(result,indent=2),'utf8')
    print(result)

if __name__ == '__main__':
    main()
