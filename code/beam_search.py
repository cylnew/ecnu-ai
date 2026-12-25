"""Tune Transformer beam width on validation BLEU-4."""
from evaluate import BLEU, Seq, batches, data, detok, device, json, out, select, torch


@torch.inference_mode()
def beam_search(model, rows, words, width, alpha=.6):
    translations = []
    for x, _ in batches(rows, size=32):
        memory, padding = model.encode(x)
        batch = len(x)
        state = (memory.repeat_interleave(width,0), padding.repeat_interleave(width,0))
        sequences = x.new_full((batch,width,1),1)
        scores = memory.new_full((batch,width),-torch.inf)
        scores[:,0] = 0.
        lengths = x.new_zeros(batch,width)
        finished = lengths.bool()
        for _ in range(50):
            logits,_ = model.decode(sequences.flatten(0,1),state)
            logits = logits[:,-1].reshape(batch,width,-1)
            logits[...,:2] = -torch.inf
            logprobs = logits.log_softmax(-1)
            logprobs = logprobs.masked_fill(finished[...,None],-torch.inf)
            logprobs[...,2] = torch.where(finished,0.,logprobs[...,2])
            new_lengths = lengths + (~finished)
            raw = scores[...,None] + logprobs
            penalty = ((5 + new_lengths.clamp_min(1))/6)**alpha
            ranks = (raw / penalty[...,None]).flatten(1)
            _, best = ranks.topk(width,dim=-1)
            n_vocab = logits.size(-1)
            parent, word = best // n_vocab, best % n_vocab
            scores = raw.flatten(1).gather(1,best)
            lengths = new_lengths.gather(1,parent)
            finished = finished.gather(1,parent) | word.eq(2)
            history = sequences.gather(1,parent[...,None].expand(-1,-1,sequences.size(-1)))
            sequences = torch.cat((history,word[...,None]),dim=-1)
            if finished.all():
                break
        for ids in sequences[:,0,1:].tolist():
            if 2 in ids:
                ids = ids[:ids.index(2)]
            translations.append(detok([words[i] for i in ids]))
    return translations


def main():
    from time import perf_counter
    vocabs, splits = data()
    name, _ = select('transformer')
    model = Seq('transformer',list(map(len,vocabs)))
    model.load_state_dict(torch.load(out/(name+'.pt'),map_location='cpu',weights_only=True))
    model.to(device).eval()
    words = list(vocabs[1])
    refs = {}
    for split in ('val','test'):
        refs[split] = [json.loads(line)['en'].lower() for line in
                       (out.parent/'data'/f'{split}.jsonl').read_text('utf8').splitlines()]
    metric = BLEU()
    validation = {}
    for width in (1,2,4):
        hyp = beam_search(model,splits['val'],words,width)
        validation[width] = metric.corpus_score(hyp,[refs['val']]).score
    best = max(validation,key=validation.get)
    result = dict(validation=validation, width=best, alpha=.6, test={})
    for width in sorted({1,best}):
        start = perf_counter()
        hyp = beam_search(model,splits['test'],words,width)
        result['test'][width] = dict(seconds=perf_counter()-start,hyp=hyp)
    (out/'beam-results.json').write_text(json.dumps(result,indent=2),'utf8')
    print(validation,best,flush=True)


if __name__ == '__main__':
    main()
