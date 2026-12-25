"""Multi30k German to English. Run from the project root."""
import math, re, json, random, time, csv
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

device = 'cuda' if torch.cuda.is_available() else 'cpu'
D = 256
out = Path('results')
out.mkdir(exist_ok=True)
torch.set_num_threads(4)

def tokens(s):
    return re.findall(r"\w+|[^\w\s]", s.lower())

def data():
    sets = {}
    for name, n in [('train',29000), ('val',1014), ('test',1000)]:
        rows = [json.loads(line) for line in Path(f'data/{name}.jsonl').read_text('utf8').splitlines()]
        assert len(rows) == n
        sets[name] = [(tokens(r['de']), tokens(r['en'])) for r in rows]
    vocabs = []
    for i in range(2):
        counts = Counter(t for row in sets['train'] for t in row[i])
        words = ['<pad>', '<bos>', '<eos>', '<unk>'] + [w for w,c in counts.items() if c >= 2]
        vocabs.append({w:j for j,w in enumerate(words)})
    def encode(row):
        return tuple(torch.tensor([1]+[v.get(w,3) for w in s]+[2]) for v,s in zip(vocabs,row))
    return vocabs, {k:[encode(r) for r in rows] for k,rows in sets.items()}

def batches(rows, train=False, size=128):
    rows = rows.copy()
    if train:
        random.shuffle(rows)
        rows.sort(key=lambda pair: len(pair[1])//3)
    chunks = [rows[i:i+size] for i in range(0,len(rows),size)]
    if train:
        random.shuffle(chunks)
    for group in chunks:
        yield tuple(pad_sequence(s,batch_first=True).to(device) for s in zip(*group))

class Seq(nn.Module):
    def __init__(self, kind, sizes):
        super().__init__()
        self.kind = kind
        self.src, self.tgt = [nn.Embedding(n,D,padding_idx=0) for n in sizes]
        self.head = nn.Linear(D,sizes[1])
        self.drop = nn.Dropout(.2)
        if kind == 'gru3':
            self.enc = nn.GRU(D,D,3,batch_first=True,dropout=.2)
            self.dec = nn.GRU(D,D,3,batch_first=True,dropout=.2)
        else:
            self.net = nn.Transformer(D,8,2,2,384,.2,batch_first=True)
            pos = torch.arange(256)[:,None] * torch.exp(-math.log(10000)*torch.arange(0,D,2)/D)
            self.register_buffer('pe',torch.stack([pos.sin(),pos.cos()],-1).flatten(1))
            self.register_buffer('mask',torch.ones(256,256,dtype=torch.bool).triu(1))

    def embed(self,x,table):
        return self.drop(table(x) + self.pe[:x.size(1)])

    def encode(self,x):
        if self.kind == 'gru3':
            # Reverse the padded sequence so the final state follows a real token.
            return self.enc(self.drop(self.src(x.flip(1))))[1]
        pad = x.eq(0)
        return self.net.encoder(self.embed(x,self.src),src_key_padding_mask=pad), pad

    def decode(self,y,state):
        if self.kind == 'gru3':
            h,state = self.dec(self.drop(self.tgt(y)),state)
            return self.head(self.drop(h)),state
        mem,pad = state
        n = y.size(1)
        h = self.net.decoder(self.embed(y,self.tgt),mem,tgt_mask=self.mask[:n,:n],
                             memory_key_padding_mask=pad,tgt_key_padding_mask=y.eq(0))
        return self.head(h),state

    def forward(self,x,y):
        return self.decode(y,self.encode(x))[0]

def train(kind,lr,vocabs,sets,epochs=15,model_class=None,record_grad=False):
    torch.manual_seed(42)
    random.seed(42)
    sizes = [len(v) for v in vocabs]
    model = (Seq(kind,sizes) if model_class is None else model_class(sizes)).to(device)
    opt = torch.optim.AdamW(model.parameters(),lr=lr,fused=device=='cuda')
    loss = nn.CrossEntropyLoss(ignore_index=0,reduction='sum')
    name = f'{kind}-{lr}'
    params = sum(p.numel() for p in model.parameters())
    print(name,params,flush=True)
    best, stale = math.inf,0
    step = 0
    with (out/f'{name}.csv').open('w',newline='') as file:
        log = csv.writer(file)
        log.writerow(['epoch','params','train_ce','val_ce','train_seconds','val_seconds'] + (['mean_grad_norm', 'clipped_fraction'] if record_grad else []))
        for epoch in range(1,epochs+1):
            record = [epoch,params]
            times = []
            grad_stats = torch.zeros(2,device=device)
            grad_batches = 0
            for training in (True,False):
                model.train(training)
                start = time.perf_counter()
                total = torch.zeros(2,device=device)
                for x,y in batches(sets['train' if training else 'val'],training):
                    target = y[:,1:].reshape(-1)
                    count = target.ne(0).sum()
                    with torch.set_grad_enabled(training),torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                        logits = model(x,y[:,:-1])
                        ce = loss(logits.flatten(0,1),target)
                    if training:
                        step += 1
                        opt.param_groups[0]['lr'] = lr * min(step/300,(300/step)**.5)
                        opt.zero_grad(set_to_none=True)
                        (ce/count).backward()
                        norm = nn.utils.clip_grad_norm_(model.parameters(),1.)
                        if record_grad:
                            grad_stats[0] += norm
                            grad_stats[1] += norm > 1
                            grad_batches += 1
                        opt.step()
                    total[0] += ce.detach()
                    total[1] += count
                record.append((total[0]/total[1]).item())
                times.append(time.perf_counter()-start)
            log.writerow(record + times + ((grad_stats / grad_batches).tolist() if record_grad else []))
            file.flush()
            print(name,epoch,*[round(n,4) for n in record[2:]+times],flush=True)
            if record[3] < best:
                best,stale = record[3],0
                torch.save(model.state_dict(),out/f'{name}.pt')
            else:
                stale += 1
                if stale >= 3:
                    break

if __name__ == '__main__':
    v,s = data()
    print([len(a) for a in v],flush=True)
    for k,r in [('gru3',.003),('transformer',.001),('gru3',.002),('transformer',.0007)]:
        train(k,r,v,s)



