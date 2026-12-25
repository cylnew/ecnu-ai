"""Transformer layers assembled from projections, SDPA, and feed-forward blocks."""
import math
from functools import partial
from train import D, data, train, torch, nn
from torch.nn import functional as F


class MultiHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.out = (nn.Linear(D,D) for _ in range(4))

    def forward(self, query, memory, mask):
        def heads(x):
            return x.unflatten(-1,(8,D//8)).transpose(1,2)
        x = F.scaled_dot_product_attention(
            heads(self.q(query)), heads(self.k(memory)), heads(self.v(memory)),
            attn_mask=mask, dropout_p=.2 if self.training else 0.)
        return self.out(x.transpose(1,2).flatten(2))


class Block(nn.Module):
    def __init__(self, decoder, pre):
        super().__init__()
        self.pre = pre
        self.attn = MultiHead()
        self.cross = MultiHead() if decoder else None
        self.ff = nn.Sequential(nn.Linear(D,384),nn.ReLU(),nn.Dropout(.2),nn.Linear(384,D))
        self.norm = nn.ModuleList(nn.LayerNorm(D) for _ in range(3 if decoder else 2))
        self.drop = nn.Dropout(.2)

    def residual(self, x, norm, op):
        if self.pre:
            return x + self.drop(op(norm(x)))
        return norm(x + self.drop(op(x)))

    def forward(self, x, mask, memory=None, memory_mask=None):
        x = self.residual(x,self.norm[0],lambda h:self.attn(h,h,mask))
        if self.cross is not None:
            x = self.residual(x,self.norm[1],lambda h:self.cross(h,memory,memory_mask))
        return self.residual(x,self.norm[-1],self.ff)


class ManualTransformer(nn.Module):
    kind = 'transformer'

    def __init__(self, sizes, pre=False):
        super().__init__()
        self.src, self.tgt = (nn.Embedding(n,D,padding_idx=0) for n in sizes)
        self.enc = nn.ModuleList(Block(False,pre) for _ in range(2))
        self.dec = nn.ModuleList(Block(True,pre) for _ in range(2))
        self.enc_norm, self.dec_norm = nn.LayerNorm(D), nn.LayerNorm(D)
        self.head = nn.Linear(D,sizes[1])
        self.drop = nn.Dropout(.2)
        pos = torch.arange(256)[:,None] * torch.exp(-math.log(10000)*torch.arange(0,D,2)/D)
        self.register_buffer('pe',torch.stack([pos.sin(),pos.cos()],-1).flatten(1))
        self.register_buffer('causal',torch.ones(256,256,dtype=torch.bool).tril())
        for stack in (self.enc,self.dec):
            for p in stack.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)

    def encode(self, x):
        mask = x.ne(0)[:,None,None,:]
        h = self.drop(self.src(x) + self.pe[:x.size(1)])
        for block in self.enc:
            h = block(h,mask)
        return self.enc_norm(h),mask

    def decode(self, y, state):
        memory, memory_mask = state
        n = y.size(1)
        mask = self.causal[:n,:n] & y.ne(0)[:,None,None,:]
        h = self.drop(self.tgt(y) + self.pe[:n])
        for block in self.dec:
            h = block(h,mask,memory,memory_mask)
        return self.head(self.dec_norm(h)),state

    def forward(self,x,y):
        return self.decode(y,self.encode(x))[0]


if __name__ == '__main__':
    vocabs, splits = data()
    for pre in (False,True):
        name = 'manual-pre' if pre else 'manual-post'
        train(name,.001,vocabs,splits,model_class=partial(ManualTransformer,pre=pre),
              record_grad=True)
