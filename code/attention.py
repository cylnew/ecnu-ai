"""Three-layer GRU with additive (Bahdanau) attention over encoder states."""
from train import Seq, D, nn, torch


class AttentionGRU(Seq):
    def __init__(self, sizes):
        super().__init__('gru3', sizes)
        width = 64
        self.key = nn.Linear(D, width, bias=False)
        self.query = nn.Linear(D, width)
        self.energy = nn.Linear(width, 1, bias=False)
        self.combine = nn.Linear(2 * D, D)

    def encode(self, x):
        # Keep the baseline's reversed input and restore source order for attention.
        memory, hidden = self.enc(self.drop(self.src(x.flip(1))))
        memory = memory.flip(1)
        return hidden, memory, self.key(memory), x.eq(0)

    def decode_with_attention(self, y, state):
        hidden, memory, keys, padding = state
        decoder, hidden = self.dec(self.drop(self.tgt(y)), hidden)
        # Compute additive attention in target blocks to bound the temporary size.
        queries = self.query(decoder)
        contexts = []
        weights = []
        for block in queries.split(8, dim=1):
            energy = self.energy(torch.tanh(block.unsqueeze(2) + keys.unsqueeze(1))).squeeze(-1)
            weight = energy.masked_fill(padding.unsqueeze(1), -torch.inf).softmax(dim=-1)
            contexts.append(torch.bmm(weight, memory))
            weights.append(weight)
        combined = torch.cat((decoder, torch.cat(contexts, dim=1)), dim=-1)
        logits = self.head(self.drop(torch.tanh(self.combine(combined))))
        return logits, (hidden, memory, keys, padding), torch.cat(weights, dim=1)

    def decode(self, y, state):
        logits, state, _ = self.decode_with_attention(y, state)
        return logits, state
