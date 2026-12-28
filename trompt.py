import torch
from torch.profiler import record_function

import baseline


class ReducedCell(baseline.TromptCell):
    def aggregate(self, mask, x_emb):
        pooled = torch.einsum("bpn,bnd->bpd", mask, x_emb)
        return self.expand(pooled)

    def expand(self, pooled):
        scale = 1 + self.dense_expand.weight
        return pooled * scale + self.dense_expand.bias[:, None]


class ReducedTrompt(baseline.Trompt):
    cell_cls = ReducedCell


class TromptCell(ReducedCell):
    def importance(self, prompt):
        with record_function("TromptCell/x_prompt"):
            w1, w2 = self.dense_imp.weight.chunk(2, dim=1)
            x_prompt = self.ln_prompt(self.emb_prompt) @ w1.T + prompt @ w2.T
            x_prompt = x_prompt + self.dense_imp.bias + self.emb_prompt

        with record_function("TromptCell/x_column"):
            columns = self.ln_col(self.emb_column)

        with record_function("TromptCell/mask"):
            return torch.softmax(x_prompt @ columns.T, dim=-1)

    def aggregate(self, mask, x_emb):
        pooled = torch.einsum("pn,bnd->bpd", mask, x_emb)
        return self.expand(pooled)


class Trompt(baseline.Trompt):
    cell_cls = TromptCell

    def forward(self, x):
        outputs = torch.stack([cell(x, self.prompt) for cell in self.tcells], dim=1)
        return self.tdown(outputs).squeeze(-1)
