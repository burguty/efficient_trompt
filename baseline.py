"""Deep Learning II starter model, adapted from https://arxiv.org/abs/2305.18446."""

import torch
from torch.profiler import record_function
import torch.nn as nn
import torch.nn.functional as F


class TromptCell(nn.Module):
    def __init__(self, n_columns, n_prompts, d_model):
        super().__init__()
        # Embeddings (Figure 3.2)
        self.feature_emb_weight = nn.Parameter(torch.empty(n_columns, d_model))
        self.feature_emb_bias = nn.Parameter(torch.empty(n_columns, d_model))
        self.ln_emb = nn.LayerNorm(d_model)

        # Importance Getter (Figure 3.1)
        self.ln_col = nn.LayerNorm(d_model)
        self.ln_prompt = nn.LayerNorm(d_model)
        self.dense_imp = nn.Linear(2 * d_model, d_model)

        self.emb_column = nn.Parameter(torch.empty(n_columns, d_model))
        self.emb_prompt = nn.Parameter(torch.empty(n_prompts, d_model))

        # Modified expansion block (Figure 3.3)
        # Without non-linearities! This is important to make significant speed-ups possible.
        self.dense_expand = nn.Linear(1, n_prompts)

        self.reset_parameters()

    def reset_parameters(self):
        d_rsqrt = self.feature_emb_weight.shape[1] ** -0.5
        nn.init.uniform_(self.feature_emb_weight, -d_rsqrt, d_rsqrt)
        nn.init.uniform_(self.feature_emb_bias, -d_rsqrt, d_rsqrt)
        nn.init.normal_(self.emb_column, std=0.01)
        nn.init.normal_(self.emb_prompt, std=0.01)

    def importance(self, prompt):
        with record_function("TromptCell/x_prompt"):
            repeated = self.emb_prompt.unsqueeze(0).repeat(prompt.size(0), 1, 1)
            inputs = torch.cat([self.ln_prompt(repeated), prompt], dim=-1)
            x_prompt = self.dense_imp(inputs) + repeated

        with record_function("TromptCell/x_column"):
            x_column = self.ln_col(self.emb_column.unsqueeze(0).repeat(prompt.size(0), 1, 1))

        with record_function("TromptCell/mask"):
            return torch.softmax(x_prompt @ x_column.transpose(1, 2), dim=-1)

    def forward(self, x, prompt):
        with record_function("TromptCell/x_emb"):
            x_emb = x.unsqueeze(-1) * self.feature_emb_weight + self.feature_emb_bias.unsqueeze(0)
            x_emb = self.ln_emb(F.relu(x_emb))

        mask = self.importance(prompt)

        with record_function("TromptCell/out"):
            return self.aggregate(mask, x_emb)

    def aggregate(self, mask, x_emb):
        x_emb = x_emb.unsqueeze(1) + self.dense_expand(x_emb.unsqueeze(-1)).permute(0, 3, 1, 2)
        return (mask.unsqueeze(-1) * x_emb).sum(dim=2)


class TromptDownstream(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.dense0 = nn.Linear(d_model, 1)
        self.dense1 = nn.Linear(d_model, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.dense_out = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.dense0(x).squeeze(-1), dim=-1)
        pooled = (weights.unsqueeze(-1) * x).sum(dim=-2)
        return self.dense_out(self.ln(F.relu(self.dense1(pooled))))


class Trompt(nn.Module):
    cell_cls = TromptCell

    def __init__(self, n_columns, n_prompts, d_model, n_cycles):
        super().__init__()
        self.tcells = nn.ModuleList([self.cell_cls(n_columns, n_prompts, d_model) for _ in range(n_cycles)])
        self.tdown = TromptDownstream(d_model)
        self.prompt = nn.Parameter(torch.empty(n_prompts, d_model))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.prompt, std=0.01)

    def forward(self, x):
        x_prompt = self.prompt.unsqueeze(0).repeat(x.shape[0], 1, 1)
        outputs = []
        for cell in self.tcells:
            outputs.append(self.tdown(cell(x, x_prompt)))

        return torch.stack(outputs, dim=1).squeeze(-1)
