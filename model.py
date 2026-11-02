import torch
import math

class CasualMaskedAttention(torch.nn.Module):
    def __init__(self, dims=768):
        super().__init__()
        self.Q = torch.nn.Parameter(torch.randn((dims,dims), dtype=torch.float32))
        self.K = torch.nn.Parameter(torch.randn((dims,dims), dtype=torch.float32))
        self.V = torch.nn.Parameter(torch.randn((dims,dims), dtype=torch.float32))

    def forward(self, x : torch.Tensor):
        x_q = x @ self.Q
        x_k = x @ self.K
        x_v = x @ self.V
        x = x_q @ x_k.transpose(-2,-1)
        x = x.masked_fill(torch.triu(torch.ones(x.size()), diagonal=1).bool(), -torch.inf)
        x = x/math.sqrt(x_k.size(-1))
        x = torch.softmax(x, dim=-1)
        x = x @ x_v

        return x

attention = CasualMaskedAttention()

x = torch.randn(3,768)
y = attention(x)
print(f"x: {x}")
print(f"attention output: {y}")