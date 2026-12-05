import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tokenization import ShakespeareData
import math


class CausalSelfAttention(nn.Module):
    def __init__(self, emb_dim, n_heads, device = 'cpu'):
        super().__init__()
        self.D = emb_dim
        self.N = n_heads
        self.device = device
        self.head_dim = emb_dim // n_heads

        self.W_q = torch.nn.Linear(self.D,self.D, device=self.device)
        self.W_k = torch.nn.Linear(self.D, self.D, device=self.device)
        self.W_v = torch.nn.Linear(self.D, self.D, device=self.device)

        self.output_proj = torch.nn.Linear(self.D, self.D, device=self.device)

    def forward(self, x):
        B = x.shape[0]
        S = x.shape[1]

        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        Q = Q.view(B, S, self.N, self.head_dim).transpose(1,2).contiguous()
        K = K.view(B, S, self.N, self.head_dim).transpose(1,2).contiguous()
        V = V.view(B, S, self.N, self.head_dim).transpose(1,2).contiguous()
        attn = Q @ K.transpose(-1,-2)
        attn = attn / (K.size(-1))**0.5
        mask = torch.triu(torch.ones(S,S, device=self.device), diagonal=1).bool()
        attn = torch.masked_fill(attn, mask, value=-torch.inf)
        attn = torch.softmax(attn, dim=-1)
        attn = attn @ V
        attn = attn.transpose(1,2).reshape(B, S, -1)
        output = self.output_proj(attn)
        return output


class GPT2(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, vocab_size)

    def forward(self, x):
        return self.token_embedding(x)

    def generate(self, x):
        pass

attention = CausalSelfAttention(128, 8)
x = torch.randn(1, 3, 128)
y = attention(x)
print(f"Shape: {y.shape}")