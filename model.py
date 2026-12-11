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

class TransformerBlock(nn.Module):
    def __init__(self, emb_dim, n_heads, device = 'cpu'):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(emb_dim)
        self.attention = CausalSelfAttention(emb_dim, n_heads, device)
        self.layernorm2 = nn.LayerNorm(emb_dim)
        self.MLP = nn.Sequential(
            nn.Linear(emb_dim, 4*emb_dim),
            nn.ReLU(),
            nn.Linear(4*emb_dim, emb_dim)
        )
    def forward(self, x):
        norm1_x = self.layernorm1(x)
        attn_x = self.attention(norm1_x)
        x = attn_x + x
        norm2_x = self.layernorm2(x)
        mlp_x = self.MLP(norm2_x)
        x = mlp_x + x
        return x


class miniGPT(nn.Module):
    def __init__(self, vocab_size, emb_dim = 768, block_size = 3, n_heads = 8, n_layers = 6, device='cpu'):
        super().__init__()

        self.token_embedding = nn.Embedding(vocab_size, emb_dim)
        self.positional_encoding = nn.Embedding(block_size, emb_dim)
        self.transformer_blocks = nn.ModuleList([TransformerBlock(emb_dim, n_heads, device) for _ in range(n_layers)])
        self.final_layernorm = nn.LayerNorm(emb_dim)
        self.classification_head = nn.Linear(emb_dim, vocab_size)

    def forward(self, x):
        x = self.token_embedding(x)
        x = x + self.positional_encoding(torch.arange(0, x.shape[-2], dtype = torch.long, device=x.device))
        for block in self.transformer_blocks:
            x = block(x)
        x = self.final_layernorm(x)
        return self.classification_head(x)

    def generate(self, x, max_tokens):
        for _ in range(max_tokens):
            logits = self.forward(x)
            logits = logits[:, -1, :]
            probabilities = torch.softmax(logits, dim=-1)
            target = torch.argmax(probabilities, dim=-1, keepdim=True)
            print(target)
            x = torch.cat((x, target), dim=-1)
        


x = torch.randint(0, 5, (2, 3))
gpt = miniGPT(5, block_size=20)
z = gpt(x)
print(f"Shape: {z.shape}")

gpt.generate(x, 5)