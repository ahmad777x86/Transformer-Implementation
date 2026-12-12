import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import miniGPT
from tokenization import ShakespeareData

# Config
MAX_ITER = 5000
BATCH_SIZE = 64
BLOCK_SIZE = 20
DEVICE = 'cuda'

# Initializations
dataset = ShakespeareData()
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
model = miniGPT(dataset.getVocabSize(), block_size=BLOCK_SIZE, device=DEVICE)
criterion = nn.CrossEntropyLoss()
optim = torch.optim.Adam(params=model.parameters(), lr=1e-4)

print(f"Vocab Size: {dataset.getVocabSize()}")

X = iter(dataloader)
features, targets = next(X)
features = features.to(DEVICE)
targets = targets.to(DEVICE)

# Training
for iteration in range(MAX_ITER):
    optim.zero_grad()

    logits = model(features)
    logits = logits.reshape(-1, dataset.getVocabSize())
    targets = targets.reshape(-1)

    loss = criterion(logits, targets)

    loss.backward()

    optim.step()

    features, targets = next(X)
    features = features.to(DEVICE)
    targets = targets.to(DEVICE)

    if iteration % 100 == 0:
        print(f"Iteration: {iteration} | Loss: {loss.item():.2f}")

# Test Generation
def generate(x : str, max_tokens):
    for i in x:
        print(i, end='')
    X = []
    for ch in x:
        X.append(dataset.stoi[ch]) 
    X = torch.tensor(X, device=DEVICE)
    X = X.reshape(1, -1)

    for _ in range(max_tokens):
        logits = model(X)
        logits = logits[:, -1, :]
        probabilities = torch.softmax(logits, dim=-1)
        target = torch.argmax(probabilities, dim=-1, keepdim=True)
        print(dataset.itos[target.item()], end='')
        X = torch.cat((X, target), dim=-1)

prompt = "I like"

generate(prompt, 10)
