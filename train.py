import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import miniGPT
from tokenization import ShakespeareData
from utils import generateGreedyDecoding

import configparser


config = configparser.ConfigParser()
config.read("config.cfg")

# Config
MAX_ITER = config["training"].getint("MAX_ITER")
BATCH_SIZE = config["training"].getint("BATCH_SIZE")
BLOCK_SIZE = config["model"].getint("BLOCK_SIZE")
DEVICE = config["model"]["DEVICE"]

# Initializations
dataset = ShakespeareData(context_window_size=BLOCK_SIZE//2)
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

prompt = "I'm hungry what do I make "

generateGreedyDecoding(model, dataset, prompt, 15, DEVICE)

torch.save(model.state_dict(), 'model.pth')
