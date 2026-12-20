import torch
import matplotlib.pyplot as plt

from model import miniGPT
from tokenization import ShakespeareData
from utils import generateGreedyDecoding, generateTopK

import configparser

config = configparser.ConfigParser()
config.read("config.cfg")

BLOCK_SIZE = config["model"].getint("BLOCK_SIZE")
DEVICE = config["model"]["DEVICE"]
dataset = ShakespeareData()

model = miniGPT(vocab_size=dataset.getVocabSize(), block_size=BLOCK_SIZE, device=DEVICE)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total model parameters: {total_params:,}")

model.load_state_dict(torch.load('model.pth'))

embeddings = model.token_embedding.weight.detach().cpu()
tokens = ['!', '$', ',', '.', 'a', 'e', 'i', 'o', 'u']

for label in tokens: 
    plt.scatter(embeddings[dataset.stoi[label], 0], embeddings[dataset.stoi[label], 1], label = label)
plt.legend()
plt.show()

prompt = "I"

# Choose max tokens according to max_block_size in general
# Unless max_block_size is not equal to context window of training dataset, which is the case here

print("Greedy Decoding: ")
generateGreedyDecoding(model, dataset, prompt, 32, DEVICE)

print("\nTopK sampling: ")
generateTopK(model, dataset, prompt, 3, 0.5, 32, DEVICE)
