import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

def generateGreedyDecoding(model, dataset, x : str, max_tokens : int, device : str):
    for i in x:
        print(i, end='')
    X = []
    for ch in x:
        X.append(dataset.stoi[ch]) 
    X = torch.tensor(X, device=device)
    X = X.reshape(1, -1)

    for _ in range(max_tokens):
        with torch.no_grad():
            logits = model(X)
            logits = logits[:, -1, :]
            probabilities = torch.softmax(logits, dim=-1)
            target = torch.argmax(probabilities, dim=-1, keepdim=True)
            print(dataset.itos[target.item()], end='')
            X = torch.cat((X, target), dim=-1)

def generateTopK(model, dataset, x : str, k : int , temperature : float, max_tokens : int, device : str):
    for i in x:
        print(i, end='')
    X = []
    for ch in x:
        X.append(dataset.stoi[ch]) 
    X = torch.tensor(X, device=device)
    X = X.reshape(1, -1)

    for _ in range(max_tokens):
        with torch.no_grad():
            logits = model(X)
            logits = logits[:, -1, :]
            top_k_values, top_k_indices = torch.topk(logits, k, dim=-1)
            if (temperature != 0.0):
                top_k_values = top_k_values / temperature
            top_k_values = torch.softmax(top_k_values, dim=-1)
            idx_in_k = torch.multinomial(top_k_values, num_samples=1)
            target = torch.gather(top_k_indices, dim=-1, index=idx_in_k)

            print(dataset.itos[target.item()], end='')
            X = torch.cat((X, target), dim=-1)

def embeddingsCosineSimilarity(embeddings, dataset, lower = 15, upper = 33):
    embeddings = F.normalize(embeddings, p=2, dim = -1)
    
    embeddings = embeddings[lower:upper]

    cos_sim = embeddings @ embeddings.T

    mask = torch.eye(embeddings.shape[0], dtype=torch.bool)
    cos_sim = torch.masked_fill(cos_sim, mask, value=-torch.inf)

    plt.rcParams.update({
    "xtick.labelsize": 7,   
    "ytick.labelsize": 7,   
    })

    fig, ax = plt.subplots()

    ax.imshow(cos_sim.numpy(), extent=[lower, upper, upper, lower])
    labels = [i.replace("\n", "\\n").replace(" ", "Space").replace(",", "Comma").replace(".", "Dot").replace("-", "Hyphen").replace("\'", "Quote")
                for i in dataset.vocab[lower:upper]]
    ax.set_xticks(torch.arange(lower, upper).numpy() + 0.5, labels)
    ax.xaxis.tick_top()
    ax.set_yticks(torch.arange(lower, upper).numpy() + 0.5, labels)

    plt.show()

if __name__ == "__main__":
    pass