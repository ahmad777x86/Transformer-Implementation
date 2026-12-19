import torch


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
    

if __name__ == "__main__":
    pass