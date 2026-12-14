import torch


def generate(model, dataset, x : str, max_tokens : int, device : str):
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

if __name__ == "__main__":
    pass