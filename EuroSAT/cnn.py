from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from data import load_eurosat, make_split

RESULTS = Path("results")
DEVICE = "cuda"

def prepare(images, mean, std):
    x = torch.from_numpy(images).to(DEVICE)
    x = x.permute(0,3,1,2).float() / 255                          
    return (x - mean) / std

def augment(x):
    if np.random.rand() < 0.5:
        x = torch.flip(x, dims=[3])
    k = np.random.randint(4)
    return torch.rot90(x, k, dims=[2, 3])

# build the network
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)    
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)    
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(64 * 16 * 16, 10)                

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.flatten(1)
        return self.fc(self.dropout(x))

# predict the class 
def predict(model, X, idx, mean, std):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(idx), 128):
            x = prepare(X[idx[i:i + 128]], mean, std)
            preds.append(model(x).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)

# training 
def train_model(model, opt, X, y, train, val, mean, std, epochs, batch_size):
    loss_fn = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    train_loss, val_acc = [], []
    best_acc, best_state = 0, None
    for epoch in range(epochs):
        model.train()
        order = np.random.permutation(train)                    
        losses = []
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            x = augment(prepare(X[b], mean, std))
            target = torch.from_numpy(y[b]).long().to(DEVICE)      
            loss = loss_fn(model(x), target)                     
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        acc = (predict(model, X, val, mean, std) == y[val]).mean()   
        train_loss.append(np.mean(losses))
        val_acc.append(acc)
        print(f"epoch {epoch + 1}/{epochs}  loss={train_loss[-1]:.4f}  val acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {name: w.clone() for name, w in model.state_dict().items()}
    model.load_state_dict(best_state)
    return train_loss, val_acc

if __name__ == "__main__":
    np.random.seed(0)
    torch.manual_seed(0)
    X, y = load_eurosat()
    train, val, test = make_split(y)

    sample = X[train[:5000]] / 255
    mean = torch.tensor(sample.mean(axis=(0, 1, 2)), dtype=torch.float32).view(1, 3, 1, 1).to(DEVICE)
    std = torch.tensor(sample.std(axis=(0, 1, 2)), dtype=torch.float32).view(1, 3, 1, 1).to(DEVICE)

    model = SimpleCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)        
    train_loss, val_acc = train_model(model, opt, X, y, train, val, mean, std,
                                      epochs=30, batch_size=128)    
    y_pred = predict(model, X, test, mean, std)                
    print(f"CNN  test acc={(y_pred == y[test]).mean():.4f}")
    np.savez(RESULTS / "cnn.npz", y_true=y[test], y_pred=y_pred,
             train_loss=train_loss, val_acc=val_acc)