from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from data import load_eurosat, make_split
from cnn import predict, train_model, DEVICE

RESULTS = Path("results")

# pretrain weight
torch.hub.set_dir("D:/project_cl/eurosat/data/pretrained")   

class FineTunedResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.resize = nn.Upsample(size=224, mode="bilinear")          
        self.net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.net.fc = nn.Linear(2048, 10)                            

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):   
            out = self.net(self.resize(x))
        return out.float()

if __name__ == "__main__":
    np.random.seed(0)
    torch.manual_seed(0)
    X, y = load_eurosat()
    train, val, test = make_split(y)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEVICE)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEVICE)
    model = FineTunedResNet().to(DEVICE)

    for p in model.net.parameters():
        p.requires_grad = False                                         
    for p in model.net.fc.parameters():
        p.requires_grad = True                                         
    opt = torch.optim.SGD(model.net.fc.parameters(), lr=0.01, momentum=0.9)      
    loss1, acc1 = train_model(model, opt, X, y, train, val, mean, std,
                              epochs=3, batch_size=64)

    for p in model.net.parameters():
        p.requires_grad = True                                         
    opt = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-4)   
    loss2, acc2 = train_model(model, opt, X, y, train, val, mean, std,
                              epochs=10, batch_size=64)

    y_pred = predict(model, X, test, mean, std)                        
    print(f"ResNet-50  test acc={(y_pred == y[test]).mean():.4f}")
    np.savez(RESULTS / "resnet50.npz", y_true=y[test], y_pred=y_pred,
             train_loss=loss1 + loss2, val_acc=acc1 + acc2)
    torch.save(model.state_dict(), RESULTS / "resnet50.pt")