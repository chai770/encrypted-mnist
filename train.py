from pathlib import Path 
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class DigitMLP(nn.Module):

    def __init__(self,activation):
        super().__init__()
        self.hidden = nn.Linear(28 * 28, 64)
        self.output = nn.Linear(64, 10)
        self.activation = activation

    def forward(self, x):
        x = x.flatten(start_dim = 1)
        x = self.hidden(x)

        if self.activation == "relu":
            x = torch.relu(x)
        else:
            x = x.square()

        return self.output(x)


@torch.no_grad()
def accuracy(model, loader):

    model.eval()
    correct = 0

    for images, labels in loader:
        predictions = model(images).argmax(dim = 1)
        correct += (predictions == labels).sum().item()

    return correct / len(loader.dataset)


def main():

    tensor_transform = transforms.ToTensor()
    train_data = datasets.MNIST("data", train = True, download = True, transform = tensor_transform)
    test_data = datasets.MNIST("data", train = False, download = True, transform = tensor_transform)
    test_loader = DataLoader(test_data, batch_size = 256)

    Path("checkpoints").mkdir(exist_ok=True)
    loss_fn = nn.CrossEntropyLoss()

    for activation in ("relu","square"):

        torch.manual_seed(0)
        model = DigitMLP(activation)

        train_loader = DataLoader(
            train_data,
            batch_size = 128,
            shuffle = True,
            generator=torch.Generator().manual_seed(0)
        )
    
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(5):
            model.train()

            for images, labels in train_loader:
                
                optimizer.zero_grad()
                loss = loss_fn(model(images), labels)
                loss.backward()
                optimizer.step()

            print(f"{activation} | epoch {epoch + 1} | last batch loss {loss.item():.4f}")

        print(f"{activation} | clean test accuracy {accuracy(model, test_loader):.2%}")
        torch.save(model.state_dict(), f"checkpoints/{activation}.pt")

if __name__ == "__main__":
    main()
