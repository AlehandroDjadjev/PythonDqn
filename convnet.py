import torch
import torch.nn as nn

class ConvNet(nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.cnn1 = nn.Conv2d(in_channels=4,out_channels=16,kernel_size=8,stride=4)
        self.rectifier = nn.ReLU()
        self.cnn2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=4,stride=2)
        self.flatten = nn.Flatten()
        self.mlp = nn.Linear(in_features=32*9*9,out_features=256)
        self.output = nn.Linear(in_features=256,out_features=actions)
    def forward(self, input):
        c1 = self.cnn1(input)
        relu1 = self.rectifier(c1)
        cnn2 = self.cnn2(relu1)
        relu2 = self.rectifier(cnn2)
        flattened = self.flatten(relu2)
        mlp = self.mlp(flattened)
        relu3 = self.rectifier(mlp)
        output = self.output(relu3)
        return output



