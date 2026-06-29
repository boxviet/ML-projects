import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib.pyplot as plt # for
plotting
import torch.optim as optim

torch.manual_seed(1) # set the random seed
class NN(nn.Module):
    def __init__(self):
        super(Pigeon, self).__init__()
        self.layer1 = nn.Linear(28 * 28, 30)
        self.layer2 = nn.Linear(30, 1)

        def forward(self, img):
            flattened = img.view(-1, 28 * 28)
            activation1 = self.layer1(flattened)
            activation1 = F.relu(activation1)
            activation2 = self.layer2(activation1)
            return activation2

model = NN()