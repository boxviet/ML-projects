import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import random

net_arch = [256, 100, 50, 10]

"""
There are 4 layers of neurons in the networks, and they consist of:
1. The input layer, 784 neurons/inputs
2. A hidden layer of 15 that connects to the input
3. Another hidden layer of 15 that connects to the first hidden layer
4. An ouput layer of 10 that determines which digit is selected
"""

# If you downloaded the raw file from UCI, it is usually semeion.data
data = np.loadtxt("nn\semeion.data")

# First 256 columns are the image pixels
X = data[:, :256]

# Reshape to (num_samples, 16, 16)
X_images = X.reshape(-1, 16, 16)

# If you want labels too, they are usually the last 10 columns (one-hot)
y_onehot = data[:, 256:]
y = np.argmax(y_onehot, axis=1)



test = X_images[0:200]
train = X_images[200:]

onehottest = y_onehot[0:200]
onehottrain = y_onehot[200:]

y_test = np.argmax(onehottest, axis=1)
y_train = np.argmax(onehottrain, axis=1)

train_tensor = torch.as_tensor(train).type(torch.FloatTensor)
train_label = torch.as_tensor(onehottrain).type(torch.FloatTensor)

test_tensor = torch.as_tensor(test).type(torch.FloatTensor)
test_label = torch.as_tensor(onehottest).type(torch.FloatTensor)



print(train_tensor.shape, train_label.shape)

class FNet(nn.Module):             
    def __init__(self):
        super(FNet, self).__init__()
        self.fc1 = nn.Linear(in_features=net_arch[0], out_features=net_arch[1])
        self.fc2 = nn.Linear(in_features=net_arch[1], out_features=net_arch[2])
        self.fc3 = nn.Linear(in_features=net_arch[2], out_features=net_arch[3])

    def forward(self, x):
        x = x.view(-1, 256)
        x = F.sigmoid(self.fc1(x))
        x = F.sigmoid(self.fc2(x))
        x = self.fc3(x)
        return x

class cnn(nn.Module):
    def __init__(self):
        super(cnn, self).__init__()
        self.name = "cnn"
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=5, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=5, out_channels=10, kernel_size=5)

        self.fc1 = nn.Linear(in_features=10*10*10, out_features=750)
        self.fc2 = nn.Linear(in_features=750, out_features=10)

    def forward(self, x):
        print("shape of input", x.shape)
        x = x[:, None, :, :]
        
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))

        print("brrwierhwrh", x.shape)
        x = x.view(-1, 10*10*10)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def loss(y_hat, y):
    return torch.dot((y - y_hat), (y-y_hat)) / 10

net = cnn()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)

print(net(train_tensor))
net.train()
predictions = net(train_tensor)
print(criterion(predictions, train_label))
avg=0
for i in range(1393):
    avg += loss(predictions[i], train_label[i])
    
print(avg/1393)
for epoch in range(100):
    optimizer.zero_grad()
    predictions = net(train_tensor)
    loss = criterion(predictions, train_label)
    if(epoch % 1 == 0):
        print(loss.item(),torch.sum(torch.argmax(predictions, dim=1)==torch.as_tensor(y_train)))

    loss.backward()
    optimizer.step()

net.eval()
predictions = net(test_tensor)

print(predictions)
print(train_label)

print(torch.sum(torch.argmax(predictions, dim=1)==torch.as_tensor(y_test)))
print((torch.sum(torch.argmax(predictions, dim=1)==torch.as_tensor(y_test))) / 200)