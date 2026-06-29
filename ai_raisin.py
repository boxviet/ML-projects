from ucimlrepo import fetch_ucirepo
import numpy as np
import math
import random

# fetch dataset
raisin = fetch_ucirepo(id=850)

X = raisin.data.features
y = raisin.data.targets

# convert labels to 0/1
labels = []
for i in range(900):
    if y["Class"][i] == "Kecimen":
        labels.append(0)
    else:
        labels.append(1)

# features
areas = np.array(X["Area"])
perimeters = np.array(X["Perimeter"])

# combine features
X_data = np.column_stack((areas, perimeters))
y_data = np.array(labels)

# normalize features (helps gradient descent)
X_data = (X_data - X_data.mean(axis=0)) / X_data.std(axis=0)

# add bias column
X_data = np.column_stack((np.ones(len(X_data)), X_data))

# initialize weights
weights = np.zeros(3)

# sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# training parameters
lr = 0.01
epochs = 5000

# gradient descent
for _ in range(epochs):

    z = np.dot(X_data, weights)
    predictions = sigmoid(z)

    gradient = np.dot(X_data.T, (predictions - y_data)) / len(y_data)

    weights -= lr * gradient

print("Trained weights:", weights)

def predict(area, perimeter):
    
    x = np.array([area, perimeter])

    # normalize same way as training
    x = (x - X_data[:,1:].mean(axis=0)) / X_data[:,1:].std(axis=0)

    x = np.insert(x, 0, 1)

    prob = sigmoid(np.dot(x, weights))

    return 1 if prob >= 0.5 else 0

correct = 0

for i in range(900):

    # feature vector (already normalized the same way)
    x = X_data[i]

    # predicted probability
    prob = sigmoid(np.dot(x, weights))
    print(prob)
    prediction = 1 if prob >= 0.5 else 0

    if prediction == y_data[i]:
        correct += 1

accuracy = correct / 900

print("Correct:", correct)
print("Accuracy:", accuracy)