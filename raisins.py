from ucimlrepo import fetch_ucirepo 
import math
import numpy as np
import random
# fetch dataset 
raisin = fetch_ucirepo(id=850) 
  
# data (as pandas dataframes) 
X = raisin.data.features 
y = raisin.data.targets 
  
# metadata 
raisins = []
for i in range(900):
    if y["Class"][i] == "Kecimen":
        raisins.append(0)
    else:
        raisins.append(1)

Areas = X["Area"]
Perimeters = X["Perimeter"]
N = 7 # N is the number of parameters

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# def y_hat(area, w1, perimeter, w2, b):
#     return sigmoid(area * w1 + perimeter * w2 + b)

def y_hat(dataframe, w, b):
    """
    Parameters

    dataframe : just the dataframe
    w: the current location of the descent
    b: part of the location

    
    Outputs
    The predicted result between 0 and 1 representing probability
    """

    return sigmoid(sum([dataframe.iloc[:,i] * w[i] for i in range(N)]) + b)

def derive_b(y_cap, rsns):
    return np.mean((y_cap - rsns))

def derive_list(y_cap, rsns, dataframe):
    return [np.mean((y_cap - rsns) * dataframe.iloc[:,i]) for i in range(N)]

def loss(rsns, y_cap,N=900):
    return -np.mean([(rsns[i] * math.log(y_cap[i]+0.00000001) + (1-rsns[i]) * math.log(1-y_cap[i]+0.00000001)) for i in range(N)])

def compare(rsns, y_cap):
    correct = 0
    MSEs = []
    for i in range(900):
        if((rsns[i] > 0.5 and y_cap[i] > 0.5) or (rsns[i] < 0.5 and y_cap[i] < 0.5)):
            correct+=1
        MSEs.append((rsns[i] - y_cap[i])**2)
    return [correct, np.mean(MSEs)]
        



random.seed(42)
ws, b = [random.randint(-5,5) for i in range(N)], random.randint(-5,5)
y_hats = y_hat(X, ws, b)
speed = [1 for i in range(N+1)]

learning_rate = 0.001

old_dw = [0 for i in range(N)]
old_db = 0
old_speed = [1 for i in range(N+1)]
epsilon = 0.0000000000000000000000001

error_counter = 0
for i in range(15000):
    past_loss = loss(raisins, y_hats)

    y_hats = y_hat(X, ws, b)
    
    dw = derive_list(y_hats, raisins, X)
    db = derive_b(y_hats, raisins)
    
    speed[-1] = (old_speed[-1] + db**2) / 2
    db = (db+old_db) / 2
    for i in range(N):
        speed[i] = (old_speed[i] + dw[i]**2) / 2
        dw[i] = (dw[i]+old_dw[i]) / 2
        
    
    
    for i in range(N):
        print(past_loss, (learning_rate / (math.sqrt(speed[i]) + epsilon)) * dw[i] )
        ws[i] -= (learning_rate / (math.sqrt(speed[i]) + epsilon)) * dw[i] 
        ws[i] *= 0.01

    # w1 -= dw1 / distance * step_size
    # w2 -= dw2 / distance * step_size

    b -= (learning_rate / (math.sqrt(speed[-1]) + epsilon)) * db
    b *= 0.01
    # print(dw1 / distance * step_size, dw2 / distance * step_size, db / distance * step_size)
    
    y_hats = y_hat(X, ws, b)
    if(loss(raisins, y_hats) >= past_loss):
        error_counter+=1
    else:
        error_counter = 0
    
    if error_counter > 1200:
        break
    
    old_dw = dw
    old_db = db
    old_speed = speed
        
    # elif loss(raisins, y_hats) < past_loss:
    #     step_size /= learning_rate


y_hats = y_hat(X, ws, b)
print(compare(raisins, y_hats))
print(loss(raisins, y_hats))
print(ws, b)

# for i in range(900):
#     print(y_hats[i], raisins[i])


# 0.97 ~ 4.5
# 0.98 ~ 12.8
# 0.96 ~ 4.4