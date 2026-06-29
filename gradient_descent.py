import numpy as np
import random

def px(x,y):
    return np.cos(x**2 + y**2) * (2*x) - (1/(x**2 + 1)**2) * (2*x)

def py(x,y):
    return np.cos(x**2 + y**2) * (2*y) - (2*np.sin(2*y))

def f(x,y):
    return np.sin(x**2 + y**2) + np.cos(2*y) + (1/x**2 + 1)

def normalize(x,y):
    return  np.sqrt(px(x,y)**2 + py(x,y)**2)

best_coords = [1,1]

for i in range(20):
    x,y=random.randint(-100,100), random.randint(-100, 100)
    step_size = 1
    for i in range(10000):
        gradient = [px(x,y) / normalize(x,y), py(x,y) / normalize(x,y)]
        x -= gradient[0] * step_size
        y -= gradient[1] * step_size
        print(x,y, f(x,y), i)
        step_size *= 0.968
    if f(x,y) < f(best_coords[0], best_coords[1]):
        best_coords[0]=x
        best_coords[1]=y

print(best_coords)
print(f(best_coords[0],best_coords[1]))