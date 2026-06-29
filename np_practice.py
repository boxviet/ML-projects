import numpy as np
import math

vector_a = np.array([[1, 2, 3]])
matrix_b = np.array([ [1],
                      [2], 
                      [3]])
print(vector_a.T)
print(matrix_b)
print(np.matmul(vector_a, matrix_b))
print(np.matmul(matrix_b, vector_a))
# dot_product = np.dot(origin, vector_a)
# print(dot_product)

def relu(x):
    return np.maximum(0, x)