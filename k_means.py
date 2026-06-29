from data import *
import numpy as np
import math
import matplotlib.pyplot as plt
import random
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

# Example data
data = points

def euclidean_distance(coordinates1:list[int], coordinates2)->float: # both coordinates = list, [1,2,3], [4,5,6], [x,y,z], [age, years_experience, skill_score]
    return math.hypot(coordinates2[0] - coordinates1[0], coordinates2[1] - coordinates1[1])


# def loss(indices, sections):
#     centers = [data[index] for index in indices]
#     center_means = []
#     t_data = data.copy()
    
#     intervals = int(len(t_data)/sections)
#     for m in range(len(centers)):
#         t_data.sort(key=lambda x : euclidean_distance(x, centers[m]))
        
#         # A_area is the mean of the distances in one sector.
#         mean_distance = np.mean([euclidean_distance(x, centers[m]) for x in t_data[:intervals]])
        
#         # we want to delete the nearest 100 items from t_data each iteration.
#         del t_data[:intervals]

#         center_means.append(mean_distance) # instead of mean of the distances, we're going to calculate the difference of distance between each sector.
    
#     print(len(center_means))
#     return np.mean(center_means)

def loss(indices):
    centers = [data[index] for index in indices]
    all_distances = []
    
    for d in data:
        distances = [euclidean_distance(d, center) for center in centers]
        min_distance = min(distances)
        all_distances.append(min_distance)
        
    return np.mean(all_distances)
        
        
def clustering(centers, data): # Centers is a list of coordinates that best represent their clusters
    """
    Returns:
    a list of lists, each list containing one cluster.
    """
    output = [[] for i in centers]
    print(centers)
    for index, d in enumerate(data):
        distances = [euclidean_distance(d, center) for center in centers]
        min_index = np.argmin(distances)
        output[min_index].append(data[index])
        del data[index]
    
    
    return output
        
def hungarian_algorithm(a,b):
    """
    Parameters
    a : the first set of points
    b : the second set of points
    
    Returns
    distances.mean()
    The mean of the distances from each corresponding point.
    """
    # convert to arrays
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)

    # cost matrix: pairwise Euclidean distances
    cost = cdist(a_arr, b_arr, metric="euclidean")

    # Hungarian algorithm (minimum total matching cost)
    row_ind, col_ind = linear_sum_assignment(cost)

    # build b_order so that b_order[i] is the match for a[i]
    b_order_arr = np.empty_like(a_arr)
    b_order_arr[row_ind] = b_arr[col_ind]

    # distances and mean
    distances = np.linalg.norm(a_arr - b_order_arr, axis=1)
    return distances.mean()

# for a good set of three centers, each center must be close to different thirds of the points.


min_val = 100000

# points
x = [p[0] for p in data]
y = [p[1] for p in data]
min_vals = []
best_centers_global = None
# finding the best centers
for k in range(2,11):
    per_k_min = 100000
    per_k_best_centers = None

    for _ in range(2000):
        center_indices = [random.randint(0,len(data)-1) for i in range(k)]
        
        val = loss(center_indices)
        if val < per_k_min:
            per_k_min = val
            per_k_best_centers = [data[center] for center in center_indices]
        if val < min_val:
            centers = [data[center] for center in center_indices]
            min_val = val
            best_centers_global = centers

    min_vals.append(per_k_min)

# plot min loss vs k
differences = []
for index in range(0, 7):
    difference = 180-(math.atan(min_vals[index]-min_vals[index+1])* (180 / math.pi))+(math.atan(min_vals[index+1]-min_vals[index+2]) * (180 / math.pi))
    differences.append(difference)

n_clusters = np.argmin(differences)+3


ks = list(range(2, 11))
plt.figure(figsize=(8, 5))
plt.plot(ks, min_vals, marker='o', linestyle='-', color='tab:blue')
plt.xticks(ks)
plt.xlabel('k')
plt.ylabel('min loss')
plt.title('Min loss vs k')
plt.grid(True)
plt.show()

print(n_clusters)

min_val = 1000000
for _ in range(2000):
        center_indices = [random.randint(0,len(data)-1) for i in range(n_clusters)]
        
        val = loss(center_indices)
        if val < per_k_min:
            per_k_min = val
            per_k_best_centers = [data[center] for center in center_indices]
        if val < min_val:
            centers = [data[center] for center in center_indices]
            min_val = val
            best_centers_global = centers
    
clusters = clustering(centers, data)


# graphing
for cluster in clusters:

    plt.scatter([row[0] for row in cluster], [row[1] for row in cluster], color=np.random.rand(3,), s=80)
    x_values = [i[0] for i in cluster]
    y_values = [i[1] for i in cluster]
    plt.scatter(np.mean(x_values), np.mean(y_values), color = "red")
    plt.title("Scatter Plot from 2D List")
    plt.xlabel("X values")
    plt.ylabel("Y values")
    plt.grid(True)


# determining the accuracy of our algorithm
print(hungarian_algorithm(correct_centers, centers))

plt.show()






#idea: just brute force every mean of triplet of points, see which mean is the lowest, and find that triplet as the clustering points.
# functions needed: euclidean distance (loss)


# go over each triplet of points, ex: [[1,1],[2,2],[3,3]], for each point of the triplet, find the mean distances from all the other points. 

# about 900 comparisons for each triplet, 300**3 triplets.



