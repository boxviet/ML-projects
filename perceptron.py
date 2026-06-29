import math
import numpy as np
import matplotlib.pyplot as plt
import random

data = [
    {'age': 29, 'years_experience': 0, 'skill_score': 97, 'label': 'Hire'},
    {'age': 27, 'years_experience': 18, 'skill_score': 77, 'label': 'Hire'},
    {'age': 35, 'years_experience': 7, 'skill_score': 82, 'label': 'Hire'},
    {'age': 48, 'years_experience': 7, 'skill_score': 78, 'label': 'Hire'},
    {'age': 32, 'years_experience': 13, 'skill_score': 71, 'label': 'Hire'},
    {'age': 24, 'years_experience': 14, 'skill_score': 84, 'label': 'Hire'},
    {'age': 40, 'years_experience': 20, 'skill_score': 89, 'label': 'Hire'},
    {'age': 26, 'years_experience': 1, 'skill_score': 92, 'label': 'Hire'},
    {'age': 39, 'years_experience': 14, 'skill_score': 90, 'label': 'Hire'},
    {'age': 45, 'years_experience': 5, 'skill_score': 73, 'label': 'Hire'},
    {'age': 44, 'years_experience': 6, 'skill_score': 92, 'label': 'Hire'},
    {'age': 32, 'years_experience': 17, 'skill_score': 96, 'label': 'Hire'},
    {'age': 37, 'years_experience': 5, 'skill_score': 79, 'label': 'Hire'},
    {'age': 46, 'years_experience': 8, 'skill_score': 90, 'label': 'Hire'},
    {'age': 36, 'years_experience': 10, 'skill_score': 99, 'label': 'Hire'},
    {'age': 26, 'years_experience': 6, 'skill_score': 86, 'label': 'Hire'},
    {'age': 42, 'years_experience': 6, 'skill_score': 91, 'label': 'Hire'},
    {'age': 53, 'years_experience': 12, 'skill_score': 91, 'label': 'Hire'},
    {'age': 30, 'years_experience': 7, 'skill_score': 97, 'label': 'Hire'},
    {'age': 38, 'years_experience': 18, 'skill_score': 77, 'label': 'Hire'},
    {'age': 41, 'years_experience': 12, 'skill_score': 67, 'label': 'Reject'},
    {'age': 29, 'years_experience': 3, 'skill_score': 75, 'label': 'Reject'},
    {'age': 47, 'years_experience': 19, 'skill_score': 68, 'label': 'Reject'},
    {'age': 28, 'years_experience': 0, 'skill_score': 55, 'label': 'Reject'},
    {'age': 32, 'years_experience': 14, 'skill_score': 50, 'label': 'Reject'},
    {'age': 33, 'years_experience': 16, 'skill_score': 56, 'label': 'Reject'},
    {'age': 34, 'years_experience': 4, 'skill_score': 73, 'label': 'Reject'},
    {'age': 55, 'years_experience': 0, 'skill_score': 88, 'label': 'Reject'},
    {'age': 42, 'years_experience': 15, 'skill_score': 51, 'label': 'Reject'},
    {'age': 29, 'years_experience': 11, 'skill_score': 69, 'label': 'Reject'},
    {'age': 37, 'years_experience': 1, 'skill_score': 65, 'label': 'Reject'},
    {'age': 53, 'years_experience': 2, 'skill_score': 98, 'label': 'Reject'},
    {'age': 30, 'years_experience': 4, 'skill_score': 92, 'label': 'Reject'},
    {'age': 52, 'years_experience': 17, 'skill_score': 60, 'label': 'Reject'},
    {'age': 50, 'years_experience': 3, 'skill_score': 65, 'label': 'Reject'},
    {'age': 36, 'years_experience': 2, 'skill_score': 71, 'label': 'Reject'},
    {'age': 36, 'years_experience': 18, 'skill_score': 64, 'label': 'Reject'},
    {'age': 25, 'years_experience': 7, 'skill_score': 54, 'label': 'Reject'},
    {'age': 24, 'years_experience': 10, 'skill_score': 54, 'label': 'Reject'},
]

P = [
    [29, 0, 97],
    [27, 18, 77],
    [35, 7, 82],
    [48, 7, 78],
    [32, 13, 71],
    [24, 14, 84],
    [40, 20, 89],
    [26, 1, 92],
    [39, 14, 90],
    [45, 5, 73],
    [44, 6, 92],
    [32, 17, 96],
    [37, 5, 79],
    [46, 8, 90],
    [36, 10, 99],
    [26, 6, 86],
    [42, 6, 91],
    [53, 12, 91],
    [30, 7, 97],
    [38, 18, 77]
]

N = [
    [41, 12, 67],
    [29, 3, 75],
    [47, 19, 68],
    [28, 0, 55],
    [32, 14, 50],
    [33, 16, 56],
    [34, 4, 73],
    [55, 0, 88],
    [42, 15, 51],
    [29, 11, 69],
    [37, 1, 65],
    [53, 2, 98],
    [30, 4, 92],
    [52, 17, 60],
    [50, 3, 65],
    [36, 2, 71],
    [36, 18, 64],
    [25, 7, 54],
    [24, 10, 54]
]


def is_in(item, arr):
    for i in arr:
        if np.array_equal(item, i):
            return True
    return False
    
P_arr = [np.array([1] + response) for response in P]
N_arr = [np.array([1] + response) for response in N]

for i in P_arr:
    np.insert(i, 0, 1)
for i in N_arr:
    np.insert(i, 0, 1)
    
w = np.array([1, 4, 3, 2]) # w = weights
def prediction(weights, data):
    result = []
    for i in data:
        ans = (weights[1] * i["age"]) + (weights[2] * i["years_experience"]) + (weights[3] * i["skill_score"]) + weights[0]
        result.append(1 if ans >= 0 else 0)
    return result





for i in range(100000):
    x = np.array([1] + random.choice(P + N))
    # print(x)
    
    if is_in(x, P_arr) and (w@x) < 0:
        w +=x
    elif is_in(x, N_arr) and (w@x) >= 0:
        w -= x
    # print(w)
Correct =0
for i in range(len(data)):
    print(bool(prediction(w, data)[i]), data[i]["label"])
    res = bool(prediction(w, data)[i])
    ans = data[i]["label"]
    if res == True and ans == "Hire":
        Correct+=1
    elif res == False and ans == "Reject":
        Correct+=1
print("Correct predictions:", Correct, "Out of", len(data))