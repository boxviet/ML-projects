import matplotlib.pyplot as plt
import numpy as np
import random
import math

a =[ [1.028967763679739, 0.646861504417024], [0.7391675193394032, 0.23129322726956514], [0.4359257959563819, 0.6719377361388126], [0.4417224781282245, 0.055463705455603224], [0.804409930628303, 0.5552675592256848], [0.335553432258045, 0.534459738650642], [0.8831123282168818, 0.3844657181631638], [0.4347562727906547, 0.10033384814766519], [0.487287657296418, 0.46839241098428963], [0.7308037124283564, 0.19696764386809798], [0.3773509786117436, 0.19044247567281075], [0.44791319275644803, 0.6850038257883113], [0.5016731930488786, 0.23554822901849928], [0.9087367812362531, 0.9624034159197346], [0.22347285111008722, 1.067265085975592], [0.5621963646143493, 0.993360783370618], [0.0010067247592091128, 0.2674747870293196], [0.10181639651322959, 0.5522426753911798], [0.3521859349475135, 0.2799722369426569], [0.19098307480604362, 0.571305256735227]]
b= ([0.3895029654220812, 0.06792655100215261], [0.1210128605305768, 0.29135341586508245], [0.6266300297659522, 0.17905663263956706], [0.6437903740222191, 0.9837499079074794], [0.33167179723545104, 0.5565180359202286], [0.40536411060669897, 0.5052840748293996], [0.9624063087716082, 0.6704489873848575], [0.8415737490676098, 0.3383492934324218], [0.66408242204871, 0.6598816228549765], [0.8104868023928152, 0.9216946071656248], [0.5282559934762812, 0.3709657666078825], [0.9935765082891221, 0.40845588540668387], [0.060804108337352614, 0.5781070384410654], [0.4985735914828051, 0.16401613260789127], [0.39685143215808083, 0.6405436769992092], [0.18211471450128447, 0.651596838595827], [0.29636168372043037, 0.2386014890318573], [0.23942729314429811, 0.2282166351200784], [0.49422403824435746, 0.5479734655103893], [0.17189554250223738, 0.9191677722518353])

b_order = []

def euclidean_distance(coordinates1:list[int], coordinates2)->float: # both coordinates = list, [1,2,3], [4,5,6], [x,y,z], [age, years_experience, skill_score]
    return math.hypot(coordinates2[0] - coordinates1[0], coordinates2[1] - coordinates1[1])
      


# compute b_order (keep existing matching logic)
best_mean = 100000000000
best_b_order = []
best_a_copy = []
for _ in range(50000):
    b_order = []
    b_copy = list(b)
    
    a_copy = list(a)
    random.shuffle(a_copy)
    
    for index in range(len(a_copy)):
        b_distances = [euclidean_distance(a_copy[index], b_copy[i]) for i in range(len(b_copy))] # b_distances are the distances from a for each point in b
        b_min_index = np.argmin(b_distances)
        b_order.append(b_copy[b_min_index])
        
        del b_copy[b_min_index]
    
    
    distances = [euclidean_distance(a_copy[i], b_order[i]) for i in range(len(b_order))]
    mean = np.mean(distances)
    
    if mean < best_mean:
        print(mean)
        print("found better")
        best_mean = mean
        best_b_order = b_order
        best_a_copy = a_copy
    
    

b_order = best_b_order
a = best_a_copy

for thing in b_order:
    if b_order.count(thing) >= 2:
        print('fwejioewofjwef')
# side-by-side plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# left: original scatter of a and b
ax1.scatter([row[0] for row in a], [row[1] for row in a], color="red", s=80, label="a")
ax1.scatter([row[0] for row in b_order], [row[1] for row in b_order], color="blue", s=80, label="b")
ax1.set_title("Original clusters (a and b)")
ax1.set_xlabel("X values")
ax1.set_ylabel("Y values")
ax1.grid(True)
ax1.legend()

# right: matched points with connecting lines
ax2.scatter([p[0] for p in a], [p[1] for p in a], color="red", s=80, label="a")
ax2.scatter([p[0] for p in b_order], [p[1] for p in b_order], color="blue", s=80, label="b_order")
n = min(len(a), len(b_order))
for i in range(n):
    x_vals = [a[i][0], b_order[i][0]]
    y_vals = [a[i][1], b_order[i][1]]
    ax2.plot(x_vals, y_vals, color="gray", linestyle="--", linewidth=1)
ax2.set_title("Matched points (a -> b_order)")
ax2.set_xlabel("X")
ax2.set_ylabel("Y")
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()