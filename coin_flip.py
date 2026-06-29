import random
import numpy as np

def ball(n=12):
    

    
    return np.sum([random.choices([-1, 3, 10], weights=[50, 45, 5]) for i in range(n)])

N=1500
trial_count = 50000
sides = 20
results = {i : 0 for i in range(-int(N/2), int(N/2)+1)}
print(results)

# dice = np.random.randint(0,sides, size=(N, trial_count))
# trials = np.sum(dice, 0)
# results = np.bincount(trials, minlength = sides*(N)+1)

for i in range(trial_count):
    result = ball(20)
    if result > int(N/2):
        result = int(N/2)
    elif result < -int(N/2):
        result = -int(N/2)
    results[result]+=1
print(results)

import matplotlib.pyplot as plt

# convert to sorted lists
x = list(results.keys())
y = [results[i] for i in x]

# Plotting the results
plt.figure(figsize=(8, 5))
plt.bar(x, y, color='C0', edgecolor='black')
# plt.xticks(x)
plt.xlabel('Final Position of Ball')
plt.ylabel('Counts (out of 10,000 trials)')
plt.title('Plinko Simulation Results')
plt.grid(axis='y', alpha=0.25)
plt.tight_layout()
plt.savefig("plinko_simulation_results.png", dpi=150)
plt.show()