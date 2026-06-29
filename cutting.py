import random
import statistics

first_trial = []

for i in range(100000):
    ps = []
    ps.append(random.uniform(0.05, 0.95))
    for j in range(2):
        ps.append(random.uniform(0.05, 1-sum(ps)))
    ps.append(1-sum(ps))
    first_trial.append(ps)

second_trial = []

for i in range(100000):
    ps2 = []
    first_cut = random.uniform(0,1)
    second_cut = random.uniform(0, first_cut)
    third_cut = random.uniform(first_cut, 1)
    second_trial.append([second_cut, first_cut - second_cut, third_cut - first_cut, 1 - third_cut])
    
third_trial = []

def generate_points(n):
    out = []
    for i in range(n):
        ps = [random.expovariate(1.0), random.expovariate(1.0), random.expovariate(1.0), random.expovariate(1.0)]
        if sum(ps) != 1:
            ps = [p / sum(ps) for p in ps]
        out.append(ps)
    print(out)
    return out
        

# Calculate mean lengths for the first trial
first_trial_means = [statistics.mean(trial) for trial in first_trial]
print(first_trial_means)
mean_first_trial = statistics.mean(first_trial_means)

# Calculate mean lengths for the second trial
second_trial_means = [statistics.mean(trial) for trial in second_trial]
print(second_trial_means)
mean_second_trial = statistics.mean(second_trial_means)

# Calculate mean lengths for the second trial
third_trial = generate_points(100000)
third_trial_means = [statistics.mean(trial) for trial in third_trial]
print(third_trial_means)
mean_third_trial = statistics.mean(third_trial_means)

# Summarize the data
print("Summary of Region Lengths:")
print(f"Mean length of regions (First Trial): {mean_first_trial}")
print(f"Mean length of regions (Second Trial): {mean_second_trial}")
print(f"Mean length of regions (Third Trial): {mean_third_trial}")

# Compare individual lengths within each trial
print("\nComparison of Individual Lengths:")

# First Trial
print("First Trial:")
for i in range(4):
    lengths = [trial[i] for trial in first_trial]
    print(f"  Segment {i + 1}: Mean = {statistics.mean(lengths):.5f}, Variance = {statistics.variance(lengths):.5f}")

# Second Trial
print("\nSecond Trial:")
for i in range(4):
    lengths = [trial[i] for trial in second_trial]
    print(f"  Segment {i + 1}: Mean = {statistics.mean(lengths):.5f}, Variance = {statistics.variance(lengths):.5f}")

print("\nThird Trial:")
for i in range(4):
    lengths = [trial[i] for trial in third_trial]
    print(f"  Segment {i + 1}: Mean = {statistics.mean(lengths):.5f}, Variance = {statistics.variance(lengths):.5f}")


