from data import *
import numpy as np
import math
import matplotlib.pyplot as plt
import random
import scipy.stats as stats

def generate_and_plot_normal_distribution(mean=0, std_dev=1, num_samples=1000):
    """
    Generates and plots a normal distribution.

    Parameters:
    mean (float): Mean of the normal distribution.
    std_dev (float): Standard deviation of the normal distribution.
    num_samples (int): Number of samples to generate.
    """
    # Generate random samples from a normal distribution
    data = np.random.normal(mean, std_dev, num_samples)
    return data
    # # Plot the histogram of the data
    # plt.hist(data, bins=30, density=True, alpha=0.6, color='g')

    # # Plot the probability density function (PDF)
    # xmin, xmax = plt.xlim()
    # x = np.linspace(xmin, xmax, 100)
    # p = (1 / (np.sqrt(2 * np.pi) * std_dev)) * np.exp(-0.5 * ((x - mean) / std_dev) ** 2)
    
    # return p
    # plt.plot(x, p, 'k', linewidth=2)

    # # Add labels and title
    # plt.title("Normal Distribution")
    # plt.xlabel("Value")
    # plt.ylabel("Frequency")

    # # Show the plot
    # plt.show()
    
def simulate_unfair_coin(flips=1000, p_heads=0.7):
    """
    Simulates flipping an unfair coin and returns the counts of heads and tails.

    Parameters:
    flips (int): Number of coin flips.
    p_heads (float): Probability of getting heads.

    Returns:
    tuple: A tuple containing the counts of heads and tails.
    """
    # Simulate coin flips using integers (1 for Heads, 0 for Tails)
    results = np.random.choice([1, 0], size=flips, p=[p_heads, 1 - p_heads])

    # Count heads and calculate tails as the difference
    heads_count = np.sum(results)
    tails_count = flips - heads_count

    return heads_count, tails_count
    
# Example usage
mean_diffs = []
median_diffs = []
std_devs = []

for i in range(100000):
    data = generate_and_plot_normal_distribution(mean=128, std_dev=10, num_samples=50)
    
    mean_diffs.append(np.abs(np.mean(data)-128))
    median_diffs.append(np.abs(np.median(data)-128))
    std_devs.append(np.std(data))

data = generate_and_plot_normal_distribution(mean=128, std_dev=10, num_samples=50)

mean = np.mean(data)
std_dev = np.std(data)
plt.hist(data, bins=10, density=True, alpha=0.6, color='g')
x = np.linspace(mean - 3*std_dev, mean + 3*std_dev, 100)
plt.plot(x, stats.norm.pdf(x, mean, std_dev))
plt.show()