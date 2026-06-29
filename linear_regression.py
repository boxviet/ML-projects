import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns



dataset = pd.read_csv("https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv")
dataset["identity"] = 1

print(dataset["medv"][24])

correlation_matrix = dataset.corr()
print(correlation_matrix)

x_axis = 'lstat'
y_axis = 'rm'

x = dataset[["identity", x_axis, y_axis]].to_numpy()
y = dataset["medv"].to_numpy()



print(x)

def calculate_best_fit_line(x, y):
        """
        Parameters
        ---------------
        Takes in x and y values for the dataset.
        
        Returns
        ---------------
        Returns two values, m, the slope of the line of best fit, and b, the y-intercept of the line of best fit.
        
        """
        Xmean = np.mean(x)
        Ymean = np.mean(y)

        # for m
        num = np.sum((x - Xmean) * (y - Ymean))
        denom = np.sum((x - Xmean)**2)
        m = num / denom

        # for b
        b = Ymean - m * Xmean

        return m, b
# Past code: failed attempt at finding the line of best fit

def compute_value_at_x(m, b, x):
    """
    Parameters
    ----------------------
    Takes in m and b, m is the slope of the line, b is the y-intercept.
    
    Returns
    ----------------------
    Returns the value of the line at certain x value
    """
    return m * x + b

def goodness(x_values, y_values, m, b):
    """
    Parameters
    -------------------
    Takes in the values for the x axis, and the values for the y axis.
    
    Returns
    -------------------
    Returns the mean of the absolute error away from the graph.
    """

    return np.mean(np.abs(y_values - (m * x_values + b)))


# the program is brute forcing most combinations of m and b, finding the "goodness" value from the function, and finding the max.
# maybe the max_i and max_j are correct but we are using matplotlib wrong
# maybe the goodness function is not evaluating a line correctly
# maybe we are not finding the max correctly
# maybe a gamma ray hit my computer 
            

x_values = np.linspace(0, 40, 10)


def find_best_values(x_arr1d, y_arr1d, min_val, max_val):
    slope_2d = np.reshape(np.arange(min_val, max_val, 0.5), (-1, 1), )
    y_intercept_3d = np.reshape(np.arange(min_val, max_val, 0.5), (-1,1,1))

    expected_y = (slope_2d*x_arr1d)+y_intercept_3d
    averages_of_errors_arr2d = np.mean(np.abs(y_arr1d - expected_y), axis=2)
    
    index_b, index_m = np.unravel_index(np.argmin(averages_of_errors_arr2d, axis=None), averages_of_errors_arr2d.shape)
    return slope_2d.flatten()[index_m], y_intercept_3d.flatten()[index_b]

def find_averages_of_errors(x_arr1d, y_arr1d, min_val, max_val):
    slope_3d = np.reshape(np.arange(min_val, max_val), (-1,1,1))
    intercept_3d = np.reshape(np.arange(min_val, max_val), (1,-1,1))
    expected_y = slope_3d * x_arr1d + intercept_3d
    averages_of_errors_arr2d = np.mean(np.abs(y_arr1d - expected_y), axis=2)
    return averages_of_errors_arr2d

def least_square(X, Y):
    return np.linalg.inv(X.T @ X) @ X.T @ Y

M = least_square(x,y)
print(M)

    
plt.figure(figsize=(10, 8)) # Adjust figure size if needed
sns.heatmap(
    correlation_matrix,
    annot=True,         # Display correlation values on the cells
    cmap='coolwarm',    # Set the color map (cool for negative, warm for positive)
    vmin=-1,            # Set the minimum value for the color scale
    vmax=1,             # Set the maximum value for the color scale
    square=True         # Ensure cells are square
)
plt.title('Correlation Matrix Heatmap')
plt.show()

m0,m1, m2 = M

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

xx, yy = np.meshgrid(np.linspace(min(dataset[x_axis]),max(dataset[x_axis]), 100), np.linspace(min(dataset[y_axis]),max(dataset[y_axis]), 100)) # Adjust range and density as needed
z = m0 + m1 * xx + m2 * yy

ax.scatter(dataset[x_axis], dataset[y_axis], dataset['medv'])

ax.plot_surface(xx, yy, z, alpha=0.7)

ax.set_xlabel(x_axis)
ax.set_ylabel(y_axis)
ax.set_zlabel('value')
plt.show()

