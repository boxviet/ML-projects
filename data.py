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
    {'age': 26, 'years_experience': 7, 'skill_score': 65, 'label': 'Reject'}
]

points = []

correct_centers = []
import numpy as np

# Random number of clusters (e.g., between 3 and 8)
N = 8



for i in range(N):
    num_points = np.random.randint(51,60)  # 10–20 points per cluster
    center = np.random.uniform(-15,15, size=2)  # Random cluster center
    cluster_points = center + np.random.randn(num_points, 2)  # Add Gaussian noise
    points.extend(cluster_points)
    correct_centers.append(center)
