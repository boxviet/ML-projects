from data import data
import math
import random

random.shuffle(data)

def KNN(data, k, coordinate): # data is the data, k is the amount of nearest neighbors we will be looking at, coordinate is the point we are trying to classify.
    lowest_distance = math.inf
    distances = []
    for application in data:
        point = [application["age"], application["years_experience"], application["skill_score"], application["label"]]
        distance = euclidean_distance(point, coordinate)
        distances.append([distance, point[3]])

    distances.sort()
    
    hired = 0
    rejected = 0
    for i in range(k):
        if distances[i][1] == "Hire":
            hired+=1
        else:
            
            rejected+=1
    
    return "Hire" if hired > rejected else "Reject"
        
    


def euclidean_distance(coordinates1, coordinates2): # both coordinates = list, [1,2,3], [4,5,6], [x,y,z], [age, years_experience, skill_score]
    return math.sqrt((coordinates2[0] - coordinates1[0])**2 + (coordinates2[1]-coordinates1[1])**2 + (coordinates2[2]-coordinates1[2])**2)

for k in range(1,20):
    results = []
    dummydata = data.copy()
    for index in range(len(data)):
        application = dummydata.pop(index)
        results.append(KNN(dummydata, k, [application["age"], application["years_experience"], application["skill_score"]]))
        dummydata = data.copy()
        
    Correct = 0
    for i in range(len(results)):
        if results[i] == data[i]["label"]:
            Correct+=1

    print(Correct, "out of", len(results))
    
