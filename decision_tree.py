import pandas
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
from data import data
import math
from typing import Union

# df = pandas.read_csv("data.csv")

# d = {'UK': 0, 'USA': 1, 'N': 2}
# df['Nationality'] = df['Nationality'].map(d)
# d = {'YES': 1, 'NO': 0}
# df['Go'] = df['Go'].map(d)

features = ['Age', 'Years of Experience', 'Skill Score']



def calculateHiresAndRejects(dataset:list[dict[str, int]])->list[int]:
    """
    
    Parameters
    -------------------
    dataset: the data
    
    Returns
    -------------------
    Returns a list with two elements: the amount of hires (first element) and the amount of rejections (second element)
    
    """
    Hire = 0
    Reject = 0
    for application in dataset:
        if application["label"] == "Hire":
            Hire+=1
        else:
            Reject+=1
    return [Hire, Reject]


def getProbability(variable:str, cutoff:float, dataset:list[dict[str, int]])->float:
    """
    
    Parameters
    -------------------
    variable: a string corresponding to a variable in the dataset eg: "age", "years_experience"
    cutoff: a float that is the number we will compare the dataset to
    
    Returns
    -------------------
    Returns the probability / The percentage of applications that made it to one side (float)
    
    """
    GreaterThans:int = 0 # how many datasets are greater than the cutoff
    for application in dataset:
        if application[variable] > cutoff:
            GreaterThans+=1
    return GreaterThans / len(dataset)
    
def calculateEntropy(p:float):
    """
    Parameters
    ---------------
    p: the probability of the values in the dataset being larger than the cutoff (as described in getProbability)
    
    Returns
    ---------------
    Returns the entropy value of the guess.
    """    
    
    p_no:float = 1-p
    if p != 0 and p_no != 0:
        return -p * math.log(p,2) - p_no * math.log(p_no,2)
    return 0
def calculateInformationGain(dataset:list[dict[str, int]], A:str, cutoff:float):
    """
    Parameters
    --------------
    dataset: the entire dataset
    A: the variable we are splitting by
    cutoff: a float that is the number we will compare the dataset to
    
    Returns
    -------------
    The Information Gain from the guess
    """
    GreaterThans:list[dict[str, int]] = [] # The list of applications greater than the cutoff
    LesserThans:list[dict[str, int]] = [] # The list of applications lesser than the cutoff
    
    # this block of code appends values to greaterthans and lessthans
    for application in dataset:
        if application[A] > cutoff:
            GreaterThans.append(application)
        else:
            LesserThans.append(application)
            
    # this block of code is for calculating Entropy(D)
    values = calculateHiresAndRejects(dataset) # Values is a list with two elements, with # of hires as first element and # of rejections as second
    entropy = calculateEntropy(values[0] / len(dataset)) # Entropy is the overall entropy of the dataset. Calculated by fetching # of hires.
    
    # this block of code is for calculating the scary sum function
    GreaterThanCount:list[int] = calculateHiresAndRejects(GreaterThans)
    LesserThanCount:list[int] = calculateHiresAndRejects(LesserThans)
    GreaterThanEntropy:float = calculateEntropy(GreaterThanCount[0] / len(GreaterThans))
    LesserThanEntropy:float = calculateEntropy(LesserThanCount[0] / len(LesserThans))
    
        


    Average_Entropy:float = (GreaterThanEntropy * len(GreaterThans) + LesserThanEntropy * len(LesserThans)) / len(dataset) # scary sum function

    return (entropy - Average_Entropy), GreaterThans, LesserThans


def getMinMaxOfVariable(dataset:list[dict[str, int]], variable_name:str)->list[int]: # 
    """
    Parameters
    ----------------
    dataset: the dataset
    variable_name: the variable name, e.g. years_experience, age, etc.
    
    Returns
    ----------------
    Returns a pair of integers, value one being the min of the variable, value two being the max.
    
    """
    
    variable_list:list[int] = []
    for application in dataset:
        variable_list.append(application[variable_name])
        
    if len(variable_list) == 0:
        return [0,0]
    
    return [min(variable_list), max(variable_list)]
        
def findBestSplit(dataset:list[dict[str,int]]):
    """
    Parameters
    ---------------
    dataset: the dataset

    Returns
    ---------------
    Values to unpack in decisionTree function.
    """
    
    Variables = ["skill_score", "age", "years_experience"]
    
    largestInfoGain:float = 0
    bestVariable:str = ""
    bestCutoff:int = 0
    
    BestGreaterThansList = []
    BestLesserThansList = []
    flag = False
    for Variable in Variables:
        
        min_max = getMinMaxOfVariable(dataset, Variable)
        
        for i in range(min_max[0], min_max[1]):
            InfoGain, GreaterThansList, LesserThansList = calculateInformationGain(dataset, Variable, i)
            
            if largestInfoGain < InfoGain: # THE ISSUE IS HERE!
                largestInfoGain = InfoGain
                bestVariable = Variable
                bestCutoff = i
                
                BestGreaterThansList = GreaterThansList
                BestLesserThansList = LesserThansList
                
                flag = True
            
    if not flag:
        print("\n FAILED! \n" ,dataset)
                
                
    return bestVariable, largestInfoGain, bestCutoff, BestGreaterThansList, BestLesserThansList


def decisionTree(dataset:list[dict[str,int]], splits:dict)->list[tuple]:
    
    # splits = {"var": "score",
	# 		"value":1, 
	# 		"left": {}
	# 		"right"	: {}
	# 	}
 
    """
    Parameters
    --------------
    dataset: the dataset
    splits: all the splits and when they occured
    
    Returns
    -------------
    returns a list of tuples: first item as the variable, second item as the cutoff, third item as the depth.
    """
    hires_rejects = calculateHiresAndRejects(dataset)
    
    if hires_rejects[0] == 0:
        return False;
    
    if hires_rejects[1] == 0:
        return True;
    
    
    bestVariable, largestInfoGain, bestCutoff, GreaterThans, LesserThans = findBestSplit(dataset)
    splits = {"var" : bestVariable, "value" : bestCutoff, "left" : {}, "right" : {}}
    
    # splits.append((bestVariable, bestCutoff, step, directions)) REPLACE THIS LINE WITH SOMETHING THAT WORKS WITH OUR CURRENT STRUCTURE
    
  
    splits["left"] = decisionTree(GreaterThans, splits)
    splits["right"] = decisionTree(LesserThans, splits)
    
    return splits

def finalPrediction(dataset:list[dict[str,int]], application:dict[str,int]):
    """
    Parameters
    ----------------
    application: the application we want to classify
    
    Returns
    ---------------
    returns bool: true if accepted, false if rejected.
    """
    splits = decisionTree(dataset, [])
    currentNode = splits
    while True:
        print(currentNode)
        if application[currentNode["var"]] > currentNode["value"]:
            currentNode = currentNode["left"]
            if currentNode == True or currentNode == False:
                return currentNode
        else:
            currentNode = currentNode["right"]
            if currentNode == True or currentNode == False:
                return currentNode
            
    
    
    
            
print(finalPrediction(data, {'age': 27, 'years_experience': 2, 'skill_score': 97, 'label': 'Hire'}))
    

# print(np.mean(lst[0]))
# print(np.mean(lst[1]))
# print(np.mean(lst[2]))
# plt.scatter(list(range(min_max[0], min_max[1])),goodnesslist, label="Goodness")
# plt.show()
    
    
# For showing the correct answer
# X = []
# y = []
# for application in data:
#     X.append([application["age"], application["years_experience"], application["skill_score"]])
#     y.append(application["label"])

# print(X,y)

# dtree = DecisionTreeClassifier()
# dtree = dtree.fit(X, y)

# tree.plot_tree(dtree, feature_names=features)
# plt.show()