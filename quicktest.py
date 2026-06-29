import math
import statistics
def standard_deviation(expectations):
    new_stdevs = []
    
    for class_index in range(len(expectations)):
        mean = statistics.mean(expectations[class_index])
        MSE = sum([(expectation - mean)**2 for expectation in expectations]) / len(expectations)
        new_stdevs.append(math.sqrt(MSE))
    return new_stdevs


    
        
print(standard_deviation([[0.2,0.8], [0.3, 0.7], [0.4, 0.6]]))

def means(lst, ):
    new_means =  []
    for class_index in range(k):
        count = Ns[class_index]
        total = [expectation[class_index]*data[index] for index, expectation in enumerate(expectations)]
        new_means.append(sum(total) / count)