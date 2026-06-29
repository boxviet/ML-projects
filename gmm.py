import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import math
import random
import time
import statistics

samples=[24.96714153011233, 18.617356988288154, 26.476885381006923, 35.23029856408026, 17.65846625276664, 17.658630430508193, 35.79212815507391, 27.674347291529088, 15.305256140650478, 25.425600435859646, 15.365823071875377, 15.342702464297432, 22.419622715660342, 0.8671975534220202, 2.750821674869673, 14.377124707590273, 9.871688796655762, 23.14247332595274, 10.91975924478789, 5.876962986647085, 34.65648768921554, 17.742236995134643, 20.67528204687924, 5.752518137865433, 14.556172754748173, 21.10922589709866, 8.490064225776973, 23.75698018345672, 13.99361310081195, 17.083062502067232, 13.982933877706031, 38.522781845089376, 19.865027752620662, 9.422890710440996, 28.22544912103189, 7.791563500289778, 22.088635950047554, 0.40329876120224384, 6.7181395110156945, 21.968612358691235, 53.69233289997705, 50.85684140594985, 49.4217585880588, 48.494481522053555, 42.60739004816286, 46.40077895802646, 47.696806145201066, 55.285611131094576, 51.718091447842305, 41.18479922318633, 51.620419846973974, 48.07458859791842, 46.61538999847021, 53.058381444204336, 55.154997612479754, 54.65640059558099, 45.80391238388681, 48.45393812074393, 51.65631715701782, 54.877725635611796, 47.60412881077355, 49.07170511668092, 44.468325129969855, 44.01896687959665, 54.06262911197099, 56.78120014285412, 49.63994939209833, 55.01766448946012, 51.808180125238174, 46.774401226974376, 51.80697802754207, 57.690182832329846, 49.82086980445024, 57.82321827907003, 36.901274479551276, 54.10951252187612, 50.435235341190854, 48.50496324767066, 50.458803882677515, 40.06215542699554, 98.90164056081244, 101.78556285755873, 107.38947022370758, 97.40864890863176, 95.95753198553406, 97.49121478207732, 104.57701058851038, 101.64375554829843, 97.3511989811648, 102.56633716556678, 100.4853877467402, 104.84322495266444, 96.48973453061323, 98.36168926701116, 98.0394592343392, 92.68242525933941, 101.48060138532288, 101.30527636089944, 100.02556728321231, 98.82706433312427, 92.92314628974793, 97.89677338617321, 98.28642741736616, 95.9886136538919, 99.19357144166996, 102.02025428407269, 109.43092950605265, 100.8728890641592, 101.28775195361382, 99.62777042116916, 90.4061439235048, 99.86743062275391, 100.30115104970513, 112.31621056242643, 99.03819517609439, 101.50773671166806, 99.82644115147379, 94.15660981190234, 105.7141140725751, 103.75966516343387]


def likelihood(samples, assumed_mean, assumed_stddev):
    output = 1  
    for sample in samples:
        output += math.log2(normal_dist(assumed_stddev, assumed_mean, sample)+0.0000000000000000000001)
    return output

def likelihood_2(samples, assumed_mean1, assumed_stddev1, assumed_mean2, assumed_stddev2, p1, p2):
    output = 1  
    for sample in samples:
        output += math.log2(max(p1*normal_dist(assumed_stddev1, assumed_mean1, sample)+0.0000000000000000000001, 
                                p2*normal_dist(assumed_stddev2, assumed_mean2, sample)+0.0000000000000000000001))
    return output

def likelihood_k(k, samples, means, stdevs, ps):
    output = 1  
    for sample in samples:
        output += math.log2(max([ps[i]*normal_dist(stdevs[i], means[i], sample)+0.0000000000000000000001 for i in range(k)]))
    return output

def normal_dist(sigma, mu, x):
    # sigma = stdev, mu = mean
    exponent = (math.e ** (-0.5 * ((x - mu) / sigma) ** 2))
    if exponent == 0:
        return 0.0000000000000000000000000000000001
    return (1 / (sigma * math.sqrt(2 * math.pi))) * exponent


# this approach relies on luck to determine the best fit.
# this approach assumes that the two distributions are clearly separated.
# this approach would not work if the two distributions were in any way merged.
counted = []
def to_histogram(array, bins):
    bin_size = (max(array)-min(array)) / bins
    list_of_bins = np.arange(min(array)+bin_size,max(array)+bin_size, bin_size)
    output = [0 for i in range(bins)]
    for item in array: # len
        for i in range(bins): # num of bins
            if item <= list_of_bins[i]: # we make 1 comparisons
                output[i]+=1
                break
    return output
    
    
def find_curve(data_list):
    max_likeliness = -111111111
    best_mean, best_stdev = 0,0
    for i in range(100000):
        mean, stdev = random.randint(5,50), random.randint(1,30)/10
        
        likeliness = likelihood(data_list, mean, stdev)
        if likeliness > max_likeliness:
            print(likeliness, max_likeliness)
            
            best_mean, best_stdev = mean, stdev
            max_likeliness = likeliness
            
    return best_mean, best_stdev

def find_curve_2(data_list):
    max_likeliness = -111111111
    best_mean1, best_stdev1, best_stdev2, best_mean2, best_p1 = 0,0,0,0,0
    past_i = 0
    for i in range(100000):
        mean1, stdev1, mean2, stdev2, p1 = random.randint(5,100), random.randint(1,200)/10, random.randint(5,100), random.randint(1,200)/10, random.uniform(0.05,0.95)
        
        p2 = 1-p1
        
        if p2 == 0:
            print("wejofjwejfowejifjowe")
        
        likeliness = likelihood_2(data_list, mean1, stdev1, mean2, stdev2, p1, p2)
        if i - past_i > 20000:
                break
            
        if likeliness > max_likeliness:
            print(i,likeliness, max_likeliness)
            
            
            best_mean1, best_stdev1, best_mean2, best_stdev2, best_p1 = mean1, stdev1, mean2, stdev2, p1
            max_likeliness = likeliness
            past_i = i
    return best_mean1, best_stdev1, best_mean2, best_stdev2, best_p1
          
def find_curve_k(k, data_list):
    max_likeliness = -111111111
    best_means, best_stdevs, best_ps = [],[],[]
    since_improvement=0
    
    for i in range(100000):
        means = [random.randint(5,100) for i in range(k)]
        stdevs = [random.randint(1,200)/10 for i in range(k)]
        ps=[]
        
        ps.append(random.uniform(0.05, 0.95))
        for j in range(k-2):
            ps.append(random.uniform(0.05, 1-sum(ps)))
        ps.append(1-sum(ps))
        
        likeliness = likelihood_k(k,data_list, means, stdevs, ps)
        
        if i - since_improvement > 40000:
            break

        if likeliness > max_likeliness:
            print(i,likeliness, max_likeliness)
            best_means, best_stdevs, best_ps = means, stdevs, ps
            max_likeliness = likeliness
            since_improvement = i
    
    return best_means, best_stdevs, best_ps

def expectation(k, means, stdevs, ps, data_point):
    """
    Parameters:
    
    k: the number of distributions in the dataset ex: 2
    means: the means of the respective distributions ex: [1,4]
    stdevs: the stdevs of the respective distributions ex : [0.5, 0.3] 
    ps: the heights of the respective distrubtions ex : [0.4, 0.6] (should add up to 1)
    data_point: some float : 2.6
    
    -----------------------------------------------------
    Returns:
    output: list of k items that contain the chance of a specific point being classified. [0.5, 0.5]
    """
    
    # denominator is the denom for the gamma function
    denominator = sum([ps[i] * normal_dist(stdevs[i], means[i], data_point) for i in range(k)])
    
    # gets k items into output, representing the chance of a specific point being classified
    output = []
    for i in range(k):
        output.append(ps[i]*normal_dist(stdevs[i], means[i], data_point) / denominator)
    return output

def expectations(k, means, stdevs, ps, data):
    """
    Parameters:
    k: the number of distributions in the dataset ex: 2
    means: the means of the respective distributions ex: [1,4]
    stdevs: the stdevs of the respective distributions ex : [0.5, 0.3] 
    ps: the heights of the respective distrubtions ex : [0.4, 0.6] (should add up to 1)
    data_point: all the data points we want to calculate the expectation of
    
    ----------------------------------------------------
    Returns:
    output: a 2d array of all the expectations of all the data points.
    """
    
    output = []
    for data_point in data:
        output.append(expectation(k, means, stdevs, ps, data_point))
    return output
    
def maximization(expectations, data):
    """
    Parameters:
    expectations: the expectations of every point in the dataset [[0.2,0.8], [0.3, 0.7], [0.4, 0.6]]
    data: all the data points [5,6,10]
    """
    expectations_arr = np.array(expectations)
    # the number of data points in each class
    
    Ns = np.sum(expectations_arr, axis=0)
    k = len(Ns)
    new_ps = list(np.sum(expectations_arr, axis=0) / len(expectations))
    
    new_means =  []
    for class_index in range(k):
        count = Ns[class_index]
        total = [expectation[class_index]*data[index] for index, expectation in enumerate(expectations)]
        new_means.append(sum(total) / count)
        
    new_stdevs =  []
    for class_index in range(k):
        mean = sum([expectations[i][class_index] * data[i] for i in range(len(data))]) / Ns[class_index]
        errors = [mean - data[i] for i in range(len(data))]
        squared_errors = [errors[i]**2 * expectations[i][class_index] for i in range(len(data))]
        average = sum(squared_errors) / Ns[class_index]
        stdev = math.sqrt(average)
        new_stdevs.append(stdev)

    return new_ps, new_means, new_stdevs
            
        
def standard_deviation(lst):
    MSE = sum([_**2 for _ in lst])
    return math.sqrt(MSE)
        
        
    
    

samples.sort()

hist = to_histogram(samples, 10) 
print(hist, "bweufhoiwehjfwhioefhjiwoehjiof")
# finding the smallest increase in probability
min_increase = 100000
best_i = 0
increase = 0
for i in range(0, len(hist)-3):
    increase = hist[i]-hist[i+1]
    if increase < 0:
        continue
    if min_increase > increase:
        print(i)
        max_drop = increase
        best_i = i

midway = sum(hist[0:best_i])
print(midway)

first_half = samples[0:midway]
second_half = samples[midway::]

def graph(best_means, best_stdevs, best_ps):
    plt.clf()  # Clear the current figure
    plt.hist(samples, bins=10, density=True)
    for i in range(len(best_means)):
        x = np.linspace(best_means[i] - 4*best_stdevs[i], best_means[i] + 4*best_stdevs[i], 100)
        p = norm.pdf(x, best_means[i], best_stdevs[i])
        plt.plot(x, p*best_ps[i], 'k', linewidth=2)
    plt.pause(0.001)  # Pause to update the plot

# first curve
print(len(first_half), len(second_half))
plt.ion()  # Turn on interactive mode


# plt.hist(samples, bins=10, density=True)
# plt.axvline(x=samples[midway], color='r', linestyle='--', label='Vertical Line at 2.5')
# best_mean1, best_stdev1, best_mean2, best_stdev2, best_p1 = find_curve_2(samples)
# best_p2 = 1- best_p1
# print("heights",best_p1, best_p2)
# x1 = np.linspace(best_mean1 - 4*best_stdev1, best_mean1 + 4*best_stdev1, 100)
# p1 = norm.pdf(x1, best_mean1, best_stdev1)
# plt.plot(x1, p1*best_p1, 'k', linewidth=2, label='Normal Distribution Curve ($\mu=10, \sigma=2$)')

# x2 = np.linspace(best_mean2 - 4*best_stdev2, best_mean2 + 4*best_stdev2, 100)
# p2 = norm.pdf(x2, best_mean2, best_stdev2)
# plt.plot(x2, p2*best_p2, 'k', linewidth=2, label='Normal Distribution Curve ($\mu=10, \sigma=2$)')

distributions = 3
best_means = [random.uniform(min(samples), max(samples)) for i in range(distributions)]
best_stdevs = [random.uniform(1,statistics.stdev(samples)) for i in range(distributions)]
best_ps=[]

best_ps.append(random.uniform(0.2, 0.80))
for j in range(distributions-2):
    best_ps.append(random.uniform(0.2, 1-sum(best_ps)))
best_ps.append(1-sum(best_ps))

for i in range(100000):
    exp = expectations(distributions, best_means, best_stdevs, best_ps, samples)
    if(statistics.mean([max(single_expectation) for single_expectation in exp]) > 0.985):
        break
    graph(best_means, best_stdevs, best_ps)
    best_ps, best_means, best_stdevs = maximization(exp, samples)

    print(best_means)
    print(best_stdevs)
    print(best_ps)

plt.ioff()  # Turn off interactive mode
plt.show()  # Show the final plot



# print(likelihood_2(samples, ))

# # second curve

# best_mean, best_stdev = find_curve(second_half)
# x = np.linspace(best_mean - 4*best_stdev, best_mean + 4*best_stdev, 100)
# p = norm.pdf(x, best_mean, best_stdev)
# plt.plot(x, p*len(second_half), 'k', linewidth=2, label='Normal Distribution Curve ($\mu=10, \sigma=2$)', color="red")
# print(best_mean, best_stdev)
# plt.show()
# # question: how do we decide if some dataset came from a normal distribution