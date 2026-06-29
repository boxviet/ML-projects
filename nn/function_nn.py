import math
import cupy as np
import random
import cProfile, pstats, io
from pstats import SortKey

with cProfile.Profile() as pr:

    #
    # This is a sample Notebook to demonstrate how to read "MNIST Dataset"
    #
    import struct
    from array import array
    from os.path  import join

    #
    # MNIST Data Loader Class
    #
    class MnistDataloader(object):
        def __init__(self, training_images_filepath,training_labels_filepath,
                    test_images_filepath, test_labels_filepath):
            self.training_images_filepath = training_images_filepath
            self.training_labels_filepath = training_labels_filepath
            self.test_images_filepath = test_images_filepath
            self.test_labels_filepath = test_labels_filepath
        
        def read_images_labels(self, images_filepath, labels_filepath):        
            labels = []
            with open(labels_filepath, 'rb') as file:
                magic, size = struct.unpack(">II", file.read(8))
                if magic != 2049:
                    raise ValueError('Magic number mismatch, expected 2049, got {}'.format(magic))
                labels = array("B", file.read())        
            
            with open(images_filepath, 'rb') as file:
                magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
                if magic != 2051:
                    raise ValueError('Magic number mismatch, expected 2051, got {}'.format(magic))
                image_data = array("B", file.read())        
            images = []
            for i in range(size):
                images.append([0] * rows * cols)
            for i in range(size):
                img = np.array(image_data[i * rows * cols:(i + 1) * rows * cols])
                img = img.reshape(28, 28)
                images[i][:] = img            
            
            return images, labels
                
        def load_data(self):
            x_train, y_train = self.read_images_labels(self.training_images_filepath, self.training_labels_filepath)
            x_test, y_test = self.read_images_labels(self.test_images_filepath, self.test_labels_filepath)
            return (x_train, y_train),(x_test, y_test)   
        


        """ end of reading stolen from kaggle """


    import random
    import matplotlib.pyplot as plt

    #
    # Set file paths based on added MNIST Datasets
    #
    input_path = ''
    training_images_filepath = join(input_path, 'nn/train-images-idx3-ubyte/train-images-idx3-ubyte')
    training_labels_filepath = join(input_path, 'nn/train-labels-idx1-ubyte/train-labels-idx1-ubyte')
    test_images_filepath = join(input_path, 'nn/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte')
    test_labels_filepath = join(input_path, 'nn/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte')

    #
    # Helper function to show a list of images with their relating titles
    #
    def show_images(images, title_texts):
        cols = 5
        rows = int(len(images)/cols) + 1
        plt.figure(figsize=(30,20))
        index = 1    
        for x in zip(images, title_texts):        
            image = x[0]        
            title_text = x[1]
            plt.subplot(rows, cols, index)        
            plt.imshow(image, cmap=plt.cm.gray)
            if (title_text != ''):
                plt.title(title_text, fontsize = 15);        
            index += 1

    def onehot(prediction):
        return np.concatenate([np.zeros(prediction), np.ones(1), np.zeros(9-prediction)])
    #
    # Load MINST dataset
    #
    mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)
    (x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()
    print(type(y_train))

    x_train = np.array(x_train, dtype="float32")
    print("pixel type:", x_train.dtype) # 60000 x 28 x 28
    x_test = np.array(x_test)
    y_onehot_train = np.array([onehot(y) for y in y_train])
    y_onehot_test = np.array([onehot(y) for y in y_test])
    

    print(y_onehot_train)
    #
    # Show some random training and test images 
    #
    # images_2_show = []
    # titles_2_show = []
    # for i in range(0, 10):
    #     r = random.randint(1, 60000)
    #     images_2_show.append(x_train[r])
    #     titles_2_show.append('training image [' + str(r) + '] = ' + str(y_train[r]))    

    # for i in range(0, 5):
    #     r = random.randint(1, 10000)
    #     images_2_show.append(x_test[r])        
    #     titles_2_show.append('test image [' + str(r) + '] = ' + str(y_test[r]))    

    # show_images(images_2_show, titles_2_show)

    """end of block 2 from kaggle"""



    print(onehot(0))
    def separate(X_images, n=1593):
        training = []
        testing = []

        for i in range(n-1):

            if i % 5:
                testing.append(X_images[i])
            else:
                training.append(X_images[i])
        return training, testing


    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def model(input_layer, hidden_layer_weights_1, hidden_layer_weights_2, output_layer_weights):
        """
        Parameters
        input_layer: the inputs for the image (784)

        hidden_layer_weights_1: first hidden layer weights

        hidden_layer_weights_2: second hidden layer weights

        output_layer_weights: some ten numbers that represent what the predicted outcome is

        Returns
        output_layer: the prediction
        """


        # add the bias
        input_layer_X = np.append(input_layer, 1)


        # 1. compute the first hidden layer values
        hidden_layer_1_A1 = sigmoid(np.matmul(hidden_layer_weights_1, input_layer_X))
        hidden_layer_1_A1 = np.append(hidden_layer_1_A1, 1)
        

        # 2. compute the second hidden layer values
        hidden_layer_2_A2 = sigmoid(np.matmul(hidden_layer_weights_2, hidden_layer_1_A1))
        hidden_layer_2_A2 = np.append(hidden_layer_2_A2, 1)


        # 3. do the same for the output layer
        output_layer_yhat = sigmoid(np.matmul(output_layer_weights, hidden_layer_2_A2))
        
        return output_layer_yhat, hidden_layer_2_A2, hidden_layer_1_A1
    

    

    def load_image(image):
        for row in image:
            for column in row:
                if(column == 1):
                    print("██", end="")
                else:
                    print("  ", end="")
            print()

    def loss(y_hat, y):
        return np.dot((y - y_hat), (y-y_hat)) / 10 # 10000 x 10 dot 10000 x 10

    def loss_matrix(y_hat, y):
        diffs = (y - y_hat)
        return np.mean(diffs**2)
    
    def prediction(y_hat):
        return np.argmax(y_hat)

    net_arch = [784, 100, 50, 10]
    input_layer_X = np.array(np.random.rand(net_arch[0]), dtype="float32")
    hidden_layer_weights_A = np.array(np.random.rand(net_arch[1], net_arch[0]+1)-0.5, dtype="float32")
    hidden_layer_weights_B = np.array(np.random.rand(net_arch[2], net_arch[1]+1)-0.5, dtype="float32")
    output_layer_weights_C = np.array(np.random.rand(10, net_arch[2]+1)-0.5, dtype="float32")

    print(input_layer_X.dtype)

    y_hat = model(input_layer_X, hidden_layer_weights_A, hidden_layer_weights_B, output_layer_weights_C)
    print(hidden_layer_weights_A.shape, hidden_layer_weights_B.shape, output_layer_weights_C.shape)
    """
    There are 4 layers of neurons in the networks, and they consist of:
    1. The input layer, 784 neurons/inputs
    2. A hidden layer of 15 that connects to the input
    3. Another hidden layer of 15 that connects to the first hidden layer
    4. An ouput layer of 10 that determines which digit is selected
    """



    training, testing = x_train, x_test

    # print(X_images.shape)  # (1593, 16, 16)
    # print(y.shape)         # (1593,)

    # load_image(X_images[0])
    # print(y[0])



    def backprop(X, y, A,B,C):
        y_hat, biased_A2, biased_A1 = model(X, A,B,C)
        A2, A1 = biased_A2[:-1], biased_A1[:-1]


        L_C = np.expand_dims((2*(y_hat - y) * y_hat * (np.ones(net_arch[3])-y_hat)), axis=0).T @ np.expand_dims(biased_A2, axis=0)
        # how can we change C so loss bigger
        assert L_C.shape == C.shape
        biased_L_A2 = (2*(y_hat - y) * y_hat * (np.ones(net_arch[3])-y_hat)) @ C

        L_A2 = biased_L_A2[:-1]
        assert L_A2.shape == A2.shape

        L_B = np.expand_dims(L_A2 * A2 * (np.ones(net_arch[2]) - A2), axis=0).T @ np.expand_dims(biased_A1, axis=0)
        assert L_B.shape == B.shape

        biased_L_A1 = (L_A2 * A2 * (np.ones(net_arch[2]) - A2)) @ B
        L_A1 = biased_L_A1[:-1]
        L_A = np.expand_dims(L_A1 * A1 * (np.ones(net_arch[1]) - A1), axis=0).T @ np.expand_dims(np.append(X, 1), axis=0)


        return L_A, L_B, L_C
    
    def model_matrix(input_layer, hidden_layer_weights_1, hidden_layer_weights_2, output_layer_weights):
        """
        Parameters
        input_layers: A list of all the input layers / the entire dataset 60000 x 28 x 28

        hidden_layer_weights_1: first hidden layer weights

        hidden_layer_weights_2: second hidden layer weights

        output_layer_weights: some ten numbers that represent what the predicted outcome is

        Returns
        output_layers: all the predictions
        """
        n = input_layer.shape[0]
        # add the bias

        input_layer_X = np.hstack((input_layer, np.ones((n, 1))))


        # 1. compute the first hidden layer values
        hidden_layer_1_A1 = sigmoid(input_layer_X @ hidden_layer_weights_1.T)
        hidden_layer_1_A1 = np.hstack((hidden_layer_1_A1, np.ones((n, 1))))
        

        # 2. compute the second hidden layer values
        hidden_layer_2_A2 = sigmoid(hidden_layer_1_A1 @ hidden_layer_weights_2.T)
        hidden_layer_2_A2 = np.hstack((hidden_layer_2_A2, np.ones((n, 1))))

        # 3. do the same for the output layer
        output_layer_yhat = sigmoid(hidden_layer_2_A2 @ output_layer_weights.T)
        
        return output_layer_yhat, hidden_layer_2_A2, hidden_layer_1_A1

    def backprop_matrix(X, y, A,B,C):
        """
        Parameters:
        X: All of the training data (60000 x 28 x 28)
        y: all of the correct labels
        A,B,C: weights

        Returns:
        L_A_avg, L_B_avg, L_C_avg: averages of gradient descent for a b and c
        """

        
        n = X.shape[0]

        y_hat, biased_A2, biased_A1 = model_matrix(X, A,B,C)
        assert y_hat.shape == (n, 10)
        assert biased_A2.shape == (n, 51)
        assert biased_A1.shape == (n ,101)
        A2, A1 = biased_A2[:, :-1], biased_A1[:, :-1]
        
        L_C = (2*(y_hat - y) * y_hat * (np.ones((n, net_arch[3]))-y_hat)).T @ biased_A2
        # how can we change C so loss bigger
        assert L_C.shape == C.shape
        biased_L_A2 = (2*(y_hat - y) * y_hat * (np.ones((n, net_arch[3]))-y_hat)) @ C

        L_A2 = biased_L_A2[:, :-1]
        assert L_A2.shape == A2.shape

        L_B = (L_A2 * A2 * (np.ones((n, net_arch[2])) - A2)).T @ biased_A1
        assert L_B.shape == B.shape

        biased_L_A1 = (L_A2 * A2 * (np.ones((n, net_arch[2])) - A2)) @ B
        L_A1 = biased_L_A1[:, :-1]
        assert L_A1.shape == A1.shape

        
  
        
        L_A = (L_A1 * A1 * (np.ones((n, net_arch[1])) - A1)).T @ np.hstack((X, np.ones((n, 1))))
        assert L_A.shape == A.shape


        return L_A, L_B, L_C
    
    
    
    training = training.reshape(60000, -1) # 60000 x 784
    testing = testing.reshape(10000, -1) # 60000 x 784


    step_size = 0.01
    training_len = len(training)
    testing_len = len(testing)

    m_a, m_b, m_c, v_a, v_b, v_c = np.zeros_like(hidden_layer_weights_A), np.zeros_like(hidden_layer_weights_B), np.zeros_like(output_layer_weights_C), np.zeros_like(hidden_layer_weights_A), np.zeros_like(hidden_layer_weights_B), np.zeros_like(output_layer_weights_C)

    for i in range(600):
        

        # for j in range(training_len):

        #     L_A, L_B, L_C = backprop(training[j], y_onehot_train[j],  hidden_layer_weights_A, hidden_layer_weights_B, output_layer_weights_C)
        #     L_A_avg += L_A
        #     L_B_avg += L_B
        #     L_C_avg += L_C
        L_A, L_B, L_C = backprop_matrix(training, y_onehot_train,  hidden_layer_weights_A, hidden_layer_weights_B, output_layer_weights_C)
        L_A = L_A / training_len
        L_B = L_B / training_len
        L_C = L_C / training_len

        # ADAM
        old_m_a, old_m_b, old_m_c, old_v_a, old_v_b, old_v_c = m_a, m_b, m_c, v_a, v_b, v_c
        m_a = 0.5 * old_m_a + 0.5 * L_A
        m_b = 0.5 * old_m_b + 0.5 * L_B
        m_c = 0.5 * old_m_c + 0.5 * L_C
        v_a = 0.5 * old_v_a + 0.5 * (L_A**2)
        v_b = 0.5 * old_v_b + 0.5 * (L_B**2)
        v_c = 0.5 * old_v_c + 0.5 * (L_C**2)

        hidden_layer_weights_A -= (step_size / (np.sqrt(v_a) + 0.0000001)) * m_a
        hidden_layer_weights_B -= (step_size / (np.sqrt(v_b) + 0.0000001)) * m_b
        output_layer_weights_C -= (step_size / (np.sqrt(v_c) + 0.0000001)) * m_c

        # hidden_layer_weights_A *= 0.99
        # hidden_layer_weights_B *= 0.99
        # output_layer_weights_C *= 0.99

        if i % 100 == 10:
            y_hat, _, _ = model_matrix(testing, hidden_layer_weights_A, hidden_layer_weights_B, output_layer_weights_C)

            print(loss_matrix(y_hat, y_onehot_test))

        

        

    print(np.min(hidden_layer_weights_A), np.max(hidden_layer_weights_A), np.mean(hidden_layer_weights_A), np.std(hidden_layer_weights_A))
    print(np.min(hidden_layer_weights_B), np.max(hidden_layer_weights_B), np.mean(hidden_layer_weights_B))
    print(np.min(output_layer_weights_C), np.max(output_layer_weights_C), np.mean(output_layer_weights_C))
    accuracy = 0
    for i in range(10000):
        
        y_hat, _, _ = model(testing[i], hidden_layer_weights_A, hidden_layer_weights_B, output_layer_weights_C)


        if prediction(y_hat) == y_test[i]:
            accuracy+=1

    print(accuracy, accuracy/10000)

# s = io.StringIO()
# sortby = SortKey.CUMULATIVE
# ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
# ps.print_stats(0.1)
# print(s.getvalue())

