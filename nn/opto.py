import struct
import cupy as np  # Keeping your import alias intact
from array import array
from os.path import join

# ==========================================
# 1. MNIST Data Loader Class (Kaggle Source)
# ==========================================
class MnistDataloader(object):
    def __init__(self, training_images_filepath, training_labels_filepath,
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
            # Read flat sequence directly
            img = image_data[i * rows * cols:(i + 1) * rows * cols]
            images[i][:] = img            
        
        return images, labels
            
    def load_data(self):
        x_train, y_train = self.read_images_labels(self.training_images_filepath, self.training_labels_filepath)
        x_test, y_test = self.read_images_labels(self.test_images_filepath, self.test_labels_filepath)
        return (x_train, y_train), (x_test, y_test)

# ==========================================
# 2. Data Loading & Vectorized Formatting
# ==========================================
input_path = ''
training_images_filepath = join(input_path, 'nn/train-images-idx3-ubyte/train-images-idx3-ubyte')
training_labels_filepath = join(input_path, 'nn/train-labels-idx1-ubyte/train-labels-idx1-ubyte')
test_images_filepath = join(input_path, 'nn/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte')
test_labels_filepath = join(input_path, 'nn/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte')

# One-hot helper function adapted for full-dataset matrix generation
def onehot_matrix(labels):
    labels_cpu = np.asnumpy(np.array(labels, dtype=np.int32))
    num_classes = 10
    return np.eye(num_classes)[labels_cpu]

# Load original datasets
mnist_dataloader = MnistDataloader(training_images_filepath, training_labels_filepath, test_images_filepath, test_labels_filepath)
(x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = mnist_dataloader.load_data()

# Convert arrays directly to CuPy and NORMALIZE pixels (0.0 to 1.0) to prevent sigmoid saturation
training = np.array(x_train_raw, dtype=np.float32) / 255.0
testing = np.array(x_test_raw, dtype=np.float32) / 255.0

y_onehot_train = onehot_matrix(y_train_raw)
y_onehot_test = onehot_matrix(y_test_raw)

# ==========================================
# 3. Model Definitions (Vectorized)
# ==========================================
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def model_vectorized(input_layer, w1, w2, w3):
    """
    Processes matrices of batches seamlessly.
    input_layer shape: (Batch_Size, 784)
    """
    batch_size = input_layer.shape[0]
    bias_col = np.ones((batch_size, 1), dtype=np.float32)
    
    # Layer 1 Forward
    X_biased = np.hstack((input_layer, bias_col))                             
    A1 = sigmoid(X_biased @ w1.T)                                             
    
    # Layer 2 Forward
    A1_biased = np.hstack((A1, bias_col))                                     
    A2 = sigmoid(A1_biased @ w2.T)                                             
    
    # Output Layer Forward
    A2_biased = np.hstack((A2, bias_col))                                     
    y_hat = sigmoid(A2_biased @ w3.T)                                         
    
    return y_hat, A2_biased, A1_biased

def backprop_vectorized(X, y, A, B, C):
    """
    Computes gradients for an entire batch using matrix multiplication.
    """
    batch_size = X.shape[0]
    bias_col = np.ones((batch_size, 1), dtype=np.float32)
    
    y_hat, biased_A2, biased_A1 = model_vectorized(X, A, B, C)
    
    # Strip bias nodes for calculating structural delta chains
    A2, A1 = biased_A2[:, :-1], biased_A1[:, :-1]
    X_biased = np.hstack((X, bias_col))

    # --- Output Layer Gradients (C) ---
    dZ3 = 2 * (y_hat - y) * y_hat * (1.0 - y_hat)                             
    L_C = (dZ3.T @ biased_A2) / batch_size                                    
    
    # --- Hidden Layer 2 Gradients (B) ---
    biased_L_A2 = dZ3 @ C                                                     
    L_A2 = biased_L_A2[:, :-1]                                                
    dZ2 = L_A2 * A2 * (1.0 - A2)                                               
    L_B = (dZ2.T @ biased_A1) / batch_size                                    
    
    # --- Hidden Layer 1 Gradients (A) ---
    biased_L_A1 = dZ2 @ B                                                     
    L_A1 = biased_L_A1[:, :-1]                                                
    dZ1 = L_A1 * A1 * (1.0 - A1)                                               
    L_A = (dZ1.T @ X_biased) / batch_size                                     

    return L_A, L_B, L_C

# ==========================================
# 4. Initialization & Training Loop
# ==========================================
net_arch = [784, 100, 50, 10]

# Weight matrix shapes match architecture (+1 on columns accounts for integrated biases)
hidden_layer_weights_A = np.random.rand(net_arch[1], net_arch[0] + 1).astype(np.float32) - 0.5
hidden_layer_weights_B = np.random.rand(net_arch[2], net_arch[1] + 1).astype(np.float32) - 0.5
output_layer_weights_C = np.random.rand(10, net_arch[2] + 1).astype(np.float32) - 0.5

step_size = 0.2
batch_size = 512  # Parallel batch processing sizes optimize GPU core usage
training_len = training.shape[0]

print("Starting training with vectorized mini-batches on GPU...")

for epoch in range(1000):
    # Shuffle indices at the start of each epoch for training stability
    indices = np.random.permutation(training_len)
    X_shuffled = training[indices]
    y_shuffled = y_onehot_train[indices]
    
    # Process dataset via chunk boundaries
    for k in range(0, training_len, batch_size):
        X_batch = X_shuffled[k : k + batch_size]
        y_batch = y_shuffled[k : k + batch_size]
        
        # Extract gradients for the mini-batch chunk
        L_A, L_B, L_C = backprop_vectorized(X_batch, y_batch, hidden_layer_weights_A, hidden_layer_weights_B, output_layer_weights_C)
        
        # Apply global network balances
        hidden_layer_weights_A -= L_A * step_size
        hidden_layer_weights_B -= L_B * step_size
        output_layer_weights_C -= L_C * step_size

    # Complete Validation Cycle performed in a single vectorized pass
    y_test_hat, _, _ = model_vectorized(testing, hidden_layer_weights_A, hidden_layer_weights_B, output_layer_weights_C)
    test_loss = np.mean(np.sum((y_test_hat - y_onehot_test) ** 2, axis=1) / 10)
    
    # Compute accuracy metric across the complete validation subset
    predictions = np.argmax(y_test_hat, axis=1)
    targets = np.argmax(y_onehot_test, axis=1)
    accuracy = np.mean(predictions == targets) * 100

    print(f"Epoch {epoch:02d} | Test Mean Squared Error: {test_loss:.6f} | Accuracy: {accuracy:.2f}%")

# ==========================================
# 5. Final Evaluation Check
# ==========================================
print("\n--- Final Model Testing Run Complete ---")
print(f"Final Test Accuracy achieved: {accuracy:.2f}%")

import tkinter as tk
import cupy as cp  # Dropping torch, keeping your CuPy backend

class DrawingApp:
    def __init__(self, w1, w2, w3, forward_model_fn):
        """
        w1, w2, w3: Your optimized CuPy network weights
        forward_model_fn: The model_vectorized function
        """
        self.w1 = w1
        self.w2 = w2
        self.w3 = w3
        self.model = forward_model_fn
        
        self.root = tk.Tk()
        self.root.title("MNIST Digit Predictor (28x28)")
        
        # UI sizing properties
        self.pixel_size = 15  # Scaled down slightly so 28x28 fits comfortably on screens
        self.grid_dim = 28
        self.canvas_dim = self.pixel_size * self.grid_dim
        
        # State: MNIST requires 0.0 for empty (black background), 1.0 for drawn (white ink)
        self.grid = cp.zeros((self.grid_dim, self.grid_dim), dtype=cp.float32)
        
        # UI Setup
        # Canvas has a black background to match MNIST styling
        self.canvas = tk.Canvas(self.root, width=self.canvas_dim, height=self.canvas_dim, bg="black")
        self.canvas.pack(side=tk.LEFT)
        
        self.info_frame = tk.Frame(self.root, padx=20)
        self.info_frame.pack(side=tk.RIGHT)
        
        self.label_predict = tk.Label(self.info_frame, text="Draw a digit!", font=("Helvetica", 18, "bold"))
        self.label_predict.pack(pady=10)
        
        self.btn_clear = tk.Button(self.info_frame, text="Clear Grid", font=("Helvetica", 12), command=self.clear_grid)
        self.btn_clear.pack(pady=10)
        
        # Bind mouse interactions (Primary drag and click)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)
        
        self.draw_grid()
        self.root.mainloop()

    def draw_grid(self):
        self.canvas.delete("all")
        # Optimization: Pull state metadata to CPU host array only once for the grid loop
        grid_cpu = cp.asnumpy(self.grid)
        
        for r in range(self.grid_dim):
            for c in range(self.grid_dim):
                x1, y1 = c * self.pixel_size, r * self.pixel_size
                x2, y2 = x1 + self.pixel_size, y1 + self.pixel_size
                # 1.0 translates to white ink, 0.0 translates to dark backdrop
                color = "white" if grid_cpu[r, c] == 1.0 else "black"
                # Outline is dark gray so you can see the pixel boxes subtly
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="#222")

    def paint(self, event):
        c = event.x // self.pixel_size
        r = event.y // self.pixel_size
        
        if 0 <= r < self.grid_dim and 0 <= c < self.grid_dim:
            # Main Pixel
            self.grid[r, c] = 1.0
            
            # Sub-feature handling: Anti-aliasing helper
            # Draws a 3x3 brush footprint to simulate real human handwriting 
            # instead of single pixel lines which are too thin for MNIST
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.grid_dim and 0 <= nc < self.grid_dim:
                        self.grid[nr, nc] = 1.0
                        
            self.draw_grid()
            self.predict()

    def clear_grid(self):
        self.grid = cp.zeros((self.grid_dim, self.grid_dim), dtype=cp.float32)
        self.draw_grid()
        self.label_predict.config(text="Draw a digit!")

    def predict(self):
        # 1. Flatten into shape (1, 784) right on the GPU
        input_data = self.grid.reshape(1, 784)
        
        # 2. Direct forward calculation using your vectorized math function
        y_hat, _, _ = self.model(
            input_data, 
            self.w1, 
            self.w2, 
            self.w3
        )
        
        # 3. Pull scalar outputs from CuPy back to Python primitives
        prediction = int(cp.argmax(y_hat, axis=1)[0])
        confidence = float(y_hat[0][prediction])
        
        self.label_predict.config(text=f"Prediction: {prediction}\n({confidence:.1%})")


# ==========================================
# How to trigger it at the end of your script:
# ==========================================
print("Training finished. Launching drawing tool...")
app = DrawingApp(
    hidden_layer_weights_A, 
    hidden_layer_weights_B, 
    output_layer_weights_C, 
    model_vectorized
)