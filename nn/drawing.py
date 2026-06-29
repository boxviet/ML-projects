import tkinter as tk
import numpy as np
import cupy as cp
import nn
import math

print("Training the neural network... Please wait.")
A, B, C = nn.training_loop(1500)
print("Training complete! Launching the drawing app.")

class DrawingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("MNIST Digit Predictor")

        self.grid_size = 28
        self.cell_size = 10
        self.canvas_size = self.grid_size * self.cell_size

        self.high_res = np.zeros((self.canvas_size, self.canvas_size), dtype=np.float32)
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        self.setup_ui()

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.predict_digit)

    def setup_ui(self):
        self.canvas = tk.Canvas(self.root, width=self.canvas_size, height=self.canvas_size, bg="black")
        self.canvas.pack(pady=10)

        # Pre-create grid cell rectangles so we can update their colors
        self.cells = {}
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                x1 = c * self.cell_size
                y1 = r * self.cell_size
                rect_id = self.canvas.create_rectangle(
                    x1, y1, x1 + self.cell_size, y1 + self.cell_size,
                    fill="black", outline=""
                )
                self.cells[(r, c)] = rect_id

        self.label_prediction = tk.Label(self.root, text="Draw a digit!", font=("Helvetica", 18, "bold"))
        self.label_prediction.pack(pady=5)

        self.btn_clear = tk.Button(self.root, text="Clear Canvas", command=self.clear_canvas, font=("Helvetica", 12))
        self.btn_clear.pack(pady=5)

    def paint(self, event):
        x, y = event.x, event.y
        if x < 0 or x >= self.canvas_size or y < 0 or y >= self.canvas_size:
            return

        # Draw a soft circular brush on the high-res (280x280) buffer
        brush_r = 12
        for dy in range(-brush_r, brush_r + 1):
            for dx in range(-brush_r, brush_r + 1):
                dist = math.sqrt(dx * dx + dy * dy)
                if dist <= brush_r:
                    intensity = max(0, 1.0 - dist / brush_r) * 255.0
                    ix, iy = x + dx, y + dy
                    if 0 <= ix < self.canvas_size and 0 <= iy < self.canvas_size:
                        self.high_res[iy, ix] = min(255.0, self.high_res[iy, ix] + intensity)

        # Update grid cells and visuals for cells under the brush
        cx, cy = x // self.cell_size, y // self.cell_size
        cell_r = 2
        for row in range(max(0, cy - cell_r), min(self.grid_size, cy + cell_r + 1)):
            for col in range(max(0, cx - cell_r), min(self.grid_size, cx + cell_r + 1)):
                block = self.high_res[row*10:(row+1)*10, col*10:(col+1)*10]
                val = block.mean() / 255.0
                self.grid[row, col] = val
                gray = int(val * 255)
                color = f'#{gray:02x}{gray:02x}{gray:02x}'
                self.canvas.itemconfig(self.cells[(row, col)], fill=color)

    def predict_digit(self, event=None):
        # Find bounding box of drawn content
        rows = np.any(self.high_res > 0, axis=1)
        cols = np.any(self.high_res > 0, axis=0)

        if not np.any(rows):
            self.label_prediction.config(text="Draw a digit!")
            return

        ymin, ymax = np.where(rows)[0][[0, -1]]
        xmin, xmax = np.where(cols)[0][[0, -1]]

        content_w = xmax - xmin + 1
        content_h = ymax - ymin + 1
        longer = max(content_w, content_h)
        side = int(longer * 1.4)

        # Center the square crop on the content
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        half = side / 2.0

        x1 = max(0, int(cx - half))
        y1 = max(0, int(cy - half))
        x2 = min(self.canvas_size, x1 + side)
        y2 = min(self.canvas_size, y1 + side)

        cropped_partial = self.high_res[y1:y2, x1:x2]

        # Pad to exact side x side if clipped at edges
        if cropped_partial.shape != (side, side):
            cropped = np.zeros((side, side), dtype=np.float32)
            r_off = (side - cropped_partial.shape[0]) // 2
            c_off = (side - cropped_partial.shape[1]) // 2
            cropped[r_off:r_off + cropped_partial.shape[0], c_off:c_off + cropped_partial.shape[1]] = cropped_partial
        else:
            cropped = cropped_partial

        # Resize to 28x28 via bilinear interpolation
        coords = np.linspace(0, side - 1, 28)
        src_coords = np.arange(side)

        temp = np.zeros((28, side), dtype=np.float32)
        for c in range(side):
            temp[:, c] = np.interp(coords, src_coords, cropped[:, c])

        resized = np.zeros((28, 28), dtype=np.float32)
        for r in range(28):
            resized[r, :] = np.interp(coords, src_coords, temp[r, :])

        flattened_normalized = resized.flatten() / 255.0
        drawing_matrix_gpu = cp.asarray(flattened_normalized)
        prediction, _, _ = nn.model(drawing_matrix_gpu, A, B, C)
        if cp.get_array_module(prediction) is cp:
            prediction = prediction.get()
        predicted_number = np.argmax(prediction)
        self.label_prediction.config(text=f"Prediction: {predicted_number}")

    def clear_canvas(self):
        self.high_res.fill(0)
        self.grid.fill(0)
        for (r, c), rect_id in self.cells.items():
            self.canvas.itemconfig(rect_id, fill="black")
        self.label_prediction.config(text="Draw a digit!")


root = tk.Tk()
app = DrawingApp(root)
root.mainloop()
