"""
Stochastic Gradient Descent (SGD) — NumPy Implementation vs PyTorch Verification
Author: Ahmed Yakout
"""

import numpy as np
import torch

# 1 NumPy SGD Implementation
class NumpySGD:
    def __init__(self, lr=0.01):
        # Store the learning rate from the constructor
        self.lr = lr

    def update(self, w, b, dw, db):
        # Standard update rule as taken in class: w = w - (lr * gradient)
        w = w - (self.lr * dw)
        b = b - (self.lr * db)
        return w, b

# 2 PyTorch SGD Implementation
class PyTorchSGD:
    def __init__(self, params, lr=0.01):
        self.params = list(params)
        self.lr = lr

    def zero_grad(self):
        for param in self.params:
            if param.grad is not None:
                param.grad.zero_()

    def step(self):
        with torch.no_grad():
            for param in self.params:
                if param.grad is not None:
                    param -= self.lr * param.grad

# 3 Simple Test Case (Linear Regression)
def main():
    # Synthetic Data: y = 2x + 1
    X_val = np.array([[1], [2], [3], [4]], dtype=np.float32)
    y_val = np.array([[3], [5], [7], [9]], dtype=np.float32)

    # NumPy Section 
    print("Testing NumPy SGD...")
    # Initialize weights and bias with 0s
    w_np = np.zeros((1, 1), dtype=np.float32)
    b_np = np.zeros(1, dtype=np.float32)
    
    np_opt = NumpySGD(lr=0.01)

    for epoch in range(100):
        # Forward pass
        y_pred = np.dot(X_val, w_np) + b_np
        # Calculate manual gradients for Mean Squared Error
        m = X_val.shape[0]
        error = y_pred - y_val
        dw = (2/m) * np.dot(X_val.T, error)
        db = (2/m) * np.sum(error)
        
        # Update
        w_np, b_np = np_opt.update(w_np, b_np, dw, db)
        

    print(f"NumPy Results -> w: {w_np[0][0]:.4f}, b: {b_np[0]:.4f}\n")


    #  PyTorch Section
    print("Testing PyTorch SGD...")
    x_tensor = torch.from_numpy(X_val)
    y_tensor = torch.from_numpy(y_val)

    # Initialize weights as tensors with requires grad=True
    w_pt = torch.zeros((1, 1), requires_grad=True)
    b_pt = torch.zeros(1, requires_grad=True)

    pt_opt = PyTorchSGD([w_pt, b_pt], lr=0.01)

    for epoch in range(100):
        # Forward pass
        predictions = torch.matmul(x_tensor, w_pt) + b_pt
        
        # Compute MSE loss
        loss = torch.mean((predictions - y_tensor)**2)
        
        # Backward pass using autograd
        loss.backward()
        
        # Step and Zero grad
        pt_opt.step()
        pt_opt.zero_grad()

    print(f"PyTorch Results -> w: {w_pt.item():.4f}, b: {b_pt.item():.4f}")

if __name__ == "__main__":
    main()