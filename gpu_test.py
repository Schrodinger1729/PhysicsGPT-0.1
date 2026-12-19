
import torch
import time

# Check GPU
print("GPU:", torch.cuda.get_device_name(0))

# Create two large matrices on GPU
a = torch.randn(5000, 5000, device="cuda")
b = torch.randn(5000, 5000, device="cuda")

# Synchronize GPU
torch.cuda.synchronize()

start = time.time()

# Matrix multiplication
c = torch.matmul(a, b)

torch.cuda.synchronize()

end = time.time()

print("Calculation completed!")
print("Result shape:", c.shape)
print("GPU calculation time:", round(end - start, 3), "seconds")
print("GPU memory allocated:",
      round(torch.cuda.memory_allocated() / 1024**2, 2), "MB")
