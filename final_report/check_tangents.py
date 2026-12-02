# Verify the five-step JVP pattern used by check_directions.py on a known linear map.
# Run in a PyTorch environment; no checkpoint, CUDA, pandas, or Loopscape required.
# Tests chronological propagation, damping, and finite differences independently.
import torch
from torch.func import jvp

A = torch.tensor([[0.8, 0.3], [0.0, 1.2]], dtype=torch.float64)
etas = [1.0, 0.9, 0.8, 0.7, 0.6]
H = torch.tensor([0.4, -0.2], dtype=torch.float64)
u = torch.tensor([0.6, 0.8], dtype=torch.float64)
v = u.clone()
P = torch.eye(2, dtype=torch.float64)

def update(state):
    return state + eta * (A @ state - state)

for eta in etas:
    H, v = jvp(update, (H,), (v,))
    P = ((1-eta)*torch.eye(2, dtype=A.dtype) + eta*A) @ P
torch.testing.assert_close(v, P @ u, atol=1e-12, rtol=1e-12)
epsilon = 1e-5
plus = torch.tensor([0.4, -0.2], dtype=torch.float64) + epsilon*u
minus = torch.tensor([0.4, -0.2], dtype=torch.float64) - epsilon*u
for eta in etas:
    plus, minus = update(plus), update(minus)
torch.testing.assert_close((plus-minus)/(2*epsilon), v, atol=1e-10, rtol=1e-10)
print('Passed: five-step damped JVP agrees with exact matrix product and finite differences.')
