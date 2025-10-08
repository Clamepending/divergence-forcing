
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from models import DiT

AutoregressiveModel = DiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16)

print("Autoregressive model created successfully!")
print(f"Model parameters: {sum(p.numel() for p in AutoregressiveModel.parameters()):,}")