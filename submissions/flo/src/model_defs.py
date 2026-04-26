import torch
import torch.nn as nn

class TriageHead(nn.Module):
    def __init__(self):
        super().__init__()
        # 384 is the embedding dimension for TerraMind-Small
        self.net = nn.Sequential(
            nn.Linear(384, 64),
            nn.ReLU(),
            nn.Linear(64, 2) # [Discard, Analyze]
        )
        
    def forward(self, x):
        return self.net(x)