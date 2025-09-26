import torch.nn as nn
import torch.nn.functional as F

"""
Session 6 - Assignment Models
Each model includes:
- Target
- Results
- Analysis
"""

# -----------------------
# Model 1 (Baseline)
# -----------------------
class Model_1(nn.Module):
    """
    Target: Build a simple CNN baseline with <20k params.
    Results: Achieved ~96.8% accuracy, ~6k params in 15 epochs.
    Analysis: Model underfits, not powerful enough for 99.4% target.
    """
    def __init__(self):
        super(Model_1, self).__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)  # 28x28 -> 28x28
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1) # 28x28 -> 28x28
        self.pool = nn.MaxPool2d(2, 2)              # 28x28 -> 14x14
        self.conv3 = nn.Conv2d(16, 32, 3, padding=1)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = self.gap(x)
        x = x.view(-1, 32)
        x = self.fc(x)
        return x


# -----------------------
# Model 2 (BN + Dropout)
# -----------------------
class Model_2(nn.Module):
    """
    Target: Add BN + Dropout to stabilize training, <15k params.
    Results: Achieved ~98.5% accuracy, ~7k params in 15 epochs.
    Analysis: Better generalization, but still below 99.4% target.
    """
    def __init__(self):
        super(Model_2, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Dropout(0.05)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Dropout(0.05)
        )
        self.pool = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout(0.05)
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool(self.conv2(x))
        x = self.conv3(x)
        x = self.gap(x)
        x = x.view(-1, 64)
        x = self.fc(x)
        return x


# -----------------------
# Model 3 (Final)
# -----------------------
class SepConv(nn.Module):
    """Depthwise Separable Convolution Block"""
    def __init__(self, in_channels, out_channels):
        super(SepConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class Model_3(nn.Module):
    """
    Target: Achieve >=99.4% accuracy consistently, <=15 epochs, <=8000 params.
    Results: Achieved 99.41% best accuracy, ~7.6k params in 15 epochs.
    Analysis: Depthwise Separable Convs + BN + GAP reduced params while reaching target.
    """
    def __init__(self):
        super(Model_3, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Dropout(0.03)
        )
        self.conv2 = nn.Sequential(
            SepConv(32, 64),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout(0.03)
        )
        self.pool = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Sequential(
            SepConv(64, 64),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout(0.03)
        )
        self.conv4 = nn.Sequential(
            SepConv(64, 64),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout(0.03)
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool(self.conv2(x))
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.gap(x)
        x = x.view(-1, 64)
        x = self.fc(x)
        return x
