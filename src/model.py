import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1, dilation=1, drop=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, 
                      padding=dilation, dilation=dilation),
            nn.GroupNorm(8, c_out), nn.SiLU(), nn.Dropout2d(drop),
            nn.Conv2d(c_out, c_out, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, c_out))
        self.skip = (nn.Identity() if (c_in == c_out and stride == 1)
                     else nn.Conv2d(c_in, c_out, 1, stride=stride))

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class ResNetDil(nn.Module):
    def __init__(self, c_in, c=48):
        super().__init__()
        self.stem = nn.Conv2d(c_in, c, 3, padding=1)
        self.blocks = nn.Sequential(*[
            ResBlock(c, c, dilation=d) for d in [1, 2, 4, 8, 4, 2, 1]
        ])
        self.head = nn.Conv2d(c, 1, 1)
        nn.init.constant_(self.head.bias, -4.5)

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))



# Define the original Simple CNN architecture.
# This model uses all 12 original input channels
# and serves as a neural network baseline.

class SimpleCNN(nn.Module):
    def __init__(self, in_channels=12, hidden_channels=32):
        super().__init__()

        # Initial convolutional layer.
        layers = [
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.ReLU()
        ]

        # Six convolutional layers without residual connections.
        for _ in range(6):
            layers += [
                nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
                nn.ReLU()
            ]

        # Output one logit for each pixel.
        layers.append(
            nn.Conv2d(hidden_channels, 1, kernel_size=1)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class DilatedCNN(nn.Module):
    def __init__(self, c_in, c=32):
        super().__init__()
        layers, prev = [], c_in
        for d in [1, 1, 2, 2, 3, 3, 1]:
            layers += [nn.Conv2d(prev, c, 3, padding=d, dilation=d), nn.ReLU()]
            prev = c
        self.net = nn.Sequential(*layers, nn.Conv2d(c, 1, 1))

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, c_in, c_out, drop=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.SiLU(),
            nn.Dropout2d(drop),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(8, c_out))
        self.skip = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))

class UNet(nn.Module):
    def __init__(self, c_in, c=32):
        super().__init__()
        w = [c, c * 2, c * 4, c * 8]
        self.down = nn.ModuleList([Block(a, b) for a, b in zip([c_in] + w[:-1], w)])
        self.up = nn.ModuleList([Block(w[i + 1] + w[i], w[i]) for i in (2, 1, 0)])
        self.head = nn.Conv2d(c, 1, 1)
        nn.init.constant_(self.head.bias, -4.5)   # start near the ~1% fire rate

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for block, skip in zip(self.up, skips[-2::-1]):
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], 1))
        return self.head(x)
class ResNetMatched(nn.Module):
    """
    Controlled ResNet baseline.

    Identical to ResNetDil except that every residual
    block uses a dilation rate of 1.
    """

    def __init__(self, c_in, c=48):
        super().__init__()

        # Same input projection as Dilated ResNet.
        self.stem = nn.Conv2d(
            c_in, c, 3, padding=1
        )

        # Keep all seven residual blocks.
        # Only disable dilated convolution.
        self.blocks = nn.Sequential(*[
            ResBlock(c, c, dilation=1)
            for _ in range(7)
        ])

        # Same output layer and bias initialization.
        self.head = nn.Conv2d(c, 1, 1)

        nn.init.constant_(self.head.bias, -4.5)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)

        return self.head(x)
