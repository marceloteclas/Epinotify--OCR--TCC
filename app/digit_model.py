import torch.nn as nn


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(
                1,
                32,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                64 * 7 * 7,
                128,
            ),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(
                128,
                10,
            ),
        )

    def forward(self, imagem):
        caracteristicas = self.features(
            imagem
        )

        return self.classifier(
            caracteristicas
        )