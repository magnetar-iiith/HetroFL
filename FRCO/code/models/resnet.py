import torch
import torch.nn as nn
import torchvision.models as models

def get_resnet18(num_classes=10):
    model = models.resnet18(weights=None)
    # Adapt for 32x32
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
