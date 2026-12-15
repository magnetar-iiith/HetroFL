import torch
import torch.nn as nn
import torchvision.models as models

def get_shufflenetv2(num_classes=10):
    model = models.shufflenet_v2_x0_5(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
