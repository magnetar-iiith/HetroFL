import torch
import torch.nn as nn
import torchvision.models as models

def get_mobilenetv2(num_classes=10):
    model = models.mobilenet_v2(weights=None)
    # Adapt for 32x32: change first layer stride to 1 if desired, but default structure works well enough, let's just change classifier
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model
