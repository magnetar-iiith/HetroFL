from .resnet import get_resnet18
from .mobilenet import get_mobilenetv2
from .shufflenet import get_shufflenetv2

def get_model(tier, num_classes=10):
    if tier == "resnet18":
        return get_resnet18(num_classes)
    elif tier == "mobilenetv2":
        return get_mobilenetv2(num_classes)
    elif tier == "shufflenetv2":
        return get_shufflenetv2(num_classes)
    else:
        raise ValueError(f"Unknown tier {tier}")
