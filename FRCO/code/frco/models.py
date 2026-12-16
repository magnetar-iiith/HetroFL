"""Heterogeneous client architectures with a common feature/head interface.

Every client model is   x -> body(x) -> [neck] -> features -> head -> logits.
  * `feature_dim: 0`  : no neck; feature width depends on the architecture
                        (ResNet-18 512, MobileNetV2 1280, ShuffleNetV2 1024, CNNs 256/128/64).
  * `feature_dim: d`  : a Linear neck maps every architecture to a common width d, as in
                        HtFLlib (Zhang et al., 2025). Needed by methods that share
                        feature-space objects across architectures (FedProto with global
                        prototypes, FedGH, FedTGP). Use the same value for every method in a
                        comparison so that all methods train identical architectures.

Tier presets
  * "paper": ResNet-18 / MobileNetV2 / ShuffleNetV2-x0.5 with CIFAR stems
  * "small": three plain CNNs of different width/depth (~50x cheaper)
"""
import torch.nn as nn

TIER_PRESETS = {
    "paper": ["resnet18", "mobilenetv2", "shufflenetv2"],
    "small": ["cnn_l", "cnn_m", "cnn_s"],
}


class HetNet(nn.Module):
    def __init__(self, body, raw_dim, num_classes, feature_dim=0):
        super().__init__()
        self.body = body
        self.neck = nn.Linear(raw_dim, feature_dim) if feature_dim else nn.Identity()
        self.feat_dim = feature_dim or raw_dim
        self.head = nn.Linear(self.feat_dim, num_classes)

    def features(self, x):
        return self.neck(self.body(x))

    def forward(self, x, return_features=False):
        f = self.features(x)
        out = self.head(f)
        return (out, f) if return_features else out


def _resnet18(cifar_stem):
    import torchvision.models as tvm
    m = tvm.resnet18(weights=None)
    if cifar_stem:
        m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
    m.fc = nn.Identity()
    return m, 512


def _mobilenetv2(cifar_stem):
    import torchvision.models as tvm
    m = tvm.mobilenet_v2(weights=None)
    if cifar_stem:
        m.features[0][0].stride = (1, 1)
        m.features[2].conv[1][0].stride = (1, 1)
    m.classifier = nn.Identity()
    return m, 1280


def _shufflenetv2(cifar_stem):
    import torchvision.models as tvm
    m = tvm.shufflenet_v2_x0_5(weights=None)
    if cifar_stem:
        m.conv1[0].stride = (1, 1)
        m.maxpool = nn.Identity()
    m.fc = nn.Identity()
    return m, 1024


def _cnn(widths, fc):
    layers, c_in = [], 3
    for w in widths:
        layers += [nn.Conv2d(c_in, w, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        c_in = w
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, fc), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers), fc


_BODIES = {
    "resnet18": _resnet18,
    "mobilenetv2": _mobilenetv2,
    "shufflenetv2": _shufflenetv2,
    "cnn_l": lambda s: _cnn([64, 128, 256], 256),
    "cnn_m": lambda s: _cnn([32, 64, 128], 128),
    "cnn_s": lambda s: _cnn([16, 32], 64),
}


def get_model(arch, num_classes, cifar_stem=True, feature_dim=0):
    if arch not in _BODIES:
        raise ValueError(f"unknown architecture {arch}")
    body, raw = _BODIES[arch](cifar_stem)
    return HetNet(body, raw, num_classes, feature_dim)


def assign_tiers(num_clients, preset="paper", layout="blocks"):
    names = TIER_PRESETS[preset] if preset in TIER_PRESETS else preset.split(",")
    if layout == "cycle":
        return [names[i % len(names)] for i in range(num_clients)]
    out, q, r = [], num_clients // len(names), num_clients % len(names)
    for j, n in enumerate(names):
        out += [n] * (q + (1 if j < r else 0))
    return out


def count_macs(model, input_shape=(1, 3, 32, 32)):
    """Multiply-accumulates of one forward pass of one sample (Conv2d + Linear only)."""
    import torch
    macs = [0]

    def conv_hook(m, inp, out):
        k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
        macs[0] += out.numel() // out.shape[0] * k

    def lin_hook(m, inp, out):
        macs[0] += m.in_features * m.out_features

    hs = []
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hs.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hs.append(mod.register_forward_hook(lin_hook))
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        model(torch.zeros(*input_shape, device=dev))
    model.train(was)
    for h in hs:
        h.remove()
    return macs[0]
