"""The classifier: a ResNet-18 with a new last layer."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .data import CLASSES

# From the output back to the input. The scrambling test follows this order.
LAYERS = ("fc", "layer4", "layer3", "layer2", "layer1", "conv1")


def build_model(pretrained=True):
    net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, len(CLASSES))
    return net
