import torch
import torch.nn as nn
import torchvision.models as models
import timm

def get_model(model_name="mobilenet_v3", num_classes=45, pretrained=True):
    if model_name == "mobilenet_v3":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        
    elif model_name == "swin_tiny":
        model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=pretrained, num_classes=num_classes)
        
    else:
        raise ValueError(f"Unknown model name: {model_name}")
        
    return model