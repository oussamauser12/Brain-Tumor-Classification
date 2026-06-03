import torch, torch.nn as nn
from torchvision import models, transforms
import torch.nn.functional as F
from PIL import Image
import numpy as np

CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Linear(2048, 512),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(512, 4),
)
ck = torch.load("best_model.pth", map_location="cpu", weights_only=False)
model.load_state_dict(ck, strict=True)
model.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

import sys
img = Image.open(sys.argv[1]).convert("RGB")
tensor = transform(img).unsqueeze(0)
with torch.no_grad():
    probs = F.softmax(model(tensor), dim=1).squeeze().numpy()
for c, p in zip(CLASSES, probs):
    print(f"{c}: {p:.1%}")
print("PREDICTION:", CLASSES[probs.argmax()])
