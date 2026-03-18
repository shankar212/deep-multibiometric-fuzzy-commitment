import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from typing import List

class ResNetFeatureExtractor:
    def __init__(self):
        # Load pretrained ResNet18
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # Remove the final fully connected layer to get 512-D features
        # ResNet18's last layer before FC is a global average pooling layer which outputs 512 channels
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model.eval()
        
        # Image preprocessing
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # Use GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def extract_features(self, image_paths: List[str]) -> np.ndarray:
        """
        Extracts 512-dimensional features for a list of images.
        """
        features = []
        with torch.no_grad():
            for img_path in image_paths:
                try:
                    # Open image and ensure it's RGB
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = self.preprocess(img).unsqueeze(0).to(self.device)
                    
                    # Forward pass
                    feat = self.model(img_tensor)
                    # Reshape from (1, 512, 1, 1) to (512,)
                    feat = feat.view(feat.size(0), -1).cpu().numpy()
                    features.append(feat)
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    # Append zeros if there's an error to maintain index alignment, 
                    # or handle as per research requirements
                    features.append(np.zeros((1, 512)))
        
        return np.vstack(features) if features else np.array([])

if __name__ == "__main__":
    # Quick sanity check
    extractor = ResNetFeatureExtractor()
    print(f"Model loaded and running on {extractor.device}")
