import numpy as np

def binarize_features(features: np.ndarray) -> np.ndarray:
    """
    Converts floating-point feature vectors into binary vectors using zero-threshold binarization.
    
    Args:
        features: Numpy array of shape (N, D) containing floating-point features.
        
    Returns:
        binary_features: Numpy array of shape (N, D) with values {0, 1}.
    """
    # Zero-threshold binarization: 1 if feature > 0, else 0
    binary_features = (features > 0).astype(np.uint8)
    return binary_features

if __name__ == "__main__":
    # Test binarization
    test_features = np.array([[0.5, -0.2, 0.1], [-0.1, 0.8, -0.5]])
    binary = binarize_features(test_features)
    print("Test features:\n", test_features)
    print("Binarized features:\n", binary)
