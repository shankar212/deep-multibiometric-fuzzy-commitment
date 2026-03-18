import numpy as np

def concatenate_features(fingerprint_binary: np.ndarray, iris_binary: np.ndarray) -> np.ndarray:
    """
    Concatenates fingerprint and iris binary vectors to create a fused vector.
    
    In a research setting, this assumes that the number of samples for both 
    modalities matches or is aligned by person_id. If shapes differ, 
    this simple implementation will raise an error, prompting proper alignment.
    
    Args:
        fingerprint_binary: Numpy array of shape (N, 512).
        iris_binary: Numpy array of shape (N, 512).
        
    Returns:
        fused_vectors: Numpy array of shape (N, 1024).
    """
    if fingerprint_binary.shape[0] != iris_binary.shape[0]:
        raise ValueError(f"Sample count mismatch: {fingerprint_binary.shape[0]} != {iris_binary.shape[0]}. "
                         "Please ensure datasets are aligned by Person ID.")
                         
    fused_vectors = np.concatenate([fingerprint_binary, iris_binary], axis=1)
    return fused_vectors

if __name__ == "__main__":
    # Test fusion
    f1 = np.ones((5, 512))
    f2 = np.zeros((5, 512))
    fused = concatenate_features(f1, f2)
    print(f"Fused shape: {fused.shape}") # Should be (5, 1024)
