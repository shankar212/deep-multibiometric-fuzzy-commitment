import numpy as np

def compute_entropy(binary_vectors: np.ndarray) -> np.ndarray:
    """
    Computes the entropy of each bit across the dataset.
    Formula: H(p) = -p*log2(p) - (1-p)*log2(1-p)
    
    Args:
        binary_vectors: Numpy array of shape (N, num_bits) with values {0, 1}.
        
    Returns:
        entropy_vector: Numpy array of shape (num_bits,)
    """
    # p is the probability of bit being 1 at each position
    p = np.mean(binary_vectors, axis=0)
    
    # Clip p to avoid log(0)
    p = np.clip(p, 1e-10, 1 - 1e-10)
    
    entropy_vector = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    return entropy_vector

if __name__ == "__main__":
    # Test entropy
    # Bit 0: all 0, Bit 1: all 1, Bit 2: half 0 half 1
    test_bits = np.array([[0, 1, 0], [0, 1, 1], [0, 1, 0], [0, 1, 1]])
    entropy = compute_entropy(test_bits)
    print("Entropy vector:", entropy) # Should be low for 0/1 and high (1.0) for 2
