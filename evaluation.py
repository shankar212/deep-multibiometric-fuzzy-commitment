import numpy as np
from typing import List, Tuple, Dict

def generate_pairs(vectors: np.ndarray, person_ids: List[str]) -> Tuple[List[float], List[float]]:
    """
    Generates genuine and impostor comparison scores (Hamming distances).
    
    Args:
        vectors: Biometric templates (N, D).
        person_ids: Corresponding person IDs for each template.
        
    Returns:
        genuine_scores: List of normalized Hamming distances for same-person pairs.
        impostor_scores: List of normalized Hamming distances for different-person pairs.
    """
    genuine_scores = []
    impostor_scores = []
    
    n = len(person_ids)
    num_bits = vectors.shape[1]
    
    for i in range(n):
        for j in range(i + 1, n):
            # Calculate normalized Hamming distance
            # XOR counts different bits, mean gives percentage
            dist = np.mean(vectors[i] != vectors[j])
            
            if person_ids[i] == person_ids[j]:
                genuine_scores.append(dist)
            else:
                impostor_scores.append(dist)
                
    return genuine_scores, impostor_scores

if __name__ == "__main__":
    # Test evaluation
    v = np.array([[1, 0, 0], [1, 0, 1], [0, 1, 1]])
    pours = ["A", "A", "B"]
    gen, imp = generate_pairs(v, pours)
    print("Genuine scores (HD):", gen)
    print("Impostor scores (HD):", imp)
