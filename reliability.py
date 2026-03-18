import numpy as np
from typing import List

def compute_reliability(binary_vectors: np.ndarray, person_ids: List[str]) -> np.ndarray:
    """
    Estimates the reliability of each bit using the bit flip rate across intra-class samples.
    Reliability is defined as (1 - BitFlipRate).
    
    Args:
        binary_vectors: Numpy array of shape (N, num_bits).
        person_ids: List of N strings/ints mapping each vector to a person.
        
    Returns:
        reliability_vector: Numpy array of shape (num_bits,)
    """
    num_bits = binary_vectors.shape[1]
    unique_ids = np.unique(person_ids)
    
    # For each bit, we calculate how often it flips for the same person
    # Bit Flip Rate (BFR) = Mean variance or mean distance from the person's average bit
    
    total_flips = np.zeros(num_bits)
    count = 0
    
    for pid in unique_ids:
        # Get all samples for this person
        indices = [i for i, x in enumerate(person_ids) if x == pid]
        if len(indices) < 2:
            continue # Need at least 2 samples per person to estimate reliability
            
        person_samples = binary_vectors[indices]
        
        # Calculate bit-wise variance/standard deviation as a proxy for flipping
        # Or more formally, the average XOR distance between all pairs in the class
        # But a faster way is: p_i = mean(bits) for this person. 
        # Flip Rate for bit j = 2 * p_ij * (1 - p_ij)
        p_person = np.mean(person_samples, axis=0)
        flip_rate_person = 2 * p_person * (1 - p_person)
        
        total_flips += flip_rate_person
        count += 1
        
    if count == 0:
        return np.ones(num_bits) # Default if no pairs available
        
    avg_flip_rate = total_flips / count
    reliability_vector = 1 - avg_flip_rate
    
    return reliability_vector

if __name__ == "__main__":
    # Test reliability
    bits = np.array([
        [1, 1, 0], [1, 0, 0], # Person 1: bit 1 flips
        [0, 1, 1], [0, 1, 0]  # Person 2: bit 2 flips
    ])
    pids = ["P1", "P1", "P2", "P2"]
    rel = compute_reliability(bits, pids)
    print("Reliability vector:", rel)
    # Bit 0: stable (1,1 then 0,0) -> High reliability
    # Bit 1 & 2: flip within a person -> Lower reliability
