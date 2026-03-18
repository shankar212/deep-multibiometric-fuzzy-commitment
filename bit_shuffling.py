import numpy as np
from typing import Tuple

def balanced_entropy_reliability_shuffle(fused_vectors: np.ndarray, 
                                         entropy: np.ndarray, 
                                         reliability: np.ndarray, 
                                         block_size: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """
    Implements a balanced block-aware bit shuffling algorithm.
    
    The primary goal of this algorithm is to prevent "error clustering" within 
    Error Correction Code (ECC) blocks. By distributing bits with different 
    reliability levels cyclically across all blocks, we ensure that no single 
    block is overwhelmed by too many unstable bits, thus maximizing the overall 
    Key Reconstruction Rate (KRR).

    Algorithm:
    1. Sort bits globally by their reliability (most stable bits first).
    2. Assign these bits to ECC blocks in a round-robin (cyclic) fashion.
    3. Generate the resulting permutation index.
    
    Args:
        fused_vectors (np.ndarray): Fused binary vectors of shape (N, num_bits).
        entropy (np.ndarray): Entropy vector for each bit.
        reliability (np.ndarray): Reliability (stability) vector for each bit.
        block_size (int): The size of the ECC blocks (typical for FCS is 64 or 128).
        
    Returns:
        shuffled_vectors (np.ndarray): Permuted bit templates.
        permutation_indices (np.ndarray): The index mapping used for the shuffle.
    """
    num_bits = fused_vectors.shape[1]
    num_blocks = num_bits // block_size
    
    # 1. Rank bits globally by reliability (highest reliability index first)
    # We use reliability as the primary factor for cryptographic stability.
    sorted_indices = np.argsort(reliability)[::-1]
    
    # 2. Distribute bits cyclically across blocks to balance error distribution
    # Permutation map: new_position -> original_position
    permutation_indices = np.zeros(num_bits, dtype=int)
    
    for i, orig_idx in enumerate(sorted_indices):
        # block_idx determines which ECC block the bit goes into (round-robin)
        # pos_in_block determines the index within that specific block
        block_idx = i % num_blocks
        pos_in_block = i // num_blocks
        
        # Ensure we don't exceed the total bit count (safety for non-multiples)
        if pos_in_block < block_size:
            new_idx = block_idx * block_size + pos_in_block
            permutation_indices[new_idx] = orig_idx
            
    # Apply the balanced permutation to the templates
    shuffled_vectors = fused_vectors[:, permutation_indices]
    
    return shuffled_vectors, permutation_indices

def entropy_reliability_shuffle(fused_vectors: np.ndarray, 
                               entropy: np.ndarray, 
                               reliability: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Implements standard (biased) entropy- and reliability-aware bit shuffling.
    
    This method sorts bits globally by a combined score of entropy and reliability.
    While it improves matching performance, it can cause error clustering, which 
    is detrimental to Fuzzy Commitment Scheme (FCS) decoding.
    """
    score = entropy * (1 - reliability)
    # Sort indices by score in descending order (highest score first)
    permutation_indices = np.argsort(score)[::-1]
    
    # Apply permutation to columns
    shuffled_vectors = fused_vectors[:, permutation_indices]
    
    return shuffled_vectors, permutation_indices

if __name__ == "__main__":
    # Unit test for balanced shuffling
    N, D = 2, 128
    vectors = np.random.randint(0, 2, (N, D))
    ent = np.random.rand(D)
    rel = np.random.rand(D)
    
    shuffled, indices = balanced_entropy_reliability_shuffle(vectors, ent, rel, block_size=64)
    print(f"Balanced Shuffling Verification:")
    print(f"Input shape: {vectors.shape} -> Output shape: {shuffled.shape}")
    print(f"Permutation indices (first 10): {indices[:10]}")
    assert len(np.unique(indices)) == D, "Permutation must include all unique bit indices."
