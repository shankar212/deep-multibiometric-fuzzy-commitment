import numpy as np
from typing import Tuple

class FuzzyCommitment:
    """
    Simulates a Fuzzy Commitment Scheme (FCS) using a block-based 
    Error Correction Code (ECC) model.
    """
    def __init__(self, block_size: int = 64, t_bits: int = 8):
        self.block_size = block_size
        self.t_bits = t_bits

    def enroll(self, template: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Generate random key
        secret_key = np.random.randint(0, 2, size=template.shape, dtype=np.uint8)
        # Helper Data = Template XOR Key
        helper_data = np.bitwise_xor(template, secret_key)
        return secret_key, helper_data

    def verify(self, query_template: np.ndarray, helper_data: np.ndarray, original_key: np.ndarray) -> bool:
        # Reconstruct noisy key
        reconstructed_noisy_key = np.bitwise_xor(query_template, helper_data)
        return verify_fcs(reconstructed_noisy_key, helper_data, original_key, self.t_bits, self.block_size)

def ecc_decode_block_sim(noisy_key_block: np.ndarray, 
                         original_key_block: np.ndarray, 
                         t_bits: int) -> bool:
    """
    Simulates Error Correction decoding for a single block.
    
    Args:
        noisy_key_block: The noisy reconstructed key bits for this block.
        original_key_block: The original secret key bits for reference.
        t_bits: Maximum number of errors correctable in this block.
        
    Returns:
        bool: True if number of errors <= t_bits (successful decoding).
    """
    num_errors = np.sum(noisy_key_block != original_key_block)
    return num_errors <= t_bits

def enroll_fcs(template: np.ndarray, secret_key: np.ndarray) -> np.ndarray:
    """
    Performs FCS enrollment by generating helper data.
    Helper Data = Template XOR Encoded_Secret_Key.
    
    Args:
        template: Binary biometric template.
        secret_key: Random binary key.
        
    Returns:
        helper_data: The helper data string (vault).
    """
    return np.bitwise_xor(template, secret_key)

def verify_fcs(reconstructed_noisy_key: np.ndarray, 
               helper_data: np.ndarray, 
               original_key: np.ndarray, 
               t_bits: int, 
               block_size: int) -> bool:
    """
    Performs FCS verification using block-based ECC decoding.
    The template is divided into fixed-size blocks. Decoding succeeds 
    only if EVERY block has a number of errors within the ECC capacity (t).
    
    Args:
        reconstructed_noisy_key: The key reconstructed from query template and helper data.
        helper_data: The stored helper data (used for parity if real ECC were used).
        original_key: The original key for validation.
        t_bits: Correction capacity per block.
        block_size: ECC block size.
        
    Returns:
        bool: True if the full key is successfully reconstructed.
    """
    num_bits = len(reconstructed_noisy_key)
    num_blocks = num_bits // block_size
    
    for i in range(num_blocks):
        start = i * block_size
        end = (i + 1) * block_size
        
        block_noisy = reconstructed_noisy_key[start:end]
        block_original = original_key[start:end]
        
        if not ecc_decode_block_sim(block_noisy, block_original, t_bits):
            return False
            
    return True

if __name__ == "__main__":
    # Test Standalone Functions
    size = 1024
    template = np.random.randint(0, 2, size, dtype=np.uint8)
    key = np.random.randint(0, 2, size, dtype=np.uint8)
    
    helper = enroll_fcs(template, key)
    
    # 1. Perfect Match
    success = verify_fcs(np.bitwise_xor(template, helper), helper, key, t_bits=8, block_size=64)
    print(f"Perfect match success: {success}")
    
    # 2. Correctable error (1 error per block)
    noisy_template = template.copy()
    for i in range(16): # 16 blocks of 64
        noisy_template[i*64] = 1 - noisy_template[i*64]
    
    noisy_key = np.bitwise_xor(noisy_template, helper)
    success_corr = verify_fcs(noisy_key, helper, key, t_bits=8, block_size=64)
    print(f"Correctable errors success (1 per block): {success_corr}")
