import os
import numpy as np
from load_datasets import load_fingerprint_dataset, load_iris_dataset
from feature_extraction import ResNetFeatureExtractor
from binarization import binarize_features
from fusion import concatenate_features
from entropy import compute_entropy
from reliability import compute_reliability
from bit_shuffling import balanced_entropy_reliability_shuffle
from experiments import run_evaluation_suite

def automated_validation(fused_vectors: np.ndarray, summary: list = None):
    """
    Performs critical checks to ensure the research pipeline is correct.
    """
    print("\n--- Automated Validation Checks ---")
    
    # Check 1: Binary Constraints
    unique_vals = np.unique(fused_vectors)
    assert np.all(np.isin(unique_vals, [0, 1])), f"Non-binary values found: {unique_vals}"
    print("[PASS] Templates are binary {0, 1}.")
    
    # Check 2: Fusion Dimensions
    assert fused_vectors.shape[1] == 1024, f"Fusion dimension error: {fused_vectors.shape[1]} bits."
    print("[PASS] Fused vector dimension is exactly 1024 bits.")
    
    if summary:
        # Check 3: Baseline Performance Check
        # Expectation: concatenation (baseline) should have very high KRR (≈98-99.9%)
        concat_res = next((s for s in summary if s['Method'] == 'concatenation'), None)
        if concat_res:
            krr_percent = concat_res['KRR'] * 100
            print(f"Info: Baseline (Concatenation) KRR is {krr_percent:.2f}%")
            if krr_percent < 95.0:
                print("[WARNING] Baseline KRR is lower than typical research benchmarks.")
            else:
                print("[PASS] Baseline performance is within research expectations.")

def main():
    # 1. Setup paths
    base_data_dir = "data"
    fingerprint_path = os.path.join(base_data_dir, "fingerprint_dataset")
    iris_path = os.path.join(base_data_dir, "iris_dataset")
    
    # 2. Limit to default subjects (600)
    print(f"--- 1. Loading Datasets ---")
    fp_data = load_fingerprint_dataset(fingerprint_path)
    iris_data = load_iris_dataset(iris_path)
    
    fp_persons = len(set(p for _, p in fp_data))
    iris_persons = len(set(p for _, p in iris_data))
    
    assert fp_persons == iris_persons, f"Mismatch in number of subjects! Fingerprint: {fp_persons}, Iris: {iris_persons}"
    print(f"Using {fp_persons} aligned subjects for multi-biometric fusion")
    print(f"Loaded {len(fp_data)} Fingerprint images and {len(iris_data)} Iris images.")
    
    # 3. Extraction
    print("\n--- 2. Extracting Deep Features (ResNet18) ---")
    extractor = ResNetFeatureExtractor()
    fp_features = extractor.extract_features([item[0] for item in fp_data])
    iris_features = extractor.extract_features([item[0] for item in iris_data])
    
    # 4. Binarization
    print("\n--- 3. Binarization ---")
    fp_binary = binarize_features(fp_features)
    iris_binary = binarize_features(iris_features)
    
    # 5. Fusion
    print("\n--- 4. Feature-Level Fusion ---")
    min_samples = min(len(fp_binary), len(iris_binary))
    fused_vectors = concatenate_features(fp_binary[:min_samples], iris_binary[:min_samples])
    fused_labels = [item[1] for item in fp_data][:min_samples]
    
    # 6. Statistical Analysis
    print("\n--- 5. Computing Entropy and Reliability ---")
    entropy_vec = compute_entropy(fused_vectors)
    reliability_vec = compute_reliability(fused_vectors, fused_labels)
    
    # 7. Automated Validation (Initial)
    automated_validation(fused_vectors)
    
    # 8. Experimental Evaluation Suite
    print("\n--- 6. Running Comparative Experiments ---")
    run_evaluation_suite(fused_vectors, fused_labels, entropy_vec, reliability_vec)
    
    print("\n--- Full Research Pipeline Complete ---")

if __name__ == "__main__":
    main()
