import os
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
from evaluation import generate_pairs
from fuzzy_commitment import enroll_fcs, verify_fcs
from bit_shuffling import entropy_reliability_shuffle, balanced_entropy_reliability_shuffle

# Set publication style
try:
    plt.style.use("seaborn-v0_8-paper")
except:
    # Fallback if seaborn style is not found
    plt.rcParams.update({'font.size': 11, 'font.family': 'serif', 'axes.grid': True})

def calculate_hamming_distance(t1: np.ndarray, t2: np.ndarray) -> float:
    return np.mean(t1 != t2)

def compute_biometric_metrics(genuine_scores: List[float], impostor_scores: List[float]) -> Tuple[np.ndarray, np.ndarray, float]:
    thresholds = np.linspace(0, 1, 1000)
    far = []
    frr = []
    
    gen_scores = np.array(genuine_scores)
    imp_scores = np.array(impostor_scores)
    
    for t in thresholds:
        far_val = np.mean(imp_scores < t)
        frr_val = np.mean(gen_scores >= t)
        far.append(far_val)
        frr.append(frr_val)
        
    far = np.array(far)
    frr = np.array(frr)
    gar = 1 - frr
    
    diff = far - frr
    idx = np.argmin(np.abs(diff))
    eer = (far[idx] + frr[idx]) / 2
    
    return far, gar, eer

def plot_publication_results(summary: List[Dict], results_dir: str):
    """
    Produces publication-ready plots for Main Comparison and Ablation Study.
    """
    # 1. Main Results Figure
    main_methods = ["concatenation", "interleaving", "random shuffle", "balanced entropy + reliability shuffle"]
    main_data = [s for s in summary if s['Method'] in main_methods]
    
    # Mapping for cleaner labels
    name_map = {
        "concatenation": "Concatenation",
        "interleaving": "Interleaving",
        "random shuffle": "Random Shuffle",
        "balanced entropy + reliability shuffle": "Proposed\n(Balanced)"
    }
    
    labels = [name_map[s['Method']] for s in main_data]
    krr_values = [s['KRR'] * 100 for s in main_data]
    
    # Professional color palette
    colors = ['#bdc3c7', '#2980b9', '#f39c12', '#c0392b'] # Proposed is Red
    
    plt.figure(figsize=(9, 6))
    bars = plt.bar(labels, krr_values, color=colors, edgecolor='black', linewidth=0.8)
    plt.ylabel('Key Reconstruction Rate (%)', fontweight='bold')
    plt.title('Key Reconstruction Rate (KRR) - Main Comparison', fontsize=14, pad=15)
    plt.ylim(0, 115)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1, f'{height:.1f}%', 
                 ha='center', va='bottom', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "krr_comparison.png"), dpi=300)
    plt.close()

    # 2. Ablation Study: Effect of Bit Distribution
    ablation_methods = ["biased entropy + reliability shuffle", "balanced entropy + reliability shuffle"]
    ablation_data = [s for s in summary if s['Method'] in ablation_methods]
    
    ab_labels = ["Biased\n(Clustered)", "Balanced\n(Proposed)"]
    ab_krr = [s['KRR'] * 100 for s in ablation_data]
    
    plt.figure(figsize=(6, 6))
    bars = plt.bar(ab_labels, ab_krr, color=['#95a5a6', '#c0392b'], edgecolor='black')
    plt.ylabel('Key Reconstruction Rate (%)', fontweight='bold')
    plt.title('Ablation: Impact of Bit Distribution', fontsize=12)
    plt.ylim(0, 115)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1, f'{height:.1f}%', 
                 ha='center', va='bottom', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "ablation_shuffle.png"), dpi=300)
    plt.close()

def run_fcs_simulation(templates: np.ndarray, labels: List[str], block_size: int = 64, t_bits: int = 8) -> float:
    unique_ids = np.unique(labels)
    success_count = 0
    total_comparisons = 0
    
    for pid in unique_ids:
        indices = [i for i, l in enumerate(labels) if l == pid]
        if len(indices) < 2:
            continue
            
        enroll_template = templates[indices[0]]
        # Simulating random secret key generation during enrollment
        secret_key = np.random.randint(0, 2, size=enroll_template.shape, dtype=np.uint8)
        helper_data = enroll_fcs(enroll_template, secret_key)
        
        for verify_idx in indices[1:]:
            verify_template = templates[verify_idx]
            # Key Reconstruction
            reconstructed_key = np.bitwise_xor(verify_template, helper_data)
            # ECC Decoding Simulation
            success = verify_fcs(reconstructed_key, helper_data, secret_key, t_bits, block_size)
            if success:
                success_count += 1
            total_comparisons += 1
            
    return success_count / total_comparisons if total_comparisons > 0 else 0.0

def run_experiment(fused_templates: np.ndarray, 
                   labels: List[str], 
                   method_name: str, 
                   entropy: np.ndarray = None, 
                   reliability: np.ndarray = None) -> Dict:
    num_bits = fused_templates.shape[1]
    
    # Bit Shuffling Phase
    if method_name == "concatenation":
        templates = fused_templates.copy()
    elif method_name == "interleaving":
        half = num_bits // 2
        idx = np.empty(num_bits, dtype=int)
        idx[0::2] = np.arange(half)
        idx[1::2] = np.arange(half, num_bits)
        templates = fused_templates[:, idx]
    elif method_name == "random shuffle":
        np.random.seed(42)
        idx = np.random.permutation(num_bits)
        templates = fused_vectors[:, idx] if 'fused_vectors' in locals() else fused_templates[:, idx]
    elif method_name == "biased entropy + reliability shuffle":
        templates, _ = entropy_reliability_shuffle(fused_templates, entropy, reliability)
    elif method_name == "balanced entropy + reliability shuffle":
        templates, _ = balanced_entropy_reliability_shuffle(fused_templates, entropy, reliability, block_size=64)
    else:
        templates = fused_templates.copy()
    
    # Biometric metrics
    gen_scores, imp_scores = generate_pairs(templates, labels)
    _, _, eer = compute_biometric_metrics(gen_scores, imp_scores)
    # KRR metrics
    krr = run_fcs_simulation(templates, labels)
    
    return {"Method": method_name, "EER": eer, "KRR": krr}

def run_evaluation_suite(fused_templates: np.ndarray, 
                         labels: List[str], 
                         entropy: np.ndarray, 
                         reliability: np.ndarray):
    methods = [
        "concatenation",
        "interleaving",
        "random shuffle",
        "biased entropy + reliability shuffle",
        "balanced entropy + reliability shuffle"
    ]
    
    summary = []
    print("\n--- Running Research Evaluation Suite ---")
    for method in methods:
        print(f"Evaluating: {method}...")
        res = run_experiment(fused_templates, labels, method, entropy, reliability)
        summary.append(res)
        
    print("\n" + "="*70)
    print(f"{'Method/Strategy':<40} | {'EER':<8} | {'KRR (%)':<10}")
    print("-" * 70)
    for s in summary:
        print(f"{s['Method']:<40} | {s['EER']:<8.4f} | {s['KRR']*100:<10.2f}")
    print("="*70)
    
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    plot_publication_results(summary, results_dir)
    print(f"Publication-quality plots generated in '{results_dir}/'.")

if __name__ == "__main__":
    # Smoke test
    N, D = 40, 1024
    dummy_templates = (np.random.rand(N, D) > 0.5).astype(np.uint8)
    dummy_labels = [str(i // 4) for i in range(N)] 
    dummy_ent = np.random.rand(D)
    dummy_rel = np.random.rand(D)
    run_evaluation_suite(dummy_templates, dummy_labels, dummy_ent, dummy_rel)
