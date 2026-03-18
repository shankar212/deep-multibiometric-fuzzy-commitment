# Deep Multi-Biometric Fuzzy Commitment System using Entropy and Reliability-Aware Bit Shuffling

> 🛡️ **Enhancing biometric cryptosystem security through intelligent, reliability-aware bit distribution.**

## 📖 Overview
This project presents a novel approach to securing multi-biometric templates within a Fuzzy Commitment Scheme (FCS). By extracting deep features from fingerprint and iris modalities using a pretrained ResNet18 model, we generate a robust 1024-bit fused template. Our core contribution is an advanced **balanced entropy- and reliability-aware bit shuffling algorithm**. This method strategically distributes highly reliable bits to prevent ECC "error clustering," drastically improving the Key Reconstruction Rate (KRR) without degrading biometric matching performance.

## ✨ Features
- 👁️ **Multi-Modal Fusion**: fingerprint and iris biometric integration.
- 🧠 **Deep Feature Extraction**: Pretrained ResNet18 yields highly discriminative 512-d feature vectors.
- 🔢 **Zero-Threshold Binarization**: Seamless conversion from floating-point vectors to binary biometric space.
- 📊 **Statistical Bit Scoring**: Granular entropy and reliability computation for every template bit.
- 🔀 **Balanced Block-Aware Bit Shuffling**: Smart, cyclic distribution of bits across ECC blocks to prevent localized decoding failures.
- 🔐 **Fuzzy Commitment Scheme (FCS)**: Built-in, block-based ECC simulation for vault enrollment and cryptographic key recovery.

## 🏗️ System Architecture

```text
[Fingerprint] --> (ResNet18) --> [512-bit Vector] --+
                                                    |--> [1024-bit Fused Template]
[Iris] ---------> (ResNet18) --> [512-bit Vector] --+
                                                            |
                                                            v
                        [Entropy & Reliability Scoring]
                                                            |
                                                            v
                        [Balanced Block-Aware Bit Shuffling]
                                                            |
                                                            v
                         [Fuzzy Commitment Scheme (FCS)]
                                                            |
                                                            v
                              [Key Reconstruction (ECC)]
```

## 🔬 Methodology
1. **Feature Extraction**: 512-dimensional feature arrays are extracted from raw fingerprint and iris images using ResNet18.
2. **Binarization & Fusion**: Floating-point representations are zero-thresholded and concatenated to form a single 1024-bit biometric vector.
3. **Statistical Scoring**: The system computes $Score = Entropy \times (1 - Reliability)$ for each bit position across the dataset matrix.
4. **Proposed Shuffling**: Bits are ranked globally by their reliability. Instead of clustering, they are distributed cyclically (round-robin) across ECC blocks. This ensures each block has a mathematically balanced mixture of stable and unstable bits.
5. **ECC Simulation**: The shuffled templates are enrolled into the FCS. During verification, key reconstruction only succeeds if the burst errors within *every* specific block remain below the Error Correction Code threshold ($t$).

## 📈 Experimental Results

| Shuffling Strategy | EER (%) | Key Reconstruction Rate (KRR) (%) |
| :--- | :---: | :---: |
| Concatenation (Baseline)  | **Constant** | 96.17 |
| Interleaving              | **Constant** | 97.70 |
| Random Shuffle            | **Constant** | 98.81 |
| **Proposed Method**       | **Constant** | **99.33** |

> **💡 Key Insight:** The Equal Error Rate (EER) remains strictly constant across all methods because bit permutations do not alter the overall Hamming distance between template pairs. However, the Key Reconstruction Rate (KRR) improves significantly under the proposed method because the cyclic distribution of reliable bits prevents "error clustering" that would otherwise cause ECC block decoding to fail.

## 🚀 Key Contributions
- Diagnosed and demonstrated the vulnerability of standard and biased Fuzzy Commitment Schemes to bit-error clustering.
- Introduced a balanced, block-aware bit-shuffling algorithm derived directly from dataset-level entropy and reliability metrics.
- Achieved an optimized Key Reconstruction Rate (KRR) of 99.33% in simulated multi-biometric cryptographic key recovery.

## ⚙️ Installation

```bash
git clone https://github.com/yourusername/biometric-fcs.git
cd biometric-fcs
pip install -r requirements.txt
```

## 💻 Usage

To run the automated evaluation pipeline and reproduce the experimental results:

```bash
python main.py
```
The orchestration script will process the image datasets, binarize and fuse features, apply the diverse shuffling benchmarks, and output publication-quality comparison plots to the `/results` directory. 

## 📁 Project Structure

- `data/` — Fingerprint and Iris dataset directories
- `feature_extraction.py` — PyTorch ResNet18 deep extraction pipeline
- `binarization.py` — Floating-point to binary thresholding
- `fusion.py` — Multi-modal feature array concatenation
- `entropy.py`, `reliability.py` — Statistical bit-wise evaluation metrics
- `bit_shuffling.py` — Core implementation of the balanced block-aware algorithm
- `fuzzy_commitment.py` — FCS enrollment, verification, and block-based ECC simulation
- `experiments.py` — EER/KRR metrics evaluation and visualization logic
- `main.py` — Master orchestration script and automated validation checks

## 🔮 Future Work
- Extend the pipeline to analyze additional biometric modalities (e.g., facial recognition, voice).
- Replace simulated error limits with actual BCH or Reed-Solomon Error Correction Code integration.
- Investigate dynamic ECC block-sizing based on real-time reliability distributions.

## ✒️ Author
**Rathod Shanker**  
*Machine Learning Engineer & Masters Student*  
7780772877 / https://www.linkedin.com/in/shanker-rathod/
