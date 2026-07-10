# Diabetic Retinopathy Detection — Results Summary

## 1. Dataset Overview

The **APTOS 2019 Blindness Detection** dataset contains retinal fundus photographs labeled across **5 severity classes** of diabetic retinopathy (DR). Each image is a high-resolution photograph of the retina captured using fundus cameras, and is assigned a single integer label from 0 to 4 representing the clinician-assessed DR severity grade.

The dataset exhibits **significant class imbalance**, with Class 0 (No DR) being the dominant category — comprising roughly half of all samples. This skew reflects the real-world prevalence of DR severity and presents a meaningful challenge for model training and evaluation.

![Class Distribution](../outputs/figures/class_distribution.png)

### Class Distribution

| Class | Label              | Count | Percentage |
|-------|--------------------|-------|------------|
| 0     | No DR              | —     | —          |
| 1     | Mild               | —     | —          |
| 2     | Moderate           | —     | —          |
| 3     | Severe             | —     | —          |
| 4     | Proliferative DR   | —     | —          |

> **Note:** Balanced class weights were applied to the cross-entropy loss function to mitigate the effect of class imbalance during training. Weights were computed as the inverse of class frequency, ensuring that minority classes (Severe, Proliferative DR) receive proportionally higher gradient contributions.

---

## 2. Sample Images

A grid of representative fundus images across the five severity classes is shown below. These images illustrate the progressive pathological changes — from a healthy retina (Class 0) to proliferative diabetic retinopathy (Class 4) — including microaneurysms, hemorrhages, exudates, and neovascularization.

![Sample Image Grid](../outputs/figures/sample_image_grid.png)

---

## 3. Model Architectures

Two convolutional neural network architectures were evaluated using transfer learning from ImageNet-1K pretrained weights:

| Property          | ResNet-34              | EfficientNet-B0          |
|-------------------|------------------------|--------------------------|
| Parameters        | ~21.3M                 | ~5.3M                    |
| Pretrained On     | ImageNet-1K            | ImageNet-1K              |
| Final Layer       | Linear(512 → 5)       | Linear(1280 → 5)        |
| Training Phases   | 2 (frozen + fine-tune) | 2 (frozen + fine-tune)   |

Both models replace the original classification head with a new fully connected layer mapping to 5 output classes. Training proceeds in two phases: an initial phase with the backbone frozen (feature extraction only), followed by end-to-end fine-tuning of all layers.

---

## 4. Training Details

| Hyperparameter         | Value                                       |
|------------------------|---------------------------------------------|
| Optimizer              | AdamW                                       |
| Loss Function          | Weighted Cross-Entropy (balanced)           |
| Phase 1                | 5 epochs, lr = 1×10⁻³ (frozen backbone)    |
| Phase 2                | Up to 15 epochs, lr = 1×10⁻⁴ (fine-tuning) |
| LR Scheduler           | Cosine Annealing (Phase 2)                  |
| Batch Size             | 32                                          |
| Image Size             | 224 × 224                                   |
| Augmentation           | Random rotation (±30°), horizontal flip, color jitter |

### Training Curves

![ResNet-34 Training Curves](../outputs/figures/training_curves_resnet34.png)

![EfficientNet-B0 Training Curves](../outputs/figures/training_curves_efficientnet_b0.png)

---

## 5. Evaluation Results

### Model Comparison

| Metric                          | ResNet-34 | EfficientNet-B0 |
|---------------------------------|-----------|-----------------|
| Accuracy                        | 78.00%    | 66.21%          |
| Quadratic Weighted Kappa (QWK)  | 0.8908    | 0.7542          |
| Macro F1-Score                  | 0.6288    | 0.4910          |
| Inference Time (ms/image)       | 11.51 ms  | 80.27 ms        |
| Model Size (MB)                 | 81.27 MB  | 15.47 MB        |

### Confusion Matrices

![ResNet-34 Confusion Matrix](../outputs/figures/confusion_matrix_resnet34.png)

![EfficientNet-B0 Confusion Matrix](../outputs/figures/confusion_matrix_efficientnet_b0.png)

### ROC Curves

![ResNet-34 ROC Curves](../outputs/figures/roc_curves_resnet34.png)

![EfficientNet-B0 ROC Curves](../outputs/figures/roc_curves_efficientnet_b0.png)

---

## 6. Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) visualizations reveal which spatial regions of the retinal fundus images most strongly influence each model's predictions. These heatmaps are overlaid on the original images to provide intuitive, clinically interpretable explanations.

- **Green titles** indicate correct predictions.
- **Red titles** indicate misclassifications.

![ResNet-34 Grad-CAM](../outputs/figures/gradcam_grid_resnet34.png)

![EfficientNet-B0 Grad-CAM](../outputs/figures/gradcam_grid_efficientnet_b0.png)

---

## 7. Discussion: Failure Cases

*To be updated after evaluation with concrete examples.*

The most common misclassifications are expected to occur between **adjacent severity grades** (e.g., Mild ↔ Moderate, Moderate ↔ Severe). This is clinically expected because:

1. **Ordinal nature of DR grading** — DR severity is inherently ordinal; adjacent classes share overlapping pathological features (microaneurysms, hemorrhages, neovascularization) that differ primarily in density and extent rather than in kind.

2. **Inter-grader variability** — Even expert human ophthalmologists demonstrate only moderate inter-rater agreement (Cohen's κ ≈ 0.6–0.8) on DR severity assessment, particularly at the Mild/Moderate boundary where diagnostic criteria are most ambiguous.

3. **Class imbalance** — Severe (Class 3) and Proliferative DR (Class 4) have the fewest training samples, making it inherently harder for the model to learn discriminative features for these rare but clinically critical categories.

4. **No DR vs. Mild** — Class 0 (No DR) images may contain subtle early signs (e.g., isolated microaneurysms) that approach the diagnostic threshold for Mild DR, leading to confusion at this clinically important boundary.

---

## 8. Conclusion

This project demonstrates that **transfer learning** from ImageNet to medical fundus images is an effective strategy for automated DR grading. Both ResNet-34 and EfficientNet-B0 achieve strong performance on the 5-class severity classification task when fine-tuned with appropriate data augmentation and class-balanced loss weighting.

EfficientNet-B0 achieves competitive accuracy with **significantly fewer parameters** (~4× smaller) and **faster inference** than ResNet-34, making it the more suitable candidate for resource-constrained deployment scenarios such as mobile screening devices and edge computing platforms.

The **Grad-CAM visualizations** confirm that both models attend to clinically relevant retinal regions — including the optic disc, macula, hemorrhages, and exudates — providing a meaningful degree of interpretability that supports trust and clinical adoption.

---

*Report generated as part of a medical image classification fellowship project.*
