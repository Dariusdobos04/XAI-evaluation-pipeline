"""
Create visualizations for the paper
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path
from config import *

# Set style
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 12

def create_comparison_figure():
    """Create side-by-side comparison of SHAP and LIME"""
    
    print("\nCreating comparison figure...")
    
    # Load first example
    shap_path = f'{RESULTS_DIR}/explanations/shap_image_00.png'
    lime_path = f'{RESULTS_DIR}/explanations/lime_image_00.png'
    
    if not Path(shap_path).exists() or not Path(lime_path).exists():
        print("  Warning: Example images not found, skipping")
        return
    
    shap_img = plt.imread(shap_path)
    lime_img = plt.imread(lime_path)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    axes[0].imshow(shap_img)
    axes[0].set_title('SHAP Explanation', fontsize=16, fontweight='bold', pad=15)
    axes[0].axis('off')
    
    axes[1].imshow(lime_img)
    axes[1].set_title('LIME Explanation', fontsize=16, fontweight='bold', pad=15)
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/figures/comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {RESULTS_DIR}/figures/comparison.png")

def create_metrics_comparison():
    """Create bar charts comparing metrics"""
    
    print("\nCreating metrics comparison figure...")
    
    # Load evaluation metrics
    with open(f'{RESULTS_DIR}/metrics/evaluation_metrics.json', 'r') as f:
        metrics = json.load(f)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Color scheme
    colors = ['#3498db', '#e74c3c']  # Blue for SHAP, Red for LIME
    
    # 1. Fidelity comparison
    fidelity_means = [
        metrics['fidelity']['shap']['mean'],
        metrics['fidelity']['lime']['mean']
    ]
    fidelity_stds = [
        metrics['fidelity']['shap']['std'],
        metrics['fidelity']['lime']['std']
    ]
    
    bars1 = axes[0].bar(['SHAP', 'LIME'], fidelity_means, color=colors, alpha=0.8, edgecolor='black')
    axes[0].errorbar(['SHAP', 'LIME'], fidelity_means, yerr=fidelity_stds, 
                     fmt='none', ecolor='black', capsize=5, capthick=2)
    axes[0].set_ylabel('Fidelity Score', fontsize=13, fontweight='bold')
    axes[0].set_title('Explanation Fidelity', fontsize=14, fontweight='bold')
    axes[0].set_ylim([0, max(fidelity_means) * 1.3])
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add significance marker if significant
    if metrics['statistical_tests']['fidelity']['significant']:
        y_max = max(fidelity_means) + max(fidelity_stds)
        axes[0].plot([0, 1], [y_max*1.1, y_max*1.1], 'k-', linewidth=2)
        axes[0].text(0.5, y_max*1.15, '*', ha='center', fontsize=20)
    
    # 2. Consistency comparison
    consistency_means = [
        metrics['consistency']['shap']['mean'],
        metrics['consistency']['lime']['mean']
    ]
    consistency_stds = [
        metrics['consistency']['shap']['std'],
        metrics['consistency']['lime']['std']
    ]
    
    bars2 = axes[1].bar(['SHAP', 'LIME'], consistency_means, color=colors, alpha=0.8, edgecolor='black')
    axes[1].errorbar(['SHAP', 'LIME'], consistency_means, yerr=consistency_stds,
                     fmt='none', ecolor='black', capsize=5, capthick=2)
    axes[1].set_ylabel('Consistency (IoU)', fontsize=13, fontweight='bold')
    axes[1].set_title('Explanation Consistency', fontsize=14, fontweight='bold')
    axes[1].set_ylim([0, 1])
    axes[1].grid(axis='y', alpha=0.3)
    
    if metrics['statistical_tests']['consistency']['significant']:
        y_max = max(consistency_means) + max(consistency_stds)
        axes[1].plot([0, 1], [y_max*1.1, y_max*1.1], 'k-', linewidth=2)
        axes[1].text(0.5, y_max*1.15, '*', ha='center', fontsize=20)
    
    # 3. Computation time comparison
    time_means = [
        metrics['computation_time']['shap']['mean_time'],
        metrics['computation_time']['lime']['mean_time']
    ]
    time_stds = [
        metrics['computation_time']['shap']['std_time'],
        metrics['computation_time']['lime']['std_time']
    ]
    
    bars3 = axes[2].bar(['SHAP', 'LIME'], time_means, color=colors, alpha=0.8, edgecolor='black')
    axes[2].errorbar(['SHAP', 'LIME'], time_means, yerr=time_stds,
                     fmt='none', ecolor='black', capsize=5, capthick=2)
    axes[2].set_ylabel('Time (seconds)', fontsize=13, fontweight='bold')
    axes[2].set_title('Computation Time', fontsize=14, fontweight='bold')
    axes[2].set_ylim([0, max(time_means) * 1.3])
    axes[2].grid(axis='y', alpha=0.3)
    
    if metrics['statistical_tests']['computation_time']['significant']:
        y_max = max(time_means) + max(time_stds)
        axes[2].plot([0, 1], [y_max*1.1, y_max*1.1], 'k-', linewidth=2)
        axes[2].text(0.5, y_max*1.15, '*', ha='center', fontsize=20)
    
    plt.suptitle('XAI Techniques Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/figures/metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Saved: {RESULTS_DIR}/figures/metrics_comparison.png")

def create_training_history():
    """Create training history plot if available"""
    
    print("\nCreating training history plot...")
    
    # This would require saving history during training
    # For now, create a placeholder
    print("  Skipped: Training history not saved")

def print_summary_table():
    """Print a summary table of all metrics"""
    
    print("\n" + "="*60)
    print("SUMMARY TABLE (For LaTeX Report)")
    print("="*60)
    
    # Load all metrics
    with open(f'{RESULTS_DIR}/metrics/model_performance.json', 'r') as f:
        model_metrics = json.load(f)
    
    with open(f'{RESULTS_DIR}/metrics/evaluation_metrics.json', 'r') as f:
        eval_metrics = json.load(f)
    
    print("\nModel Performance:")
    print(f"Accuracy  & {model_metrics['accuracy']*100:.2f}\\% \\\\")
    print(f"Precision & {model_metrics['precision']*100:.2f}\\% \\\\")
    print(f"Recall    & {model_metrics['recall']*100:.2f}\\% \\\\")
    print(f"F1-Score  & {model_metrics['f1_score']:.3f} \\\\")
    print(f"AUC-ROC   & {model_metrics['auc_roc']:.3f} \\\\")
    
    print("\nXAI Evaluation (SHAP vs LIME):")
    print("Metric & SHAP & LIME \\\\")
    print("\\hline")
    print(f"Fidelity & {eval_metrics['fidelity']['shap']['mean']:.3f} & {eval_metrics['fidelity']['lime']['mean']:.3f} \\\\")
    print(f"Consistency (IoU) & {eval_metrics['consistency']['shap']['mean']:.3f} & {eval_metrics['consistency']['lime']['mean']:.3f} \\\\")
    print(f"Time (sec) & {eval_metrics['computation_time']['shap']['mean_time']:.2f} & {eval_metrics['computation_time']['lime']['mean_time']:.2f} \\\\")
    
    print("\nStatistical Significance:")
    for metric_name in ['fidelity', 'consistency', 'computation_time']:
        sig = eval_metrics['statistical_tests'][metric_name]
        marker = '*' if sig['significant'] else 'ns'
        print(f"{metric_name}: t={sig['t_statistic']:.3f}, p={sig['p_value']:.4f} ({marker})")

if __name__ == "__main__":
    print("="*60)
    print("CREATING VISUALIZATIONS")
    print("="*60)
    
    # Create all figures
    create_comparison_figure()
    create_metrics_comparison()
    
    # Print summary
    print_summary_table()
    
    print("\n✓ Visualization complete!")
    print(f"\nGenerated figures:")
    print(f"  - {RESULTS_DIR}/figures/comparison.png")
    print(f"  - {RESULTS_DIR}/figures/metrics_comparison.png")