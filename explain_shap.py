"""
Generate SHAP explanations
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import json
import shap
from tensorflow import keras
from data_loader import create_data_generators, load_test_images
from config import *

def generate_shap_explanations(model, test_images):
    """Generate SHAP explanations for test images"""
    
    print("\n" + "="*60)
    print("GENERATING SHAP EXPLANATIONS")
    print("="*60)
    print(f"Images: {len(test_images)}")
    print(f"Background samples: {SHAP_BACKGROUND_SAMPLES}")
    print(f"Estimated time: {len(test_images) * 0.3:.1f} minutes")
    
    # Select background samples
    background = test_images[:SHAP_BACKGROUND_SAMPLES]
    
    # Initialize explainer
    print("\nInitializing SHAP explainer...")
    explainer = shap.GradientExplainer(model, background)
    
    shap_values_list = []
    computation_times = []
    
    print("\nGenerating explanations...")
    for idx, img in enumerate(test_images):
        start_time = time.time()
        
        # Compute SHAP values
        shap_values = explainer.shap_values(img[np.newaxis, ...])
        shap_values_list.append(shap_values[0])
        
        elapsed = time.time() - start_time
        computation_times.append(elapsed)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(img.squeeze(), cmap='gray')
        axes[0].set_title('Original X-Ray', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # SHAP heatmap
        shap_img = shap_values[0].squeeze()
        vmax = np.abs(shap_img).max()
        im = axes[1].imshow(shap_img, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        axes[1].set_title('SHAP Attribution', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046)
        
        # Overlay
        axes[2].imshow(img.squeeze(), cmap='gray', alpha=0.6)
        axes[2].imshow(shap_img, cmap='RdBu_r', alpha=0.4, vmin=-vmax, vmax=vmax)
        axes[2].set_title('SHAP Overlay', fontsize=14, fontweight='bold')
        axes[2].axis('off')
        
        plt.suptitle(f'SHAP Explanation - Image {idx+1}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(
            f'{RESULTS_DIR}/explanations/shap_image_{idx:02d}.png',
            dpi=FIGURE_DPI,
            bbox_inches='tight'
        )
        plt.close()
        
        print(f"  [{idx+1}/{len(test_images)}] Generated in {elapsed:.2f}s")
    
    # Save computation times
    metrics = {
        'mean_time': float(np.mean(computation_times)),
        'std_time': float(np.std(computation_times)),
        'min_time': float(np.min(computation_times)),
        'max_time': float(np.max(computation_times)),
        'total_time': float(np.sum(computation_times)),
        'times': [float(t) for t in computation_times]
    }
    
    with open(f'{RESULTS_DIR}/metrics/shap_times.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✓ SHAP explanations generated:")
    print(f"  Average time: {metrics['mean_time']:.2f} ± {metrics['std_time']:.2f} seconds")
    print(f"  Total time: {metrics['total_time']:.1f} seconds ({metrics['total_time']/60:.1f} minutes)")
    
    # Save SHAP values
    np.save(f'{RESULTS_DIR}/shap_values.npy', np.array(shap_values_list))
    print(f"  SHAP values saved to: {RESULTS_DIR}/shap_values.npy")
    
    return np.array(shap_values_list), computation_times

if __name__ == "__main__":
    print("="*60)
    print("SHAP EXPLANATION GENERATION")
    print("="*60)
    
    # Load model
    print(f"\nLoading model from: {MODEL_PATH}")
    model = keras.models.load_model(MODEL_PATH)
    
    # Load test images
    _, _, test_gen = create_data_generators()
    test_images, test_labels = load_test_images(test_gen)
    
    # Generate explanations
    shap_values, times = generate_shap_explanations(model, test_images)
    
    print("\n✓ SHAP generation complete!")