"""
Generate LIME explanations
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import json
try:
    from lime import lime_image
except ModuleNotFoundError:
    import importlib
    import lime
    importlib.reload(lime)
    from lime import lime_image
from skimage.segmentation import mark_boundaries
from tensorflow import keras
from data_loader import create_data_generators, load_test_images
from config import *

def generate_lime_explanations(model, test_images):
    """Generate LIME explanations for test images"""
    
    print("\n" + "="*60)
    print("GENERATING LIME EXPLANATIONS")
    print("="*60)
    print(f"Images: {len(test_images)}")
    print(f"Perturbation samples: {LIME_N_SAMPLES}")
    print(f"Estimated time: {len(test_images) * 0.5:.1f} minutes")
    
    # Initialize explainer
    explainer = lime_image.LimeImageExplainer()
    
    lime_explanations = []
    computation_times = []
    
    print("\nGenerating explanations...")
    for idx, img in enumerate(test_images):
        start_time = time.time()
        
        # Prediction function for LIME
        def predict_fn(images):
            # LIME passes images with shape (n, h, w, c) but our model expects (n, h, w, 1)
            if images.shape[-1] == 1:
                return model.predict(images, verbose=0)
            else:
                # Convert to grayscale if needed
                images_gray = np.mean(images, axis=-1, keepdims=True)
                return model.predict(images_gray, verbose=0)
        
        # Generate LIME explanation
        explanation = explainer.explain_instance(
            img.squeeze(),
            predict_fn,
            top_labels=1,
            hide_color=0,
            num_samples=LIME_N_SAMPLES,
            batch_size=BATCH_SIZE
        )
        
        lime_explanations.append(explanation)
        
        elapsed = time.time() - start_time
        computation_times.append(elapsed)
        
        # Get image and mask
        temp, mask = explanation.get_image_and_mask(
            0,
            positive_only=False,
            num_features=LIME_NUM_FEATURES,
            hide_rest=False
        )
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original
        axes[0].imshow(img.squeeze(), cmap='gray')
        axes[0].set_title('Original X-Ray', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # LIME with boundaries
        axes[1].imshow(mark_boundaries(temp, mask, color=(0, 1, 0), mode='thick'))
        axes[1].set_title('LIME Explanation', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        # Mask overlay
        axes[2].imshow(img.squeeze(), cmap='gray', alpha=0.6)
        axes[2].imshow(mask, cmap='RdYlGn', alpha=0.4)
        axes[2].set_title('LIME Mask', fontsize=14, fontweight='bold')
        axes[2].axis('off')
        
        plt.suptitle(f'LIME Explanation - Image {idx+1}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(
            f'{RESULTS_DIR}/explanations/lime_image_{idx:02d}.png',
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
    
    with open(f'{RESULTS_DIR}/metrics/lime_times.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✓ LIME explanations generated:")
    print(f"  Average time: {metrics['mean_time']:.2f} ± {metrics['std_time']:.2f} seconds")
    print(f"  Total time: {metrics['total_time']:.1f} seconds ({metrics['total_time']/60:.1f} minutes)")
    
    return lime_explanations, computation_times

if __name__ == "__main__":
    print("="*60)
    print("LIME EXPLANATION GENERATION")
    print("="*60)
    
    # Load model
    print(f"\nLoading model from: {MODEL_PATH}")
    model = keras.models.load_model(MODEL_PATH)
    
    # Load test images
    _, _, test_gen = create_data_generators()
    test_images, test_labels = load_test_images(test_gen)
    
    # Generate explanations
    lime_explanations, times = generate_lime_explanations(model, test_images)
    
    print("\n✓ LIME generation complete!")