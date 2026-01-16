"""
Master script to run entire experimental pipeline
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import sys
import time
from pathlib import Path

# Import all modules
import setup
import data_loader
import model
import explain_shap
import explain_lime
import evaluate
import visualize
from config import *

def print_banner(text):
    """Print a formatted banner"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def run_pipeline():
    """Run the complete experimental pipeline"""
    
    start_time = time.time()
    
    print_banner("XAI TECHNICAL EVALUATION - COMPLETE PIPELINE")
    
    # Step 0: Setup
    print_banner("STEP 0: SETUP")
    setup.create_directories()
    if not setup.verify_dataset():
        print("\n❌ Cannot proceed without dataset. Exiting.")
        sys.exit(1)
    
    # Step 1: Load data
    print_banner("STEP 1: DATA LOADING")
    train_gen, val_gen, test_gen = data_loader.create_data_generators()
    test_images, test_labels = data_loader.load_test_images(test_gen)
    
    # Step 2: Train/load model
    print_banner("STEP 2: MODEL TRAINING")
    model_path = Path(MODEL_PATH)
    
    if model_path.exists():
        choice = input(f"\nModel already exists at {MODEL_PATH}. Use existing? (y/n): ")
        if choice.lower() == 'y':
            print("Loading existing model...")
            trained_model = model.keras.models.load_model(MODEL_PATH)
        else:
            trained_model, history = model.train_model(train_gen, val_gen)
    else:
        trained_model, history = model.train_model(train_gen, val_gen)
    
    # Evaluate model
    model_metrics = model.evaluate_model(trained_model, test_gen)
    
    # Step 3: Generate SHAP explanations
    print_banner("STEP 3: SHAP EXPLANATION GENERATION")
    shap_values, shap_times = explain_shap.generate_shap_explanations(trained_model, test_images)
    
    # Step 4: Generate LIME explanations
    print_banner("STEP 4: LIME EXPLANATION GENERATION")
    lime_explanations, lime_times = explain_lime.generate_lime_explanations(trained_model, test_images)
    
    # Step 5: Evaluate explanations
    print_banner("STEP 5: EXPLANATION EVALUATION")
    
    # Run evaluation script
    import subprocess
    result = subprocess.run([sys.executable, 'evaluate.py'], capture_output=False)
    
    # Step 6: Create visualizations
    print_banner("STEP 6: CREATING VISUALIZATIONS")
    visualize.create_comparison_figure()
    visualize.create_metrics_comparison()
    visualize.print_summary_table()
    
    # Final summary
    elapsed_time = time.time() - start_time
    
    print_banner("PIPELINE COMPLETE!")
    
    print(f"Total execution time: {elapsed_time/60:.1f} minutes ({elapsed_time:.0f} seconds)")
    print(f"\n📁 Results location: {RESULTS_DIR}/")
    print(f"\nGenerated files:")
    print(f"  ├── models/")
    print(f"  │   └── trained_model.h5")
    print(f"  ├── metrics/")
    print(f"  │   ├── model_performance.json")
    print(f"  │   ├── evaluation_metrics.json")
    print(f"  │   ├── shap_times.json")
    print(f"  │   └── lime_times.json")
    print(f"  ├── explanations/")
    print(f"  │   ├── shap_image_*.png ({N_TEST_IMAGES} files)")
    print(f"  │   └── lime_image_*.png ({N_TEST_IMAGES} files)")
    print(f"  ├── figures/")
    print(f"  │   ├── comparison.png")
    print(f"  │   └── metrics_comparison.png")
    print(f"  └── shap_values.npy")
    
    print("\n📝 Next steps:")
    print("  1. Check results/metrics/evaluation_metrics.json for your numbers")
    print("  2. Fill in the LaTeX report template with your results")
    print("  3. Include figures from results/figures/ in your report")
    print("  4. Compile LaTeX: pdflatex report.tex")
    print("  5. Push to GitHub and update repository link in report")
    
    print("\n✅ All done! Good luck with your report!")

if __name__ == "__main__":
    try:
        run_pipeline()
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)