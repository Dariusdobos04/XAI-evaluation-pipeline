"""
Configuration file for XAI evaluation experiments
Modify these parameters to customize the experiments
"""

# Dataset paths
DATA_DIR = 'chest_xray'
RESULTS_DIR = 'results'
MODEL_PATH = 'results/trained_model.h5'

# Image parameters
IMG_SIZE = (224, 224)
IMG_CHANNELS = 1  # Grayscale

# Training parameters
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2

# Model architecture
CONV_FILTERS = [32, 64, 128]
DENSE_UNITS = 128
DROPOUT_RATE = 0.5

# Explanation parameters
N_TEST_IMAGES = 16  # Number of images to explain
SHAP_BACKGROUND_SAMPLES = 50  # Number of background samples for SHAP
LIME_N_SAMPLES = 1000  # Number of perturbation samples for LIME
LIME_NUM_FEATURES = 10  # Number of superpixel features to highlight

# Evaluation parameters
FIDELITY_N_PIXELS = 100  # Number of top pixels to mask for fidelity test
CONSISTENCY_PERCENTILE = 90  # Percentile threshold for consistency masks

# Random seed for reproducibility
RANDOM_SEED = 42

# Visualization parameters
FIGURE_DPI = 150
SAVE_FORMAT = 'png'

# Quick mode (for testing - reduces computation time)
QUICK_MODE = False  # Set to True for faster execution

if QUICK_MODE:
    N_TEST_IMAGES = 4
    EPOCHS = 3
    SHAP_BACKGROUND_SAMPLES = 25
    LIME_N_SAMPLES = 500
    print("⚡ QUICK MODE ENABLED - Reduced parameters for faster execution")