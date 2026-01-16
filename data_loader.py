"""
Data loading and preprocessing
"""

import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path
from config import *

def create_data_generators():
    """Create data generators for training, validation, and testing"""
    
    print("\nLoading dataset...")
    
    # Training data with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=False  # Don't flip medical images
    )
    
    # Validation and test data without augmentation
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        f'{DATA_DIR}/train',
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        color_mode='grayscale',
        shuffle=True,
        seed=RANDOM_SEED
    )
    
    val_generator = val_test_datagen.flow_from_directory(
        f'{DATA_DIR}/val',
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        color_mode='grayscale',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        f'{DATA_DIR}/test',
        target_size=IMG_SIZE,
        batch_size=1,
        class_mode='binary',
        color_mode='grayscale',
        shuffle=False
    )
    
    print(f"✓ Training samples: {train_generator.samples}")
    print(f"✓ Validation samples: {val_generator.samples}")
    print(f"✓ Test samples: {test_generator.samples}")
    
    return train_generator, val_generator, test_generator

def load_test_images(test_generator, n_images=N_TEST_IMAGES):
    """Load and select test images for explanation"""
    
    print(f"\nSelecting {n_images} test images...")
    
    test_generator.reset()
    
    # Collect all test images
    all_images = []
    all_labels = []
    
    for i in range(len(test_generator)):
        x, y = test_generator[i]
        all_images.append(x[0])
        all_labels.append(y[0])
        
        if len(all_images) >= test_generator.samples:
            break
    
    all_images = np.array(all_images)
    all_labels = np.array(all_labels)
    
    # Select balanced sample
    normal_indices = np.where(all_labels == 0)[0]
    pneumonia_indices = np.where(all_labels == 1)[0]
    
    n_per_class = n_images // 2
    
    np.random.seed(RANDOM_SEED)
    selected_normal = np.random.choice(normal_indices, n_per_class, replace=False)
    selected_pneumonia = np.random.choice(pneumonia_indices, n_per_class, replace=False)
    
    selected_indices = np.concatenate([selected_normal, selected_pneumonia])
    np.random.shuffle(selected_indices)
    
    selected_images = all_images[selected_indices]
    selected_labels = all_labels[selected_indices]
    
    print(f"✓ Selected {n_images} images:")
    print(f"  - NORMAL: {np.sum(selected_labels == 0)}")
    print(f"  - PNEUMONIA: {np.sum(selected_labels == 1)}")
    
    return selected_images, selected_labels

if __name__ == "__main__":
    # Test data loading
    train_gen, val_gen, test_gen = create_data_generators()
    test_images, test_labels = load_test_images(test_gen)
    print(f"\n✓ Data loading test successful!")
    print(f"  Test images shape: {test_images.shape}")