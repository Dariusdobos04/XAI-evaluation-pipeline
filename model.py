"""
CNN model definition, training, and evaluation
"""

import numpy as np
import json
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from data_loader import create_data_generators
from config import *

def build_cnn():
    """Build CNN architecture for pneumonia detection"""
    
    model = keras.Sequential([
        layers.Input(shape=(*IMG_SIZE, IMG_CHANNELS)),
        
        # First conv block
        layers.Conv2D(CONV_FILTERS[0], (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Second conv block
        layers.Conv2D(CONV_FILTERS[1], (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Third conv block
        layers.Conv2D(CONV_FILTERS[2], (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Dense layers
        layers.Flatten(),
        layers.Dense(DENSE_UNITS, activation='relu'),
        layers.Dropout(DROPOUT_RATE),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', 
                 keras.metrics.Precision(name='precision'),
                 keras.metrics.Recall(name='recall')]
    )
    
    print("\n✓ Model architecture:")
    model.summary()
    
    return model

def train_model(train_gen, val_gen):
    """Train the CNN model"""
    
    print("\n" + "="*60)
    print("TRAINING MODEL")
    print("="*60)
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"This will take approximately {EPOCHS * 3} minutes...")
    
    model = build_cnn()
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            f'{RESULTS_DIR}/models/best_model.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save(MODEL_PATH)
    print(f"\n✓ Model saved to: {MODEL_PATH}")
    
    return model, history

def evaluate_model(model, test_gen):
    """Evaluate model on test set"""
    
    print("\n" + "="*60)
    print("EVALUATING MODEL")
    print("="*60)
    
    test_gen.reset()
    predictions = model.predict(test_gen, verbose=1)
    y_pred = (predictions > 0.5).astype(int).flatten()
    y_true = test_gen.classes
    
    # Calculate metrics
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred)),
        'recall': float(recall_score(y_true, y_pred)),
        'f1_score': float(f1_score(y_true, y_pred)),
        'auc_roc': float(roc_auc_score(y_true, predictions))
    }
    
    # Print results
    print("\nModel Performance:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
    print(f"  Recall:    {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
    print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    print(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")
    
    # Save metrics
    with open(f'{RESULTS_DIR}/metrics/model_performance.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✓ Metrics saved to: {RESULTS_DIR}/metrics/model_performance.json")
    
    return metrics

if __name__ == "__main__":
    # Run training pipeline
    print("="*60)
    print("CNN TRAINING PIPELINE")
    print("="*60)
    
    # Load data
    train_gen, val_gen, test_gen = create_data_generators()
    
    # Train model
    model, history = train_model(train_gen, val_gen)
    
    # Evaluate
    metrics = evaluate_model(model, test_gen)
    
    print("\n✓ Training complete!")