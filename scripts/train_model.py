import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Hyperparameters
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 10

def build_model():
    """
    Final model architecture selected after iterative experimentation.
    Focus on small-footprint, high-speed inference.
    """
    model = Sequential([
        # Feature Extraction
        Conv2D(32, (3, 3), activation='relu', input_shape=(*IMG_SIZE, 1)),
        MaxPooling2D(2, 2),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        # Classification
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5), # Regularization to prevent overfitting
        Dense(1, activation='sigmoid') # Pass vs Fail (Binary)
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def main():
    # Setup data paths (Expected structure in ../data/train)
    # data/
    #   train/
    #     pass/
    #     fail/
    
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        validation_split=0.2
    )

    # In a real scenario, we would load from disk:
    # train_generator = train_datagen.flow_from_directory(...)
    
    model = build_model()
    model.summary()
    
    print("\n[INFO] Model architecture initialized for PatternSense.")
    print("[INFO] Ready for training on custom dataset.")
    
    # model.fit(train_generator, epochs=EPOCHS, ...)
    # model.save('../models/pattern_model.h5')

if __name__ == "__main__":
    main()
