import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import argparse

def build_model():
    """Builds the MobileNetV2 based model for cardiovascular disease detection."""
    # Load MobileNetV2 without the top classification layer
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Freeze the base layers
    for layer in base_model.layers:
        layer.trainable = False
        
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile the model
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    
    return model

def train_model(data_dir='dataset', epochs=10, batch_size=32):
    """Trains the model using the provided dataset structure."""
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'validation')
    
    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        print(f"Dataset directories not found. Please ensure {train_dir} and {val_dir} exist.")
        return
        
    # ImageDataGenerator for data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    # Try creating flow iterators
    try:
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='binary'
        )
        
        val_generator = val_datagen.flow_from_directory(
            val_dir,
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='binary'
        )
        
        model = build_model()
        
        if train_generator.samples > 0 and val_generator.samples > 0:
            model.fit(
                train_generator,
                epochs=epochs,
                validation_data=val_generator
            )
        else:
            print("No images found in dataset directories. Creating an untrained model for demonstration purposes.")
            
        model.save('cardio_model.h5')
        print("Model saved to cardio_model.h5")
    except Exception as e:
        print(f"Error during dataset loading: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Cardiovascular Disease Detection Model")
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs to train')
    parser.add_argument('--create_dummy', action='store_true', help='Create an untrained model if no dataset is present')
    args = parser.parse_args()
    
    if args.create_dummy:
        print("Creating an untrained dummy model for immediate demonstration...")
        model = build_model()
        model.save('cardio_model.h5')
        print("Dummy model saved to cardio_model.h5")
    else:
        train_model(epochs=args.epochs)
