"""
U-Net Model for Cattle Detection from Satellite Imagery
Optimized for Sentinel-2 10m resolution
"""

import tensorflow as tf
from keras import layers, models
import numpy as np
import os
import pandas as pd


def conv_block(inputs, filters, kernel_size=3, dropout=0.1):
    """Convolutional block with BatchNorm and Dropout"""
    x = layers.Conv2D(filters, kernel_size, activation='relu', 
                      padding='same', kernel_initializer='he_normal')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv2D(filters, kernel_size, activation='relu', 
                      padding='same', kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    return x


def unet_model(input_shape=(256, 256, 4), num_classes=3, dropout=0.1):
    """
    U-Net architecture for semantic segmentation
    
    Args:
        input_shape: (height, width, channels) - Default 4 channels for R,G,B,NIR
        num_classes: Number of output classes (background, cattle, kraal)
        dropout: Dropout rate for regularization
    
    Returns:
        Keras Model
    """
    inputs = layers.Input(shape=input_shape)
    
    # Encoder Path (Contracting)
    c1 = conv_block(inputs, 64, dropout=dropout)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    
    c2 = conv_block(p1, 128, dropout=dropout)
    p2 = layers.MaxPooling2D((2, 2))(c2)
    
    c3 = conv_block(p2, 256, dropout=dropout)
    p3 = layers.MaxPooling2D((2, 2))(c3)
    
    c4 = conv_block(p3, 512, dropout=dropout)
    p4 = layers.MaxPooling2D((2, 2))(c4)
    
    # Bottleneck
    c5 = conv_block(p4, 1024, dropout=dropout)
    
    # Decoder Path (Expanding)
    u6 = layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = conv_block(u6, 512, dropout=dropout)
    
    u7 = layers.Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = conv_block(u7, 256, dropout=dropout)
    
    u8 = layers.Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = conv_block(u8, 128, dropout=dropout)
    
    u9 = layers.Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = conv_block(u9, 64, dropout=dropout)
    
    # Output layer
    outputs = layers.Conv2D(num_classes, (1, 1), activation='softmax')(c9)
    
    model = models.Model(inputs=[inputs], outputs=[outputs], name='unet_cattle_detection')
    return model


def dice_coefficient(y_true, y_pred, smooth=1):
    """
    Dice coefficient for measuring overlap
    Higher is better (0-1 range)
    """
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + 
                                           tf.keras.backend.sum(y_pred_f) + smooth)


def dice_loss(y_true, y_pred, smooth=1):
    """Dice loss for training"""
    return 1 - dice_coefficient(y_true, y_pred, smooth)


def focal_loss(y_true, y_pred, alpha=0.25, gamma=2.0):
    """
    Focal loss for handling class imbalance
    Focuses on hard examples
    """
    epsilon = tf.keras.backend.epsilon()
    y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)
    
    # Calculate cross entropy
    cross_entropy = -y_true * tf.math.log(y_pred)
    
    # Calculate focal term
    weight = alpha * y_true * tf.pow((1 - y_pred), gamma)
    
    loss = weight * cross_entropy
    return tf.reduce_mean(tf.reduce_sum(loss, axis=-1))


def combined_loss(y_true, y_pred):
    """
    Combination of Dice loss and Focal loss
    Best for imbalanced segmentation
    """
    return 0.5 * dice_loss(y_true, y_pred) + 0.5 * focal_loss(y_true, y_pred)


def weighted_categorical_crossentropy(class_weights):
    """
    Weighted cross-entropy for class imbalance
    
    Args:
        class_weights: List of weights for each class [background, cattle, kraal]
    """
    def loss(y_true, y_pred):
        # Flatten
        y_true = tf.reshape(y_true, [-1, tf.shape(y_true)[-1]])
        y_pred = tf.reshape(y_pred, [-1, tf.shape(y_pred)[-1]])
        
        # Calculate weighted cross entropy
        weights = tf.constant(class_weights, dtype=tf.float32)
        weighted_loss = -tf.reduce_sum(y_true * tf.math.log(y_pred + 1e-7) * weights, axis=-1)
        
        return tf.reduce_mean(weighted_loss)
    
    return loss


class MeanIoU(tf.keras.metrics.Metric):
    """Mean Intersection over Union metric"""
    
    def __init__(self, num_classes, name='mean_iou', **kwargs):
        super(MeanIoU, self).__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.total_cm = self.add_weight('total_confusion_matrix',
                                       shape=(num_classes, num_classes),
                                       initializer='zeros')
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.argmax(y_true, axis=-1)
        y_pred = tf.argmax(y_pred, axis=-1)
        
        # Flatten
        y_true = tf.reshape(y_true, [-1])
        y_pred = tf.reshape(y_pred, [-1])
        
        # Calculate confusion matrix
        current_cm = tf.math.confusion_matrix(y_true, y_pred, 
                                             num_classes=self.num_classes,
                                             dtype=tf.float32)
        return self.total_cm.assign_add(current_cm)
    
    def result(self):
        sum_over_row = tf.reduce_sum(self.total_cm, axis=0)
        sum_over_col = tf.reduce_sum(self.total_cm, axis=1)
        true_positives = tf.linalg.diag_part(self.total_cm)
        
        # IoU = TP / (TP + FP + FN)
        denominator = sum_over_row + sum_over_col - true_positives
        iou = tf.math.divide_no_nan(true_positives, denominator)
        
        return tf.reduce_mean(iou)
    
    def reset_states(self):
        self.total_cm.assign(tf.zeros((self.num_classes, self.num_classes)))


def compile_model(model, learning_rate=1e-4, class_weights=None):
    """
    Compile model with optimizer, loss, and metrics
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for Adam optimizer
        class_weights: Optional class weights for loss function
    """
    if class_weights is not None:
        loss_fn = weighted_categorical_crossentropy(class_weights)
    else:
        loss_fn = combined_loss
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=[
            'accuracy',
            MeanIoU(num_classes=2),
            dice_coefficient
        ]
    )
    
    return model


def create_callbacks(model_path='best_model.h5', patience=10):
    """
    Create training callbacks
    
    Args:
        model_path: Path to save best model
        patience: Patience for early stopping
    """
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            model_path,
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        tf.keras.callbacks.CSVLogger('training_log.csv'),
        tf.keras.callbacks.TensorBoard(log_dir='./logs')
    ]
    
    return callbacks

def load_dataset():
    """
    Load dataset from TFDS
    """
    df = pd.read_csv('data/manifests/manifest.csv')
    df = df.sample(frac=1).reset_index(drop=True)

    train_data = None
    val_data = None

    for i, row in df.iterrows():
        image_path = row['npz_path']
        if train_data is None:
            train_data = (image_path)
        else:
            train_data = train_data + (image_path)

    return train_data, val_data

if __name__ == "__main__":
    # Example usage
    print("Creating U-Net model...")

    if not os.path.exists("model.h5"):
        # Create model
        model = unet_model(input_shape=(256, 256, 4), num_classes=3, dropout=0.2)
        
        # Compile with default settings
        model = compile_model(model, learning_rate=1e-4)
        
        # Print model summary
        model.summary()

        model.save('model.h5')
    else:
        model = tf.keras.models.load_model('model.h5', custom_objects={'MeanIoU': MeanIoU, 'dice_coefficient': dice_coefficient})
        
    print("\nModel created successfully!")
    print(f"Total parameters: {model.count_params():,}")
    print("\nTo train the model:")
    print("1. Prepare your dataset")
    print("2. Create data generators/loaders")
    print("3. Call: model.fit(train_data, validation_data=val_data, epochs=100, callbacks=create_callbacks())")

    train_data, val_data = load_dataset()

    model.fit(train_data, validation_data=val_data, epochs=100, callbacks=create_callbacks())