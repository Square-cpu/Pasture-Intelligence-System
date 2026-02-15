"""
Training Script for Cattle Detection - NPZ Tile Format
Works with manifest.csv and .npz tiles
"""

import tensorflow as tf
import numpy as np
from pathlib import Path
import argparse
import json
from datetime import datetime
import sys

# Import custom data loader
from npz_data_loader import (
    NPZTileDataset, NPZDataGenerator,
    create_augmentation_pipeline, analyze_dataset
)

# Import model components
from unet_model import (
    unet_model, compile_model, create_callbacks,
    combined_loss, dice_coefficient, MeanIoU
)


def setup_directories(experiment_name):
    """Create experiment directories"""
    exp_dir = Path('experiments') / experiment_name
    dirs = {
        'checkpoints': exp_dir / 'checkpoints',
        'logs': exp_dir / 'logs',
        'results': exp_dir / 'results',
    }
    
    for name, path in dirs.items():
        path.mkdir(exist_ok=True, parents=True)
        print(f"✓ {name}: {path}")
    
    return dirs


def determine_num_channels(manifest_path):
    """Determine number of channels from first tile"""
    import pandas as pd
    manifest = pd.read_csv(manifest_path)
    
    if len(manifest) == 0:
        raise ValueError("Empty manifest!")
    
    # Load first tile to check dimensions
    first_tile_path = manifest.iloc[0]['npz_path']
    data = np.load(first_tile_path)
    image = data['image']
    
    return image.shape[-1]


def calculate_class_weights(manifest_path, num_classes=2):
    """
    Calculate class weights from manifest statistics
    
    Args:
        manifest_path: Path to manifest
        num_classes: Number of classes
    
    Returns:
        List of class weights
    """
    import pandas as pd
    manifest = pd.read_csv(manifest_path)
    
    # Sample some tiles to calculate pixel distribution
    n_samples = min(100, len(manifest))
    sample_indices = np.random.choice(len(manifest), n_samples, replace=False)
    
    class_counts = np.zeros(num_classes)
    
    print(f"Calculating class weights from {n_samples} sample tiles...")
    for idx in sample_indices:
        tile_path = manifest.iloc[idx]['npz_path']
        data = np.load(tile_path)
        mask = data['mask']
        
        for c in range(num_classes):
            class_counts[c] += (mask == c).sum()
    
    # Calculate weights (inverse frequency)
    total_pixels = class_counts.sum()
    class_weights = total_pixels / (num_classes * class_counts + 1e-10)
    
    # Normalize so background weight = 1.0
    class_weights = class_weights / class_weights[0]
    
    print(f"Class weights: {class_weights}")
    return class_weights.tolist()


def train_model(config):
    """Main training function"""
    print("=" * 70)
    print("CATTLE DETECTION TRAINING - NPZ TILE FORMAT")
    print("=" * 70)
    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    print()
    
    # Analyze dataset first
    print("Analyzing dataset...")
    analyze_dataset(config['manifest_path'])
    
    # Setup directories
    print("\nSetting up experiment directories...")
    dirs = setup_directories(config['experiment_name'])
    
    # Auto-detect number of channels
    if config['input_channels'] == 'auto':
        print("\nAuto-detecting number of input channels...")
        config['input_channels'] = determine_num_channels(config['manifest_path'])
        print(f"Detected {config['input_channels']} channels")
    
    # Load dataset
    print("\nLoading dataset from manifest...")
    dataset = NPZTileDataset(
        config['manifest_path'],
        tile_dir=config.get('tile_dir'),
        balance_classes=config['balance_classes'],
        pos_weight=config['positive_weight']
    )
    
    # Split dataset
    print("\nSplitting dataset...")
    train_ds, val_ds, test_ds = dataset.split(
        val_split=config['val_split'],
        test_split=config['test_split'],
        stratify=True,
        random_state=42
    )
    
    # Calculate class weights if requested
    if config['auto_class_weights']:
        print("\nCalculating class weights...")
        class_weights = calculate_class_weights(
            config['manifest_path'],
            num_classes=config['num_classes']
        )
        config['class_weights'] = class_weights
    
    # Create augmentation
    print("\nCreating augmentation pipeline...")
    if config['augmentation']:
        augmentation = create_augmentation_pipeline(
            advanced=True,
            include_sar=True  # We have SAR data
        )
        print("✓ Advanced augmentation enabled")
    else:
        augmentation = None
        print("✓ No augmentation")
    
    # Create data generators
    print("\nCreating data generators...")
    train_gen = NPZDataGenerator(
        train_ds,
        batch_size=config['batch_size'],
        shuffle=True,
        augmentation=augmentation,
        num_classes=config['num_classes']
    )
    
    val_gen = NPZDataGenerator(
        val_ds,
        batch_size=config['batch_size'],
        shuffle=False,
        augmentation=None,
        num_classes=config['num_classes']
    )
    
    print(f"✓ Train batches per epoch: {len(train_gen)}")
    print(f"✓ Val batches per epoch: {len(val_gen)}")
    
    # Test data loading
    print("\nTesting data loading...")
    X_test, y_test = train_gen[0]
    print(f"✓ Batch shape: images={X_test.shape}, masks={y_test.shape}")
    print(f"✓ Image range: [{X_test.min():.3f}, {X_test.max():.3f}]")
    
    # Build model
    print("\nBuilding U-Net model...")
    model = unet_model(
        input_shape=(config['patch_size'], config['patch_size'], config['input_channels']),
        num_classes=config['num_classes'],
        dropout=config['dropout']
    )
    
    # Compile
    print("Compiling model...")
    model = compile_model(
        model,
        learning_rate=config['learning_rate'],
        class_weights=config.get('class_weights')
    )
    
    # Print summary
    print("\nModel Summary:")
    model.summary()
    print(f"Total parameters: {model.count_params():,}")
    
    # Create callbacks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = dirs['checkpoints'] / f'best_model_{timestamp}.h5'
    
    callbacks = create_callbacks(
        model_path=str(model_path),
        patience=config['early_stopping_patience']
    )
    
    # Add TensorBoard with correct log directory
    callbacks.append(
        tf.keras.callbacks.TensorBoard(
            log_dir=str(dirs['logs']),
            histogram_freq=1
        )
    )
    
    # Save config
    config_path = dirs['results'] / f'config_{timestamp}.json'
    with open(config_path, 'w') as f:
        # Convert any Path objects to strings
        config_save = {k: str(v) if isinstance(v, Path) else v 
                      for k, v in config.items()}
        json.dump(config_save, f, indent=2)
    print(f"\n✓ Configuration saved: {config_path}")
    
    # Train
    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    print(f"Monitor training: tensorboard --logdir {dirs['logs']}")
    print()
    
    try:
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=config['epochs'],
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 70)
        
        # Save final model
        final_model_path = dirs['checkpoints'] / f'final_model_{timestamp}.h5'
        model.save(str(final_model_path))
        print(f"\n✓ Final model: {final_model_path}")
        print(f"✓ Best model: {model_path}")
        
        # Save history
        history_path = dirs['results'] / f'history_{timestamp}.json'
        history_dict = {k: [float(x) for x in v] for k, v in history.history.items()}
        
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        print(f"✓ Training history: {history_path}")
        
        # Print final metrics
        print("\nFinal Metrics:")
        print(f"  Train Loss: {history.history['loss'][-1]:.4f}")
        print(f"  Val Loss: {history.history['val_loss'][-1]:.4f}")
        print(f"  Train Accuracy: {history.history['accuracy'][-1]:.4f}")
        print(f"  Val Accuracy: {history.history['val_accuracy'][-1]:.4f}")
        
        if 'val_mean_iou' in history.history:
            best_iou = max(history.history['val_mean_iou'])
            print(f"  Best Val IoU: {best_iou:.4f}")
        
        # Evaluate on test set if available
        if test_ds is not None:
            print("\nEvaluating on test set...")
            test_gen = NPZDataGenerator(
                test_ds,
                batch_size=config['batch_size'],
                shuffle=False,
                augmentation=None,
                num_classes=config['num_classes']
            )
            
            test_results = model.evaluate(test_gen, verbose=1)
            print(f"Test Loss: {test_results[0]:.4f}")
            print(f"Test Accuracy: {test_results[1]:.4f}")
        
        print("\n" + "=" * 70)
        print("Next steps:")
        print("1. Review TensorBoard: tensorboard --logdir experiments/{}/logs".format(
            config['experiment_name']))
        print("2. Run inference: python inference_npz.py --model {}".format(model_path))
        print("3. Evaluate results and iterate")
        print("=" * 70)
        
        return model, history
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        return None, None
    
    except Exception as e:
        print(f"\n\nError during training: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


def create_default_config():
    """Create default configuration"""
    config = {
        # Experiment
        'experiment_name': f'cattle_detection_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        
        # Data
        'manifest_path': 'data/manifests/manifest.csv',
        'tile_dir': None,  # Use paths from manifest
        'patch_size': 256,
        'input_channels': 'auto',  # Auto-detect from data
        'num_classes': 2,  # background, cattle, kraal (adjust if needed)
        
        # Dataset split
        'val_split': 0.2,
        'test_split': 0.1,
        
        # Class balancing
        'balance_classes': True,
        'positive_weight': 0.3,  # Target 30% positive samples
        'auto_class_weights': True,  # Auto-calculate class weights
        'class_weights': None,  # Will be set if auto_class_weights=True
        
        # Model
        'dropout': 0.2,
        
        # Training
        'batch_size': 8,
        'epochs': 100,
        'learning_rate': 1e-4,
        'early_stopping_patience': 15,
        
        # Augmentation
        'augmentation': True,
    }
    return config


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Train cattle detection model on NPZ tiles')
    parser.add_argument('--manifest', type=str, help='Path to manifest.csv')
    parser.add_argument('--experiment', type=str, help='Experiment name')
    parser.add_argument('--config', type=str, help='Path to config JSON')
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--no-augmentation', action='store_true', help='Disable augmentation')
    parser.add_argument('--no-balance', action='store_true', help='Disable class balancing')
    parser.add_argument('--analyze-only', action='store_true', help='Only analyze dataset')
    
    args = parser.parse_args()
    
    # Load or create config
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = json.load(f)
        print(f"Loaded config from {args.config}")
    else:
        config = create_default_config()
        print("Using default configuration")
    
    # Override with command line args
    if args.manifest:
        config['manifest_path'] = args.manifest
    if args.experiment:
        config['experiment_name'] = args.experiment
    if args.epochs:
        config['epochs'] = args.epochs
    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.no_augmentation:
        config['augmentation'] = False
    if args.no_balance:
        config['balance_classes'] = False
    
    # Check if manifest exists
    if not Path(config['manifest_path']).exists():
        print(f"Error: Manifest not found: {config['manifest_path']}")
        print("Run make_tiles.py first to create tiles and manifest")
        sys.exit(1)
    
    # Analyze only mode
    if args.analyze_only:
        analyze_dataset(config['manifest_path'])
        sys.exit(0)
    
    # Check GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"\n✓ GPU available: {len(gpus)} device(s)")
        for gpu in gpus:
            print(f"  {gpu}")
    else:
        print("\n⚠ No GPU detected - training will be slow")
    
    # Train
    model, history = train_model(config)
    
    if model is not None:
        print("\n✓ Training pipeline completed successfully!")


if __name__ == "__main__":
    main()
