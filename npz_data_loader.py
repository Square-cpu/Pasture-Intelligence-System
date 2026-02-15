"""
Custom Data Loader for NPZ Tiles with Manifest
Works with the tiling pipeline output
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path
import albumentations as A
import cv2
from sklearn.model_selection import train_test_split


class NPZTileDataset:
    """Dataset class for NPZ tiles with manifest"""
    
    def __init__(self, manifest_path, tile_dir=None, filter_positives_only=False,
                 balance_classes=False, pos_weight=1.0):
        """
        Args:
            manifest_path: Path to manifest.csv
            tile_dir: Optional override for tile directory
            filter_positives_only: Only load positive tiles
            balance_classes: Balance positive/negative tiles
            pos_weight: Weight multiplier for positive samples when balancing
        """
        self.manifest = pd.read_csv(manifest_path)
        self.tile_dir = Path(tile_dir) if tile_dir else None
        
        # Filter positives if requested
        if filter_positives_only:
            self.manifest = self.manifest[self.manifest['has_positives'] == 1]
            print(f"Filtered to {len(self.manifest)} positive tiles")
        
        # Balance classes if requested
        if balance_classes and not filter_positives_only:
            self.manifest = self._balance_classes(pos_weight)
        
        print(f"Loaded manifest with {len(self.manifest)} tiles")
        if 'has_positives' in self.manifest.columns:
            n_pos = (self.manifest['has_positives'] == 1).sum()
            n_neg = (self.manifest['has_positives'] == 0).sum()
            print(f"  - Positive: {n_pos}")
            print(f"  - Negative: {n_neg}")
            if n_pos + n_neg > 0:
                print(f"  - Ratio: {n_pos/(n_pos+n_neg):.2%} positive")
    
    def _balance_classes(self, pos_weight=1.0):
        """Balance positive and negative samples"""
        pos_samples = self.manifest[self.manifest['has_positives'] == 1]
        neg_samples = self.manifest[self.manifest['has_positives'] == 0]
        
        n_pos = len(pos_samples)
        n_neg = len(neg_samples)
        
        # Target: keep all positives, sample negatives
        target_neg = int(n_pos / pos_weight)
        
        if n_neg > target_neg:
            neg_samples = neg_samples.sample(n=target_neg, random_state=42)
            print(f"Balanced: {n_pos} pos + {target_neg} neg (from {n_neg} available)")
        
        balanced = pd.concat([pos_samples, neg_samples]).sample(frac=1, random_state=42)
        return balanced.reset_index(drop=True)
    
    def __len__(self):
        return len(self.manifest)
    
    def __getitem__(self, idx):
        """Load a single tile"""
        row = self.manifest.iloc[idx]
        
        # Get path
        npz_path = row['npz_path']
        if self.tile_dir:
            npz_path = self.tile_dir / Path(npz_path).name
        
        # Load NPZ
        data = np.load(npz_path)
        image = data['image']
        mask = data['mask']
        
        return image, mask, row.to_dict()
    
    def split(self, val_split=0.2, test_split=0.1, stratify=True, random_state=42):
        """
        Split dataset into train/val/test
        
        Args:
            val_split: Fraction for validation
            test_split: Fraction for test
            stratify: Stratify split by has_positives
            random_state: Random seed
        
        Returns:
            train_dataset, val_dataset, test_dataset
        """
        indices = np.arange(len(self.manifest))
        
        if stratify and 'has_positives' in self.manifest.columns:
            stratify_col = self.manifest['has_positives'].values
        else:
            stratify_col = None
        
        # First split: train+val vs test
        if test_split > 0:
            train_val_idx, test_idx = train_test_split(
                indices,
                test_size=test_split,
                stratify=stratify_col,
                random_state=random_state
            )
            
            # Second split: train vs val
            if stratify_col is not None:
                stratify_trainval = stratify_col[train_val_idx]
            else:
                stratify_trainval = None
            
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=val_split / (1 - test_split),
                stratify=stratify_trainval,
                random_state=random_state
            )
        else:
            # Only train/val split
            train_idx, val_idx = train_test_split(
                indices,
                test_size=val_split,
                stratify=stratify_col,
                random_state=random_state
            )
            test_idx = np.array([])
        
        # Create subset datasets
        train_ds = NPZTileSubset(self, train_idx)
        val_ds = NPZTileSubset(self, val_idx)
        test_ds = NPZTileSubset(self, test_idx) if len(test_idx) > 0 else None
        
        print(f"\nDataset split:")
        print(f"  Train: {len(train_ds)} tiles")
        print(f"  Val: {len(val_ds)} tiles")
        if test_ds:
            print(f"  Test: {len(test_ds)} tiles")
        
        return train_ds, val_ds, test_ds


class NPZTileSubset:
    """Subset of NPZTileDataset"""
    
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


class NPZDataGenerator(tf.keras.utils.Sequence):
    """
    Keras data generator for NPZ tiles
    Compatible with the training pipeline
    """
    
    def __init__(self, dataset, batch_size=8, shuffle=True,
                 augmentation=None, num_classes=3):
        """
        Args:
            dataset: NPZTileDataset or NPZTileSubset
            batch_size: Batch size
            shuffle: Shuffle after each epoch
            augmentation: Albumentations transform
            num_classes: Number of output classes for one-hot encoding
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augmentation = augmentation
        self.num_classes = num_classes
        self.indices = np.arange(len(dataset))
        
        if shuffle:
            np.random.shuffle(self.indices)
    
    def __len__(self):
        return int(np.ceil(len(self.dataset) / self.batch_size))
    
    def __getitem__(self, batch_idx):
        """Generate one batch"""
        # Get batch indices
        start_idx = batch_idx * self.batch_size
        end_idx = min(start_idx + self.batch_size, len(self.dataset))
        batch_indices = self.indices[start_idx:end_idx]
        
        # Load batch
        images = []
        masks = []
        
        for idx in batch_indices:
            image, mask, metadata = self.dataset[idx]
            
            # Apply augmentation
            if self.augmentation is not None:
                augmented = self.augmentation(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
            
            # Convert mask to one-hot if needed
            if len(mask.shape) == 2:
                mask_onehot = self._mask_to_onehot(mask, self.num_classes)
            else:
                mask_onehot = mask
            
            images.append(image)
            masks.append(mask_onehot)
        
        return np.array(images, dtype=np.float32), np.array(masks, dtype=np.float32)
    
    def on_epoch_end(self):
        """Shuffle after epoch"""
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def _mask_to_onehot(self, mask, num_classes):
        """Convert integer mask to one-hot encoding"""
        h, w = mask.shape
        mask_onehot = np.zeros((h, w, num_classes), dtype=np.float32)
        
        for c in range(num_classes):
            mask_onehot[:, :, c] = (mask == c).astype(np.float32)
        
        return mask_onehot


def create_augmentation_pipeline(advanced=True, include_sar=True):
    """
    Create augmentation pipeline
    
    Args:
        advanced: Use advanced augmentations
        include_sar: If True, avoid color augmentations that don't make sense for SAR
    """
    if advanced:
        transforms = [
            # Geometric
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.2,
                rotate_limit=45,
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                p=0.5
            ),
            
            # Intensity (careful with SAR bands)
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.3 if include_sar else 0.5
            ),
            
            # Noise and blur
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.GaussianBlur(blur_limit=(3, 7), p=0.2),
            
            # Coarse dropout (simulate missing data)
            A.CoarseDropout(
                max_holes=8,
                max_height=32,
                max_width=32,
                fill_value=0,
                p=0.3
            ),
        ]
        
        # Add optical-specific augmentations if not all SAR
        if not include_sar:
            transforms.extend([
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20,
                    p=0.3
                ),
            ])
    
    else:
        # Basic augmentation
        transforms = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
        ]
    
    return A.Compose(transforms)


def analyze_dataset(manifest_path):
    """
    Analyze dataset statistics
    
    Args:
        manifest_path: Path to manifest.csv
    """
    manifest = pd.read_csv(manifest_path)
    
    print("=" * 60)
    print("DATASET ANALYSIS")
    print("=" * 60)
    print(f"\nTotal tiles: {len(manifest)}")
    
    if 'has_positives' in manifest.columns:
        pos_count = (manifest['has_positives'] == 1).sum()
        neg_count = (manifest['has_positives'] == 0).sum()
        print(f"\nClass distribution:")
        print(f"  Positive: {pos_count} ({pos_count/len(manifest)*100:.1f}%)")
        print(f"  Negative: {neg_count} ({neg_count/len(manifest)*100:.1f}%)")
    
    if 'positive_pixels' in manifest.columns:
        pos_tiles = manifest[manifest['has_positives'] == 1]
        if len(pos_tiles) > 0:
            print(f"\nPositive pixel statistics:")
            print(f"  Mean: {pos_tiles['positive_pixels'].mean():.1f}")
            print(f"  Median: {pos_tiles['positive_pixels'].median():.1f}")
            print(f"  Min: {pos_tiles['positive_pixels'].min():.0f}")
            print(f"  Max: {pos_tiles['positive_pixels'].max():.0f}")
    
    if 'variance' in manifest.columns:
        print(f"\nImage variance statistics:")
        print(f"  Mean: {manifest['variance'].mean():.4f}")
        print(f"  Median: {manifest['variance'].median():.4f}")
    
    if 'date' in manifest.columns:
        unique_dates = manifest['date'].unique()
        print(f"\nTemporal coverage:")
        print(f"  Unique dates: {len(unique_dates)}")
        for date in sorted(unique_dates):
            count = (manifest['date'] == date).sum()
            print(f"    {date}: {count} tiles")
    
    if 'source_tif' in manifest.columns:
        unique_sources = manifest['source_tif'].unique()
        print(f"\nSource files:")
        print(f"  Unique sources: {len(unique_sources)}")
    
    print()


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze NPZ tile dataset')
    parser.add_argument('--manifest', type=str, default='data/manifests/manifest.csv',
                       help='Path to manifest.csv')
    parser.add_argument('--test-loader', action='store_true',
                       help='Test data loader')
    
    args = parser.parse_args()
    
    # Analyze dataset
    analyze_dataset(args.manifest)
    
    # Test data loader
    if args.test_loader:
        print("\nTesting data loader...")
        dataset = NPZTileDataset(args.manifest, balance_classes=True, pos_weight=0.3)
        
        # Split dataset
        train_ds, val_ds, test_ds = dataset.split(val_split=0.2, test_split=0.1)
        
        # Create generators
        augmentation = create_augmentation_pipeline(advanced=True, include_sar=True)
        
        train_gen = NPZDataGenerator(
            train_ds,
            batch_size=8,
            shuffle=True,
            augmentation=augmentation,
            num_classes=3
        )
        
        val_gen = NPZDataGenerator(
            val_ds,
            batch_size=8,
            shuffle=False,
            augmentation=None,
            num_classes=3
        )
        
        # Test loading a batch
        print(f"\nTesting batch loading...")
        X, y = train_gen[0]
        print(f"  Batch shape: X={X.shape}, y={y.shape}")
        print(f"  X range: [{X.min():.3f}, {X.max():.3f}]")
        print(f"  y classes: {y.argmax(axis=-1).max() + 1}")
        print(f"\n✓ Data loader working correctly!")
