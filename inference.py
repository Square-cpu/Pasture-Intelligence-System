"""
Inference Script for NPZ Tiles
Run predictions on test tiles and visualize results
"""

import numpy as np
import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt
import json
import argparse
from scipy import ndimage
import cv2

from npz_data_loader import NPZTileDataset


class NPZInference:
    """Inference on NPZ tiles"""
    
    def __init__(self, model_path):
        """Load trained model"""
        print(f"Loading model from {model_path}...")
        self.model = tf.keras.models.load_model(model_path, compile=False)
        print("✓ Model loaded successfully")
        
        # Get model info
        input_shape = self.model.input_shape
        output_shape = self.model.output_shape
        print(f"  Input shape: {input_shape}")
        print(f"  Output shape: {output_shape}")
        
        self.num_classes = output_shape[-1]
    
    def predict_tile(self, image):
        """
        Predict on single tile
        
        Args:
            image: numpy array (H, W, C)
        
        Returns:
            prediction: numpy array (H, W, num_classes)
        """
        # Add batch dimension
        image_batch = np.expand_dims(image, axis=0)
        
        # Predict
        prediction = self.model.predict(image_batch, verbose=0)[0]
        
        return prediction
    
    def postprocess(self, prediction, threshold=0.5, min_size=10):
        """
        Post-process prediction
        
        Args:
            prediction: Model output (H, W, num_classes)
            threshold: Probability threshold
            min_size: Minimum object size in pixels
        
        Returns:
            Dictionary with processed results
        """
        results = {}
        
        for class_idx in range(1, self.num_classes):  # Skip background
            # Get probability map for this class
            prob_map = prediction[:, :, class_idx]
            
            # Threshold
            binary_mask = prob_map > threshold
            
            # Remove small objects
            binary_mask = self._remove_small_objects(binary_mask, min_size)
            
            # Connected components
            labeled, num_objects = ndimage.label(binary_mask)
            
            # Extract object properties
            objects = []
            for obj_id in range(1, num_objects + 1):
                obj_mask = (labeled == obj_id)
                obj_pixels = np.argwhere(obj_mask)
                
                if len(obj_pixels) > 0:
                    centroid = obj_pixels.mean(axis=0)
                    size = len(obj_pixels)
                    confidence = prob_map[obj_mask].mean()
                    
                    objects.append({
                        'centroid': (int(centroid[0]), int(centroid[1])),
                        'size': int(size),
                        'confidence': float(confidence),
                        'bbox': self._get_bbox(obj_pixels)
                    })
            
            results[f'class_{class_idx}'] = {
                'count': num_objects,
                'objects': objects,
                'mask': binary_mask,
                'probability': prob_map
            }
        
        return results
    
    def _remove_small_objects(self, mask, min_size):
        """Remove small connected components"""
        labeled, num = ndimage.label(mask)
        sizes = ndimage.sum(mask, labeled, range(1, num + 1))
        mask_sizes = sizes < min_size
        remove_pixel = mask_sizes[labeled - 1]
        labeled[remove_pixel] = 0
        return labeled > 0
    
    def _get_bbox(self, pixels):
        """Get bounding box from pixel coordinates"""
        y_coords = pixels[:, 0]
        x_coords = pixels[:, 1]
        return {
            'y_min': int(y_coords.min()),
            'y_max': int(y_coords.max()),
            'x_min': int(x_coords.min()),
            'x_max': int(x_coords.max())
        }
    
    def visualize_prediction(self, image, mask, prediction, results, 
                           save_path=None, class_names=None):
        """
        Visualize prediction results
        
        Args:
            image: Input image (H, W, C)
            mask: Ground truth mask (H, W)
            prediction: Model prediction (H, W, num_classes)
            results: Post-processed results
            save_path: Path to save figure
            class_names: List of class names
        """
        if class_names is None:
            class_names = [f'Class {i}' for i in range(self.num_classes)]
        
        # Number of classes to show (excluding background)
        n_classes = self.num_classes - 1
        
        # Create figure
        fig, axes = plt.subplots(2, n_classes + 1, figsize=(5*(n_classes+1), 10))
        
        # Make 2D if only one class
        if n_classes == 1:
            axes = axes.reshape(2, -1)
        
        # RGB visualization (use bands 7,8,9 if available, else fall back to first 3 channels)
        if image.shape[-1] >= 9:
            # bands 7,8,9 -> indices 6,7,8 (0-based)
            rgb = image[:, :, [6, 7, 8]].astype(np.float32)
            # Normalize for visualization
            rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-10)
            rgb = np.clip(rgb * 2, 0, 1)
        elif image.shape[-1] >= 3:
            rgb = image[:, :, :3].astype(np.float32)
            rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-10)
            rgb = np.clip(rgb * 2, 0, 1)
        else:
            # Grayscale
            rgb = np.repeat(image[:, :, 0:1], 3, axis=-1)
            rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-10)
        
        # Row 1: Predictions
        axes[0, 0].imshow(rgb)
        axes[0, 0].set_title('Input Image', fontsize=12)
        axes[0, 0].axis('off')
        
        for class_idx in range(1, self.num_classes):
            col_idx = class_idx
            class_results = results[f'class_{class_idx}']
            
            axes[0, col_idx].imshow(rgb)
            
            # Overlay prediction mask
            mask_overlay = np.ma.masked_where(
                class_results['mask'] == 0,
                class_results['mask']
            )
            axes[0, col_idx].imshow(mask_overlay, cmap='Reds', alpha=0.6)
            
            # Mark detected objects
            for obj in class_results['objects']:
                y, x = obj['centroid']
                axes[0, col_idx].plot(x, y, 'r*', markersize=10)
            
            axes[0, col_idx].set_title(
                f"{class_names[class_idx]} Prediction\n({class_results['count']} detected)",
                fontsize=12
            )
            axes[0, col_idx].axis('off')
        
        # Row 2: Ground truth and probability maps
        axes[1, 0].imshow(rgb)
        
        # Overlay ground truth
        for class_idx in range(1, self.num_classes):
            gt_mask = (mask == class_idx)
            if gt_mask.any():
                gt_overlay = np.ma.masked_where(gt_mask == 0, gt_mask)
                axes[1, 0].imshow(gt_overlay, cmap='Blues', alpha=0.5)
        
        axes[1, 0].set_title('Ground Truth', fontsize=12)
        axes[1, 0].axis('off')
        
        for class_idx in range(1, self.num_classes):
            col_idx = class_idx
            class_results = results[f'class_{class_idx}']
            
            im = axes[1, col_idx].imshow(
                class_results['probability'],
                cmap='hot',
                vmin=0,
                vmax=1
            )
            axes[1, col_idx].set_title(
                f"{class_names[class_idx]} Confidence",
                fontsize=12
            )
            axes[1, col_idx].axis('off')
            plt.colorbar(im, ax=axes[1, col_idx], fraction=0.046)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved visualization: {save_path}")
        
        plt.show()


def evaluate_on_dataset(model_path, manifest_path, output_dir, 
                       threshold=0.5, max_samples=None, class_names=None):
    """
    Run inference on dataset and generate visualizations
    
    Args:
        model_path: Path to trained model
        manifest_path: Path to manifest
        output_dir: Directory to save results
        threshold: Detection threshold
        max_samples: Maximum number of samples to process
        class_names: List of class names
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Load model
    inference = NPZInference(model_path)
    
    # Load dataset
    print(f"\nLoading dataset from {manifest_path}...")
    dataset = NPZTileDataset(manifest_path)
    
    # Process samples
    n_samples = min(len(dataset), max_samples) if max_samples else len(dataset)
    print(f"Processing {n_samples} samples...")
    
    all_results = []
    
    for i in range(n_samples):
        if (i + 1) % 10 == 0:
            print(f"Progress: {i+1}/{n_samples}", end='\r')
        
        # Load tile
        image, mask, metadata = dataset[i]
        
        # Predict
        prediction = inference.predict_tile(image)
        
        # Post-process
        results = inference.postprocess(prediction, threshold=threshold)
        
        # Save results
        tile_id = metadata.get('tile_id', i)
        
        # Create visualization
        vis_path = output_dir / f'prediction_{tile_id:06d}.png'
        inference.visualize_prediction(
            image, mask, prediction, results,
            save_path=str(vis_path),
            class_names=class_names
        )
        plt.close()
        
        # Save numerical results
        result_summary = {
            'tile_id': tile_id,
            'metadata': metadata,
        }
        
        for class_name, class_results in results.items():
            result_summary[class_name] = {
                'count': class_results['count'],
                'objects': class_results['objects']
            }
        
        all_results.append(result_summary)
    
    print(f"\nProcessed {n_samples} tiles")
    
    # Save summary
    summary_path = output_dir / 'inference_results.json'
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"✓ Results saved: {summary_path}")
    
    # Calculate overall statistics
    total_detections = {}
    for class_idx in range(1, inference.num_classes):
        class_key = f'class_{class_idx}'
        total = sum(r[class_key]['count'] for r in all_results)
        total_detections[class_key] = total
    
    print("\nDetection Summary:")
    for class_key, count in total_detections.items():
        print(f"  {class_key}: {count} detections across {n_samples} tiles")
    
    return all_results


def main():
    parser = argparse.ArgumentParser(description='Run inference on NPZ tiles')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--manifest', type=str, default='data/manifests/manifest.csv',
                       help='Path to manifest')
    parser.add_argument('--output', type=str, default='experiments/cattle_detection_2/results/inference',
                       help='Output directory')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Detection threshold')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='Maximum samples to process')
    parser.add_argument('--classes', type=str, nargs='+',
                       default=['Background', 'Cattle'],
                       help='Class names')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"Error: Model not found: {args.model}")
        return
    
    # Check if manifest exists
    if not Path(args.manifest).exists():
        print(f"Error: Manifest not found: {args.manifest}")
        return
    
    # Run inference
    results = evaluate_on_dataset(
        args.model,
        args.manifest,
        args.output,
        threshold=args.threshold,
        max_samples=args.max_samples,
        class_names=args.classes
    )
    
    print("\n✓ Inference complete!")
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
