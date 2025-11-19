"""
Inference script for Human3D model on custom point cloud data.

This script provides inference on custom point cloud data (.ply files) using either:
1. Human3D model (mask3d_hp): Multi-Human Body Part Segmentation (MHBPS) - segments humans and 16 body parts
2. Mask3D model (mask3d): Human Instance Segmentation - segments whole humans only

Usage:
    python inference.py --input_file path/to/your/pointcloud.ply --checkpoint checkpoints/human3d.ckpt --model_type human3d
    python inference.py --input_file path/to/your/pointcloud.ply --checkpoint checkpoints/mask3d.ckpt --model_type mask3d
"""

import argparse
import sys
from pathlib import Path

import albumentations as A
import hydra
import MinkowskiEngine as ME
import numpy as np
import open3d as o3d
import torch
from hydra import compose, initialize
from loguru import logger
from omegaconf import OmegaConf

from utils.utils import load_checkpoint_with_missing_or_exsessive_keys


class InferenceModel(torch.nn.Module):
    """Wrapper for the segmentation model."""

    def __init__(self, cfg):
        super().__init__()
        self.model = hydra.utils.instantiate(cfg.model)

    def forward(
        self,
        x,
        point2segment=None,
        raw_coordinates=None,
        is_eval=True,
        clip_feat=None,
        clip_pos=None,
    ):
        return self.model(
            x,
            point2segment,
            raw_coordinates=raw_coordinates,
            is_eval=is_eval,
            clip_feat=clip_feat,
            clip_pos=clip_pos,
        )


def get_model(checkpoint_path, model_type="human3d"):
    """
    Initialize and load the model.

    Args:
        checkpoint_path: Path to the checkpoint file
        model_type: Either "human3d" or "mask3d"

    Returns:
        model: Loaded model
        cfg: Configuration object
    """
    # Initialize Hydra
    with initialize(version_base=None, config_path="conf"):
        cfg = compose(config_name="config_base_instance_segmentation.yaml")

    # Common configuration
    cfg.general.checkpoint = checkpoint_path
    cfg.general.train_mode = False
    cfg.general.save_visualizations = False
    cfg.data.num_workers = 0
    cfg.general.topk_per_image = -1

    # Model-specific configuration
    if model_type == "human3d":
        logger.info("Loading Human3D model (Multi-Human Body Part Segmentation)")
        cfg.general.experiment_name = "Human3D_inference"
        cfg.general.project_name = "human3d"
        cfg.general.num_targets = 16  # 16 body parts
        cfg.data.num_labels = 16
        cfg.model = OmegaConf.create({
            "_target_": "models.Mask3DHumanParts"
        })
        # Load the full config from mask3d_hp.yaml
        with initialize(version_base=None, config_path="conf/model"):
            model_cfg = compose(config_name="mask3d_hp.yaml")
        cfg.model.update(model_cfg)
        cfg.loss = "set_criterion_hp"
    elif model_type == "mask3d":
        logger.info("Loading Mask3D model (Human Instance Segmentation)")
        cfg.general.experiment_name = "Mask3D_inference"
        cfg.general.project_name = "mask3d_humanseg"
        cfg.general.num_targets = 2  # Background and human
        cfg.data.num_labels = 2
        cfg.model = OmegaConf.create({
            "_target_": "models.Mask3D"
        })
        # Load the full config from mask3d.yaml
        with initialize(version_base=None, config_path="conf/model"):
            model_cfg = compose(config_name="mask3d.yaml")
        cfg.model.update(model_cfg)
        cfg.loss = "set_criterion"
        cfg.model.num_classes = 2
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Use 'human3d' or 'mask3d'")

    # Override backbone
    cfg.model.config.backbone._target_ = "models.Res16UNet18B"

    # Create model
    model = InferenceModel(cfg)

    # Load checkpoint
    if checkpoint_path and Path(checkpoint_path).exists():
        logger.info(f"Loading checkpoint from {checkpoint_path}")
        cfg, model = load_checkpoint_with_missing_or_exsessive_keys(cfg, model)
    else:
        logger.warning(f"Checkpoint not found at {checkpoint_path}")
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    return model, cfg


def load_point_cloud(pcl_file):
    """
    Load point cloud from file.

    Args:
        pcl_file: Path to .ply file

    Returns:
        mesh: Open3D mesh/point cloud object
    """
    logger.info(f"Loading point cloud from {pcl_file}")

    if not Path(pcl_file).exists():
        raise FileNotFoundError(f"Point cloud file not found: {pcl_file}")

    # Try to read as mesh first (with triangles)
    mesh = o3d.io.read_triangle_mesh(pcl_file)

    # If no vertices, try reading as point cloud
    if len(mesh.vertices) == 0:
        pcd = o3d.io.read_point_cloud(pcl_file)
        # Convert to mesh format for consistency
        mesh.vertices = pcd.points
        mesh.vertex_colors = pcd.colors if pcd.has_colors() else o3d.utility.Vector3dVector()

    logger.info(f"Loaded {len(mesh.vertices)} points")
    return mesh


def prepare_data(mesh, device, voxel_size=0.02):
    """
    Prepare point cloud data for inference.

    Args:
        mesh: Open3D mesh object
        device: torch device
        voxel_size: Voxel size for sparse quantization

    Returns:
        data: MinkowskiEngine SparseTensor
        points: Original point coordinates
        colors: Original point colors
        features: Voxelized features
        unique_map: Mapping from voxelized to original points
        inverse_map: Inverse mapping
    """
    # Color normalization (using egobody statistics)
    color_mean = (0.47793125906962, 0.4303257521323044, 0.3749598901421883)
    color_std = (0.2834475483823543, 0.27566157565723015, 0.27018971370874995)
    normalize_color = A.Normalize(mean=color_mean, std=color_std)

    points = np.asarray(mesh.vertices)

    # Handle colors
    if len(mesh.vertex_colors) == 0:
        logger.warning("No colors found in point cloud, using white color")
        colors = np.ones((len(points), 3), dtype=np.float32)
    else:
        colors = np.asarray(mesh.vertex_colors)
        # If colors are in [0, 1] range, keep them, otherwise normalize
        if colors.max() > 1.0:
            colors = colors / 255.0

    # Normalize colors
    pseudo_image = (colors * 255).astype(np.uint8)[np.newaxis, :, :]
    colors = np.squeeze(normalize_color(image=pseudo_image)["image"])

    # Voxelize point cloud
    coords = np.floor(points / voxel_size)

    # Sparse quantization
    _, _, unique_map, inverse_map = ME.utils.sparse_quantize(
        coordinates=torch.from_numpy(coords).contiguous(),
        features=torch.from_numpy(colors).float(),
        return_index=True,
        return_inverse=True,
    )

    sample_coordinates = coords[unique_map]
    coordinates = [torch.from_numpy(sample_coordinates).int()]
    sample_features = colors[unique_map]
    features = [torch.from_numpy(sample_features).float()]

    # Create sparse tensor
    coordinates, _ = ME.utils.sparse_collate(coords=coordinates, feats=features)
    features = torch.cat(features, dim=0)

    data = ME.SparseTensor(
        coordinates=coordinates,
        features=features,
        device=device,
    )

    logger.info(f"Voxelized to {len(sample_coordinates)} points")

    return data, points, colors, features, unique_map, inverse_map


def process_outputs(outputs, inverse_map, model_type="human3d", confidence_threshold=0.5):
    """
    Process model outputs and map back to original point cloud.

    Args:
        outputs: Model output dictionary
        inverse_map: Mapping from voxelized to original points
        model_type: Type of model used
        confidence_threshold: Confidence threshold for predictions

    Returns:
        labels: Predicted labels for each point
        masks: Binary masks for each instance/part
        confidences: Confidence scores for each instance/part
    """
    if model_type == "human3d":
        # Multi-Human Body Part Segmentation
        human_logits = outputs["pred_human_logits"]
        part_logits = outputs["pred_part_logits"]
        masks = outputs["pred_masks"]

        # Process on CPU
        human_logits = human_logits[0].detach().cpu()
        part_logits = part_logits[0].detach().cpu()
        masks = masks[0].detach().cpu()

        logger.info(f"Human predictions shape: {human_logits.shape}")
        logger.info(f"Part predictions shape: {part_logits.shape}")
        logger.info(f"Masks shape: {masks.shape}")

        labels_list = []
        confidences_list = []
        masks_list = []

        # Process human queries (first num_human_queries)
        num_humans = human_logits.shape[0]
        for i in range(num_humans):
            # Human classification
            p_human = torch.softmax(human_logits[i], dim=-1)
            human_class = torch.argmax(p_human, dim=-1)
            human_conf = torch.max(p_human)

            # Mask
            p_mask = torch.sigmoid(masks[:, i])
            m = p_mask > 0.5
            mask_conf = p_mask[m].sum() / (m.sum() + 1e-8)

            confidence = human_conf * mask_conf

            if human_class == 1 and confidence > confidence_threshold:  # 1 = human class
                labels_list.append(1)  # Human instance
                confidences_list.append(confidence.item())
                masks_list.append(m[inverse_map].numpy())

        # Process part queries
        start_idx = num_humans
        parts_per_human = part_logits.shape[0] // num_humans if num_humans > 0 else 0

        for i in range(part_logits.shape[0]):
            # Part classification
            p_part = torch.softmax(part_logits[i], dim=-1)
            part_class = torch.argmax(p_part, dim=-1)
            part_conf = torch.max(p_part)

            # Mask
            mask_idx = start_idx + i
            p_mask = torch.sigmoid(masks[:, mask_idx])
            m = p_mask > 0.5
            mask_conf = p_mask[m].sum() / (m.sum() + 1e-8)

            confidence = part_conf * mask_conf

            if confidence > confidence_threshold:
                labels_list.append(part_class.item() + 2)  # Offset by 2 (0=bg, 1=human)
                confidences_list.append(confidence.item())
                masks_list.append(m[inverse_map].numpy())

    else:  # mask3d
        # Human Instance Segmentation
        logits = outputs["pred_logits"]
        masks = outputs["pred_masks"]

        logits = logits[0].detach().cpu()
        masks = masks[0].detach().cpu()

        logger.info(f"Predictions shape: {logits.shape}")
        logger.info(f"Masks shape: {masks.shape}")

        labels_list = []
        confidences_list = []
        masks_list = []

        for i in range(len(logits)):
            p_labels = torch.softmax(logits[i], dim=-1)
            p_masks = torch.sigmoid(masks[:, i])
            l = torch.argmax(p_labels, dim=-1)
            c_label = torch.max(p_labels)
            m = p_masks > 0.5
            c_m = p_masks[m].sum() / (m.sum() + 1e-8)
            c = c_label * c_m

            if l == 1 and c > confidence_threshold:  # 1 = human class
                labels_list.append(l.item())
                confidences_list.append(c.item())
                masks_list.append(m[inverse_map].numpy())

    logger.info(f"Found {len(labels_list)} instances/parts above threshold")

    return labels_list, masks_list, confidences_list


def create_labeled_mesh(mesh, labels_list, masks_list, confidences_list):
    """
    Create a labeled mesh with colored instances/parts.

    Args:
        mesh: Original mesh
        labels_list: List of labels for each instance/part
        masks_list: List of binary masks
        confidences_list: List of confidence scores

    Returns:
        mesh_labeled: Colored mesh
    """
    # Create output mesh
    mesh_labeled = o3d.geometry.TriangleMesh()
    mesh_labeled.vertices = mesh.vertices
    mesh_labeled.triangles = mesh.triangles

    # Initialize with background color (white)
    colors = np.ones((len(mesh.vertices), 3))

    # Generate distinct colors for each label
    np.random.seed(42)
    unique_labels = list(set(labels_list))
    color_map = {}
    for label in unique_labels:
        color_map[label] = np.random.rand(3)

    # Apply colors based on masks (later masks override earlier ones)
    for label, mask, conf in sorted(zip(labels_list, masks_list, confidences_list),
                                     key=lambda x: x[2]):  # Sort by confidence
        colors[mask] = color_map[label]

    mesh_labeled.vertex_colors = o3d.utility.Vector3dVector(colors)

    return mesh_labeled


def save_results(mesh_labeled, output_file):
    """Save the labeled mesh to file."""
    logger.info(f"Saving results to {output_file}")
    o3d.io.write_triangle_mesh(str(output_file), mesh_labeled)
    logger.info("Done!")


def main():
    parser = argparse.ArgumentParser(description="Run inference on custom point cloud data")
    parser.add_argument("--input_file", type=str, required=True,
                       help="Path to input .ply file")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--model_type", type=str, default="human3d",
                       choices=["human3d", "mask3d"],
                       help="Model type: 'human3d' for body part segmentation or 'mask3d' for instance segmentation")
    parser.add_argument("--output_file", type=str, default=None,
                       help="Path to output .ply file (default: input_file with _labeled suffix)")
    parser.add_argument("--confidence_threshold", type=float, default=0.5,
                       help="Confidence threshold for predictions (default: 0.5)")
    parser.add_argument("--voxel_size", type=float, default=0.02,
                       help="Voxel size for sparse quantization (default: 0.02)")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use (default: cuda if available)")

    args = parser.parse_args()

    # Setup device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # Setup output file
    if args.output_file is None:
        input_path = Path(args.input_file)
        args.output_file = input_path.parent / f"{input_path.stem}_labeled{input_path.suffix}"

    # Load model
    model, cfg = get_model(args.checkpoint, args.model_type)
    model.eval()
    model.to(device)

    # Load point cloud
    mesh = load_point_cloud(args.input_file)

    # Prepare data
    data, points, colors, features, unique_map, inverse_map = prepare_data(
        mesh, device, voxel_size=args.voxel_size
    )

    # Run inference
    logger.info("Running inference...")
    with torch.no_grad():
        outputs = model(data, raw_coordinates=features)

    # Process outputs
    labels_list, masks_list, confidences_list = process_outputs(
        outputs, inverse_map, args.model_type, args.confidence_threshold
    )

    if len(labels_list) == 0:
        logger.warning("No instances/parts found above confidence threshold!")
        logger.info("Try lowering --confidence_threshold")
    else:
        # Create labeled mesh
        mesh_labeled = create_labeled_mesh(mesh, labels_list, masks_list, confidences_list)

        # Save results
        save_results(mesh_labeled, args.output_file)

        # Print summary
        logger.info(f"\nSummary:")
        logger.info(f"  Input: {args.input_file}")
        logger.info(f"  Output: {args.output_file}")
        logger.info(f"  Model: {args.model_type}")
        logger.info(f"  Instances/Parts found: {len(labels_list)}")
        logger.info(f"  Average confidence: {np.mean(confidences_list):.3f}")


if __name__ == "__main__":
    main()
