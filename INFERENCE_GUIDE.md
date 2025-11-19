# Inference Guide for Human3D

This guide explains how to use the Human3D models for inference on your own point cloud data.

## Quick Start

### 1. Download Checkpoints

First, download the model checkpoints:

```bash
./download_checkpoints.sh
```

This will download two checkpoints to the `checkpoints/` directory:
- `human3d.ckpt`: Multi-Human Body Part Segmentation (MHBPS) model
- `mask3d.ckpt`: Human Instance Segmentation model

### 2. Run Inference

#### Human3D Model (Body Part Segmentation)

This model segments humans and their 16 body parts:

```bash
python inference.py \
    --input_file path/to/your/pointcloud.ply \
    --checkpoint checkpoints/human3d.ckpt \
    --model_type human3d \
    --output_file output_labeled.ply
```

#### Mask3D Model (Human Instance Segmentation)

This model only segments whole humans (no body parts):

```bash
python inference.py \
    --input_file path/to/your/pointcloud.ply \
    --checkpoint checkpoints/mask3d.ckpt \
    --model_type mask3d \
    --output_file output_labeled.ply
```

## Command-Line Arguments

- `--input_file`: **(Required)** Path to your input `.ply` file
- `--checkpoint`: **(Required)** Path to the model checkpoint file
- `--model_type`: **(Required)** Either `human3d` or `mask3d`
- `--output_file`: Path to save the labeled output (default: input file with `_labeled` suffix)
- `--confidence_threshold`: Minimum confidence for detections (default: 0.5)
  - Lower this if you're not detecting anything (e.g., 0.3)
  - Raise this if you have too many false positives (e.g., 0.7)
- `--voxel_size`: Voxel size for point cloud quantization (default: 0.02)
- `--device`: Device to use for inference (default: auto-detect cuda/cpu)

## Expected Input Format

Your point cloud file should be in `.ply` format with:
- 3D coordinates (XYZ)
- RGB colors (optional but recommended)

If your point cloud doesn't have colors, the script will use white color by default.

## Output Format

The script outputs a `.ply` file where each detected instance/body part is colored differently.

You can visualize the results using:
- [CloudCompare](https://www.cloudcompare.org/)
- [MeshLab](https://www.meshlab.net/)
- [Open3D Viewer](http://www.open3d.org/docs/latest/tutorial/visualization/visualization.html)

## Model Comparison

| Model | Task | Output | Use Case |
|-------|------|--------|----------|
| **human3d** | Multi-Human Body Part Segmentation | Humans + 16 body parts | Detailed human analysis, pose estimation, clothing detection |
| **mask3d** | Human Instance Segmentation | Whole humans only | People counting, crowd analysis, simple detection |

## Body Part Labels (human3d model)

The human3d model predicts 16 body parts:
1. Head
2. Torso
3. Left Upper Arm
4. Left Lower Arm
5. Left Hand
6. Right Upper Arm
7. Right Lower Arm
8. Right Hand
9. Left Upper Leg
10. Left Lower Leg
11. Left Foot
12. Right Upper Leg
13. Right Lower Leg
14. Right Foot
15. (Additional parts as per dataset)
16. (Additional parts as per dataset)

*Note: The exact label mapping depends on the training dataset. Check the dataset documentation for precise labels.*

## Troubleshooting

### Issue: "No instances/parts found above confidence threshold!"

**Solutions:**
1. Lower the confidence threshold:
   ```bash
   python inference.py --input_file your_file.ply --checkpoint checkpoints/human3d.ckpt --model_type human3d --confidence_threshold 0.3
   ```
2. Check that your point cloud contains humans
3. Ensure your point cloud has reasonable scale (not too large or too small)
4. Try adjusting the voxel size

### Issue: Getting NaN values or errors during inference

**Solutions:**
1. Make sure you're using the correct `model_type` for your checkpoint:
   - `human3d.ckpt` → `--model_type human3d`
   - `mask3d.ckpt` → `--model_type mask3d`
2. Check that your input file is valid and can be opened
3. Ensure your environment is set up correctly (see main README.md)

### Issue: "Checkpoint not found"

**Solution:**
Run the download script:
```bash
./download_checkpoints.sh
```

### Issue: CUDA out of memory

**Solutions:**
1. Use CPU instead:
   ```bash
   python inference.py --input_file your_file.ply --checkpoint checkpoints/human3d.ckpt --model_type human3d --device cpu
   ```
2. Increase voxel size to reduce point count:
   ```bash
   python inference.py --input_file your_file.ply --checkpoint checkpoints/human3d.ckpt --model_type human3d --voxel_size 0.03
   ```

## Understanding the Issues from GitHub

The GitHub issue you referenced had several problems:

1. **Wrong config parameters**: The issue code tried to set `num_human_queries` and `num_parts_per_human_queries` for a regular mask3d model. These parameters only exist for the mask3d_hp (Human3D) model.

2. **Wrong output keys**: Accessing `pred_human_logits` when using the mask3d model. The regular mask3d model only outputs `pred_logits`, while mask3d_hp outputs `pred_human_logits` and `pred_part_logits`.

3. **Config mismatch**: Using `data/datasets=scannet` when only `egobody` and `synthetic_humans` datasets are available in the config.

4. **Model initialization**: Not properly loading the model-specific configurations from the yaml files.

The `inference.py` script provided here fixes all these issues by:
- Properly loading model-specific configurations
- Using correct output keys based on model type
- Handling both human3d and mask3d models correctly
- Providing clear error messages and logging

## Advanced Usage

### Python API

You can also use the inference functions in your own Python code:

```python
import torch
from inference import get_model, load_point_cloud, prepare_data, process_outputs

# Load model
model, cfg = get_model("checkpoints/human3d.ckpt", model_type="human3d")
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Load and prepare data
mesh = load_point_cloud("your_file.ply")
data, points, colors, features, unique_map, inverse_map = prepare_data(mesh, device)

# Run inference
with torch.no_grad():
    outputs = model(data, raw_coordinates=features)

# Process results
labels, masks, confidences = process_outputs(outputs, inverse_map, model_type="human3d")

# Now you can use labels, masks, and confidences for your own processing
```

## Citation

If you use this code, please cite the Human3D paper:

```bibtex
@inproceedings{takmaz23iccv,
    title     = {{3D Segmentation of Humans in Point Clouds with Synthetic Data}},
    author    = {Takmaz, Ay\c{c}a and Schult, Jonas and Kaftan, Irem and Ak\c{c}ay, Mertcan
                  and Leibe, Bastian and Sumner, Robert and Engelmann, Francis and Tang, Siyu},
    booktitle = {{International Conference on Computer Vision}},
    year      = {2023}
}
```
