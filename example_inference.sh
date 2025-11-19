#!/bin/bash
# Example inference script for Human3D
#
# This script demonstrates how to use the inference.py script
# for both Human3D and Mask3D models.

set -e  # Exit on error

echo "=================================="
echo "Human3D Inference Example"
echo "=================================="
echo ""

# Check if checkpoints exist
if [ ! -d "checkpoints" ]; then
    echo "Downloading checkpoints..."
    ./download_checkpoints.sh
    echo ""
fi

# Check if input file is provided
if [ -z "$1" ]; then
    echo "Usage: $0 <path_to_pointcloud.ply>"
    echo ""
    echo "Example:"
    echo "  $0 data/my_pointcloud.ply"
    echo ""
    echo "This script will run inference using both models:"
    echo "  1. Human3D (Multi-Human Body Part Segmentation)"
    echo "  2. Mask3D (Human Instance Segmentation)"
    echo ""
    exit 1
fi

INPUT_FILE="$1"

if [ ! -f "$INPUT_FILE" ]; then
    echo "Error: Input file not found: $INPUT_FILE"
    exit 1
fi

# Get output directory and filename
OUTPUT_DIR=$(dirname "$INPUT_FILE")
FILENAME=$(basename "$INPUT_FILE" .ply)

echo "Input file: $INPUT_FILE"
echo "Output directory: $OUTPUT_DIR"
echo ""

# Run Human3D inference (Body Part Segmentation)
echo "=================================="
echo "1. Running Human3D Inference"
echo "   (Multi-Human Body Part Segmentation)"
echo "=================================="
python inference.py \
    --input_file "$INPUT_FILE" \
    --checkpoint checkpoints/human3d.ckpt \
    --model_type human3d \
    --output_file "${OUTPUT_DIR}/${FILENAME}_human3d.ply" \
    --confidence_threshold 0.5

echo ""
echo "✓ Human3D inference complete!"
echo "  Output: ${OUTPUT_DIR}/${FILENAME}_human3d.ply"
echo ""

# Run Mask3D inference (Instance Segmentation)
echo "=================================="
echo "2. Running Mask3D Inference"
echo "   (Human Instance Segmentation)"
echo "=================================="
python inference.py \
    --input_file "$INPUT_FILE" \
    --checkpoint checkpoints/mask3d.ckpt \
    --model_type mask3d \
    --output_file "${OUTPUT_DIR}/${FILENAME}_mask3d.ply" \
    --confidence_threshold 0.5

echo ""
echo "✓ Mask3D inference complete!"
echo "  Output: ${OUTPUT_DIR}/${FILENAME}_mask3d.ply"
echo ""

echo "=================================="
echo "All inference complete!"
echo "=================================="
echo ""
echo "Results:"
echo "  1. Human3D (body parts): ${OUTPUT_DIR}/${FILENAME}_human3d.ply"
echo "  2. Mask3D (instances):   ${OUTPUT_DIR}/${FILENAME}_mask3d.ply"
echo ""
echo "You can visualize these files using CloudCompare, MeshLab, or Open3D."
echo ""
