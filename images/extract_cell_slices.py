"""
Purpose:
    Extract the 2D image slices given to the multimodal LLM (paper Methods, "Generation of image-based cell
    slices"). For every cell and time point, the central z-slice of the cell is taken from the CMOS raw-membrane
    (RawMemb) and segmentation (SegCell) volumes, cropped and resized so the target cell is centered in an
    896 x 896 image, using one fixed scale factor for all images (the first cell at time point 1 fills ~80% of
    the frame). Raw-membrane slices use bilinear and segmentation slices nearest-neighbor interpolation;
    segmentation labels get fixed pseudorandom RGB colors, and a small yellow "x" marks the target cell.

Input (in the images folder: this script's folder ``images/`` by default, or ``--images-dir`` /
``$CELLDEV_IMAGES_DIR``):
    - ``RawMemb/`` and ``SegCell/`` NIfTI volumes per time point, and ``name_dict.json`` (cell ID -> name).

Output:
    - ``cell_slices/time_TTT/cell_<id>_<name>/{rawmemb,segmentation}/slice_SSS.png`` plus
      ``cell_slices/time_TTT/metadata.json`` (center slice per cell), read by ``generate_dataset.py``.
    - Optional labeled images with cell names overlaid; these are for visual inspection only and were never
      given to the models.
"""

import os
import numpy as np
import nibabel as nib
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for faster rendering
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import zoom
from multiprocessing import Pool, cpu_count
import argparse


# Configuration
# Folder holding RawMemb/, SegCell/ and name_dict.json; cell_slices/ is written there too. Defaults to this
# script's folder (images/); override with --images-dir or the CELLDEV_IMAGES_DIR environment variable.
IMAGES_DIR_ENV = "CELLDEV_IMAGES_DIR"


def _set_base_dir(base_dir) -> None:
    """Point all data paths at ``base_dir`` (also read by worker processes through the environment)."""
    global BASE_DIR, SEGCELL_DIR, RAWMEMB_DIR, OUTPUT_DIR, NAME_DICT_PATH
    BASE_DIR = Path(base_dir).resolve()
    SEGCELL_DIR = BASE_DIR / "SegCell"
    RAWMEMB_DIR = BASE_DIR / "RawMemb"
    OUTPUT_DIR = BASE_DIR / "cell_slices"
    NAME_DICT_PATH = BASE_DIR / "name_dict.json"


_set_base_dir(os.environ.get(IMAGES_DIR_ENV) or Path(__file__).resolve().parent)

# Slice extraction options
SLICE_AXIS = 'z'  # 'z' = XY plane (data[:, :, slice_idx]), 'y' = XZ plane, 'x' = YZ plane

# Image format
IMAGE_FORMAT = 'png'
DPI = 150
IMAGE_SIZE = 896  # Square image size in pixels

# Unified scale factor settings
# TARGET_CELL_COVERAGE: Target percentage of image that the baseline cell should occupy (0.0-1.0)
# The scale factor is computed from the first cell at time point 1 to achieve this coverage
TARGET_CELL_COVERAGE = 0.80

# Visualization options
SHOW_TARGET_MARKER = True  # Place a marker on the target cell (unlabeled images only)
TARGET_MARKER = "x"  # Marker character for target cell
FONT_SIZE = 12  # Size for target cell marker
LABEL_FONT_SIZE = 6  # Small font for cell name labels (labeled images) to avoid overlap
TARGET_LABEL_COLOR = 'yellow'  # Color for target cell name in labeled images

# Fixed colormap for segmentation (matching notebook style)
MAX_LABELS = 1400
np.random.seed(42)
SEGMENTATION_COLORS = np.random.rand(MAX_LABELS, 3)
SEGMENTATION_COLORS[0] = [0, 0, 0]  # Background is black
FIXED_CMAP = ListedColormap(SEGMENTATION_COLORS)


def load_name_dict():
    """Load the mapping from cell ID to cell name."""
    if NAME_DICT_PATH.exists():
        with open(NAME_DICT_PATH, 'r') as f:
            name_dict = json.load(f)
        return {int(k): v for k, v in name_dict.items()}
    return {}


def get_cell_bounds(mask):
    """Get bounding box of a cell mask."""
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return None
    z_min, y_min, x_min = coords.min(axis=0)
    z_max, y_max, x_max = coords.max(axis=0)
    return (z_min, z_max, y_min, y_max, x_min, x_max)


def compute_baseline_scale_factor(target_coverage=0.80, target_size=896):
    """
    Compute a unified scale factor based on the first cell at the first time point.
    
    The scale factor is calculated so that the first cell occupies approximately
    `target_coverage` (e.g., 80%) of the output image.
    
    Args:
        target_coverage: Target fraction of image the cell should occupy (0.0-1.0)
        target_size: Size of the output image in pixels
        
    Returns:
        scale_factor: The computed unified scale factor, or None if computation fails
    """
    # Load the first time point (time 1)
    time_idx_str = "001"
    segcell_path = SEGCELL_DIR / f"WT_Sample1_{time_idx_str}_segCell.nii.gz"
    
    if not segcell_path.exists():
        print(f"Warning: Could not find {segcell_path} for baseline computation")
        return None
    
    print(f"Computing baseline scale factor from time point 1...")
    
    # Load segmentation data
    segcell_img = nib.load(segcell_path)
    segcell_data = segcell_img.get_fdata().astype(np.int32)
    
    # Get the first cell ID (smallest non-zero ID)
    unique_cell_ids = set(segcell_data.flatten())
    unique_cell_ids.discard(0)  # Remove background
    
    if not unique_cell_ids:
        print("Warning: No cells found in first time point")
        return None
    
    first_cell_id = min(unique_cell_ids)
    print(f"  Using cell ID {first_cell_id} as baseline")
    
    # Create mask for this cell
    cell_mask = (segcell_data == first_cell_id)
    
    # Get bounding box
    bounds = get_cell_bounds(cell_mask)
    if bounds is None:
        print("Warning: Could not get bounds for first cell")
        return None
    
    z_min, z_max, y_min, y_max, x_min, x_max = bounds
    
    # Get center slice (z-axis)
    center_slice = (z_min + z_max) // 2
    
    # Extract the 2D slice
    seg_slice = segcell_data[center_slice, :, :]
    target_cell_mask_2d = (seg_slice == first_cell_id)
    
    # Find 2D bounding box of the cell in this slice
    cell_coords = np.argwhere(target_cell_mask_2d)
    if len(cell_coords) == 0:
        print("Warning: Cell not visible in center slice")
        return None
    
    min_y, min_x = cell_coords.min(axis=0)
    max_y, max_x = cell_coords.max(axis=0)
    cell_height = max_y - min_y + 1
    cell_width = max_x - min_x + 1
    max_cell_dim = max(cell_height, cell_width)
    
    # Calculate scale factor to achieve target coverage
    # target_cell_size_pixels = target_coverage * target_size
    # scale_factor = target_cell_size_pixels / max_cell_dim
    target_cell_size_pixels = target_coverage * target_size
    scale_factor = target_cell_size_pixels / max_cell_dim
    
    print(f"  Cell dimensions in center slice: {cell_height}x{cell_width} pixels")
    print(f"  Max dimension: {max_cell_dim} pixels")
    print(f"  Target cell size: {target_cell_size_pixels:.1f} pixels ({target_coverage*100:.0f}% of {target_size})")
    print(f"  Computed scale factor: {scale_factor:.2f}x")
    
    return scale_factor


def center_and_pad_slice(slice_data, target_cell_mask, target_size=896, fixed_scale_factor=None):
    """
    Zoom in on the target cell in the final image.
    The cell center will be positioned at the absolute center (448, 448).
    
    Parameters:
    - slice_data: 2D numpy array (raw membrane or segmentation)
    - target_cell_mask: 2D boolean mask for the target cell
    - target_size: Size of the output square image (896)
    - fixed_scale_factor: If provided, use this fixed scale factor instead of adaptive scaling.
      This ensures all images have the same zoom level regardless of cell size.
    
    Returns:
    - centered_slice: Square image with target cell zoomed and centered
    - offset_y, offset_x: Offsets used for label positioning
    - scale_factor: Scale factor applied (for label positioning)
    """
    
    h, w = slice_data.shape
    
    # Find bounding box of target cell
    cell_coords = np.argwhere(target_cell_mask)
    if len(cell_coords) == 0:
        # If no cell found, just center the original image
        center_y, center_x = h // 2, w // 2
        cell_height, cell_width = h, w
        min_y, max_y = 0, h
        min_x, max_x = 0, w
    else:
        min_y, min_x = cell_coords.min(axis=0)
        max_y, max_x = cell_coords.max(axis=0)
        center_y = (min_y + max_y) // 2
        center_x = (min_x + max_x) // 2
        cell_height = max_y - min_y + 1
        cell_width = max_x - min_x + 1
    
    # Calculate scale factor
    max_cell_dim = max(cell_height, cell_width)

    scale_factor = fixed_scale_factor
    
    crop_size = max(target_size / scale_factor, max_cell_dim)
    crop_size = int(crop_size)
    
    # Ensure crop_size is at least as large as the cell itself
    crop_size = max(crop_size, max_cell_dim)
    
    # Calculate crop boundaries centered on the cell
    crop_half_size = crop_size // 2
    crop_min_y = max(0, center_y - crop_half_size)
    crop_max_y = min(h, center_y + crop_half_size)
    crop_min_x = max(0, center_x - crop_half_size)
    crop_max_x = min(w, center_x + crop_half_size)
    
    # Adjust if we hit boundaries - try to maintain crop size, but don't force if it would cut the cell
    actual_crop_h = crop_max_y - crop_min_y
    actual_crop_w = crop_max_x - crop_min_x
    
    # Only adjust if we can do so without cutting into the cell
    if actual_crop_h < crop_size:
        if crop_min_y == 0 and crop_max_y < h:
            crop_max_y = min(h, crop_min_y + crop_size)
        elif crop_max_y == h and crop_min_y > 0:
            crop_min_y = max(0, crop_max_y - crop_size)
    
    if actual_crop_w < crop_size:
        if crop_min_x == 0 and crop_max_x < w:
            crop_max_x = min(w, crop_min_x + crop_size)
        elif crop_max_x == w and crop_min_x > 0:
            crop_min_x = max(0, crop_max_x - crop_size)
    
    # Crop the region
    cropped = slice_data[crop_min_y:crop_max_y, crop_min_x:crop_max_x]
    
    # Calculate where the cell center is in the cropped region (relative to crop origin)
    cell_center_in_crop_y = center_y - crop_min_y
    cell_center_in_crop_x = center_x - crop_min_x
    
    # Resize using scipy zoom (nearest neighbor for segmentation, can use bilinear for raw membrane)
    if slice_data.dtype == np.int32 or slice_data.dtype == np.int64:
        # For segmentation, use nearest neighbor
        resized = zoom(cropped, scale_factor, order=0, mode='constant', cval=0)
    else:
        # For raw membrane, use bilinear
        resized = zoom(cropped, scale_factor, order=1, mode='constant', cval=0)
    
    # Calculate where the cell center is now in the resized image
    cell_center_resized_y = cell_center_in_crop_y * scale_factor
    cell_center_resized_x = cell_center_in_crop_x * scale_factor
    
    # Target center position in final image (absolute center)
    target_center_y = target_size / 2.0  # 448.0
    target_center_x = target_size / 2.0  # 448.0
    
    # Create final image with cell centered at exactly (448, 448)
    result = np.zeros((target_size, target_size), dtype=resized.dtype)
    
    # Calculate where to place the resized image so cell center is at (448, 448)
    # We want: result_position + cell_center_resized = target_center
    # So: result_position = target_center - cell_center_resized
    # This can be negative if cell center is far into the resized image
    place_y = int(round(target_center_y - cell_center_resized_y))
    place_x = int(round(target_center_x - cell_center_resized_x))
    
    # Calculate the overlap between resized image and result canvas
    # Source (resized image) coordinates
    src_y_start = max(0, -place_y)
    src_x_start = max(0, -place_x)
    src_y_end = min(resized.shape[0], target_size - place_y)
    src_x_end = min(resized.shape[1], target_size - place_x)
    
    # Destination (result) coordinates
    dst_y_start = max(0, place_y)
    dst_x_start = max(0, place_x)
    dst_y_end = dst_y_start + (src_y_end - src_y_start)
    dst_x_end = dst_x_start + (src_x_end - src_x_start)
    
    # Only copy if there's valid overlap
    if src_y_end > src_y_start and src_x_end > src_x_start:
        result[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = \
            resized[src_y_start:src_y_end, src_x_start:src_x_end]
    
    # Calculate padding offsets for label positioning
    # Use place_y/place_x (can be negative) for correct offset calculation
    pad_y_top = place_y / scale_factor
    pad_x_left = place_x / scale_factor
    
    # Return crop offsets, scale factor, and padding adjustments for label positioning
    return result, crop_min_y, crop_min_x, scale_factor, pad_y_top, pad_x_left


def extract_slice_with_labels(raw_data, seg_data, cell_id, slice_idx, axis='z', name_dict=None):
    """
    Extract a 2D slice from raw membrane and segmentation data.
    
    Returns:
    - raw_slice: 2D array of raw membrane slice
    - seg_slice: 2D array of segmentation slice
    - cell_positions: dict of {cell_id: (y_center, x_center)} for labeling
    - target_cell_mask: boolean mask for target cell
    """
    # Extract slice based on axis
    if axis == 'z':
        raw_slice = raw_data[slice_idx, :, :].copy()  # Shape: (356, 214)
        seg_slice = seg_data[slice_idx, :, :].copy()
    elif axis == 'y':
        raw_slice = raw_data[:, slice_idx, :].copy()  # Shape: (256, 214)
        seg_slice = seg_data[:, slice_idx, :].copy()
    elif axis == 'x':
        raw_slice = raw_data[:, :, slice_idx].copy()  # Shape: (256, 356)
        seg_slice = seg_data[:, :, slice_idx].copy()
    else:
        raise ValueError(f"Invalid axis: {axis}")
    
    # Create mask for target cell
    target_cell_mask = (seg_slice == cell_id)
    
    # Find all cells present in this slice and their positions
    cell_positions = {}
    unique_cells = set(seg_slice.flatten())
    unique_cells.discard(0)  # Remove background
    
    for cid in unique_cells:
        positions = np.argwhere(seg_slice == cid)
        if positions.size > 0:
            mean_pos = positions.mean(axis=0)  # (y, x)
            cell_positions[cid] = mean_pos
    
    return raw_slice, seg_slice, cell_positions, target_cell_mask


def save_rawmemb_image(raw_slice, seg_slice, cell_id, cell_name, target_cell_mask, output_path, 
                        name_dict=None, vmin=None, vmax=None, time_idx=None, fixed_scale_factor=None,
                        show_labels=False):
    """
    Save a raw membrane image (896x896 square, centered).
    
    Args:
        show_labels: If True, add text labels (cell names) on each cell.
    """
    # Center and pad the raw membrane slice (targets cell size to 50% of image = 448 pixels)
    centered_raw, crop_min_y, crop_min_x, scale_factor, pad_y_top, pad_x_left = center_and_pad_slice(
        raw_slice, target_cell_mask, IMAGE_SIZE, fixed_scale_factor=fixed_scale_factor
    )
    
    # Also scale the segmentation slice to find all cells in the final image
    # Crop segmentation the same way we cropped the raw slice
    h, w = seg_slice.shape
    crop_max_y = min(crop_min_y + int((IMAGE_SIZE - pad_y_top * scale_factor) / scale_factor) if pad_y_top >= 0 else h, h)
    crop_max_x = min(crop_min_x + int((IMAGE_SIZE - pad_x_left * scale_factor) / scale_factor) if pad_x_left >= 0 else w, w)
    cropped_seg = seg_slice[crop_min_y:crop_max_y, crop_min_x:crop_max_x]
    
    # Scale the segmentation slice using the same scale_factor
    scaled_seg = zoom(cropped_seg, scale_factor, order=0, mode='constant', cval=0)
    
    # Crop/pad to exact IMAGE_SIZE (same logic as in center_and_pad_slice)
    if scaled_seg.shape[0] > IMAGE_SIZE:
        start_y = (scaled_seg.shape[0] - IMAGE_SIZE) // 2
        final_seg = scaled_seg[start_y:start_y + IMAGE_SIZE, :]
    elif scaled_seg.shape[0] < IMAGE_SIZE:
        final_seg = np.zeros((IMAGE_SIZE, scaled_seg.shape[1]), dtype=scaled_seg.dtype)
        start_y = (IMAGE_SIZE - scaled_seg.shape[0]) // 2
        final_seg[start_y:start_y + scaled_seg.shape[0], :] = scaled_seg
    else:
        final_seg = scaled_seg
    
    if final_seg.shape[1] > IMAGE_SIZE:
        start_x = (final_seg.shape[1] - IMAGE_SIZE) // 2
        final_seg = final_seg[:, start_x:start_x + IMAGE_SIZE]
    elif final_seg.shape[1] < IMAGE_SIZE:
        padded = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=final_seg.dtype)
        start_x = (IMAGE_SIZE - final_seg.shape[1]) // 2
        padded[:, start_x:start_x + final_seg.shape[1]] = final_seg
        final_seg = padded
    
    # Find all cells in the final scaled image and their positions
    adjusted_positions = {}
    unique_cells = set(final_seg.flatten())
    unique_cells.discard(0)  # Remove background
    
    for cid in unique_cells:
        positions = np.argwhere(final_seg == cid)
        if positions.size > 0:
            mean_pos = positions.mean(axis=0)  # (y, x) in final image coordinates
            adjusted_positions[cid] = (mean_pos[0], mean_pos[1])
    
    # Create figure with exact pixel dimensions: IMAGE_SIZE x IMAGE_SIZE
    # figsize in inches = pixels / DPI to get exact pixel output
    figsize_inches = IMAGE_SIZE / DPI
    fig, ax = plt.subplots(figsize=(figsize_inches, figsize_inches), facecolor='black')
    ax.set_facecolor('black')
    
    # Remove all margins/padding - make axes fill entire figure
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    # Set axes limits to exactly match IMAGE_SIZE to ensure pixel-perfect output
    ax.set_xlim(0, IMAGE_SIZE)
    ax.set_ylim(IMAGE_SIZE, 0)  # Inverted because imshow uses image coordinates
    ax.set_aspect('equal')
    
    # Show raw membrane image (gray colormap)
    # Use extent to map image pixels to axes coordinates exactly
    ax.imshow(centered_raw, cmap='gray', vmin=vmin, vmax=vmax, 
              interpolation='nearest', extent=[0, IMAGE_SIZE, IMAGE_SIZE, 0])
    
    ax.axis('off')
    
    # Unlabeled: marker on target cell only. Labeled: cell names on each cell, target in different color
    if show_labels:
        _name_dict = name_dict or {}
        for cid, (y, x) in adjusted_positions.items():
            label = _name_dict.get(cid, f"Cell_{cid}")
            color = TARGET_LABEL_COLOR if cid == cell_id else 'white'
            ax.text(x, y, label, color=color, fontsize=LABEL_FONT_SIZE,
                    ha='center', va='center', fontweight='bold')
    elif SHOW_TARGET_MARKER and cell_id in adjusted_positions:
        y, x = adjusted_positions[cell_id]
        ax.text(x, y, TARGET_MARKER, color='yellow', fontsize=FONT_SIZE,
                ha='center', va='center', fontweight='bold')
    
    # Save with exact dimensions - ensure 896x896 pixels output
    # No tight_layout needed since we removed all margins
    # bbox_inches=None uses the figure bbox, which is exactly figsize_inches * DPI = IMAGE_SIZE
    plt.savefig(output_path, dpi=DPI, bbox_inches=None, pad_inches=0, 
                facecolor='black', edgecolor='none')
    plt.close(fig)


def save_segmentation_image(seg_slice, cell_id, cell_name, target_cell_mask, output_path, 
                            name_dict=None, time_idx=None, fixed_scale_factor=None, show_labels=False):
    """
    Save a segmentation image with colored cells (896x896 square, centered).
    Matches the style from 03_3D_singleCell_Trajectory.ipynb
    
    Args:
        fixed_scale_factor: If provided, use this unified scale factor instead of adaptive scaling.
        show_labels: If True, add text labels (cell names) on each cell.
    """
    # Center and pad the segmentation slice
    centered_seg, crop_min_y, crop_min_x, scale_factor, pad_y_top, pad_x_left = center_and_pad_slice(
        seg_slice, target_cell_mask, IMAGE_SIZE, fixed_scale_factor=fixed_scale_factor
    )
    
    # Find all cells in the final scaled image and their positions
    # centered_seg is already the final scaled segmentation
    adjusted_positions = {}
    unique_cells = set(centered_seg.flatten())
    unique_cells.discard(0)  # Remove background
    
    for cid in unique_cells:
        positions = np.argwhere(centered_seg == cid)
        if positions.size > 0:
            mean_pos = positions.mean(axis=0)  # (y, x) in final image coordinates
            adjusted_positions[cid] = (mean_pos[0], mean_pos[1])
    
    # Create figure with exact pixel dimensions: IMAGE_SIZE x IMAGE_SIZE
    # figsize in inches = pixels / DPI to get exact pixel output
    figsize_inches = IMAGE_SIZE / DPI
    fig, ax = plt.subplots(figsize=(figsize_inches, figsize_inches), facecolor='black')
    ax.set_facecolor('black')
    
    # Remove all margins/padding - make axes fill entire figure
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    # Set axes limits to exactly match IMAGE_SIZE to ensure pixel-perfect output
    ax.set_xlim(0, IMAGE_SIZE)
    ax.set_ylim(IMAGE_SIZE, 0)  # Inverted because imshow uses image coordinates
    ax.set_aspect('equal')
    
    # Show segmentation with fixed colormap
    # Use extent to map image pixels to axes coordinates exactly
    ax.imshow(centered_seg, cmap=FIXED_CMAP, vmin=0, vmax=MAX_LABELS-1, 
              interpolation='nearest', extent=[0, IMAGE_SIZE, IMAGE_SIZE, 0])
    
    ax.axis('off')
    
    # Unlabeled: marker on target cell only. Labeled: cell names on each cell, target in different color
    if show_labels:
        _name_dict = name_dict or {}
        for cid, (y, x) in adjusted_positions.items():
            label = _name_dict.get(cid, f"Cell_{cid}")
            color = TARGET_LABEL_COLOR if cid == cell_id else 'white'
            ax.text(x, y, label, color=color, fontsize=LABEL_FONT_SIZE,
                    ha='center', va='center', fontweight='bold')
    elif SHOW_TARGET_MARKER and cell_id in adjusted_positions:
        y, x = adjusted_positions[cell_id]
        ax.text(x, y, TARGET_MARKER, color='yellow', fontsize=FONT_SIZE,
                ha='center', va='center', fontweight='bold')
    
    # Save with exact dimensions - ensure 896x896 pixels output
    # No tight_layout needed since we removed all margins
    # bbox_inches=None uses the figure bbox, which is exactly figsize_inches * DPI = IMAGE_SIZE
    plt.savefig(output_path, dpi=DPI, bbox_inches=None, pad_inches=0, 
                facecolor='black', edgecolor='none')
    plt.close(fig)


def process_time_point(time_idx, name_dict, image_type='both', fixed_scale_factor=None, label_mode='both'):
    """
    Process a single time point: extract slices for all cells.
    
    Args:
        time_idx: Time point index
        name_dict: Dictionary mapping cell IDs to names
        image_type: 'rawmemb', 'segmentation', or 'both'
        fixed_scale_factor: If provided, use this unified scale factor for all images
        label_mode: 'both' (labeled + unlabeled), 'labeled' (only with cell names), or 'unlabeled' (only without)
    """
    time_idx_str = str(time_idx).zfill(3)
    
    # Load segmentation and raw membrane data
    segcell_path = SEGCELL_DIR / f"WT_Sample1_{time_idx_str}_segCell.nii.gz"
    rawmemb_path = RAWMEMB_DIR / f"WT_Sample1_{time_idx_str}_rawMemb.nii.gz"
    
    if not segcell_path.exists() or not rawmemb_path.exists():
        print(f"Warning: Files not found for time {time_idx}")
        return None
    
    # Load NIfTI files
    segcell_img = nib.load(segcell_path)
    rawmemb_img = nib.load(rawmemb_path)
    
    segcell_data = segcell_img.get_fdata().astype(np.int32)
    rawmemb_data = rawmemb_img.get_fdata().astype(np.float32)
    
    # Get unique cell IDs (excluding background)
    unique_cell_ids = set(segcell_data.flatten())
    unique_cell_ids.discard(0)
    
    # Get global intensity range for consistent visualization
    vmin = rawmemb_data.min()
    vmax = rawmemb_data.max()
    
    # Create output directory for this time point
    time_output_dir = OUTPUT_DIR / f"time_{time_idx_str}"
    time_output_dir.mkdir(parents=True, exist_ok=True)
    
    cell_metadata = {}
    
    # Process each cell
    for cell_id in tqdm(unique_cell_ids, desc=f"Time {time_idx}", leave=False):
        cell_name = name_dict.get(cell_id, f"Cell_{cell_id}")
        
        # Create mask for this cell
        cell_mask = (segcell_data == cell_id)
        
        # Get bounding box
        bounds = get_cell_bounds(cell_mask)
        if bounds is None:
            continue
        
        # Determine slice range for this cell
        if SLICE_AXIS == 'z':
            slice_start, slice_end = int(bounds[0]), int(bounds[1])
        elif SLICE_AXIS == 'y':
            slice_start, slice_end = int(bounds[2]), int(bounds[3])
        elif SLICE_AXIS == 'x':
            slice_start, slice_end = int(bounds[4]), int(bounds[5])
        
        # Calculate center slice
        center_slice = (slice_start + slice_end) // 2
        
        # Create output directory for this cell
        cell_id_int = int(cell_id)
        cell_output_dir = time_output_dir / f"cell_{cell_id_int}_{cell_name}"
        cell_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract slice
        raw_slice, seg_slice, cell_positions, target_cell_mask = extract_slice_with_labels(
            rawmemb_data, segcell_data, cell_id, center_slice, 
            axis=SLICE_AXIS, name_dict=name_dict
        )
        
        slice_files = []
        
        # Save images based on image_type and label_mode
        # label_mode: 'both' -> generate both labeled and unlabeled in separate dirs
        #             'labeled' -> only rawmemb_labeled/ and segmentation_labeled/
        #             'unlabeled' -> only rawmemb/ and segmentation/
        if cell_id in cell_positions:
            save_unlabeled = label_mode in ['both', 'unlabeled']
            save_labeled = label_mode in ['both', 'labeled']
            
            if image_type in ['rawmemb', 'both']:
                if save_unlabeled:
                    rawmemb_dir = cell_output_dir / "rawmemb"
                    rawmemb_dir.mkdir(exist_ok=True)
                    rawmemb_filename = f"slice_{center_slice:03d}.{IMAGE_FORMAT}"
                    rawmemb_path = rawmemb_dir / rawmemb_filename
                    save_rawmemb_image(
                        raw_slice, seg_slice, cell_id, cell_name, target_cell_mask, rawmemb_path,
                        name_dict=name_dict, vmin=vmin, vmax=vmax, time_idx=time_idx,
                        fixed_scale_factor=fixed_scale_factor, show_labels=False
                    )
                    slice_files.append(('rawmemb', rawmemb_filename))
                if save_labeled:
                    rawmemb_labeled_dir = cell_output_dir / "rawmemb_labeled"
                    rawmemb_labeled_dir.mkdir(exist_ok=True)
                    rawmemb_filename = f"slice_{center_slice:03d}.{IMAGE_FORMAT}"
                    rawmemb_path = rawmemb_labeled_dir / rawmemb_filename
                    save_rawmemb_image(
                        raw_slice, seg_slice, cell_id, cell_name, target_cell_mask, rawmemb_path,
                        name_dict=name_dict, vmin=vmin, vmax=vmax, time_idx=time_idx,
                        fixed_scale_factor=fixed_scale_factor, show_labels=True
                    )
                    slice_files.append(('rawmemb_labeled', rawmemb_filename))
            
            if image_type in ['segmentation', 'both']:
                if save_unlabeled:
                    seg_dir = cell_output_dir / "segmentation"
                    seg_dir.mkdir(exist_ok=True)
                    seg_filename = f"slice_{center_slice:03d}.{IMAGE_FORMAT}"
                    seg_path = seg_dir / seg_filename
                    save_segmentation_image(
                        seg_slice, cell_id, cell_name, target_cell_mask, seg_path,
                        name_dict=name_dict, time_idx=time_idx, fixed_scale_factor=fixed_scale_factor,
                        show_labels=False
                    )
                    slice_files.append(('segmentation', seg_filename))
                if save_labeled:
                    seg_labeled_dir = cell_output_dir / "segmentation_labeled"
                    seg_labeled_dir.mkdir(exist_ok=True)
                    seg_filename = f"slice_{center_slice:03d}.{IMAGE_FORMAT}"
                    seg_path = seg_labeled_dir / seg_filename
                    save_segmentation_image(
                        seg_slice, cell_id, cell_name, target_cell_mask, seg_path,
                        name_dict=name_dict, time_idx=time_idx, fixed_scale_factor=fixed_scale_factor,
                        show_labels=True
                    )
                    slice_files.append(('segmentation_labeled', seg_filename))
        
        # Save metadata
        cell_metadata[cell_id_int] = {
            'cell_name': cell_name,
            'cell_id': cell_id_int,
            'time': int(time_idx),
            'bounds': tuple(int(b) for b in bounds),
            'axis': SLICE_AXIS,
            'center_slice': center_slice if slice_files else None,
            'slice_range': (slice_start, slice_end) if slice_files else None,
            'files': slice_files,
            'image_type': image_type
        }
    
    # Save metadata for this time point
    metadata_path = time_output_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(cell_metadata, f, indent=2)
    
    return cell_metadata


def create_index_file(all_metadata):
    """Create a master index file with all cells and time points."""
    index = {
        'total_time_points': len(all_metadata),
        'time_points': {}
    }
    
    for time_idx, time_metadata in all_metadata.items():
        if time_metadata is None:
            continue
        
        time_idx_int = int(time_idx)
        index['time_points'][time_idx_int] = {
            'num_cells': len(time_metadata),
            'cell_ids': [int(cid) for cid in time_metadata.keys()],
            'cell_names': {int(cid): info['cell_name'] for cid, info in time_metadata.items()}
        }
    
    index_path = OUTPUT_DIR / "index.json"
    with open(index_path, 'w') as f:
        json.dump(index, f, indent=2)
    
    print(f"\nIndex file saved to: {index_path}")


def _process_time_point_wrapper(args):
    """Wrapper function for multiprocessing."""
    time_idx, name_dict, image_type, fixed_scale_factor, label_mode = args
    return process_time_point(time_idx, name_dict, image_type, fixed_scale_factor, label_mode)


def main():
    """Main function to extract slices for all time points."""
    parser = argparse.ArgumentParser(description='Extract 2D slices from 3D cell images')
    num_cpus = cpu_count()
    parser.add_argument('--n-workers', type=int, default=1,
                       help=f'Number of parallel workers (default: 1, available: {num_cpus})')
    parser.add_argument('--image-type', type=str, default='both',
                       choices=['rawmemb', 'segmentation', 'both'],
                       help='Type of images to generate (default: both)')
    parser.add_argument('--label-mode', type=str, default='both',
                       choices=['both', 'labeled', 'unlabeled'],
                       help=("Whether to add cell name labels: 'both' generates both labeled and "
                             "unlabeled versions in separate dirs (rawmemb/rawmemb_labeled, etc.); "
                             "'labeled' only with labels; 'unlabeled' only without (default: both)"))
    parser.add_argument('--target-coverage', type=float, default=None,
                       help=f'Target cell coverage as fraction of image (default: {TARGET_CELL_COVERAGE}). ')
    parser.add_argument('--images-dir', type=str, default=None,
                       help=f'Folder with RawMemb/, SegCell/ and name_dict.json; cell_slices/ is written there '
                            f"(default: ${IMAGES_DIR_ENV} or the folder of this script, currently {BASE_DIR})")
    args = parser.parse_args()
    if args.images_dir:
        os.environ[IMAGES_DIR_ENV] = str(Path(args.images_dir).resolve())  # inherited by worker processes
        _set_base_dir(args.images_dir)
    
    print("Starting slice extraction...")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Image type: {args.image_type}")
    print(f"Label mode: {args.label_mode}")
    print(f"Image size: {IMAGE_SIZE}x{IMAGE_SIZE} pixels (square, centered)")
    print(f"Extracting slices along axis: {SLICE_AXIS}")
    print(f"Unlabeled: target marker '{TARGET_MARKER}'. Labeled: cell names (target in {TARGET_LABEL_COLOR}, font={LABEL_FONT_SIZE})")
    print(f"Available CPU cores: {num_cpus}")
    
    # Compute unified scale factor from the first cell at time point 1
    target_coverage = args.target_coverage if args.target_coverage is not None else TARGET_CELL_COVERAGE
    fixed_scale_factor = compute_baseline_scale_factor(
        target_coverage=target_coverage, 
        target_size=IMAGE_SIZE
    )
    
    if fixed_scale_factor is None:
        print("Error: Could not compute baseline scale factor. Exiting.")
        return
    
    print(f"\nUsing unified scale factor: {fixed_scale_factor:.2f}x for all cells/timepoints")
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load name dictionary
    name_dict = load_name_dict()
    print(f"Loaded {len(name_dict)} cell name mappings")
    
    # Process all time points
    time_points = list(range(1, 256))
    print(f"Processing {len(time_points)} time points: {time_points[0]} to {time_points[-1]}")
    
    if args.n_workers > num_cpus:
        print(f"Warning: Using {args.n_workers} workers but only {num_cpus} CPU cores available.")
    
    all_metadata = {}
    
    if args.n_workers > 1:
        print(f"Using {args.n_workers} parallel workers")
        process_args = [(t, name_dict, args.image_type, fixed_scale_factor, args.label_mode) for t in time_points]
        with Pool(processes=args.n_workers) as pool:
            results = list(tqdm(
                pool.imap(_process_time_point_wrapper, process_args),
                total=len(time_points),
                desc="Processing time points"
            ))
            for time_idx, metadata in zip(time_points, results):
                all_metadata[time_idx] = metadata
    else:
        for time_idx in tqdm(time_points, desc="Processing time points"):
            metadata = process_time_point(time_idx, name_dict, args.image_type, fixed_scale_factor, args.label_mode)
            all_metadata[time_idx] = metadata
    
    # Create master index
    create_index_file(all_metadata)
    
    print(f"\nExtraction complete!")
    print(f"Total time points processed: {len([m for m in all_metadata.values() if m is not None])}")
    print(f"Output saved to: {OUTPUT_DIR}")
    print(f"\nOutput structure (depends on --image-type and --label-mode):")
    if args.label_mode in ['both', 'unlabeled']:
        print(f"  cell_slices/time_XXX/cell_ID_NAME/rawmemb/ (unlabeled)")
        print(f"  cell_slices/time_XXX/cell_ID_NAME/segmentation/ (unlabeled)")
    if args.label_mode in ['both', 'labeled']:
        print(f"  cell_slices/time_XXX/cell_ID_NAME/rawmemb_labeled/ (with cell names)")
        print(f"  cell_slices/time_XXX/cell_ID_NAME/segmentation_labeled/ (with cell names)")


if __name__ == "__main__":
    main()