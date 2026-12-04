"""
Purpose:
    Interactive Plotly 3D views of the CMOS volumes over time, used to illustrate the data in Fig. 1b.
    - ``--mode rawmemb``: volume rendering of the raw membrane intensity with a time slider.
    - ``--mode segmentation``: marching-cubes meshes of the segmented cells with a time slider.

Input:
    - ``RawMemb/`` and ``SegCell/`` NIfTI volumes in this script's folder (``images/``) or in ``--images-dir`` /
      ``$CELLDEV_IMAGES_DIR``; CLI ``--max-time``, ``--downscale``, ``--isosurface-pct``, ``--output-dir``.

Output:
    - HTML files (default ``images/3d_mesh_timepoints/``). Not part of the model pipeline.
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from scipy.ndimage import zoom

try:
    from skimage.measure import marching_cubes
except ImportError:
    from skimage.measure import marching_cubes_lewiner as marching_cubes

import plotly.graph_objects as go
import os

# Configuration (aligned with extract_cell_slices.py): folder holding RawMemb/ and SegCell/. Defaults to this
# script's folder (images/); override with --images-dir or the CELLDEV_IMAGES_DIR environment variable.
IMAGES_DIR_ENV = "CELLDEV_IMAGES_DIR"


def _set_base_dir(base_dir) -> None:
    global BASE_DIR, SEGCELL_DIR, RAWMEMB_DIR
    BASE_DIR = Path(base_dir).resolve()
    SEGCELL_DIR = BASE_DIR / "SegCell"
    RAWMEMB_DIR = BASE_DIR / "RawMemb"


_set_base_dir(os.environ.get(IMAGES_DIR_ENV) or Path(__file__).resolve().parent)

# Fixed colormap for cells (same seed as extract_cell_slices)
MAX_LABELS = 1400
np.random.seed(42)
SEGMENTATION_COLORS = np.random.rand(MAX_LABELS, 3)
SEGMENTATION_COLORS[0] = [0, 0, 0]


def _cell_id_to_hex(cell_id: int) -> str:
    """Map cell ID to a consistent hex color."""
    idx = int(cell_id) % MAX_LABELS
    if idx == 0:
        idx = 1
    r, g, b = SEGMENTATION_COLORS[idx]
    return "#{:02x}{:02x}{:02x}".format(
        int(r * 255), int(g * 255), int(b * 255)
    )


def load_cell_meshes_at_time(t: int, downscale_factor=(4, 4, 4)):
    """
    Load 3D meshes for all cells at time point t from SegCell NIfTI.

    Args:
        t: Time point (1-based).
        downscale_factor: (dz, dy, dx) to downscale volume before meshing.

    Returns:
        meshes: dict cell_id -> placeholder (for compatibility)
        verts_dict: dict cell_id -> (N, 3) vertex array
        faces_dict: dict cell_id -> (F, 3) face indices
        cell_colors: dict cell_id -> hex color string
    """
    time_str = str(t).zfill(3)
    seg_path = SEGCELL_DIR / f"WT_Sample1_{time_str}_segCell.nii.gz"
    if not seg_path.exists():
        return {}, {}, {}, {}

    seg_img = nib.load(seg_path)
    seg = seg_img.get_fdata().astype(np.int32)

    if downscale_factor != (1, 1, 1):
        scale = tuple(1 / s for s in downscale_factor)
        seg = zoom(seg, scale, order=0)  # nearest neighbor

    unique_ids = np.setdiff1d(np.unique(seg), [0])
    meshes = {}
    verts_dict = {}
    faces_dict = {}
    cell_colors = {}

    for cell_id in unique_ids:
        mask = (seg == cell_id)
        if np.sum(mask) < 4:  # too few voxels for a surface
            continue
        try:
            verts, faces, _, _ = marching_cubes(mask.astype(np.float32), level=0.5)
        except Exception:
            continue
        meshes[cell_id] = None
        verts_dict[cell_id] = verts
        faces_dict[cell_id] = faces
        cell_colors[cell_id] = _cell_id_to_hex(cell_id)

    return meshes, verts_dict, faces_dict, cell_colors


def load_rawmemb_at_time(t: int, downscale_factor=(4, 4, 4)):
    """
    Load RawMemb 3D volume at time point t.

    Returns:
        volume: 3D float32 array (optionally downscaled), or None if file missing.
    """
    time_str = str(t).zfill(3)
    path = RAWMEMB_DIR / f"WT_Sample1_{time_str}_rawMemb.nii.gz"
    if not path.exists():
        return None
    img = nib.load(path)
    vol = np.asarray(img.get_fdata(), dtype=np.float32)
    if downscale_factor != (1, 1, 1):
        scale = tuple(1 / s for s in downscale_factor)
        vol = zoom(vol, scale, order=1)
    return vol


def get_available_time_points(source="segcell"):
    """Return sorted list of time indices. source in ('segcell', 'rawmemb')."""
    if source == "rawmemb":
        pattern = "WT_Sample1_*_rawMemb.nii.gz"
        directory = RAWMEMB_DIR
        suffix = "_rawMemb"
    else:
        pattern = "WT_Sample1_*_segCell.nii.gz"
        directory = SEGCELL_DIR
        suffix = "_segCell"
    available = []
    for p in directory.glob(pattern):
        stem = p.stem.replace(".nii", "").replace(suffix, "")
        parts = stem.split("_")
        if len(parts) >= 3:
            try:
                available.append(int(parts[2]))
            except ValueError:
                pass
    return sorted(set(available)) if available else list(range(1, 101))


def _rawmemb_isosurface(vol, level=None):
    """
    Extract a single isosurface from RawMemb volume via marching cubes.
    Returns (verts, faces) or (None, None) if no surface.
    """
    if level is None:
        # Level = low percentile of positive voxels so we see membrane boundary
        nonzero = vol[vol > 0]
        if len(nonzero) == 0:
            return None, None
        level = float(np.percentile(nonzero, 15))
    try:
        verts, faces, _, _ = marching_cubes(np.asarray(vol, dtype=np.float32), level=level)
    except Exception:
        return None, None
    if len(verts) == 0:
        return None, None
    return verts, faces


def _make_rawmemb_mesh_trace(vol, level=None):
    """Build a single Plotly Mesh3d trace for RawMemb isosurface (visible 3D surface)."""
    verts, faces = _rawmemb_isosurface(vol, level=level)
    if verts is None:
        verts = np.zeros((0, 3))
        faces = np.zeros((0, 3), dtype=np.int32)
    return go.Mesh3d(
        x=verts[:, 0],
        y=verts[:, 1],
        z=verts[:, 2],
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        color="rgb(180, 180, 200)",
        opacity=1,
        flatshading=False,
        lighting=dict(ambient=0.6, diffuse=0.8, specular=0.3, roughness=0.9, fresnel=0.2),
        lightposition=dict(x=100, y=200, z=0),
    )


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Plot 3D RawMemb or SegCell time series")
    parser.add_argument("--mode", choices=["rawmemb", "segmentation"], default="rawmemb",
                        help="Plot raw membrane volume (rawmemb) or cell meshes (segmentation)")
    parser.add_argument("--max-time", type=int, default=100, help="Last time point (default 100)")
    parser.add_argument("--downscale", type=int, default=4, help="Downscale factor per axis (default 4)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output folder")
    parser.add_argument("--isosurface-pct", type=float, default=15,
                        help="For rawmemb: percentile of positive voxels for isosurface level (default 15)")
    parser.add_argument("--images-dir", type=str, default=None,
                        help="Folder with RawMemb/ and SegCell/ (default: $CELLDEV_IMAGES_DIR or this script's folder)")
    args = parser.parse_args()
    if args.images_dir:
        _set_base_dir(args.images_dir)

    downscale_factor = (args.downscale,) * 3
    source = "rawmemb" if args.mode == "rawmemb" else "segcell"
    available = get_available_time_points(source)
    time_points = [t for t in available if 1 <= t <= args.max_time]
    if not time_points:
        time_points = list(range(1, min(args.max_time, max(available or [1])) + 1))
    if not time_points:
        raise SystemExit(f"No {source} time points found.")
    output_folder = Path(args.output_dir) if args.output_dir else BASE_DIR / "3d_mesh_timepoints"
    output_folder.mkdir(parents=True, exist_ok=True)
    print(f"Mode: {args.mode}, using {len(time_points)} time points: {time_points[0]}..{time_points[-1]}")

    if args.mode == "rawmemb":
        _main_rawmemb(time_points, downscale_factor, output_folder, args.isosurface_pct)
    else:
        _main_segmentation(time_points, downscale_factor, output_folder)


def _main_rawmemb(time_points, downscale_factor, output_folder, isosurface_pct=15):
    """Build and save RawMemb 3D isosurface time-series plot (visible mesh)."""
    # Compute a single isosurface level from all time points so the surface is consistent
    levels = []
    for t in time_points:
        vol = load_rawmemb_at_time(t, downscale_factor)
        if vol is not None:
            nonzero = vol[vol > 0]
            if len(nonzero) > 0:
                levels.append(float(np.percentile(nonzero, isosurface_pct)))
    isosurface_level = float(np.median(levels)) if levels else 5.0
    print(f"RawMemb isosurface level ({isosurface_pct}th pct of positive voxels): {isosurface_level:.2f}")

    initial_vol = load_rawmemb_at_time(time_points[0], downscale_factor)
    if initial_vol is None:
        raise SystemExit("Could not load RawMemb volume.")
    initial_trace = _make_rawmemb_mesh_trace(initial_vol, level=isosurface_level)
    fig = go.Figure(data=[initial_trace])

    frames = []
    for t in time_points:
        vol = load_rawmemb_at_time(t, downscale_factor)
        if vol is None:
            vol = np.zeros_like(initial_vol)
        n_verts = 0
        verts, faces = _rawmemb_isosurface(vol, level=isosurface_level)
        if verts is not None:
            n_verts = len(verts)
        print(f"Time {t}: RawMemb isosurface vertices={n_verts}")
        frame_data = [_make_rawmemb_mesh_trace(vol, level=isosurface_level)]
        frames.append(go.Frame(data=frame_data, name=str(t)))
    fig.frames = frames

    steps = []
    for t in time_points:
        steps.append(
            dict(
                method="animate",
                args=[
                    [str(t)],
                    dict(mode="immediate", frame=dict(duration=500, redraw=True), transition=dict(duration=0)),
                ],
                label=f"Time {t}",
            )
        )
    sliders = [dict(steps=steps, transition=dict(duration=0), x=0, y=0, currentvalue=dict(prefix="Time: "), len=1.0)]

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
            bgcolor="black",
            camera=dict(eye=dict(x=0.1, y=0, z=2.5)),
        ),
        paper_bgcolor="black",
        plot_bgcolor="black",
        width=1200,
        height=800,
        margin=dict(l=0, r=0, b=0, t=0),
        sliders=sliders,
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                buttons=[
                    dict(label="Play", method="animate",
                         args=[None, dict(frame=dict(duration=500, redraw=True), fromcurrent=True, mode="immediate")]),
                    dict(label="Pause", method="animate",
                         args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
                ],
            )
        ],
    )

    html_file = output_folder / "rawmemb_3d_time_series.html"
    fig.write_html(str(html_file))
    print(f"Saved RawMemb 3D isosurface slider to: {html_file}")


def _main_segmentation(time_points, downscale_factor, output_folder):
    """Build and save SegCell mesh time-series plot."""
    all_cell_ids = set()
    for t in time_points:
        print(f"Loading meshes for time {t} to gather cell IDs...")
        meshes, _, _, _ = load_cell_meshes_at_time(t, downscale_factor=downscale_factor)
        all_cell_ids.update(meshes.keys())
    all_cell_ids = sorted(list(all_cell_ids))

    first_t = time_points[0]
    meshes, verts_dict, faces_dict, cell_colors = load_cell_meshes_at_time(
        first_t, downscale_factor=downscale_factor
    )
    initial_meshes = []
    for cell_id in all_cell_ids:
        if cell_id in meshes:
            verts = verts_dict[cell_id]
            faces = faces_dict[cell_id]
            color = cell_colors[cell_id]
            visible = True
        else:
            verts = np.zeros((0, 3))
            faces = np.zeros((0, 3), dtype=np.int32)
            color = "#000000"
            visible = False
        initial_meshes.append(
            go.Mesh3d(
                x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                color=color, opacity=1, flatshading=False,
                lighting=dict(ambient=0.5, diffuse=0.8, specular=0.5, roughness=0.9, fresnel=0.2),
                lightposition=dict(x=100, y=200, z=0),
                visible=visible,
            )
        )

    fig = go.Figure(initial_meshes)

    frames = []
    for t in time_points:
        meshes, verts_dict, faces_dict, cell_colors = load_cell_meshes_at_time(
            t, downscale_factor=downscale_factor
        )
        print(f"Time {t}: Loaded {len(meshes)} meshes")
        frame_data = []
        for cell_id in all_cell_ids:
            if cell_id in meshes:
                verts = verts_dict[cell_id]
                faces = faces_dict[cell_id]
                color = cell_colors[cell_id]
                visible = True
            else:
                verts = np.zeros((0, 3))
                faces = np.zeros((0, 3), dtype=np.int32)
                color = "#000000"
                visible = False
            frame_data.append(
                go.Mesh3d(
                    x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                    i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                    color=color, opacity=1, flatshading=False, visible=visible,
                )
            )
        frames.append(go.Frame(data=frame_data, name=str(t)))
    fig.frames = frames

    steps = []
    for t in time_points:
        steps.append(
            dict(
                method="animate",
                args=[
                    [str(t)],
                    dict(mode="immediate", frame=dict(duration=500, redraw=True), transition=dict(duration=0)),
                ],
                label=f"Time {t}",
            )
        )
    sliders = [dict(steps=steps, transition=dict(duration=0), x=0, y=0, currentvalue=dict(prefix="Time: "), len=1.0)]

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
            bgcolor="black",
            camera=dict(eye=dict(x=0.1, y=0, z=2.5)),
        ),
        paper_bgcolor="black",
        plot_bgcolor="black",
        width=1200,
        height=800,
        margin=dict(l=0, r=0, b=0, t=0),
        sliders=sliders,
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                buttons=[
                    dict(label="Play", method="animate",
                         args=[None, dict(frame=dict(duration=500, redraw=True), fromcurrent=True, mode="immediate")]),
                    dict(label="Pause", method="animate",
                         args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
                ],
            )
        ],
    )

    html_file = output_folder / "meshes_time_series.html"
    fig.write_html(str(html_file))
    print(f"Saved interactive 3D mesh slider to: {html_file}")


if __name__ == "__main__":
    main()
