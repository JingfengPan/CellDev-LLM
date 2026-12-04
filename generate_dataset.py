#!/usr/bin/env python3
"""
Purpose:
    Build the task datasets of the paper (Methods, "Dataset construction" and "Train-test splits") from the per-cell
    alive JSON files (``sample_*_alive.json``). Each valid time point (volume and surface area present and nonzero) is
    serialized as ``Time_t: volume=..., surface_area=..., age=..., gene_g=..., ...`` with integer age, four-decimal
    values and zero-valued genes omitted; promoter values are used for genes measured with both reporters.
    Sliding windows of ``--input_length`` time points (default 5) are built for:
      - cell fate (``cellfate_*``): terminal fate at the last input time point, 7 classes (Unspecified/Other/Unknown
        windows dropped); split per fate class (1 cell -> train, 2 cells -> 1/1, otherwise 80/20).
      - cell division (``division_time_*``): time points from the last input time point to the first observed time
        point of either daughter (parent -> children from ``lineage_tree_children.csv``); only cells with an observed
        division.
      - time series (``timeseries_*``): the next ``--output_length`` time points (default 5) as the target.
    Division and time-series tasks share one 80/20 cell-level split per seed. ``*_image_allgenes`` variants store the
    raw-membrane and segmentation slice paths of every input time point (the models use only the last one).

Used in the paper:
    All main datasets (seeds 42-46): ``--task all_allgenes`` and ``--task all_image``.

Input:
    - CLI: ``--task`` among ``timeseries_*``, ``cellfate_*``, ``division_time_*``, ``all_allgenes``, ``all_image``; sliding lengths
      ``--input_length`` / ``--output_length`` (timeseries); ``--data_folder`` default ``data/raw``; ``--datasets_path`` output root default ``data/datasets``;
      optional ``--image_base_dir`` defaulting to ``images/cell_slices`` next to this script; ``--n_splits`` / ``--seed_start``
      controlling replicate splits (default 5 splits, seeds 42-46).
    - ``lineage_tree_children.csv`` in the parent folder of ``--data_folder`` (i.e. ``data/``) for division times.

Output:
    - JSONL files such as ``{datasets_path}/train/{task}_train_seed{N}.jsonl`` and paired ``test/`` files for each seed requested.
"""

import json
import os
import csv
import numpy as np
import argparse
from sklearn.model_selection import train_test_split
from typing import Dict, List, Tuple, Any, Set
import glob

class DatasetProcessor:
    def __init__(self, json_folder_path: str, task: str, input_length: int, output_length: int, datasets_path: str, 
                 image_base_dir: str = None):
        """
        Initialize the dataset processor.
        
        Args:
            json_folder_path: Path to folder containing raw JSON files with cell data
            task: Task type - 'timeseries_allgenes', 'timeseries_image_allgenes', 'cellfate_allgenes', 'cellfate_image_allgenes',
                  'division_time_allgenes', 'division_time_image_allgenes', 'all_allgenes', or 'all_image'
            input_length: Number of input time points for sliding window
            output_length: Number of output time points to predict (for timeseries only)
            datasets_path: Path for final dataset files
            image_base_dir: Base directory for cell slice images (default: images/cell_slices next to this script)
        """
        self.json_folder_path = json_folder_path
        self.task = task
        self.input_length = input_length
        self.output_length = output_length
        self.datasets_path = datasets_path
        
        # Image-related paths
        if image_base_dir is None:
            # Default to images/cell_slices relative to the script location
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.image_base_dir = os.path.join(script_dir, "images", "cell_slices")
        else:
            self.image_base_dir = image_base_dir
        
        # Load name dict for cell_id to cell_name mapping
        self.name_dict = self._load_name_dict()
        self.name_to_id = {v: int(k) for k, v in self.name_dict.items()} if self.name_dict else {}
        
        # Cache for image metadata by time point
        self._image_metadata_cache = {}
    
    def _load_name_dict(self) -> Dict[str, str]:
        """Load the mapping from cell ID to cell name."""
        name_dict_path = os.path.join(os.path.dirname(self.image_base_dir), "name_dict.json")
        if os.path.exists(name_dict_path):
            with open(name_dict_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _load_image_metadata(self, time_idx: int) -> Dict:
        """Load image metadata for a specific time point (cached)."""
        if time_idx in self._image_metadata_cache:
            return self._image_metadata_cache[time_idx]
        
        time_str = str(time_idx).zfill(3)
        metadata_path = os.path.join(self.image_base_dir, f"time_{time_str}", "metadata.json")
        
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self._image_metadata_cache[time_idx] = metadata
                return metadata
        return {}
    
    def _get_image_paths(self, cell_name: str, time_idx: int, image_type: str = 'both') -> Dict[str, str]:
        """
        Get image paths for a cell at a specific time point.
        
        Args:
            cell_name: Name of the cell
            time_idx: Time point index
            image_type: 'rawmemb', 'segmentation', or 'both'
            
        Returns:
            Dictionary with image paths, e.g., {'rawmemb': '...', 'segmentation': '...'}
        """
        metadata = self._load_image_metadata(time_idx)
        
        # Get cell_id from name
        cell_id = self.name_to_id.get(cell_name)
        if cell_id is None:
            return {}
        
        # Look up cell in metadata (metadata keys are string cell_ids)
        cell_metadata = metadata.get(str(cell_id))
        if cell_metadata is None:
            return {}
        
        # Build paths
        time_str = str(time_idx).zfill(3)
        cell_dir = f"cell_{cell_id}_{cell_name}"
        center_slice = cell_metadata.get('center_slice')
        
        if center_slice is None:
            return {}
        
        slice_str = str(center_slice).zfill(3)
        paths = {}
        
        if image_type in ['rawmemb', 'both']:
            paths['rawmemb'] = os.path.join(
                self.image_base_dir, f"time_{time_str}", cell_dir, "rawmemb", f"slice_{slice_str}.png"
            )
        
        if image_type in ['segmentation', 'both']:
            paths['segmentation'] = os.path.join(
                self.image_base_dir, f"time_{time_str}", cell_dir, "segmentation", f"slice_{slice_str}.png"
            )
        
        return paths
        
    # ==================== RAW DATA PROCESSING METHODS ====================
    
    def load_json_files(self, state: str) -> List[Tuple[int, Dict]]:
        json_files = glob.glob(os.path.join(self.json_folder_path, "*.json"))
        data = []
        
        for file_path in json_files:
            try:
                filename = os.path.basename(file_path)
                
                if not filename.endswith(f'_{state}.json'):
                    continue
                
                with open(file_path, 'r') as f:
                    file_data = json.load(f)
                    # Extract sample number from filename (e.g., sample_1_alive.json -> sample 1)
                    if filename.startswith('sample_') and '_' in filename:
                        sample_num = int(filename.split('_')[1])
                        data.append((sample_num, file_data))
                        print(f"Loaded: {file_path}")

            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                
        return data
    
    def is_valid_timepoint(self, cell_data: Dict) -> bool:
        """
        Check if a timepoint is valid for an alive cell:
            must have valid geometry (volume and surface_area not None and not 0)
        
        Args:
            cell_data: Dictionary containing cell information
            
        Returns:
            True if timepoint has valid geometry, False otherwise
        """
        
        volume = cell_data.get('volume')
        surface_area = cell_data.get('surface_area')
        
        # Check if values exist and are not 0
        if volume is None or surface_area is None:
            return False
        if volume == 0 or surface_area == 0:
            return False
        
        return True
    
    # ==================== PREPROCESSING SAVE METHODS ====================
    
    def _create_directories(self, output_path: str) -> Tuple[str, str]:
        """Create output directories and return train/test directory paths."""
        os.makedirs(output_path, exist_ok=True)
        train_dir = os.path.join(output_path, "train")
        test_dir = os.path.join(output_path, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        return train_dir, test_dir

    def _format_features_allgenes(self, arr: List[float], gene_names: List[str]) -> str:
        """Format feature array as comma-separated string with all available genes."""
        feature_names = ["volume", "surface_area", "age"] + [f"gene_{gene}" for gene in gene_names]
        
        formatted_parts = []
        for name, value in zip(feature_names, arr):
            # Always include geometry and age features
            if name == "age":
                formatted_parts.append(f"{name}={int(value)}")
            elif name in ("volume", "surface_area"):
                formatted_parts.append(f"{name}={value:.4f}")
            # Only keep genes that are not 0
            elif value != 0:
                formatted_parts.append(f"{name}={value:.4f}")
        return ", ".join(formatted_parts)

    def _extract_all_genes(self, cell_data: Dict) -> Dict[str, Any]:
        """
        Extract all available genes from a cell's data (not just target genes).
        
        Args:
            cell_data: Dictionary containing cell information
            
        Returns:
            Dictionary with extracted features including all available genes
        """
        features = {}
        
        # Extract basic cell info
        features['cell_name'] = cell_data.get('cell_name', '')
        features['time_point'] = cell_data.get('time_point', 0)
        
        # Extract geometric features with proper None handling
        volume = cell_data.get('volume')
        surface_area = cell_data.get('surface_area')
        age = cell_data.get('age')
        
        features['volume'] = volume if volume is not None else 0.0
        features['surface_area'] = surface_area if surface_area is not None else 0.0
        features['age'] = age if age is not None else 0.0
        
        # Extract all gene expression from promoters and proteins
        promoters = cell_data.get('promoters', {})
        proteins = cell_data.get('proteins', {})
        
        # Collect all unique genes from both promoters and proteins
        all_genes = set()
        all_genes.update(promoters.keys())
        all_genes.update(proteins.keys())
        
        for gene in all_genes:
            # Check both promoters and proteins sections
            gene_value = promoters.get(gene)
            if gene_value is None:
                gene_value = proteins.get(gene)
            features[f'gene_{gene}'] = gene_value if gene_value is not None else 0.0
            
        return features

    def _collect_all_available_genes(self, raw_data: List[Tuple[int, Dict]]) -> List[str]:
        """
        Collect all available genes across all cells in the dataset.
        
        Args:
            raw_data: List of (sample_idx, sample_data) tuples
            
        Returns:
            Sorted list of all unique gene names found in the dataset
        """
        all_genes = set()
        for _, sample in raw_data:
            for _, cell_time_data in sample.items():
                if not isinstance(cell_time_data, dict):
                    continue
                for _, cell_data in cell_time_data.items():
                    if not isinstance(cell_data, dict):
                        continue
                    promoters = cell_data.get('promoters', {})
                    proteins = cell_data.get('proteins', {})
                    all_genes.update(promoters.keys())
                    all_genes.update(proteins.keys())
        
        # Return sorted list for consistent ordering
        return sorted(list(all_genes))

    def _save_timeseries_allgenes_data(self, train_dir: str, test_dir: str, train_cells: Set[Tuple[int, str]] = None, test_cells: Set[Tuple[int, str]] = None, seed: int = 42):
        """Save timeseries data with all available genes (same structure as _save_timeseries_data)."""
        raw_data = self.load_json_files(state='alive')
        all_available_genes = self._collect_all_available_genes(raw_data)
        print(f"  Timeseries allgenes: using {len(all_available_genes)} genes")

        valid_cell_data = []
        for sample_idx, sample in raw_data:
            for cell_name, cell_time_data in sample.items():
                if not isinstance(cell_time_data, dict):
                    continue
                time_points = sorted(cell_time_data.keys(), key=int)
                if len(time_points) < self.input_length + self.output_length:
                    continue
                valid_cell_data.append((sample_idx, cell_name, cell_time_data))

        if len(valid_cell_data) == 0:
            return

        if train_cells is None or test_cells is None:
            unique_cells = sorted({(sidx, cname) for sidx, cname, _ in valid_cell_data})
            cell_indices = np.arange(len(unique_cells))
            train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=seed)
            train_cells = {unique_cells[int(i)] for i in train_idx}
            test_cells = {unique_cells[int(i)] for i in test_idx}

        train_path = os.path.join(train_dir, f"timeseries_allgenes_train_seed{seed}.jsonl")
        test_path = os.path.join(test_dir, f"timeseries_allgenes_test_seed{seed}.jsonl")
        with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
            for sample_idx, cell_name, cell_time_data in valid_cell_data:
                time_points = sorted(cell_time_data.keys(), key=int)
                target_file = f_train if (sample_idx, cell_name) in train_cells else f_test if (sample_idx, cell_name) in test_cells else None
                if target_file is None:
                    continue

                for i in range(len(time_points) - self.input_length - self.output_length + 1):
                    input_times = time_points[i:i + self.input_length]
                    output_times = time_points[i + self.input_length:i + self.input_length + self.output_length]
                    all_valid = True
                    for t_str in input_times + output_times:
                        rec = cell_time_data.get(t_str)
                        if not self.is_valid_timepoint(rec):
                            all_valid = False
                            break
                    if not all_valid:
                        continue

                    input_parts = []
                    for t_str in input_times:
                        rec = cell_time_data.get(t_str)
                        feats = self._extract_all_genes(rec)
                        features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                            feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                        ]
                        input_parts.append(f"Time_{int(t_str)}: " + self._format_features_allgenes(features_row, all_available_genes))

                    output_parts = []
                    for t_str in output_times:
                        rec = cell_time_data.get(t_str)
                        feats = self._extract_all_genes(rec)
                        features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                            feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                        ]
                        output_parts.append(f"Time_{int(t_str)}: " + self._format_features_allgenes(features_row, all_available_genes))

                    entry = {
                        "sample": sample_idx,
                        "cell": cell_name,
                        "input": " | ".join(input_parts),
                        "output": " | ".join(output_parts),
                    }
                    target_file.write(json.dumps(entry) + "\n")

    def _save_timeseries_image_allgenes_data(self, train_dir: str, test_dir: str, train_cells: Set[Tuple[int, str]] = None, test_cells: Set[Tuple[int, str]] = None, seed: int = 42):
        """Save timeseries data with image paths and all available genes."""
        raw_data = self.load_json_files(state='alive')
        all_available_genes = self._collect_all_available_genes(raw_data)
        print(f"  Timeseries_image allgenes: using {len(all_available_genes)} genes")

        valid_cell_data = []
        for sample_idx, sample in raw_data:
            for cell_name, cell_time_data in sample.items():
                if not isinstance(cell_time_data, dict):
                    continue
                time_points = sorted(cell_time_data.keys(), key=int)
                if len(time_points) < self.input_length + self.output_length:
                    continue
                valid_cell_data.append((sample_idx, cell_name, cell_time_data))

        if len(valid_cell_data) == 0:
            print("No cells found with sufficient data for timeseries_image_allgenes")
            return

        if train_cells is None or test_cells is None:
            unique_cells = sorted({(sidx, cname) for sidx, cname, _ in valid_cell_data})
            cell_indices = np.arange(len(unique_cells))
            train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=seed)
            train_cells = {unique_cells[int(i)] for i in train_idx}
            test_cells = {unique_cells[int(i)] for i in test_idx}

        train_path = os.path.join(train_dir, f"timeseries_image_allgenes_train_seed{seed}.jsonl")
        test_path = os.path.join(test_dir, f"timeseries_image_allgenes_test_seed{seed}.jsonl")
        with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
            for sample_idx, cell_name, cell_time_data in valid_cell_data:
                time_points = sorted(cell_time_data.keys(), key=int)
                target_file = f_train if (sample_idx, cell_name) in train_cells else f_test if (sample_idx, cell_name) in test_cells else None
                if target_file is None:
                    continue

                for i in range(len(time_points) - self.input_length - self.output_length + 1):
                    input_times = time_points[i:i + self.input_length]
                    output_times = time_points[i + self.input_length:i + self.input_length + self.output_length]
                    all_times = input_times + output_times

                    all_valid = True
                    for t_str in all_times:
                        rec = cell_time_data.get(t_str)
                        if not self.is_valid_timepoint(rec):
                            all_valid = False
                            break
                    if not all_valid:
                        continue

                    image_paths_list = []
                    all_images_exist = True
                    for t_str in input_times:
                        t = int(t_str)
                        paths = self._get_image_paths(cell_name, t, image_type='both')
                        if not paths or not all(os.path.exists(p) for p in paths.values()):
                            all_images_exist = False
                            break
                        image_paths_list.append({
                            'time': t,
                            'rawmemb': paths.get('rawmemb', ''),
                            'segmentation': paths.get('segmentation', '')
                        })
                    if not all_images_exist:
                        continue

                    input_parts = []
                    for t_str in input_times:
                        rec = cell_time_data.get(t_str)
                        feats = self._extract_all_genes(rec)
                        features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                            feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                        ]
                        input_parts.append(f"Time_{int(t_str)}: " + self._format_features_allgenes(features_row, all_available_genes))

                    output_parts = []
                    for t_str in output_times:
                        rec = cell_time_data.get(t_str)
                        feats = self._extract_all_genes(rec)
                        features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                            feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                        ]
                        output_parts.append(f"Time_{int(t_str)}: " + self._format_features_allgenes(features_row, all_available_genes))

                    entry = {
                        "sample": sample_idx,
                        "cell": cell_name,
                        "input": " | ".join(input_parts),
                        "output": " | ".join(output_parts),
                        "image_paths": image_paths_list,
                    }
                    target_file.write(json.dumps(entry) + "\n")

    def _get_unified_train_test_split(self, seed: int = 42, alive_data: List[Tuple[int, Dict]] = None) -> Tuple[Set[Tuple[int, str]], Set[Tuple[int, str]]]:
        """
        Get unified train/test split for all tasks based on valid cells.
        This ensures timeseries and division_time tasks use the same split.
        
        Strategy: Split first on all cells that could be valid for any task, then each task filters its records.
        
        Args:
            seed: Random seed for the split
            alive_data: Optional pre-loaded alive data to avoid reloading
        
        Returns:
            Tuple of (train_cells, test_cells) sets where each cell is (sample_idx, cell_name)
        """
        # Load raw JSON files (alive cells) or use provided
        if alive_data is None:
            raw_data = self.load_json_files(state='alive')
        else:
            raw_data = alive_data
        
        # Collect all cells that could be valid for any task
        # A cell is valid if it has:
        # - At least input_length timepoints (minimum requirement for all tasks)
        # - All time points have valid geometry
        valid_cells = set()
        for sample_num, sample in raw_data:
            for cell_name, cell_time_data in sample.items():
                if not isinstance(cell_time_data, dict):
                    continue
                    
                time_points = sorted(cell_time_data.keys(), key=int)
                # Minimum requirement: at least input_length timepoints
                if len(time_points) < self.input_length:
                    continue

                # Check if this cell has at least one valid window
                # (valid geometry at every time point)
                has_valid_window = False
                for start_idx in range(len(time_points) - self.input_length + 1):
                    window_times = time_points[start_idx:start_idx + self.input_length]
                    
                    # Validate all time points in this window
                    all_valid = True
                    for tp_str in window_times:
                        rec = cell_time_data.get(tp_str)
                        if not self.is_valid_timepoint(rec):
                            all_valid = False
                            break
                    
                    if all_valid:
                        has_valid_window = True
                        break
                
                if has_valid_window:
                    valid_cells.add((sample_num, cell_name))
        
        # Create split based on valid cells
        unique_cells = sorted(list(valid_cells))
        cell_indices = np.arange(len(unique_cells))
        train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=seed)
        train_cells = {unique_cells[int(i)] for i in train_idx}
        test_cells = {unique_cells[int(i)] for i in test_idx}
        
        print(f"Unified split: {len(train_cells)} train cells, {len(test_cells)} test cells")
        return train_cells, test_cells

    def _get_cellfate_stratified_split(self, processed_records: List[Dict], seed: int = 42) -> Tuple[Set[Tuple[int, str]], Set[Tuple[int, str]]]:
        """
        Get stratified train/test split for cellfate tasks based on cell fate categories.
        Splits each fate category separately (80/20), ensuring at least one cell in each set per category.
        
        Args:
            processed_records: List of processed records with cell fate information
            seed: Random seed for the split
            
        Returns:
            Tuple of (train_cells, test_cells) sets where each cell is (sample_idx, cell_name)
        """
        # Group unique cells by their cell fate
        cells_by_fate: Dict[str, List[Tuple[int, str]]] = {}
        for record in processed_records:
            fate = record.get('cell_fate')
            cell_key = (record['sample_idx'], record['cell_name'])
            if fate not in cells_by_fate:
                cells_by_fate[fate] = []
            if cell_key not in cells_by_fate[fate]:
                cells_by_fate[fate].append(cell_key)
        
        train_cells = set()
        test_cells = set()
        
        # Split each fate category separately
        for fate, cells in cells_by_fate.items():
            unique_cells = sorted(list(set(cells)))  # Remove duplicates and sort for consistency
            n_cells = len(unique_cells)
            
            fate_train_cells = []
            fate_test_cells = []
            
            if n_cells == 1:
                # Only 1 cell: assign to train (can't split with at least 1 in each set)
                fate_train_cells.append(unique_cells[0])
            elif n_cells == 2:
                # 2 cells: 1 train, 1 test
                fate_train_cells.append(unique_cells[0])
                fate_test_cells.append(unique_cells[1])
            else:
                # 3+ cells: 80/20 split, ensuring at least 1 in each set
                cell_indices = np.arange(n_cells)
                train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=seed)
                
                # Ensure at least 1 in each set
                if len(train_idx) == 0:
                    train_idx = np.array([0])
                    test_idx = test_idx[test_idx != 0]
                if len(test_idx) == 0:
                    test_idx = np.array([n_cells - 1])
                    train_idx = train_idx[train_idx != (n_cells - 1)]
                
                for idx in train_idx:
                    fate_train_cells.append(unique_cells[int(idx)])
                for idx in test_idx:
                    fate_test_cells.append(unique_cells[int(idx)])
            
            # Add to overall sets
            train_cells.update(fate_train_cells)
            test_cells.update(fate_test_cells)
            
            print(f"  {fate}: {len(fate_train_cells)} train, {len(fate_test_cells)} test (total: {n_cells})")
        
        print(f"Stratified split by fate: {len(train_cells)} train cells, {len(test_cells)} test cells")
        return train_cells, test_cells

    def _save_cellfate_allgenes_data(self, train_dir: str, test_dir: str, seed: int = 42):
        """Save cellfate data for alive cells with all available genes.
        Only includes windows in which every time point has valid geometry; all available genes are serialized.
        Uses the fate-stratified cell-level split (``_get_cellfate_stratified_split``).
        
        Args:
            train_dir: Directory for training data
            test_dir: Directory for test data
            seed: Split seed (also used in the output file names)
        """
        # Load raw JSON files (alive cells)
        raw_data = self.load_json_files(state='alive')
        
        # Collect all available genes across the dataset
        all_available_genes = self._collect_all_available_genes(raw_data)
        print(f"Found {len(all_available_genes)} unique genes in dataset")
        
        # Process all cells
        processed_records = []
        for sample_num, sample in raw_data:
            for cell_name, cell_time_data in sample.items():
                if not isinstance(cell_time_data, dict):
                    continue
                    
                # Process this cell
                time_points = sorted(cell_time_data.keys(), key=int)

                # Skip cells that don't have enough timepoints
                if len(time_points) < self.input_length:
                    continue

                # Create sliding windows
                for start_idx in range(len(time_points) - self.input_length + 1):
                    window_times = time_points[start_idx:start_idx + self.input_length]
                    current_time = int(window_times[-1])
                    
                    # Validate that all time points in this window have valid geometry
                    all_valid = True
                    for tp_str in window_times:
                        rec = cell_time_data.get(tp_str)
                        if not self.is_valid_timepoint(rec):
                            all_valid = False
                            break
                    
                    if not all_valid:
                        continue
                    
                    # Get cell fate
                    current_snapshot = cell_time_data.get(str(current_time), {})
                    cell_fate = current_snapshot.get('cell_fate') if isinstance(current_snapshot, dict) else 'Unknown'
                    
                    # Skip records with Unspecified or Other cell fate
                    if cell_fate == 'Unspecified' or cell_fate == 'Other' or cell_fate is None or cell_fate == 'Unknown':
                        continue

                    record_info = {
                        'sample_idx': sample_num,
                        'cell_name': cell_name,
                        'current_time': current_time,
                        'sequence_time_points': [int(tp_str) for tp_str in window_times],
                        'cell_fate': cell_fate,
                    }
                    processed_records.append(record_info)

        if len(processed_records) == 0:
            print("No cell records found for cellfate_allgenes")
            return {}

        # Build fate mapping
        fate_mapping: Dict[str, int] = {}
        next_id = 0
        for record in processed_records:
            fate = record.get('cell_fate')
            if fate not in fate_mapping:
                fate_mapping[fate] = next_id
                next_id += 1

        # Use stratified split by cell fate category
        train_cells, test_cells = self._get_cellfate_stratified_split(processed_records, seed=seed)

        # Open files with seed suffix
        train_path = os.path.join(train_dir, f"cellfate_allgenes_train_seed{seed}.jsonl")
        test_path = os.path.join(test_dir, f"cellfate_allgenes_test_seed{seed}.jsonl")
        with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
            for record in processed_records:
                input_text_parts = []
                sample_raw = {sidx: sample for sidx, sample in raw_data}.get(record['sample_idx'], {})
                cell_time_data = sample_raw.get(record['cell_name'], {}) if isinstance(sample_raw, dict) else {}
                
                for t in record['sequence_time_points']:
                    rec = cell_time_data.get(str(t)) if isinstance(cell_time_data, dict) else None
                    if not isinstance(rec, dict):
                        continue
                    feats = self._extract_all_genes(rec)
                    # Build features row with all available genes in consistent order
                    features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                        feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                    ]
                    input_text_parts.append(f"Time_{int(t)}: " + self._format_features_allgenes(features_row, all_available_genes))
                input_text = " | ".join(input_text_parts)

                entry = {
                    "sample": record['sample_idx'],
                    "cell": record['cell_name'],
                    "input": input_text,
                    "output": record.get('cell_fate'),
                }

                if (record['sample_idx'], record['cell_name']) in train_cells:
                    f_train.write(json.dumps(entry) + "\n")
                elif (record['sample_idx'], record['cell_name']) in test_cells:
                    f_test.write(json.dumps(entry) + "\n")

    def _save_division_time_allgenes_data(self, train_dir: str, test_dir: str, train_cells: Set[Tuple[int, str]] = None, test_cells: Set[Tuple[int, str]] = None, seed: int = 42, alive_data: List[Tuple[int, Dict]] = None):
        """Save division_time data with all available genes."""
        if alive_data is None:
            alive_data = self.load_json_files(state='alive')
        all_available_genes = self._collect_all_available_genes(alive_data)
        print(f"  Division_time allgenes: using {len(all_available_genes)} genes")

        lineage_path = os.path.join(os.path.dirname(self.json_folder_path), 'lineage_tree_children.csv')
        parent_to_children = {}
        if os.path.exists(lineage_path):
            with open(lineage_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    parent = row['parent']
                    child1 = row['child1']
                    child2 = row['child2']
                    if child1 and child2:
                        parent_to_children[parent] = [child1, child2]

        cell_first_time = {}
        for sample_num, sample in alive_data:
            for cell_name, cell_time_data in sample.items():
                if isinstance(cell_time_data, dict):
                    time_points = sorted(cell_time_data.keys(), key=int)
                    if len(time_points) > 0:
                        cell_first_time[(sample_num, cell_name)] = int(time_points[0])

        processed_records = []
        for sample_num, sample in alive_data:
            for cell_name, cell_time_data in sample.items():
                if not isinstance(cell_time_data, dict):
                    continue
                if cell_name not in parent_to_children:
                    continue
                children = parent_to_children[cell_name]
                child_first_times = []
                for child_name in children:
                    first_time = cell_first_time.get((sample_num, child_name))
                    if first_time is not None:
                        child_first_times.append(first_time)
                if len(child_first_times) != len(children):
                    continue
                time_points = sorted(cell_time_data.keys(), key=int)
                if len(time_points) < self.input_length:
                    continue
                division_time = min(child_first_times)

                for start_idx in range(len(time_points) - self.input_length + 1):
                    window_times = time_points[start_idx:start_idx + self.input_length]
                    current_time = int(window_times[-1])
                    if current_time >= division_time:
                        continue
                    all_valid = True
                    for tp_str in window_times:
                        rec = cell_time_data.get(tp_str)
                        if not self.is_valid_timepoint(rec):
                            all_valid = False
                            break
                    if not all_valid:
                        continue
                    current_snapshot = cell_time_data.get(str(current_time), {})
                    cell_fate = current_snapshot.get('cell_fate') if isinstance(current_snapshot, dict) else 'Unknown'
                    relative_division_time = division_time - current_time
                    record_info = {
                        'sample_idx': sample_num,
                        'cell_name': cell_name,
                        'current_time': current_time,
                        'sequence_time_points': [int(tp_str) for tp_str in window_times],
                        'cell_fate': cell_fate,
                        'relative_division_time': relative_division_time,
                    }
                    processed_records.append(record_info)

        if len(processed_records) == 0:
            return

        if train_cells is None or test_cells is None:
            unique_cells = sorted({(rec['sample_idx'], rec['cell_name']) for rec in processed_records})
            cell_indices = np.arange(len(unique_cells))
            train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=seed)
            train_cells = {unique_cells[int(i)] for i in train_idx}
            test_cells = {unique_cells[int(i)] for i in test_idx}

        train_path = os.path.join(train_dir, f"division_time_allgenes_train_seed{seed}.jsonl")
        test_path = os.path.join(test_dir, f"division_time_allgenes_test_seed{seed}.jsonl")
        with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
            for record in processed_records:
                input_text_parts = []
                sample_raw = {sidx: sample for sidx, sample in alive_data}.get(record['sample_idx'], {})
                cell_time_data = sample_raw.get(record['cell_name'], {}) if isinstance(sample_raw, dict) else {}
                for t in record['sequence_time_points']:
                    rec = cell_time_data.get(str(t)) if isinstance(cell_time_data, dict) else None
                    if not isinstance(rec, dict):
                        continue
                    feats = self._extract_all_genes(rec)
                    features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                        feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                    ]
                    input_text_parts.append(f"Time_{int(t)}: " + self._format_features_allgenes(features_row, all_available_genes))
                input_text = " | ".join(input_text_parts)
                entry = {
                    "sample": record['sample_idx'],
                    "cell": record['cell_name'],
                    "input": input_text,
                    "output": record.get('relative_division_time', -1),
                }
                if (record['sample_idx'], record['cell_name']) in train_cells:
                    f_train.write(json.dumps(entry) + "\n")
                elif (record['sample_idx'], record['cell_name']) in test_cells:
                    f_test.write(json.dumps(entry) + "\n")

    def _save_cellfate_image_allgenes_data(self, train_dir: str, test_dir: str, seed: int = 42):
        """Save cellfate data with image paths and all available genes."""
        raw_data = self.load_json_files(state='alive')
        all_available_genes = self._collect_all_available_genes(raw_data)
        print(f"  Cellfate_image allgenes: using {len(all_available_genes)} genes")

        processed_records = []
        for sample_num, sample in raw_data:
            for cell_name, cell_time_data in sample.items():
                if not isinstance(cell_time_data, dict):
                    continue
                time_points = sorted(cell_time_data.keys(), key=int)
                if len(time_points) < self.input_length:
                    continue

                for start_idx in range(len(time_points) - self.input_length + 1):
                    window_times = time_points[start_idx:start_idx + self.input_length]
                    current_time = int(window_times[-1])

                    all_valid = True
                    for tp_str in window_times:
                        rec = cell_time_data.get(tp_str)
                        if not self.is_valid_timepoint(rec):
                            all_valid = False
                            break
                    if not all_valid:
                        continue

                    image_paths_list = []
                    all_images_exist = True
                    for tp_str in window_times:
                        t = int(tp_str)
                        paths = self._get_image_paths(cell_name, t, image_type='both')
                        if not paths or not all(os.path.exists(p) for p in paths.values()):
                            all_images_exist = False
                            break
                        image_paths_list.append({
                            'time': t,
                            'rawmemb': paths.get('rawmemb', ''),
                            'segmentation': paths.get('segmentation', '')
                        })
                    if not all_images_exist:
                        continue

                    current_snapshot = cell_time_data.get(str(current_time), {})
                    cell_fate = current_snapshot.get('cell_fate') if isinstance(current_snapshot, dict) else 'Unknown'
                    if cell_fate == 'Unspecified' or cell_fate == 'Other' or cell_fate is None or cell_fate == 'Unknown':
                        continue

                    record_info = {
                        'sample_idx': sample_num,
                        'cell_name': cell_name,
                        'current_time': current_time,
                        'sequence_time_points': [int(tp_str) for tp_str in window_times],
                        'cell_fate': cell_fate,
                        'image_paths': image_paths_list,
                    }
                    processed_records.append(record_info)

        if len(processed_records) == 0:
            print("No cell records found for cellfate_image_allgenes")
            return

        train_cells, test_cells = self._get_cellfate_stratified_split(processed_records, seed=seed)

        train_path = os.path.join(train_dir, f"cellfate_image_allgenes_train_seed{seed}.jsonl")
        test_path = os.path.join(test_dir, f"cellfate_image_allgenes_test_seed{seed}.jsonl")
        with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
            for record in processed_records:
                input_text_parts = []
                sample_raw = {sidx: sample for sidx, sample in raw_data}.get(record['sample_idx'], {})
                cell_time_data = sample_raw.get(record['cell_name'], {}) if isinstance(sample_raw, dict) else {}
                for t in record['sequence_time_points']:
                    rec = cell_time_data.get(str(t)) if isinstance(cell_time_data, dict) else None
                    if not isinstance(rec, dict):
                        continue
                    feats = self._extract_all_genes(rec)
                    features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                        feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                    ]
                    input_text_parts.append(f"Time_{int(t)}: " + self._format_features_allgenes(features_row, all_available_genes))
                input_text = " | ".join(input_text_parts)

                entry = {
                    "sample": record['sample_idx'],
                    "cell": record['cell_name'],
                    "input": input_text,
                    "output": record.get('cell_fate'),
                    "image_paths": record['image_paths'],
                }
                if (record['sample_idx'], record['cell_name']) in train_cells:
                    f_train.write(json.dumps(entry) + "\n")
                elif (record['sample_idx'], record['cell_name']) in test_cells:
                    f_test.write(json.dumps(entry) + "\n")

    def _save_division_time_image_allgenes_data(self, train_dir: str, test_dir: str, train_cells: Set[Tuple[int, str]] = None,
                                                 test_cells: Set[Tuple[int, str]] = None, seed: int = 42,
                                                 alive_data: List[Tuple[int, Dict]] = None):
        """Save division time data with image paths and all available genes."""
        if alive_data is None:
            alive_data = self.load_json_files(state='alive')
        all_available_genes = self._collect_all_available_genes(alive_data)
        print(f"  Division_time_image allgenes: using {len(all_available_genes)} genes")

        lineage_path = os.path.join(os.path.dirname(self.json_folder_path), 'lineage_tree_children.csv')
        parent_to_children = {}
        if os.path.exists(lineage_path):
            with open(lineage_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    parent = row['parent']
                    child1 = row['child1']
                    child2 = row['child2']
                    if child1 and child2:
                        parent_to_children[parent] = [child1, child2]

        cell_first_time = {}
        for sample_num, sample in alive_data:
            for cell_name, cell_time_data in sample.items():
                if isinstance(cell_time_data, dict):
                    time_points = sorted(cell_time_data.keys(), key=int)
                    if len(time_points) > 0:
                        cell_first_time[(sample_num, cell_name)] = int(time_points[0])

        processed_records = []
        for sample_num, sample in alive_data:
            for cell_name, cell_time_data in sample.items():
                if not isinstance(cell_time_data, dict):
                    continue
                if cell_name not in parent_to_children:
                    continue
                children = parent_to_children[cell_name]
                child_first_times = []
                for child_name in children:
                    first_time = cell_first_time.get((sample_num, child_name))
                    if first_time is not None:
                        child_first_times.append(first_time)
                if len(child_first_times) != len(children):
                    continue
                time_points = sorted(cell_time_data.keys(), key=int)
                if len(time_points) < self.input_length:
                    continue
                division_time = min(child_first_times)

                for start_idx in range(len(time_points) - self.input_length + 1):
                    window_times = time_points[start_idx:start_idx + self.input_length]
                    current_time = int(window_times[-1])
                    if current_time >= division_time:
                        continue
                    all_valid = True
                    for tp_str in window_times:
                        rec = cell_time_data.get(tp_str)
                        if not self.is_valid_timepoint(rec):
                            all_valid = False
                            break
                    if not all_valid:
                        continue

                    image_paths_list = []
                    all_images_exist = True
                    for tp_str in window_times:
                        t = int(tp_str)
                        paths = self._get_image_paths(cell_name, t, image_type='both')
                        if not paths or not all(os.path.exists(p) for p in paths.values()):
                            all_images_exist = False
                            break
                        image_paths_list.append({
                            'time': t,
                            'rawmemb': paths.get('rawmemb', ''),
                            'segmentation': paths.get('segmentation', '')
                        })
                    if not all_images_exist:
                        continue

                    current_snapshot = cell_time_data.get(str(current_time), {})
                    cell_fate = current_snapshot.get('cell_fate') if isinstance(current_snapshot, dict) else 'Unknown'
                    relative_division_time = division_time - current_time
                    record_info = {
                        'sample_idx': sample_num,
                        'cell_name': cell_name,
                        'current_time': current_time,
                        'sequence_time_points': [int(tp_str) for tp_str in window_times],
                        'cell_fate': cell_fate,
                        'relative_division_time': relative_division_time,
                        'image_paths': image_paths_list,
                    }
                    processed_records.append(record_info)

        if len(processed_records) == 0:
            print("No cell records found for division_time_image_allgenes")
            return

        if train_cells is None or test_cells is None:
            unique_cells = sorted({(rec['sample_idx'], rec['cell_name']) for rec in processed_records})
            cell_indices = np.arange(len(unique_cells))
            train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=seed)
            train_cells = {unique_cells[int(i)] for i in train_idx}
            test_cells = {unique_cells[int(i)] for i in test_idx}

        train_path = os.path.join(train_dir, f"division_time_image_allgenes_train_seed{seed}.jsonl")
        test_path = os.path.join(test_dir, f"division_time_image_allgenes_test_seed{seed}.jsonl")
        with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
            for record in processed_records:
                input_text_parts = []
                sample_raw = {sidx: sample for sidx, sample in alive_data}.get(record['sample_idx'], {})
                cell_time_data = sample_raw.get(record['cell_name'], {}) if isinstance(sample_raw, dict) else {}
                for t in record['sequence_time_points']:
                    rec = cell_time_data.get(str(t)) if isinstance(cell_time_data, dict) else None
                    if not isinstance(rec, dict):
                        continue
                    feats = self._extract_all_genes(rec)
                    features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                        feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                    ]
                    input_text_parts.append(f"Time_{int(t)}: " + self._format_features_allgenes(features_row, all_available_genes))
                input_text = " | ".join(input_text_parts)

                entry = {
                    "sample": record['sample_idx'],
                    "cell": record['cell_name'],
                    "input": input_text,
                    "output": record.get('relative_division_time', -1),
                    "image_paths": record['image_paths'],
                }
                if (record['sample_idx'], record['cell_name']) in train_cells:
                    f_train.write(json.dumps(entry) + "\n")
                elif (record['sample_idx'], record['cell_name']) in test_cells:
                    f_test.write(json.dumps(entry) + "\n")

    def save_datasets(self, output_path: str = None, n_splits: int = 5, seed_start: int = 42):
        """Save final datasets for alive cells with all available genes.
        Only includes windows in which every time point has valid geometry (volume and surface area nonzero).
        Uses unified train/test split for timeseries and division_time tasks.
        Uses stratified split by cell fate category for cellfate and cellfate_allgenes tasks.
        
        Args:
            output_path: Output directory path
            n_splits: Number of different train/test splits to generate (default: 5)
            seed_start: Starting seed for splits (default: 42)
        """
        if output_path is None:
            output_path = self.datasets_path
            
        train_dir, test_dir = self._create_directories(output_path)

        # Generate multiple splits
        seeds = [seed_start + i for i in range(n_splits)]
        print(f"Generating {n_splits} train/test splits with seeds: {seeds}")

        for seed in seeds:
            print(f"\n{'='*60}")
            print(f"Generating split with seed {seed}")
            print(f"{'='*60}")
            
            # Create unified split for timeseries and division_time tasks
            # Load alive data once and reuse it to avoid double loading
            alive_data_for_reuse = None
            if self.task in ('timeseries_image_allgenes', 'timeseries_allgenes', 'division_time_image_allgenes', 'division_time_allgenes', 'all_allgenes', 'all_image'):
                # Load alive data once for reuse
                alive_data_for_reuse = self.load_json_files(state='alive')
                # Create split using the loaded data
                train_cells, test_cells = self._get_unified_train_test_split(seed=seed, alive_data=alive_data_for_reuse)
            else:
                train_cells, test_cells = self._get_unified_train_test_split(seed=seed)

            if self.task == 'timeseries_image_allgenes':
                self._save_timeseries_image_allgenes_data(train_dir, test_dir, train_cells, test_cells, seed=seed)
                print(f"  Saved: {train_dir}/timeseries_image_allgenes_train_seed{seed}.jsonl, {test_dir}/timeseries_image_allgenes_test_seed{seed}.jsonl")
            
            elif self.task == 'cellfate_image_allgenes':
                # Use stratified split by cell fate category, with image paths and all genes
                self._save_cellfate_image_allgenes_data(train_dir, test_dir, seed=seed)
                print(f"  Saved: {train_dir}/cellfate_image_allgenes_train_seed{seed}.jsonl, {test_dir}/cellfate_image_allgenes_test_seed{seed}.jsonl")
            
            elif self.task == 'cellfate_allgenes':
                # Use stratified split by cell fate category
                self._save_cellfate_allgenes_data(train_dir, test_dir, seed=seed)
                print(f"  Saved: {train_dir}/cellfate_allgenes_train_seed{seed}.jsonl, {test_dir}/cellfate_allgenes_test_seed{seed}.jsonl")
            
            elif self.task == 'division_time_image_allgenes':
                self._save_division_time_image_allgenes_data(train_dir, test_dir, train_cells, test_cells, seed=seed, alive_data=alive_data_for_reuse)
                print(f"  Saved: {train_dir}/division_time_image_allgenes_train_seed{seed}.jsonl, {test_dir}/division_time_image_allgenes_test_seed{seed}.jsonl")
            
            elif self.task == 'timeseries_allgenes':
                self._save_timeseries_allgenes_data(train_dir, test_dir, train_cells, test_cells, seed=seed)
                print(f"  Saved: {train_dir}/timeseries_allgenes_train_seed{seed}.jsonl, {test_dir}/timeseries_allgenes_test_seed{seed}.jsonl")

            elif self.task == 'division_time_allgenes':
                self._save_division_time_allgenes_data(train_dir, test_dir, train_cells, test_cells, seed=seed, alive_data=alive_data_for_reuse)
                print(f"  Saved: {train_dir}/division_time_allgenes_train_seed{seed}.jsonl, {test_dir}/division_time_allgenes_test_seed{seed}.jsonl")

            elif self.task == 'all_allgenes':
                # All tasks with all genes (for ML baseline without embeddings)
                self._save_timeseries_allgenes_data(train_dir, test_dir, train_cells, test_cells, seed=seed)
                print(f"  Saved: timeseries_allgenes (seed {seed})")
                self._save_cellfate_allgenes_data(train_dir, test_dir, seed=seed)
                print(f"  Saved: cellfate_allgenes (seed {seed})")
                self._save_division_time_allgenes_data(train_dir, test_dir, train_cells, test_cells, seed=seed, alive_data=alive_data_for_reuse)
                print(f"  Saved: division_time_allgenes (seed {seed})")
                print(f"  All all-genes tasks completed for seed {seed}")
            
            elif self.task == 'all_image':
                # Process cellfate_image_allgenes (uses stratified split)
                self._save_cellfate_image_allgenes_data(train_dir, test_dir, seed=seed)
                print(f"  Saved: cellfate_image_allgenes (seed {seed})")
                # Process timeseries_image_allgenes (uses unified split)
                self._save_timeseries_image_allgenes_data(train_dir, test_dir, train_cells, test_cells, seed=seed)
                print(f"  Saved: timeseries_image_allgenes (seed {seed})")
                # Process division_time_image_allgenes (reuse loaded alive data)
                self._save_division_time_image_allgenes_data(train_dir, test_dir, train_cells, test_cells, seed=seed, alive_data=alive_data_for_reuse)
                print(f"  Saved: division_time_image_allgenes (seed {seed})")
                print(f"  All image tasks (all genes) completed for seed {seed}")
        
        print(f"\n{'='*60}")
        print(f"All {n_splits} splits generated successfully!")
        print(f"Final datasets saved to {output_path}/")
        print(f"{'='*60}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Process alive cell data with all genes to final datasets')
    parser.add_argument('--task', type=str, 
                       choices=['timeseries_image_allgenes', 'timeseries_allgenes', 'cellfate_image_allgenes', 'cellfate_allgenes', 
                                'division_time_image_allgenes', 'division_time_allgenes', 'all_image', 'all_allgenes'], 
                       default='all_allgenes', 
                       help='Task to process. all_allgenes = cellfate_allgenes + timeseries_allgenes + division_time_allgenes. '
                            'all_image = cellfate_image_allgenes + timeseries_image_allgenes + division_time_image_allgenes.')
    parser.add_argument('--input_length', type=int, default=5,
                       help='Number of input time points for sliding window')
    parser.add_argument('--output_length', type=int, default=5,
                       help='Number of output time points to predict for timeseries')
    parser.add_argument('--data_folder', type=str, default='data/raw',
                       help='Path to folder containing raw JSON files (default: data/raw)')
    parser.add_argument('--datasets_path', type=str, default='data/datasets',
                       help='Output path for final datasets (default: data/datasets)')
    parser.add_argument('--image_base_dir', type=str, default=None,
                       help='Base directory for cell slice images (default: images/cell_slices)')
    parser.add_argument('--n_splits', type=int, default=5,
                       help='Number of different train/test splits to generate (default: 5)')
    parser.add_argument('--seed_start', type=int, default=42,
                       help='Starting seed for splits (default: 42)')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    print(f"Starting data processing...")
    print(f"Task: {args.task}")
    print(f"Input length: {args.input_length}")
    if args.task in ('timeseries_image_allgenes', 'timeseries_allgenes'):
        print(f"Output length: {args.output_length}")
    print(f"Data folder: {args.data_folder}")
    print(f"Datasets path: {args.datasets_path}")
    if args.task in ('timeseries_image_allgenes', 'cellfate_image_allgenes', 'division_time_image_allgenes', 'all_image'):
        print(f"Image base dir: {args.image_base_dir or 'default (images/cell_slices)'}")
    
    processor = DatasetProcessor(
        json_folder_path=args.data_folder,
        task=args.task,
        input_length=args.input_length,
        output_length=args.output_length,
        datasets_path=args.datasets_path,
        image_base_dir=args.image_base_dir
    )
    
    processor.save_datasets(n_splits=args.n_splits, seed_start=args.seed_start)
