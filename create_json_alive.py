"""
Purpose:
    Convert the raw CMOS tables of each wild-type embryo into ``sample_<N>_alive.json``: one record per cell per
    time point at which the cell is alive, with the fields of Supplementary Table 1 (lifecycle, age, parent,
    cell_lineage, cell_fate, proteins, promoters, surface_area, volume, neighbours, contacting_area). Gene
    expression is the reporter-based profile assigned to each cell by identity (promoter and protein reporters kept
    separately; ``generate_dataset.py`` prefers the promoter value when both exist). These files are the only
    input of the dataset builders; the paper uses sample 1 (CMOS WT_Sample1).

Input (relative to the working directory):
    - ``data/raw/WorkSpace_*.csv`` expression tables and ``data/raw/FileInfo.txt`` (file -> gene)
    - ``data/additional/name_dictionary.csv``, ``data/additional/lineage_tree_parent.csv``
      (from ``build_lineage_tree.py``) and ``data/Cell Fate.csv``
    - ``data/additional/WT_Sample<N>/WT_Sample<N>_{lifescycle,surface,volume,Stat}.csv``

Output:
    - ``json/sample_<N>_alive.json`` for N = 1..8; copy the files to ``data/raw/`` for ``generate_dataset.py``.
"""

import pandas as pd
import json
import os
import re
from collections import defaultdict

def parse_filename(filename):
    """Parse filename to extract modality and sample number"""
    match = re.match(r'WorkSpace_(\d+)_(\d+)_(\d+)_(\d+)\.csv', filename)
    if match:
        _, _, construct_num, sample_num = map(int, match.groups())
        # Modality: 'Promoter' or 'Protein'
        if construct_num == 1:
            modality = 'Promoter'
        elif construct_num == 2:
            modality = 'Protein'
        return modality, sample_num
    return None

def build_filename_to_gene_map(fileinfo_path):
    """Build mapping from filename to gene name"""
    filename_to_gene = {}
    with open(fileinfo_path, 'r', encoding='utf-8') as f:
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            filename = parts[0]
            gene = parts[1]
            filename_to_gene[filename] = gene
    return filename_to_gene

def load_gene_expression_data(data_dir, sample_num):
    """Load gene expression data directly from CSV files for a specific sample"""
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    fileinfo_path = 'data/raw/FileInfo.txt'
    filename_to_gene = build_filename_to_gene_map(fileinfo_path)
    
    # Dictionary to store expression data: {(time, cell, modality): {gene: value}}
    expression_data = {}
    
    for filename in csv_files:
        parsed = parse_filename(filename)
        if parsed is None:
            continue
        modality, file_sample_num = parsed
        
        # Only process files for the current sample
        if file_sample_num != sample_num:
            continue
            
        gene_name = filename_to_gene.get(filename)
        if gene_name is None:
            continue
            
        df = pd.read_csv(os.path.join(data_dir, filename))
        df = df[df['Table4'].notna()]  # Filter out rows where Table4 is NaN
        
        for _, row in df.iterrows():
            cell = str(row['Table1'])
            time = int(row['Table2'])
            expression_rate = row['Table4']
            
            key = (time, cell, modality)
            if key not in expression_data:
                expression_data[key] = {}
            expression_data[key][gene_name] = float(expression_rate)
    
    return expression_data

# Load cell ID to name mapping
def load_name_dict():
    df = pd.read_csv('data/additional/name_dictionary.csv', header=None)[1:]
    return {str(row[0]): str(row[1]) for _, row in df.iterrows()}

# Load lineage tree data
def load_lineage_trees():
    # Load parent relationships
    parent_df = pd.read_csv('data/additional/lineage_tree_parent.csv')
    parent_dict = {str(row['child']): str(row['parent']) for _, row in parent_df.iterrows()}
    
    return parent_dict

# Load cell fate data
def load_cell_fate_data():
    df = pd.read_csv('data/Cell Fate.csv')
    cell_fate_dict = {}
    for _, row in df.iterrows():
        cell_name = str(row['Cell identity']).strip("'")  # Remove single quotes
        cell_lineage = str(row['Cell lineage']).strip("'")  # Remove single quotes
        cell_fate = str(row['Cell fate']).strip("'")  # Remove single quotes
        cell_fate_dict[cell_name] = {
            'cell_lineage': cell_lineage,
            'cell_fate': cell_fate
        }
    return cell_fate_dict

name_dict = load_name_dict()
parent_dict = load_lineage_trees()
cell_fate_dict = load_cell_fate_data()

for sample_num in range(1, 9):
    print(f"\nProcessing sample {sample_num}...")
    
    # 1. Load gene expression data directly from CSV files
    print(f"Loading gene expression data for sample {sample_num}...")
    expression_data = load_gene_expression_data('data/raw', sample_num)
    print(f"Loaded expression data for {len(expression_data)} time-cell-modality combinations")
    
    # 2. Load alive time points for each cell
    lifecycle_path = f'data/additional/WT_Sample{sample_num}/WT_Sample{sample_num}_lifescycle.csv'
    cell_lifecycles = {}
    with open(lifecycle_path, 'r') as f:
        for line in f:
            # Remove whitespace and split by comma
            parts = line.split(',')
            if not parts or not parts[0]:
                continue
            cell_id = str(parts[0])
            cell_name = name_dict.get(cell_id, cell_id)
            alive_times = [int(x) for x in parts[1:] if x]
            if alive_times:
                cell_lifecycles[cell_name] = list(range(alive_times[0], alive_times[-1] + 1))

    # 2. Load surface and volume
    surface_path = f'data/additional/WT_Sample{sample_num}/WT_Sample{sample_num}_surface.csv'
    volume_path = f'data/additional/WT_Sample{sample_num}/WT_Sample{sample_num}_volume.csv'
    surface_df = pd.read_csv(surface_path, index_col=0)
    volume_df = pd.read_csv(volume_path, index_col=0)

    # 3. Load contact area (Stat)
    stat_path = f'data/additional/WT_Sample{sample_num}/WT_Sample{sample_num}_Stat.csv'
    stat_df = pd.read_csv(stat_path)
    stat_time_points = [str(tp) for tp in stat_df.columns[2:]]

    # Preprocess Stat for fast lookup
    cell_time_to_neighbors = defaultdict(dict)
    for _, row in stat_df.iterrows():
        c1, c2 = str(row['cell1']), str(row['cell2'])
        for t_str in stat_time_points:
            val = row.get(t_str, None)
            if pd.notna(val) and val > 0:
                cell_time_to_neighbors[(c1, t_str)][c2] = float(val)
                cell_time_to_neighbors[(c2, t_str)][c1] = float(val)

    # 4. Build the output structure
    output = {}
    for cell, times in cell_lifecycles.items():
        output[cell] = {}
        
        # Get parent for this cell
        parent = parent_dict.get(cell, None)
        
        for i, t in enumerate(times):
            t_str = str(t)
            
            # Calculate age (first time point is age 0)
            age = i
            
            # Surface and volume
            surface = None
            volume = None
            if cell in surface_df.columns and t in surface_df.index:
                val = surface_df.at[t, cell]
                surface = float(val) if pd.notna(val) else None
            if cell in volume_df.columns and t in volume_df.index:
                val = volume_df.at[t, cell]
                volume = float(val) if pd.notna(val) else None

            # Neighbours and contacting area
            contacting_area = cell_time_to_neighbors.get((cell, t_str), {})
            neighbours = list(contacting_area.keys())

            # Gene expression - get directly from expression_data
            proteins = {}
            promoters = {}
            
            # Check for Promoter data
            promoter_key = (t, cell, 'Promoter')
            if promoter_key in expression_data:
                promoters.update(expression_data[promoter_key])
            
            # Check for Protein data
            protein_key = (t, cell, 'Protein')
            if protein_key in expression_data:
                proteins.update(expression_data[protein_key])

            # Get cell lineage and fate information
            cell_fate_info = cell_fate_dict.get(cell, {})
            cell_lineage = cell_fate_info.get('cell_lineage', None)
            cell_fate = cell_fate_info.get('cell_fate', None)
            
            output[cell][t_str] = {
                "lifecycle": "alive",
                "age": age,
                "parent": parent,
                "cell_lineage": cell_lineage,
                "cell_fate": cell_fate,
                "proteins": proteins,
                "promoters": promoters,
                "surface_area": surface,
                "volume": volume,
                "neighbours": neighbours,
                "contacting_area": contacting_area
            }

    # 5. Save to file
    os.makedirs('json', exist_ok=True)
    out_path = f'json/sample_{sample_num}_alive.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=4)
    print(f"Saved {out_path}")