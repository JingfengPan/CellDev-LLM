"""
Purpose:
    Build the full intermediate JSON representation described in Supplementary Table 1: every cell is indexed over
    the common timeline of the embryo, and a ``lifecycle`` field records whether it is ``unborn``, ``alive``,
    ``divided`` or ``dead`` at each time point, which keeps lineage relationships (parent/children) continuous.
    The models never read this file; the task datasets are built from the alive records
    (``create_json_alive.py``).

Input (relative to the working directory):
    - Same raw CMOS tables as ``create_json_alive.py``, plus ``data/additional/lineage_tree_children.csv``.

Output:
    - ``json/sample_<N>_unborn.json`` for N = 1..8.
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

def get_gene_expression_start_time(data_dir, sample_num):
    """Determine the earliest time point for gene expression data in a sample"""
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    fileinfo_path = 'data/raw/FileInfo.txt'
    filename_to_gene = build_filename_to_gene_map(fileinfo_path)
    
    earliest_time = None
    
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
        
        if not df.empty:
            sample_earliest_time = df['Table2'].min()
            if earliest_time is None or sample_earliest_time < earliest_time:
                earliest_time = sample_earliest_time
    
    return earliest_time if earliest_time is not None else 1

def align_time_points(t, gene_start_time, original_start_time=1):
    """Align time points by shifting gene expression time to start from 1"""
    if gene_start_time == 1:
        # No alignment needed
        return t, t
    else:
        # Shift gene expression time to start from 1
        aligned_gene_time = t - gene_start_time + 1
        # For other features, keep original time but filter out times before gene_start_time
        aligned_feature_time = t
        return aligned_gene_time, aligned_feature_time

# Load cell ID to name mapping
def load_name_dict():
    df = pd.read_csv('data/additional/name_dictionary.csv', header=None)[1:]
    return {str(row[0]): str(row[1]) for _, row in df.iterrows()}

# Load lineage tree data
def load_lineage_trees():
    # Load parent relationships
    parent_df = pd.read_csv('data/additional/lineage_tree_parent.csv')
    parent_dict = {str(row['child']): str(row['parent']) for _, row in parent_df.iterrows()}
    
    # Load children relationships
    children_df = pd.read_csv('data/additional/lineage_tree_children.csv')
    children_dict = {}
    for _, row in children_df.iterrows():
        parent = str(row['parent'])
        child1 = str(row['child1'])
        child2 = str(row['child2'])
        children_dict[parent] = [child1, child2]
    
    return parent_dict, children_dict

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

def get_ancestor_data(cell, t, t_str, parent_dict, children_dict, cell_fate_dict, cell_lifecycles, surface_df, volume_df, 
                     cell_time_to_neighbors, expression_data, sample_num):
    """
    Find the most direct ancestor that was alive at time t and return their data.
    Only considers ancestors that were alive before the current cell's birth time.
    """
    current_cell = cell
    
    # Get the birth time of the current cell
    cell_birth_time = None
    if cell in cell_lifecycles:
        cell_birth_time = cell_lifecycles[cell][0]
    
    # Traverse up the lineage tree until we find an ancestor that was alive at time t
    while current_cell in parent_dict:
        ancestor = parent_dict[current_cell]
        
        # Check if this ancestor was alive at time t AND was alive before the current cell's birth
        if (ancestor in cell_lifecycles and 
            cell_lifecycles[ancestor][0] <= t <= cell_lifecycles[ancestor][-1] and
            (cell_birth_time is None or cell_lifecycles[ancestor][0] < cell_birth_time)):
            
            # Found the most direct ancestor that was alive, return their data
            age = int(t - cell_lifecycles[ancestor][0])
            
            # Surface and volume
            surface = None
            volume = None
            if ancestor in surface_df.columns and t in surface_df.index:
                val = surface_df.at[t, ancestor]
                surface = float(val) if pd.notna(val) else None
            if ancestor in volume_df.columns and t in volume_df.index:
                val = volume_df.at[t, ancestor]
                volume = float(val) if pd.notna(val) else None

            # Neighbours and contacting area
            contacting_area = cell_time_to_neighbors.get((ancestor, t_str), {})
            neighbours = list(contacting_area.keys())

            # Gene expression - get directly from expression_data
            proteins = {}
            promoters = {}
            
            # Check for Promoter data
            promoter_key = (t, ancestor, 'Promoter')
            if promoter_key in expression_data:
                promoters.update(expression_data[promoter_key])
            
            # Check for Protein data
            protein_key = (t, ancestor, 'Protein')
            if protein_key in expression_data:
                proteins.update(expression_data[protein_key])
            
            # Get inherited parent, children, and cell_fate information
            inherited_parent = parent_dict.get(ancestor, None)
            inherited_children = children_dict.get(ancestor, [])
            inherited_cell_fate_info = cell_fate_dict.get(ancestor, {})
            inherited_cell_fate = inherited_cell_fate_info.get('cell_fate', None)
            
            return {
                'age': age,
                'surface': surface,
                'volume': volume,
                'neighbours': neighbours,
                'contacting_area': contacting_area,
                'proteins': proteins,
                'promoters': promoters,
                'parent': inherited_parent,
                'children': inherited_children,
                'cell_fate': inherited_cell_fate
            }
        
        # Move up to the next ancestor
        current_cell = ancestor
    
    # If we reach here, no ancestor was alive at this time, return empty data
    return {
        'age': None,
        'surface': None,
        'volume': None,
        'neighbours': [],
        'contacting_area': {},
        'proteins': {},
        'promoters': {},
        'parent': None,
        'children': [],
        'cell_fate': None
    }

name_dict = load_name_dict()
parent_dict, children_dict = load_lineage_trees()
cell_fate_dict = load_cell_fate_data()

for sample_num in range(1, 9):
    print(f"\nProcessing sample {sample_num}...")
    
    # 1. Determine gene expression start time for this sample
    gene_start_time = get_gene_expression_start_time('data/raw', sample_num)
    print(f"Sample {sample_num} gene expression starts from time {gene_start_time}")
    
    # 2. Load gene expression data directly from CSV files
    print(f"Loading gene expression data for sample {sample_num}...")
    expression_data = load_gene_expression_data('data/raw', sample_num)
    print(f"Loaded expression data for {len(expression_data)} time-cell-modality combinations")
    
    # 3. Load alive time points for each cell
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

    # 4. Load surface and volume
    surface_path = f'data/additional/WT_Sample{sample_num}/WT_Sample{sample_num}_surface.csv'
    volume_path = f'data/additional/WT_Sample{sample_num}/WT_Sample{sample_num}_volume.csv'
    surface_df = pd.read_csv(surface_path, index_col=0)
    volume_df = pd.read_csv(volume_path, index_col=0)
    
    # Get all time points from the data, but filter out times before gene_start_time
    sample_time_points = [int(t) for t in surface_df.index if int(t) >= gene_start_time]
    sample_time_points.sort()
    print(f"Sample {sample_num} has aligned time points: {sample_time_points}")

    # 5. Load contact area (Stat)
    stat_path = f'data/additional/WT_Sample{sample_num}/WT_Sample{sample_num}_Stat.csv'
    stat_df = pd.read_csv(stat_path)
    # Filter stat time points to only include those >= gene_start_time
    stat_time_points = [str(tp) for tp in stat_df.columns[2:] if int(tp) >= gene_start_time]

    # Preprocess Stat for fast lookup
    cell_time_to_neighbors = defaultdict(dict)
    for _, row in stat_df.iterrows():
        c1, c2 = str(row['cell1']), str(row['cell2'])
        for t_str in stat_time_points:
            val = row.get(t_str, None)
            if pd.notna(val) and val > 0:
                cell_time_to_neighbors[(c1, t_str)][c2] = float(val)
                cell_time_to_neighbors[(c2, t_str)][c1] = float(val)

    # 5. Get all cells that appear in this sample
    all_cells = set()
    # Add cells from lifecycle data
    all_cells.update(cell_lifecycles.keys())
    # Add cells from surface data
    all_cells.update(surface_df.columns)
    # Add cells from volume data
    all_cells.update(volume_df.columns)
    # Add cells from stat data
    for _, row in stat_df.iterrows():
        all_cells.add(str(row['cell1']))
        all_cells.add(str(row['cell2']))

    # 6. Build the output structure
    output = {}
    sorted_cells = sorted(all_cells)
    for cell in sorted_cells:
        output[cell] = {}
        
        # Get parent and children for this cell
        parent = parent_dict.get(cell, None)
        potential_children = children_dict.get(cell, [])
        
        # Get birth and death times for this cell
        birth_time = None
        death_time = None
        if cell in cell_lifecycles:
            birth_time = cell_lifecycles[cell][0]
            death_time = cell_lifecycles[cell][-1]
        
        for t in sample_time_points:
            # Align time points: gene expression starts from 1, other features use original time
            aligned_gene_time, aligned_feature_time = align_time_points(t, gene_start_time)
            t_str = str(aligned_gene_time)  # Use aligned time for output keys
            
            # Filter children to only include those that have been born by this time point
            # (even if they are now dead or divided)
            born_children = []
            for child in potential_children:
                if child in cell_lifecycles and cell_lifecycles[child][0] <= t:
                    born_children.append(child)
            
            # Determine lifecycle state
            if birth_time is None or t < birth_time:
                lifecycle = "unborn"
                # Get inherited data from the most direct ancestor that was alive at this time
                inherited_data = get_ancestor_data(cell, t, str(t), parent_dict, children_dict, cell_fate_dict, 
                                                cell_lifecycles, surface_df, volume_df, cell_time_to_neighbors, 
                                                expression_data, sample_num)
                age = inherited_data['age']
                surface = inherited_data['surface']
                volume = inherited_data['volume']
                neighbours = inherited_data['neighbours']
                contacting_area = inherited_data['contacting_area']
                proteins = inherited_data['proteins']
                promoters = inherited_data['promoters']
                # Use inherited parent, children, and cell_fate for unborn cells
                inherited_parent = inherited_data['parent']
                inherited_children = inherited_data['children']
                inherited_cell_fate = inherited_data['cell_fate']
            elif t <= death_time:
                # Cell is alive
                lifecycle = "alive"
                age = int(t - birth_time)
                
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
                contacting_area = cell_time_to_neighbors.get((cell, str(t)), {})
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
            else:
                # Cell is dead or divided
                if born_children:  # Has born children, so it divided
                    lifecycle = "divided"
                else:  # No born children, so it died
                    lifecycle = "dead"
                
                age = None
                surface = None
                volume = None
                neighbours = []
                contacting_area = {}
                proteins = {}
                promoters = {}

            # Get cell lineage and fate information
            cell_fate_info = cell_fate_dict.get(cell, {})
            cell_lineage = cell_fate_info.get('cell_lineage', None)
            cell_fate = cell_fate_info.get('cell_fate', None)
            
            # For unborn cells, use inherited data for parent, children, and cell_fate
            if lifecycle == "unborn":
                output_parent = inherited_parent
                output_children = inherited_children
                output_cell_fate = inherited_cell_fate
            else:
                output_parent = parent
                output_children = born_children
                output_cell_fate = cell_fate
            
            output[cell][t_str] = {
                "lifecycle": lifecycle,
                "age": int(age) if age is not None else None,
                "parent": output_parent,
                "children": output_children,
                "cell_lineage": cell_lineage,
                "cell_fate": output_cell_fate,
                "proteins": proteins,
                "promoters": promoters,
                "surface_area": float(surface) if surface is not None else None,
                "volume": float(volume) if volume is not None else None,
                "neighbours": neighbours,
                "contacting_area": contacting_area
            }

    # 7. Save to file
    os.makedirs('json', exist_ok=True)
    out_path = f'json/sample_{sample_num}_unborn.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=4)
    print(f"Saved {out_path}")