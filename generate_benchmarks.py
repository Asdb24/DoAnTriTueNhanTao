"""
Benchmark Generator & Downloader
Creates synthetic VLSI benchmarks in ISPD/Bookshelf format for testing.
"""

import os
import random
import numpy as np
from pathlib import Path


def generate_benchmark(name: str, 
                       num_cells: int = 100,
                       num_nets: int = 150,
                       num_terminals: int = 10,
                       chip_width: int = 1000,
                       chip_height: int = 1000,
                       output_dir: str = "./benchmarks"):
    """
    Generate a synthetic VLSI benchmark in Bookshelf format.
    
    Args:
        name: Benchmark name
        num_cells: Number of movable cells
        num_nets: Number of nets
        num_terminals: Number of fixed terminals (I/O pads)
        chip_width: Chip width
        chip_height: Chip height
        output_dir: Output directory
    """
    benchmark_dir = Path(output_dir) / name
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Generating benchmark: {name}")
    print(f"  Cells: {num_cells}, Nets: {num_nets}, Terminals: {num_terminals}")
    
    # Generate cells
    cells = []
    for i in range(num_cells):
        width = random.randint(5, 30)
        height = random.randint(5, 30)
        cells.append({
            'name': f'c{i}',
            'width': width,
            'height': height,
            'terminal': False
        })
    
    # Generate terminals (fixed I/O pads)
    for i in range(num_terminals):
        cells.append({
            'name': f't{i}',
            'width': 5,
            'height': 5,
            'terminal': True
        })
    
    # Write .nodes file
    nodes_file = benchmark_dir / f"{name}.nodes"
    with open(nodes_file, 'w') as f:
        f.write(f"UCLA nodes 1.0\n\n")
        f.write(f"NumNodes : {len(cells)}\n")
        f.write(f"NumTerminals : {num_terminals}\n\n")
        
        for cell in cells:
            line = f"{cell['name']} {cell['width']} {cell['height']}"
            if cell['terminal']:
                line += " terminal"
            f.write(line + "\n")
    
    # Generate nets (random connectivity)
    nets = []
    cell_names = [c['name'] for c in cells]
    
    for i in range(num_nets):
        # Random degree between 2 and 6
        degree = random.randint(2, min(6, len(cell_names)))
        connected_cells = random.sample(cell_names, degree)
        
        pins = []
        for cell_name in connected_cells:
            cell = next(c for c in cells if c['name'] == cell_name)
            pin_x = random.uniform(0, cell['width'])
            pin_y = random.uniform(0, cell['height'])
            pin_type = random.choice(['I', 'O', 'B'])
            pins.append({
                'cell': cell_name,
                'type': pin_type,
                'x': pin_x,
                'y': pin_y
            })
        
        nets.append({
            'name': f'n{i}',
            'pins': pins
        })
    
    # Write .nets file
    nets_file = benchmark_dir / f"{name}.nets"
    total_pins = sum(len(n['pins']) for n in nets)
    
    with open(nets_file, 'w') as f:
        f.write(f"UCLA nets 1.0\n\n")
        f.write(f"NumNets : {len(nets)}\n")
        f.write(f"NumPins : {total_pins}\n\n")
        
        for net in nets:
            f.write(f"NetDegree : {len(net['pins'])} {net['name']}\n")
            for pin in net['pins']:
                f.write(f"  {pin['cell']} {pin['type']} : {pin['x']:.2f} {pin['y']:.2f}\n")
    
    # Generate initial placement (random)
    pl_file = benchmark_dir / f"{name}.pl"
    with open(pl_file, 'w') as f:
        f.write(f"UCLA pl 1.0\n\n")
        
        for i, cell in enumerate(cells):
            if cell['terminal']:
                # Place terminals on edges
                edge = random.choice(['top', 'bottom', 'left', 'right'])
                if edge == 'top':
                    x = random.randint(0, chip_width - cell['width'])
                    y = chip_height - cell['height']
                elif edge == 'bottom':
                    x = random.randint(0, chip_width - cell['width'])
                    y = 0
                elif edge == 'left':
                    x = 0
                    y = random.randint(0, chip_height - cell['height'])
                else:
                    x = chip_width - cell['width']
                    y = random.randint(0, chip_height - cell['height'])
                
                f.write(f"{cell['name']} {x} {y} : N /FIXED\n")
            else:
                x = random.randint(0, chip_width - cell['width'])
                y = random.randint(0, chip_height - cell['height'])
                f.write(f"{cell['name']} {x} {y} : N\n")
    
    # Generate .scl file (row definitions)
    scl_file = benchmark_dir / f"{name}.scl"
    row_height = 30
    num_rows = chip_height // row_height
    
    with open(scl_file, 'w') as f:
        f.write(f"UCLA scl 1.0\n\n")
        f.write(f"NumRows : {num_rows}\n\n")
        
        for i in range(num_rows):
            f.write("CoreRow Horizontal\n")
            f.write(f"  Coordinate : {i * row_height}\n")
            f.write(f"  Height : {row_height}\n")
            f.write("  Sitewidth : 1\n")
            f.write("  Sitespacing : 1\n")
            f.write("  Siteorient : 1\n")
            f.write("  Sitesymmetry : 1\n")
            f.write(f"  SubrowOrigin : 0 NumSites : {chip_width}\n")
            f.write("End\n\n")
    
    # Generate .aux file
    aux_file = benchmark_dir / f"{name}.aux"
    with open(aux_file, 'w') as f:
        f.write(f"RowBasedPlacement : {name}.nodes {name}.nets {name}.pl {name}.scl\n")
    
    print(f"  Generated files in: {benchmark_dir}")
    
    # Return stats
    return {
        'name': name,
        'cells': num_cells,
        'terminals': num_terminals,
        'nets': num_nets,
        'pins': total_pins,
        'chip_size': (chip_width, chip_height)
    }


def generate_benchmark_suite(output_dir: str = "./benchmarks"):
    """Generate a suite of benchmarks of varying sizes."""
    
    suite = [
        # Small (for testing)
        {'name': 'small_01', 'num_cells': 20, 'num_nets': 30, 'num_terminals': 4},
        {'name': 'small_02', 'num_cells': 50, 'num_nets': 75, 'num_terminals': 6},
        
        # Medium
        {'name': 'medium_01', 'num_cells': 100, 'num_nets': 150, 'num_terminals': 10},
        {'name': 'medium_02', 'num_cells': 200, 'num_nets': 300, 'num_terminals': 15},
        
        # Large (for real experiments)
        {'name': 'large_01', 'num_cells': 500, 'num_nets': 750, 'num_terminals': 20},
        {'name': 'large_02', 'num_cells': 1000, 'num_nets': 1500, 'num_terminals': 30},
    ]
    
    results = []
    for config in suite:
        result = generate_benchmark(
            name=config['name'],
            num_cells=config['num_cells'],
            num_nets=config['num_nets'],
            num_terminals=config['num_terminals'],
            output_dir=output_dir
        )
        results.append(result)
    
    return results


if __name__ == "__main__":
    print("=" * 60)
    print("VLSI Benchmark Generator")
    print("=" * 60)
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', action='store_true', help='Generate full benchmark suite')
    parser.add_argument('--name', type=str, default='custom', help='Benchmark name')
    parser.add_argument('--cells', type=int, default=100, help='Number of cells')
    parser.add_argument('--nets', type=int, default=150, help='Number of nets')
    parser.add_argument('--output', type=str, default='./benchmarks', help='Output directory')
    
    args = parser.parse_args()
    
    if args.suite:
        print("\nGenerating benchmark suite...")
        results = generate_benchmark_suite(args.output)
        
        print("\n" + "=" * 60)
        print("Generated Benchmarks:")
        print("-" * 60)
        for r in results:
            print(f"  {r['name']:15} | {r['cells']:5} cells | {r['nets']:5} nets | {r['pins']:5} pins")
    else:
        generate_benchmark(
            name=args.name,
            num_cells=args.cells,
            num_nets=args.nets,
            output_dir=args.output
        )
    
    print("\nDone!")
