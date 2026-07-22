#!/usr/bin/env python3
"""
Analyze the weight structure to understand the correct architecture
"""
import h5py
import numpy as np

def analyze_weight_file(filepath):
    """Analyze the structure of a weight file"""
    print(f"\n=== Analyzing {filepath} ===")
    
    try:
        with h5py.File(filepath, 'r') as f:
            def print_structure(name, obj):
                if isinstance(obj, h5py.Dataset):
                    print(f"  {name}: shape={obj.shape}, dtype={obj.dtype}")
            
            print("Weight structure:")
            f.visititems(print_structure)
            
    except Exception as e:
        print(f"Error analyzing {filepath}: {e}")

def analyze_all_weights():
    """Analyze all weight files to understand the architecture"""
    weight_files = [
        "pretrained/Meso4_F2F.h5",
        "pretrained/Meso4_DF.h5"
    ]
    
    for weight_file in weight_files:
        analyze_weight_file(weight_file)

if __name__ == "__main__":
    analyze_all_weights()
    
    print("\n=== Architecture Reconstruction ===")
    print("Based on the weight shapes, the correct architecture should be:")
    print("1. Input: (256, 256, 3)")
    print("2. Conv layers with specific filter counts")
    print("3. Dense layers matching the weight shapes")
    print("4. Output: 1 neuron with sigmoid activation")
