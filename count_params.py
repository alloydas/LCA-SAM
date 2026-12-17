"""
LSA Parameter Counter
Usage: python count_params.py
"""

import torch
import torch.nn as nn
import sys
import os

# --- Update this path to point to your LSA module file ---
# sys.path.insert(0, "/path/to/your/project")
# from lsa_cbam import create_lsa

# If you want to run standalone, paste your LSA file path here:
LSA_FILE = None  # e.g., "./lsa_cbam.py"

def count_params(model: nn.Module, verbose: bool = True):
    """Count total, trainable, and per-submodule parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"  Model: {model.__class__.__name__}")
        print(f"{'='*60}")
        print(f"  {'Submodule':<35} {'Params':>10} {'Trainable':>10}")
        print(f"  {'-'*55}")
        
        for name, module in model.named_children():
            sub_total = sum(p.numel() for p in module.parameters())
            sub_train = sum(p.numel() for p in module.parameters() if p.requires_grad)
            print(f"  {name:<35} {sub_total:>10,} {sub_train:>10,}")
        
        # Check for direct parameters (not in submodules)
        direct = sum(p.numel() for n, p in model.named_parameters() if '.' not in n)
        if direct > 0:
            print(f"  {'(direct params)':<35} {direct:>10,} {direct:>10,}")
        
        print(f"  {'-'*55}")
        print(f"  {'TOTAL per block':<35} {total:>10,} {trainable:>10,}")
        print(f"  {'TOTAL x4 blocks':<35} {4*total:>10,} {4*trainable:>10,}")
        
        # Size in MB
        size_mb = total * 4 / (1024 ** 2)  # float32
        print(f"\n  Memory (float32): {size_mb:.3f} MB per block")
    
    return total, trainable


if __name__ == "__main__":
    # Option 1: Import from your project
    if LSA_FILE and os.path.exists(LSA_FILE):
        import importlib.util
        spec = importlib.util.spec_from_file_location("lsa_module", LSA_FILE)
        lsa_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(lsa_mod)
        
        versions = {
            "v1": lsa_mod.create_lsa("v1"),
            "v2": lsa_mod.create_lsa("v2"),
            "v3": lsa_mod.create_lsa("v3"),
        }
    else:
        # Option 2: If running without file, try direct import
        try:
            from lsa_cbam import create_lsa
            versions = {
                "v1": create_lsa("v1"),
                "v2": create_lsa("v2"),
                "v3": create_lsa("v3"),
            }
        except ImportError:
            print("Could not import LSA module.")
            print("Either set LSA_FILE path or run from the project directory.")
            print("\nUsage:")
            print("  1. Set LSA_FILE variable in this script")
            print("  2. Or run: cd /path/to/project && python count_params.py")
            sys.exit(1)

    # --- Count and compare ---
    results = {}
    for name, model in versions.items():
        print(f"\n{'#'*60}")
        print(f"  {name.upper()}")
        print(f"{'#'*60}")
        total, trainable = count_params(model, verbose=True)
        results[name] = total

    # --- Summary comparison ---
    ORIGINAL_4_BLOCKS = 2_330_000
    print(f"\n\n{'='*60}")
    print(f"  SUMMARY COMPARISON")
    print(f"{'='*60}")
    print(f"  {'Version':<12} {'Per Block':>12} {'x4 Blocks':>12} {'Reduction':>12}")
    print(f"  {'-'*48}")
    print(f"  {'Original':<12} {'—':>12} {ORIGINAL_4_BLOCKS:>12,} {'1.0x':>12}")
    for name, total in results.items():
        reduction = ORIGINAL_4_BLOCKS / (4 * total)
        print(f"  {name.upper():<12} {total:>12,} {4*total:>12,} {reduction:>11.1f}x")

    # --- Verify forward pass ---
    print(f"\n\n{'='*60}")
    print(f"  FORWARD PASS VERIFICATION")
    print(f"{'='*60}")
    x = torch.randn(1, 768, 64, 64)
    for name, model in versions.items():
        model.eval()
        with torch.no_grad():
            out = model(x)
        status = "PASS" if out.shape == x.shape else "FAIL"
        print(f"  {name.upper()}  input: {tuple(x.shape)} -> output: {tuple(out.shape)}  [{status}]")
