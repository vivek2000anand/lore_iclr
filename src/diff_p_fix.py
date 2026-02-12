import pandas as pd
import os
from pathlib import Path

# Define path
base_path = Path("results/different_p")
large_file = base_path / "different_p.pkl"

if large_file.exists():
    print(f"Loading {large_file}...")
    df = pd.read_pickle(large_file)
    
    # Split dataframe in half
    midpoint = len(df) // 2
    part1 = df.iloc[:midpoint]
    part2 = df.iloc[midpoint:]
    
    # Save as two parts
    part1.to_pickle(base_path / "different_p_part1.pkl")
    part2.to_pickle(base_path / "different_p_part2.pkl")
    print("Saved part 1 and part 2.")
    
    # Remove the original large file so Git doesn't track it
    os.remove(large_file)
    print("Deleted original large file.")
else:
    print("File not found. check your path.")