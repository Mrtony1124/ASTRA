#!/usr/bin/env python3
"""Re-run the Python baselines with the round-1 methodology: medians instead of means."""
import statistics, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines as B
B.mean = statistics.median
if __name__ == "__main__":
    B.main()
