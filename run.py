"""
Launcher script for ARpest.

This can be run from anywhere: python run.py
"""
#Fermi level fit quality check
#curvature and background options, crop data, modify axes, are not wide as the panel under operations
#sometimes, you want to operate on the cuts of a fermi surface, i.e. the captured figures
# draw brillion zone boundaries
import sys
from pathlib import Path

# Get the directory containing this script
SCRIPT_DIR = Path(__file__).parent.resolve()

# Add to path if not already there
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Now import
from arpest.app import main

if __name__ == "__main__":
    sys.exit(main())

