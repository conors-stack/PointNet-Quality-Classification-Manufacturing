import sys
from pathlib import Path

# Locate the project directory
project_root = Path(__file__).resolve().parents[1]

# Locate the third-party repository
repository = project_root / "Pointnet_Pointnet2_pytorch"

# Tell Python where to find the repository
sys.path.insert(0, str(repository))

import torch
from models.pointnet2_utils import PointNetSetAbstraction

print("PointNet++ imported successfully!")