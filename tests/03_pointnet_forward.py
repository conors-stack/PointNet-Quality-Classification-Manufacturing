import torch
import open3d as o3d
import numpy as np
from pathlib import Path
import sys


project_dir = Path(__file__).resolve().parents[1]

file_path = project_dir / "data" / "data" / "F074.ply"

#import cloud point
point_cloud = o3d.io.read_point_cloud(str(file_path))

#convert to numpy array and then a torch tensor
points = np.asarray(point_cloud.points)
points_tensor = torch.tensor(points, dtype=torch.float32)

print(points_tensor)
print(points_tensor.shape)
print(points_tensor.dtype)
print(points_tensor.device)

#PointNet++ expects a tensor in the shape of (B,C,N) where B is the number of parts, C is the number of feature per part (3 in our case X,Y, and Z coordiantes), N is the numer of points per part
#Convert N x 3 array to 3 by N
points_tensor = points_tensor.transpose(0, 1)
print(points_tensor.shape)

#makes the array 1,3,N since this toy example only has one part
points_tensor = points_tensor.unsqueeze(0)
print(points_tensor.shape)

#Import the pointnet2 files
repo_dir = project_dir / "Pointnet_Pointnet2_pytorch"
sys.path.insert(0, str(repo_dir / "models"))
import pointnet2_cls_ssg

#create neural network
num_classes = 3  #number of classes, good, bump, overiszied hole

model = pointnet2_cls_ssg.get_model(
    num_classes,
    normal_channel=False
)

model = model.to("cpu")
print(model)

#print number of parameters inside the neural network. to help see if we are overfitting relative to our small traning set
num_parameters = sum(
    p.numel() for p in model.parameters()
)
print(f"Number of model parameters: {num_parameters:,}")

#first forward pass, set to evaluation mode and pass the points_tensor, return predictions tensor
model.eval()
with torch.no_grad():
    predictions, features = model(points_tensor)

print(predictions)
print(predictions.shape)
print(features.shape)

#convert predictions tensor into probabilities a human can understand
probabilities = torch.exp(predictions)
predicted_class = torch.argmax(probabilities, dim=1)

print(probabilities)
print(predicted_class)