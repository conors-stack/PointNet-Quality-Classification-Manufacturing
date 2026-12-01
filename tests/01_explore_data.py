import open3d as o3d
import numpy as np
from pathlib import Path

#declare project directory as the parent directory of this file
project_dir = Path(__file__).resolve().parents[1]

#declare data directory
data_dir = project_dir / "data" / "data"

#test point cloud file directory
file_path = data_dir / "F074.ply"

#print directories
print(project_dir)
print(file_path)
print(file_path.exists())

#load in point cloud from .ply file
point_cloud = o3d.io.read_point_cloud(str(file_path))

print(point_cloud)

#convert point cloud points into np array
points = np.asarray(point_cloud.points)

print(points.shape)
print(points[:5])
print(points.dtype)

#practice
num_points =len(points) #number of points in a test point cloud
print(f"Number of points in the point cloud is {num_points}")

min_coords = points[np.argmin(np.linalg.norm(points, axis=1), keepdims = True)] #find the index of the smallest magnitude vector and print that vector. 
##We do this by finding the norm along each row of points (axis =1) and return a N x 1 array (keepdims = True). We then find the index of this array (np.argmin). We then save the index of points, using our found index)
max_coords = points[np.argmax(np.linalg.norm(points, axis=1), keepdims = True)] #find the index of the smallest magnitude vector and print that vector. 

print(f"The min coordinate is {min_coords}")
print(f"The max coordinate is {max_coords}")

#Bounding box calculation
bounding_box = np.abs(np.max(points, axis = 0) - np.min(points, axis = 0))
print(f"The bounding dimensions of the part are {bounding_box}")

#Centroid calculation
centroid = np.mean(points, axis = 0)
print(f"The centroid is located at: {centroid}")


#visualize points
o3d.visualization.draw_geometries([point_cloud])


