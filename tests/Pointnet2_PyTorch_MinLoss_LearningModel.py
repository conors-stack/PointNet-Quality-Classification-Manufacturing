import torch
import open3d as o3d
import numpy as np
import sys
import pandas as pd
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
import time

#create project directory
project_dir = Path(__file__).resolve().parents[1]


#Import the pointnet2 files
repo_dir = project_dir / "Pointnet_Pointnet2_pytorch"
sys.path.insert(0, str(repo_dir / "models"))
import pointnet2_cls_ssg

#path to point cloud data
pointcloud_path = project_dir / "data" / "data" 

#path to labels
labels_path = project_dir / "data" / "labels.xlsx"

#import and print labels
labels = pd.read_excel(labels_path)
print(labels.head())


#Goal: divide dataset into training and testing dataset based on the label csv. 60 training. 30 testing
#Step 1: Divide up dataset and import training and test dataset as arrays

print(f"The number of labled samples is: {labels.shape[0]}")
print(f"The header names are: {labels.columns.tolist()}")

percent_training = 2/3
num_trainingsamples = int(labels.shape[0] * percent_training) #2/3 of samples are training set
num_testingsamples = labels.shape[0] - num_trainingsamples #rest is the testing set

#we want 2/3 of the total number of each class to be in the training set. first we count how many of each class we have
unique_qualityclasses = labels["quality_class"].unique()
print(f"The unique quality classes are: {unique_qualityclasses}")

#store the number of each quality class as a dictionary
num_ofeachclass = labels["quality_class"].value_counts().to_dict()
print(num_ofeachclass["good"])

num_training_eachclass = {}

for qualityclass in unique_qualityclasses:
    num_training_eachclass[qualityclass] = int(num_ofeachclass[qualityclass] * percent_training)

#print number of each class
for qualityclass in unique_qualityclasses:
    num_class = (labels["quality_class"] == qualityclass).sum()
    print(f"The number of {qualityclass} samples found is: {num_class}")


#Step 1a: Store the file names of the training set and the test set such that we keep the desired ratio 
good_files = labels.loc[labels['quality_class'] == 'good', 'part_id'].tolist()    #create a list of all the file names that are good quality class
trainingset_good = good_files[:num_training_eachclass['good']] #create a list of the first 20 of this class
testset_good = good_files[num_training_eachclass['good']:]#create a list of the remaining

bump_files = labels.loc[labels['quality_class'] == 'bump', 'part_id'].tolist()
trainingset_bump = bump_files[:num_training_eachclass['bump']]
testset_bump = bump_files[num_training_eachclass['bump']:]
      
oversized_hole_files = labels.loc[labels['quality_class'] == 'oversized_hole', 'part_id'].tolist()
trainingset_oversized_hole = oversized_hole_files[:num_training_eachclass['oversized_hole']]
testset_oversized_hole = oversized_hole_files[num_training_eachclass['oversized_hole']:]

#the order of the trainingset and the testset will be the same as the trainingset labels and the pytorch tensors
trainingset_all_part_id = trainingset_bump + trainingset_good + trainingset_oversized_hole
testset_all_part_id = testset_bump + testset_good + testset_oversized_hole


class_to_id = {
    "good": 0,
    "bump": 1,
    "oversized_hole": 2
}

trainingset_all_quality_class = []
trainingset_all_class_id = []

#store class_id and quality_class in the same order as the master training part_id list
for part_id in trainingset_all_part_id:

    # Find the quality class corresponding to the part ID
    quality_class = labels.loc[labels["part_id"] == part_id, "quality_class"].iloc[0]

    # Store the quality class as a string
    trainingset_all_quality_class.append(quality_class)

    # Convert the quality class to a numerical ID
    class_id = class_to_id[quality_class]

    # Store the numerical class ID
    trainingset_all_class_id.append(class_id)


testset_all_quality_class = []
testset_all_class_id = []

#store class_id and quality_class in the same order as the master test part_id list
for part_id in testset_all_part_id:

    quality_class = labels.loc[labels["part_id"] == part_id, "quality_class"].iloc[0]

    testset_all_quality_class.append(quality_class)

    class_id = class_to_id[quality_class]

    testset_all_class_id.append(class_id)

#Step 2: Go through each point cloud in the set, downsample it, store it in a large pytorch matrix

trainingset_numpyarray =[]
testset_numpyarray =[]
for part_id in trainingset_all_part_id:
    #select the point cloud file
    file_path = project_dir / "data" / "data" / f"{part_id}.ply"
    #load the point cloud and downsample
    point_cloud = o3d.io.read_point_cloud(str(file_path))
    point_cloud_downsampled = point_cloud.farthest_point_down_sample(2048)
    #convert to numpy array and then a torch tensor
    points = np.asarray(point_cloud_downsampled.points)
    #PointNet++ expects a tensor in the shape of (B,C,N) where B is the number of parts, C is the number of feature per part (3 in our case X,Y, and Z coordiantes), N is the numer of points per part
    #Convert N x 3 array to 3 by N
    # Center the point cloud
    centroid = np.mean(points, axis=0)
    points = points - centroid
    points = points.T
    trainingset_numpyarray.append(points)

#convert numpy array to tensor array
trainingset_numpyarray = np.stack(trainingset_numpyarray, axis=0) #create (B,C,N) from C,N
trainingset_tensor = torch.tensor(trainingset_numpyarray, dtype=torch.float32)

#store and convert test set into pytorch tensor
for part_id in testset_all_part_id:
    #select the point cloud file
    file_path = project_dir / "data" / "data" / f"{part_id}.ply"
    #load the point cloud and downsample
    point_cloud = o3d.io.read_point_cloud(str(file_path))
    point_cloud_downsampled = point_cloud.farthest_point_down_sample(2048)
    #convert to numpy array and then a torch tensor
    points = np.asarray(point_cloud_downsampled.points)
    #PointNet++ expects a tensor in the shape of (B,C,N) where B is the number of parts, C is the number of feature per part (3 in our case X,Y, and Z coordiantes), N is the numer of points per part
    #Convert N x 3 array to 3 by N
    # Center the point cloud
    centroid = np.mean(points, axis=0)
    points = points - centroid
    points = points.T
    testset_numpyarray.append(points)


#convert numpy array to tensor array
testset_numpyarray = np.stack(testset_numpyarray, axis=0) #create (B,C,N) from C,N
testset_tensor = torch.tensor(testset_numpyarray, dtype=torch.float32)

#convert labels (class_id) into tensor arrays
trainingset_labels_tensor = torch.tensor(trainingset_all_class_id, dtype=torch.long)
testset_labels_tensor = torch.tensor(testset_all_class_id, dtype=torch.long)

#make sure the shapes of the tensors look good
print("Training data:", trainingset_tensor.shape)
print("Training labels:", trainingset_labels_tensor.shape)
print("Testing data:", testset_tensor.shape)
print("Testing labels:", testset_labels_tensor.shape)


# Scale all point clouds using the same reference length
training_radii = torch.linalg.vector_norm(trainingset_tensor, dim=1)
common_scale = training_radii.max().item()
print(f"Common scaling factor: {common_scale:.6f}")
trainingset_tensor = trainingset_tensor / common_scale
testset_tensor = testset_tensor / common_scale


#associate each tensor of point cloud data to its proper label
train_dataset = TensorDataset(trainingset_tensor, trainingset_labels_tensor)
test_dataset = TensorDataset(testset_tensor,testset_labels_tensor)

#Step 3: create batch and run first forward pass to check things and measure loss function
#create batches of datasets for better training
batch_size = 12
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


#create neural network
num_classes = 3  #number of classes, good, bump, overiszied hole
model = pointnet2_cls_ssg.get_model(num_classes, normal_channel=False)
model = model.to("cpu")

print("\n--- PointNet++ Architecture Parameters ---")
for name, layer in model.named_modules():

    if hasattr(layer, "npoint"):
        print(f"\nLayer: {name}")
        print(f"Number of sampling centers: {layer.npoint}")
        print(f"Neighborhood radius: {layer.radius}")
        print(f"Number of neighbors: {layer.nsample}")
        print(f"Group all: {layer.group_all}")


#print number of parameters inside the neural network. to help see if we are overfitting relative to our small traning set
num_parameters = sum(p.numel() for p in model.parameters())
print(f"Number of model parameters: {num_parameters:,}")


# set the model to evaluation mode
model.eval()

# get the first batch
batch_points, batch_labels = next(iter(train_loader))
print("Batch points:", batch_points.shape)
print("Batch labels:", batch_labels.shape)

# do forward pass
with torch.no_grad():
    predictions, features = model(batch_points)

print("Predictions:", predictions)
print("Prediction shape:", predictions.shape)


#convert predictions tensor into probabilities a human can understand
probabilities = torch.exp(predictions)
predicted_classes = torch.argmax(probabilities, dim=1)

print("Probabilities:")
print(probabilities)

print("Predicted classes:", predicted_classes)
print("Actual classes:", batch_labels)
loss = F.nll_loss(predictions, batch_labels)

print(f"Batch loss: {loss.item():.4f}")



#Step 4 begin learning and backpropagation
#select optimizer (i heard adam was good)
learning_rate = 0.002
optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)

num_epochs = 100 #number of passes through a full training set

training_loss_history = []
training_accuracy_history = []

best_loss = float("inf")
best_epoch = 0

best_accuracy = 0.0


model_save_path = project_dir / "pointnet2_best.pth"


#store timing data for model compleixity sensitivity and time cost summary
training_time_history = []
epoch_time_history = []

training_start_time = time.perf_counter()

for epoch in range(num_epochs):
    #start timer
    epoch_start_time = time.perf_counter()

    model.train() #set to training mode

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for batch_points, batch_labels in train_loader:

        # clear gradients
        optimizer.zero_grad()

        # forward pass
        predictions, features = model(batch_points)

        # calc loss
        loss = F.nll_loss(predictions, batch_labels)

        # backpropagation
        loss.backward()

        # update weights
        optimizer.step()

        # record loss
        running_loss += loss.item() * batch_labels.size(0)

        # determine predicted classes
        predicted_classes = torch.argmax(predictions, dim=1)

        # Count correct predictions
        correct_predictions += (predicted_classes == batch_labels).sum().item()

        total_samples += batch_labels.size(0)

    # calc epoch statistics
    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    # calc timing statistics
    epoch_time = time.perf_counter() - epoch_start_time
    elapsed_time = time.perf_counter() - training_start_time

    # Store statistics
    training_loss_history.append(epoch_loss)
    training_accuracy_history.append(epoch_accuracy)
    training_time_history.append(elapsed_time)
    epoch_time_history.append(epoch_time)

    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Loss: {epoch_loss:.4f} | "
        f"Accuracy: {epoch_accuracy * 100:.2f}% | "
        f"Epoch Time: {epoch_time:.2f} s | "
        f"Elapsed Time: {elapsed_time / 60:.2f} min"
    )
    #save lowest loss not best accuracy. we want high confidence not simply the best results
    # if epoch_loss < best_loss:

    #     best_loss = epoch_loss
    #     best_epoch = epoch + 1

    #     torch.save(model.state_dict(), model_save_path)

    #     print(f"New best model saved at epoch {best_epoch}")


    #save best accuracy and if accuracy is the same. then if loss is better save again

    if (epoch_accuracy > best_accuracy) or (epoch_accuracy == best_accuracy and epoch_loss < best_loss):
        best_loss = epoch_loss
        best_accuracy = epoch_accuracy
        best_epoch = epoch + 1

        torch.save(model.state_dict(), model_save_path)

        print(f"New best model saved at epoch {best_epoch}")

#step 4a: store training result and summary
total_training_time = time.perf_counter() - training_start_time

print("\n--- Training Summary ---")
print(f"Model parameters: {num_parameters:,}")
print(f"Total training time: {total_training_time / 60:.2f} min")
print(f"Average epoch time: {np.mean(epoch_time_history):.2f} s")

training_history = pd.DataFrame({
    "epoch": np.arange(1, num_epochs + 1),
    "parameters": num_parameters,
    "elapsed_time_s": training_time_history,
    "epoch_time_s": epoch_time_history,
    "training_loss": training_loss_history,
    "training_accuracy": training_accuracy_history
})

training_history.to_csv(
    project_dir / f"training_history_{num_parameters}_params.csv",
    index=False
)

# step 5: evaluate best trained model

model.load_state_dict(torch.load(model_save_path, map_location="cpu"))
model.eval()

class_names = ["Good", "Bump", "Oversized Hole"]

fig, ax = plt.subplots(1, 2, figsize=(12, 5))


# test dataset evaluation
predicted_test = []

with torch.no_grad():
    for test_part in range(testset_tensor.shape[0]):

        predictions, _ = model(testset_tensor[test_part:test_part+1])

        predicted_test.append(predictions.argmax(dim=1).item())

actual_test = testset_labels_tensor.numpy()
predicted_test = np.array(predicted_test)

test_accuracy = np.mean(predicted_test == actual_test)

print(f"Test set accuracy: {test_accuracy * 100:.2f}%")

ConfusionMatrixDisplay.from_predictions(
    actual_test,
    predicted_test,
    labels=[0, 1, 2],
    display_labels=class_names,
    ax=ax[0],
    cmap="Blues",
    colorbar=False
)

ax[0].set_title(f"Testing Accuracy: {test_accuracy * 100:.2f}%")


# training dataset evaluation
predicted_train = []

with torch.no_grad():
    for train_part in range(trainingset_tensor.shape[0]):

        predictions, _ = model(trainingset_tensor[train_part:train_part+1])

        predicted_train.append(predictions.argmax(dim=1).item())

actual_train = trainingset_labels_tensor.numpy()
predicted_train = np.array(predicted_train)

train_accuracy = np.mean(predicted_train == actual_train)

print(f"Training set accuracy: {train_accuracy * 100:.2f}%")

ConfusionMatrixDisplay.from_predictions(
    actual_train,
    predicted_train,
    labels=[0, 1, 2],
    display_labels=class_names,
    ax=ax[1],
    cmap="Blues",
    colorbar=False
)

ax[1].set_title(f"Training Accuracy: {train_accuracy * 100:.2f}%")

plt.tight_layout()
plt.show()