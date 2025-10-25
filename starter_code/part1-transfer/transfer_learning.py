# Starter code for Part 1 of the Small Data Solutions Project
# 

#Set up image data for train and test
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torchvision import datasets, transforms 
from TrainModel import train_model
from TestModel import test_model
from torchvision import models


# use this mean and sd from torchvision transform documentation
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

#Set up Transforms (train, val, and test)

# ✅ Set up Transforms (Train, Val, Test)
# RandomResizedCrop (mitigate overfitting)
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

test_transform = val_transform



#Set up DataLoaders (train, val, and test)
batch_size = 10
num_workers = 0

data_dir = "C:/Users/sakel/Downloads/cd12528-small-data-project-starter-main/cd12528-small-data-project-starter-main/starter_code/part1-transfer/imagedata-50"  # root folder containing train/val/new folders

train_dir = os.path.join(data_dir, "train")
val_dir = os.path.join(data_dir, "val")
test_dir = os.path.join(data_dir, "test")

train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)
test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# class names
class_names = train_dataset.classes
#hint, create a variable that contains the class_names. You can get them from the ImageFolder



# Using the VGG16 model for transfer learning 
# 1. Get trained model weights
# 2. Freeze layers so they won't all be trained again with our data
# 3. Replace top layer classifier with a classifer for our 3 categories

# ✅ Import VGG16 model pre-trained
model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

# Freeze convolutional layers
for param in model.features.parameters():
    param.requires_grad = False

# Replace classifier for 3 categories
model.classifier[6] = nn.Linear(in_features=4096, out_features=3)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Train model with these hyperparameters
# 1. num_epochs 
# 2. criterion 
# 3. optimizer 
# 4. train_lr_scheduler 

# ✅ Hyperparameters
num_epochs = 5
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam([
    {'params': model.classifier.parameters(), 'lr': 0.0001},
    {'params': model.features[24:].parameters(), 'lr': 1e-4}  # smaller lr for conv layers
])
train_lr_scheduler = lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

# ✅ Train + Test
def main():
    trained_model = train_model(
        model,
        criterion,
        optimizer,
        train_lr_scheduler,
        train_loader,
        val_loader,
        num_epochs=num_epochs
    )
    test_model(test_loader, trained_model, class_names)

if __name__ == '__main__':
    main()
    print("✅ Done — Model Trained & Tested!")