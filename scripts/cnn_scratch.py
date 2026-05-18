import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import time
import os

# If a CUDA GPU is available it will be used, otherwise it uses the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Path to the dataset folder
data_dir = 'DataSet_1'

# Transformations to apply to images for train and val
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((128, 128)),     # Resize image to 128x128 px
        transforms.ToTensor(),             # Convert image to PyTorch tensor
        transforms.Normalize([0.5], [0.5]) # Normalize pixels (mean=0.5, std=0.5) 
    ]),
    'val': transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ]),
}

# Create dataset for train and val using ImageFolder 
image_datasets = {
    x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
    for x in ['train', 'val']
}

# Create DataLoader to iterate over the data
dataloaders = {
     # batch_size and num_workers can be increased but execution would slow down significantly
    x: DataLoader(image_datasets[x], batch_size=32, shuffle=(x == 'train'), num_workers=0)  
    for x in ['train', 'val']
}

# Get classes from the training dataset and count how many there are
class_names = image_datasets['train'].classes
num_classes = len(class_names)

# Definition of a simple CNN 
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
       
        # Convolutional blocks + ReLU + MaxPooling
        self.conv_block = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # Conv layer with 3 channels (RGB)
            nn.ReLU(),
            nn.MaxPool2d(2),                             # Reduces dimensions by half (64x64)
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # Conv from 32 to 64 feature maps
            nn.ReLU(),
            nn.MaxPool2d(2),  # Reduces dimensions by half (32x32)
        )
        
        # Fully connected blocks for final classification
        self.fc_block = nn.Sequential(
            nn.Flatten(),                    # Flattens the tensor (64*32*32)
            nn.Linear(64 * 32 * 32, 128),    # FC with 128 neurons
            nn.ReLU(),
            nn.Linear(128, num_classes)      # Final FC with output equal to the number of classes
        )

    def forward(self, x):
        x = self.conv_block(x)  # Passes the input through the convolutional blocks
        x = self.fc_block(x)    # Then passes the output through the fully connected block
        return x

# Initializes the model and moves it to device (GPU or CPU)
model = SimpleCNN(num_classes=num_classes).to(device)

# Defines the loss function (CrossEntropyLoss for multi-class classification)
criterion = nn.CrossEntropyLoss()

# Adam optimizer with learning rate 0.001 to update weights
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Function to train the model
def train_model(model, num_epochs=10):
    since = time.time()  # Tracks the training start time

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}\n{"-"*10}')  # Prints the current epoch

        for phase in ['train', 'val']:  # Two phases: training and validation
            
            # Sets model to train or eval mode (important for dropout, batchnorm, etc.)
            model.train() if phase == 'train' else model.eval()

            running_loss = 0.0
            running_corrects = 0

            # Iterate over the data batches of the current phase
            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)  # Moves data to device
                optimizer.zero_grad()                                  # Resetting gradients

                # Calculate gradients only during training
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)             # Passes data through the model
                    _, preds = torch.max(outputs, 1)    # Prediction: index of the class with max probability
                    loss = criterion(outputs, labels)   # Calculates loss

                    if phase == 'train':
                        loss.backward()  
                        optimizer.step()  # Updates weights

                # Accumulates loss and number of correct predictions for the phase
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            # Calculates average loss and accuracy per epoch
            epoch_loss = running_loss / len(image_datasets[phase])
            epoch_acc = running_corrects.double() / len(image_datasets[phase])

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
    time_elapsed = time.time() - since  # Calculates total training time
    print(f'\nTraining complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')

# Saves the trained model weights to file
torch.save(model.state_dict(), 'cnn_scratch_model.pth') 

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()  # Multiprocessing support for Windows
    train_model(model, num_epochs=10)  # Starts training