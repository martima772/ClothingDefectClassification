if __name__ == "__main__":
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.optim import lr_scheduler
    import torch.backends.cudnn as cudnn
    from torchvision import datasets, models, transforms
    import numpy as np
    import matplotlib.pyplot as plt
    import time
    import os
    from PIL import Image
    from tempfile import TemporaryDirectory
    import cv2

    cudnn.benchmark = True  # Automatic optimization for better performance on CUDA GPU
    plt.ion()               # Display images with matplotlib without blocking execution

    # Definition of transformations
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),          # Random cropping and resizing to 224x224
            transforms.RandomHorizontalFlip(),          # Horizontal flip
            transforms.ToTensor(),                      # Conversion to PyTorch tensor
            transforms.Normalize([0.485, 0.456, 0.406], # Normalization using ImageNet mean and standard deviation
                                [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),      # Resize the smaller dimension to 256
            transforms.CenterCrop(224),  # Crop at the center to 224x224
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                [0.229, 0.224, 0.225])
        ]),
    }

    data_dir = 'DataSet_1'  # Directory containing data
    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])  # Creates dataset from folders
        for x in ['train', 'val']
    }
    dataloaders = {
        x: torch.utils.data.DataLoader(image_datasets[x], batch_size=4, shuffle=True, num_workers=4)  # Loader to iterate over data
        for x in ['train', 'val']
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}  # Number of images for train and val
    class_names = image_datasets['train'].classes  # List of output classes
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  

    # Function to display normalized image
    def imshow(inp, title=None):
        inp = inp.numpy().transpose((1, 2, 0))  # Change dimension order for matplotlib 
        mean = np.array([0.485, 0.456, 0.406])  # Mean used in normalization
        std = np.array([0.229, 0.224, 0.225])   # Standard deviation used in normalization
        inp = std * inp + mean                  # Denormalize the image
        inp = np.clip(inp, 0, 1)                # Clip values between 0 and 1
        plt.imshow(inp)                         # Show image
        if title:
            plt.title(title)                    # Set title 
        plt.pause(0.001)                        # Brief pause to update the display

    # Function to train the model
    def train_model(model, criterion, optimizer, scheduler, num_epochs=5):
        since = time.time()
        with TemporaryDirectory() as tempdir:  # Temporary folder to save the best model
            best_model_params_path = os.path.join(tempdir, 'best_model.pt')
            torch.save(model.state_dict(), best_model_params_path)  # Saves initial state
            best_acc = 0.0  

            for epoch in range(num_epochs):
                print(f'Epoch {epoch}/{num_epochs - 1}')
                print('-' * 10)

                for phase in ['train', 'val']:  # Two phases: training and validation
                    
                    model.train() if phase == 'train' else model.eval()  # Train or eval mode
                    running_loss = 0.0
                    running_corrects = 0

                    for inputs, labels in dataloaders[phase]:
                        inputs, labels = inputs.to(device), labels.to(device)
                        optimizer.zero_grad()  # Reset gradient

                        with torch.set_grad_enabled(phase == 'train'):  # Gradient only during training
                            outputs = model(inputs)
                            _, preds = torch.max(outputs, 1)  # Prediction of the most probable class
                            loss = criterion(outputs, labels)
                            if phase == 'train':
                                loss.backward()  
                                optimizer.step()  # Update weights

                        running_loss += loss.item() * inputs.size(0)  # Accumulates loss
                        running_corrects += torch.sum(preds == labels.data)  # Counts correct predictions

                    if phase == 'train':
                        scheduler.step()  # Updates learning rate according to the scheduler

                    epoch_loss = running_loss / dataset_sizes[phase]
                    epoch_acc = running_corrects.double() / dataset_sizes[phase]
                    print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

                    # Saves the best model based on validation accuracy
                    if phase == 'val' and epoch_acc > best_acc:
                        best_acc = epoch_acc
                        torch.save(model.state_dict(), best_model_params_path)

                print()

            time_elapsed = time.time() - since
            print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
            print(f'Best val Acc: {best_acc:.4f}')
            
            # Loads the best model weights
            model.load_state_dict(torch.load(best_model_params_path))
        
        return model

    # Function to configure and train the model (feature extraction or fine tuning)
    def setup_and_train_model(base_model, num_classes, feature_extract=True, lr=0.001, momentum=0.9,
                            step_size=7, gamma=0.1, num_epochs=25):
        if feature_extract:
            # Freeze all parameters to avoid updating weights 
            for param in base_model.parameters():
                param.requires_grad = False

        # Fully connected: Replaces the last layer with a new one suitable for the dataset classes
        num_ftrs = base_model.fc.in_features
        base_model.fc = nn.Linear(num_ftrs, num_classes)
        model = base_model.to(device)

        criterion = nn.CrossEntropyLoss()  # Multi-class classification
       
        # If feature_extract=True updates only the parameters of the last layer, otherwise the whole model
        params_to_update = model.fc.parameters() if feature_extract else model.parameters()
        optimizer = optim.SGD(params_to_update, lr=lr, momentum=momentum)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)  # Reduces lr periodically

        return train_model(model, criterion, optimizer, scheduler, num_epochs)

    # Function to display the prediction of an image
    def visualize_model_predictions(model, img_path):
        model.eval()
        img = Image.open(img_path).convert('RGB')  # Open image
        img_tensor = data_transforms['val'](img).unsqueeze(0).to(device)  # Transform image and add batch dimension
        with torch.no_grad():
            output = model(img_tensor)
            _, pred = torch.max(output, 1)  # Prediction
        plt.figure()
        imshow(img_tensor.cpu().data[0], title=f'Predicted: {class_names[pred[0]]}')  # Show image with label
        plt.show()

    # Function to perform prediction on a single frame 
    def predict_from_frame(frame, model):
        model.eval()
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # Convert OpenCV BGR frame to PIL RGB
        img_tensor = data_transforms['val'](img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(img_tensor)
            _, pred = torch.max(output, 1)
        return class_names[pred[0]]  # Returns the predicted class


    # General prints
    print("\nFull fine-tuning model training complete...")
    # Model training with full fine-tuning 
    model_ft = setup_and_train_model(models.resnet18(weights='IMAGENET1K_V1'), len(class_names), feature_extract=False)

    print("\nModel training as feature extractor...")
    # Model training with last layer only (feature extractor)
    model_conv = setup_and_train_model(models.resnet18(weights='IMAGENET1K_V1'), len(class_names), feature_extract=True)

    # Prediction on a single image to test the feature extractor model
    img_path = r'C:\Users\manni\pytorch_project\DataSet_1\train\classe_2\B_00_002.jpg'
    print("\nSingle image prediction:")
    visualize_model_predictions(model_conv, img_path)

    # Real-time inference from webcam
    print("\nStarting webcam. Press 'q' to exit.")
    cap = cv2.VideoCapture(0)  # Open webcam
    color = (0, 255, 0)  # Green color for text

    if not cap.isOpened():
        print("Error: unable to open webcam")
        exit()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error capturing frame")
            break

        label = predict_from_frame(frame, model_conv)  # Prediction on the current frame
        # Writes the predicted class on the frame at the top left
        cv2.putText(frame, label.upper(), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow('Webcam Defect Detection', frame)  # Shows the frame with label

        if cv2.waitKey(1) & 0xFF == ord('q'):  # Exit by pressing 'q'
            break

    cap.release()
    cv2.destroyAllWindows()
    plt.ioff()  # Disables interactive matplotlib mode
    plt.show()