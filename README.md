**Automated Defect Classification in Clothing Images**



\##Description

This project utilizes Convolutional Neural Networks (CNN) to automatically classify defects in clothing images. Two distinct approaches have been implemented:

* Transfer Learning: Utilizing a pre-trained ResNet18 architecture.
* SimpleCNN: A custom CNN architecture trained from scratch.



\##Requirements

Ensure you have Python 3.8+ installed along with the libraries listed in the requirements.txt file.



\##Execution

To run the model using transfer learning, execute:

python main\_classifier.py



Note: On line 170, the script is configured to train/test on a single image. You will need to update the file path manually, as it varies depending on your local directory structure.



To run the model trained from scratch, execute:

python cnn\_scratch.py



During execution, the system will display predictions on static images or via a live webcam feed.



Press q to close the webcam window.



\##Additional Notes

Dataset: The dataset consists exclusively of images containing defects, categorized by type.



Scope: The model is designed to classify the specific type of defect among known categories; it is not currently configured for binary detection (i.e., it does not distinguish between "defect present" and "no defect").

