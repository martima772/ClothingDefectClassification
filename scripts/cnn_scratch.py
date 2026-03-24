import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import time
import os

# se c'è una GPU CUDA disponibile la usa, altrimenti usa la CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Percorso alla cartella del dataset
data_dir = 'DataSet_1'

# Trasformazioni da applicare alle immagini per train e val
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((128, 128)),   # Ridimensiona immagine a 128x128 px
        transforms.ToTensor(),            # Converte immagine in tensore PyTorch
        transforms.Normalize([0.5], [0.5]) # Normalizza i pixel (mean=0.5, std=0.5) — attenzione, solo 1 canale?
    ]),
    'val': transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ]),
}

# Crea dataset per train e val usando ImageFolder 
image_datasets = {
    x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
    for x in ['train', 'val']
}

# Crea DataLoader per iterare sui dati
dataloaders = {
     #si possono aumentare i numeri di batch_size e num_workers ma l'esecuzione rallenterebbe molto
    x: DataLoader(image_datasets[x], batch_size=32, shuffle=(x == 'train'), num_workers=0)  
    for x in ['train', 'val']
}

# Ottiene le classi dal dataset di training e conta quante sono
class_names = image_datasets['train'].classes
num_classes = len(class_names)

# Definizione di una CNN semplice 
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        # Blocchi convoluzionali + ReLU + MaxPooling
        self.conv_block = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # Conv layer da 3 canali (RGB)
            nn.ReLU(),
            nn.MaxPool2d(2),  # Riduce dimensioni a metà (64x64)
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # Conv da 32 a 64 feature maps
            nn.ReLU(),
            nn.MaxPool2d(2),  # Riduce dimensioni a metà (32x32)
        )
        # Blocchi fully connected per classificazione finale
        self.fc_block = nn.Sequential(
            nn.Flatten(),                    # Appiattisce il tensore (64*32*32)
            nn.Linear(64 * 32 * 32, 128),   # FC con 128 neuroni
            nn.ReLU(),
            nn.Linear(128, num_classes)     # FC finale con output pari al numero di classi
        )

    def forward(self, x):
        x = self.conv_block(x)  # Passa l'input nei blocchi convoluzionali
        x = self.fc_block(x)    # Poi passa l'output nel blocco fully connected
        return x

# Inizializza il modello e lo sposta su device (GPU o CPU)
model = SimpleCNN(num_classes=num_classes).to(device)

# Definisce la funzione di perdita (CrossEntropyLoss per classificazione multi-classe)
criterion = nn.CrossEntropyLoss()

# Ottimizzatore Adam con learning rate 0.001 per aggiornare i pesi
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Funzione per addestrare il modello
def train_model(model, num_epochs=10):
    since = time.time()  # Tiene traccia del tempo di inizio addestramento

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}\n{"-"*10}')  # Stampa l'epoca corrente

        for phase in ['train', 'val']:  # Due fasi: training e validazione
            # Imposta modalità train o eval del modello (importante per dropout, batchnorm, ecc)
            model.train() if phase == 'train' else model.eval()

            running_loss = 0.0
            running_corrects = 0

            # Itera sui batch di dati della fase corrente
            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)  # Sposta dati su device
                optimizer.zero_grad()  # Azzeramento dei gradienti

                # Solo in train calcola i gradienti
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)  # Passa i dati nel modello
                    _, preds = torch.max(outputs, 1)  # Predizione: indice della classe con max probabilità
                    loss = criterion(outputs, labels)  # Calcola la perdita

                    if phase == 'train':
                        loss.backward()  
                        optimizer.step()  # Aggiorna i pesi

                # Accumula loss e numero di predizioni corrette per la fase
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            # Calcola loss e accuratezza medie per epoca
            epoch_loss = running_loss / len(image_datasets[phase])
            epoch_acc = running_corrects.double() / len(image_datasets[phase])

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
    time_elapsed = time.time() - since  # Calcola tempo totale di addestramento
    print(f'\nTraining complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')

# Salva i pesi del modello addestrato su file
torch.save(model.state_dict(), 'cnn_scratch_model.pth') 

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()  # Supporto per multiprocessing su Windows
    train_model(model, num_epochs=10)  # Avvia l'addestramento
