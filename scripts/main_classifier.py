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

    cudnn.benchmark = True  # Ottimizzazione automatica per migliori prestazioni su GPU CUDA
    plt.ion()  # Mostrare immagini con matplotlib senza bloccare l'esecuzione

    # Definizione delle trasformazioni
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),  # Ritaglio casuale e ridimensionamento a 224x224
            transforms.RandomHorizontalFlip(),  # Flip orizzontale
            transforms.ToTensor(),  # Conversione in tensore PyTorch
            transforms.Normalize([0.485, 0.456, 0.406],  # Normalizzazione con media e deviazione standard di ImageNet
                                [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),  # Ridimensiona la minore dimensione a 256
            transforms.CenterCrop(224),  # Ritaglia al centro a 224x224
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                [0.229, 0.224, 0.225])
        ]),
    }

    data_dir = 'DataSet_1'  # Directory contenente i dati
    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])  # Crea dataset da cartelle
        for x in ['train', 'val']
    }
    dataloaders = {
        x: torch.utils.data.DataLoader(image_datasets[x], batch_size=4, shuffle=True, num_workers=4)  # Loader per iterare i dati
        for x in ['train', 'val']
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}  # Numero immagini per train e val
    class_names = image_datasets['train'].classes  # Lista delle classi di output
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  

    # Funzione per visualizzare immagine normalizzata
    def imshow(inp, title=None):
        inp = inp.numpy().transpose((1, 2, 0))  # Cambia ordine dimensioni per matplotlib 
        mean = np.array([0.485, 0.456, 0.406])  # Media usata nella normalizzazione
        std = np.array([0.229, 0.224, 0.225])  # Deviazione standard usata nella normalizzazione
        inp = std * inp + mean  # Denormalizza l'immagine
        inp = np.clip(inp, 0, 1)  # Limita i valori tra 0 e 1
        plt.imshow(inp)  # Mostra immagine
        if title:
            plt.title(title)  # Imposta titolo 
        plt.pause(0.001)  # Breve pausa per aggiornare la visualizzazione

    # Funzione per addestrare il modello
    def train_model(model, criterion, optimizer, scheduler, num_epochs=5):
        since = time.time()
        with TemporaryDirectory() as tempdir:  # Cartella temporanea per salvare il miglior modello
            best_model_params_path = os.path.join(tempdir, 'best_model.pt')
            torch.save(model.state_dict(), best_model_params_path)  # Salva stato iniziale
            best_acc = 0.0  

            for epoch in range(num_epochs):
                print(f'Epoch {epoch}/{num_epochs - 1}')
                print('-' * 10)

                for phase in ['train', 'val']:  # Due fasi: training e validazione
                    model.train() if phase == 'train' else model.eval()  # Modalità train o eval
                    running_loss = 0.0
                    running_corrects = 0

                    for inputs, labels in dataloaders[phase]:
                        inputs, labels = inputs.to(device), labels.to(device)
                        optimizer.zero_grad()  # Reset gradiente

                        with torch.set_grad_enabled(phase == 'train'):  # Gradiente solo in training
                            outputs = model(inputs)
                            _, preds = torch.max(outputs, 1)  # Predizione classe più probabile
                            loss = criterion(outputs, labels)
                            if phase == 'train':
                                loss.backward()  
                                optimizer.step()  # Aggiorna pesi

                        running_loss += loss.item() * inputs.size(0)  # Accumula loss
                        running_corrects += torch.sum(preds == labels.data)  # Conta predizioni corrette

                    if phase == 'train':
                        scheduler.step()  # Aggiorna learning rate secondo scheduler

                    epoch_loss = running_loss / dataset_sizes[phase]
                    epoch_acc = running_corrects.double() / dataset_sizes[phase]
                    print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

                    # Salva modello migliore in base all'accuratezza
                    if phase == 'val' and epoch_acc > best_acc:
                        best_acc = epoch_acc
                        torch.save(model.state_dict(), best_model_params_path)

                print()

            time_elapsed = time.time() - since
            print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
            print(f'Best val Acc: {best_acc:.4f}')
            # Carica i pesi del modello migliore
            model.load_state_dict(torch.load(best_model_params_path))
        return model

    # Funzione per configurare e addestrare il modello (feature extraction o fine tuning)
    def setup_and_train_model(base_model, num_classes, feature_extract=True, lr=0.001, momentum=0.9,
                            step_size=7, gamma=0.1, num_epochs=25):
        if feature_extract:
            # Blocca tutti i parametri per non aggiornare i pesi 
            for param in base_model.parameters():
                param.requires_grad = False

        # Fully connected: Sostituisce l'ultimo layer con uno nuovo adatto alle classi del dataset
        num_ftrs = base_model.fc.in_features
        base_model.fc = nn.Linear(num_ftrs, num_classes)
        model = base_model.to(device)

        criterion = nn.CrossEntropyLoss()  # classificazione multi-classe
        # Se feature_extract=True aggiorna solo i parametri dell'ultimo layer, altrimenti tutto il modello
        params_to_update = model.fc.parameters() if feature_extract else model.parameters()
        optimizer = optim.SGD(params_to_update, lr=lr, momentum=momentum)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)  # Riduce lr periodicamente

        return train_model(model, criterion, optimizer, scheduler, num_epochs)

    # Funzione per visualizzare la predizione di un'immagine
    def visualize_model_predictions(model, img_path):
        model.eval()
        img = Image.open(img_path).convert('RGB')  # Apri immagine
        img_tensor = data_transforms['val'](img).unsqueeze(0).to(device)  # Trasforma immagine e aggiungi batch dimension
        with torch.no_grad():
            output = model(img_tensor)
            _, pred = torch.max(output, 1)  # Predizione
        plt.figure()
        imshow(img_tensor.cpu().data[0], title=f'Predicted: {class_names[pred[0]]}')  # Mostra immagine con etichetta
        plt.show()

    # Funzione per fare predizione su un singolo frame 
    def predict_from_frame(frame, model):
        model.eval()
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))  # Converti frame BGR OpenCV in RGB PIL
        img_tensor = data_transforms['val'](img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(img_tensor)
            _, pred = torch.max(output, 1)
        return class_names[pred[0]]  # Ritorna la classe predetta

    # print generali

    print("\nAddestramento modello fine-tuning completo...")
    # Addestramento modello con fine-tuning completo 
    model_ft = setup_and_train_model(models.resnet18(weights='IMAGENET1K_V1'), len(class_names), feature_extract=False)

    print("\nAddestramento modello come feature extractor...")
    # Addestramento modello solo con ultimo layer (feature extractor)
    model_conv = setup_and_train_model(models.resnet18(weights='IMAGENET1K_V1'), len(class_names), feature_extract=True)

    # Predizione su immagine singola per testare modello feature extractor
    img_path = r'C:\Users\manni\pytorch_project\DataSet_1\train\classe_2\B_00_002.jpg'
    print("\nPredizione immagine singola:")
    visualize_model_predictions(model_conv, img_path)

    # Inferenza in tempo reale da webcam
    print("\nAvvio webcam. Premi 'q' per uscire.")
    cap = cv2.VideoCapture(0)  # Apertura webcam
    color = (0, 255, 0)  # Colore verde per il testo

    if not cap.isOpened():
        print("Errore: impossibile aprire la webcam")
        exit()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Errore nel catturare il frame")
            break

        label = predict_from_frame(frame, model_conv)  # Predizione sul frame corrente
        # Scrive la classe predetta sul frame in alto a sinistra
        cv2.putText(frame, label.upper(), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.imshow('Webcam Defect Detection', frame)  # Mostra il frame con label

        if cv2.waitKey(1) & 0xFF == ord('q'):  # Esci premendo 'q'
            break

    cap.release()
    cv2.destroyAllWindows()
    plt.ioff()  # Disabilita modalità interattiva matplotlib
    plt.show()
