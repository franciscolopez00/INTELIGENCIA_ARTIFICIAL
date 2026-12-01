import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# configuracion basica de entrenamiento
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 128
epochs = 6
learning_rate = 1e-3

# descargar dataset kmnist (caracteres japoneses 28x28)
transform = transforms.Compose([
    transforms.ToTensor()
])

train_dataset = datasets.KMNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

# arquitectura del autoencoder convolucional
class ConvAutoencoder(nn.Module):
    def __init__(self):
        super(ConvAutoencoder, self).__init__()
        
        # encoder comprime la imagen de 28x28 hasta un vector de 32
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 32, kernel_size=7)
        )
        
        # decoder reconstruye la imagen desde el vector de 32
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=7),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(16, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

model = ConvAutoencoder().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# entrenar modelo
print("Entrenando autoencoder...")
for epoch in range(epochs):
    running_loss = 0.0
    for data in train_loader:
        img, _ = data
        img = img.to(device)
        
        output = model(img)
        loss = criterion(output, img)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * img.size(0)
        
    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"Epoca [{epoch+1}/{epochs}] - Error (MSE): {epoch_loss:.4f}")

# guardar pesos del modelo entrenado
torch.save(model.state_dict(), "autoencoder_kmnist.pth")
print("Modelo guardado como autoencoder_kmnist.pth")

# probar con 5 imagenes nuevas y graficar resultados
test_dataset = datasets.KMNIST(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(dataset=test_dataset, batch_size=5, shuffle=True)

model.eval()
with torch.no_grad():
    images, labels = next(iter(test_loader))
    images = images.to(device)
    latent_space = model.encoder(images)
    latent_vector = latent_space.view(latent_space.size(0), -1)
    reconstructed = model(images)

images = images.cpu().numpy()
latent_vector = latent_vector.cpu().numpy()
reconstructed = reconstructed.cpu().numpy()

fig, axes = plt.subplots(3, 5, figsize=(14, 7))

for i in range(5):
    # fila 1 imagen original
    axes[0, i].imshow(images[i, 0], cmap='gray')
    axes[0, i].axis('off')
    axes[0, i].set_title(f'Original (Clase {labels[i].item()})', fontsize=10)

    # fila 2 espacio latente comprimido
    axes[1, i].bar(range(32), latent_vector[i], color='steelblue')
    axes[1, i].set_xlim(0, 32)
    axes[1, i].set_title('Vector Latente (32D)', fontsize=10)
    axes[1, i].tick_params(axis='both', which='both', bottom=False, top=False, labelbottom=False)

    # fila 3 imagen reconstruida
    axes[2, i].imshow(reconstructed[i, 0], cmap='gray')
    axes[2, i].axis('off')
    axes[2, i].set_title('Reconstruida', fontsize=10)

plt.tight_layout()
plt.savefig("reconstrucciones_kmnist.png", dpi=150)
print("Grafica guardada como reconstrucciones_kmnist.png")
plt.show()