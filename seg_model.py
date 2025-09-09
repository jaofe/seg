import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
import random



# Dataset 
class PetDataset(torch.utils.data.Dataset):
    def __init__(self, root, split="trainval", transform=None, target_transform=None):
        self.dataset = OxfordIIITPet(root=root, split=split, target_types="segmentation", download=True)
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, mask = self.dataset[idx]

        if self.transform:
            img = self.transform(img)
        
        if self.target_transform:
            mask = self.target_transform(mask)

        mask = mask - 1
        mask[mask < 0] = 0 

        return img, mask

img_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

mask_transform = transforms.Compose([
    transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.NEAREST),
    transforms.PILToTensor(),
    transforms.Lambda(lambda x: x.squeeze().long()) 
])

# U-Net
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class UNet(nn.Module):
    def __init__(self, num_classes):
        super(UNet, self).__init__()
        self.enc1 = DoubleConv(3, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)

        self.pool = nn.MaxPool2d(2)

        self.dec2 = DoubleConv(256 + 128, 128)
        self.dec1 = DoubleConv(128 + 64, 64)

        self.final = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        d2 = nn.functional.interpolate(e3, scale_factor=2, mode="bilinear", align_corners=True)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = nn.functional.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=True)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        out = self.final(d1)
        return out

# Treinamento
def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    dataset = PetDataset(root="./data", transform=img_transform, target_transform=mask_transform)

    indices = list(range(len(dataset)))
    random.shuffle(indices)
    small_subset = Subset(dataset, indices[:2000])

    dataloader = DataLoader(small_subset, batch_size=8, shuffle=True)

    num_classes = 3
    model = UNet(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(5):
        model.train()
        running_loss = 0.0
        for imgs, masks in dataloader:
            imgs, masks = imgs.to(device), masks.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/5], Loss: {running_loss/len(dataloader):.4f}")

    torch.save(model.state_dict(), "unet_seg.pth")
    print("Modelo salvo em 'unet_seg.pth'")

    model.eval()
    example_input = torch.randn(1, 3, 128, 128).to(device)
    traced_script_module = torch.jit.trace(model, example_input)
    traced_script_module.save("unet_seg.pt")
    print("Modelo TorchScript salvo em 'unet_seg.pt' (para Android)")

if __name__ == "__main__":
    train()
