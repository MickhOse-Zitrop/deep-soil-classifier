# train_model.py
import os
import argparse
import copy
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
from utils import get_transforms

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', type=str, default='soil_dataset', help='root folder with train/ and val/')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--save_path', type=str, default='models/soil_model.pth')
    p.add_argument('--freeze', action='store_true', help='freeze backbone parameters initially')
    p.add_argument('--workers', type=int, default=4)
    return p.parse_args()

def build_model(num_classes, freeze_backbone=False, device='cpu'):
    model = models.resnet18(pretrained=True)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    in_feats = model.fc.in_features
    model.fc = nn.Linear(in_feats, num_classes)
    return model.to(device)

def train(args):
    train_dir = os.path.join(args.data_dir, 'train')
    val_dir = os.path.join(args.data_dir, 'val')

    train_ds = datasets.ImageFolder(train_dir, transform=get_transforms(train=True))
    val_ds = datasets.ImageFolder(val_dir, transform=get_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    class_names = train_ds.classes
    num_classes = len(class_names)
    print('Classes:', class_names)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(num_classes, freeze_backbone=args.freeze, device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc = 0.0
    best_wts = copy.deepcopy(model.state_dict())

    os.makedirs(os.path.dirname(args.save_path) or '.', exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        print(f'\nEpoch {epoch}/{args.epochs}')
        # train
        model.train()
        running_loss = 0.0
        preds = []
        trues = []
        for inputs, labels in tqdm(train_loader, desc='Train'):
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, p = torch.max(outputs, 1)
            preds.extend(p.detach().cpu().numpy())
            trues.extend(labels.detach().cpu().numpy())

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = accuracy_score(trues, preds)
        print(f'Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

        # validation
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_trues = []
        with torch.no_grad():
            for inputs, labels in tqdm(val_loader, desc='Val'):
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, p = torch.max(outputs, 1)
                val_preds.extend(p.detach().cpu().numpy())
                val_trues.extend(labels.detach().cpu().numpy())

        val_epoch_loss = val_loss / len(val_loader.dataset)
        val_epoch_acc = accuracy_score(val_trues, val_preds)
        print(f'Val Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f}')

        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            best_wts = copy.deepcopy(model.state_dict())
            torch.save({'model_state_dict': best_wts, 'class_names': class_names}, args.save_path)
            print('Saved best model to', args.save_path)

        scheduler.step()

    print('\nTraining complete. Best val Acc: {:.4f}'.format(best_acc))

if __name__ == '__main__':
    args = parse_args()
    train(args)
