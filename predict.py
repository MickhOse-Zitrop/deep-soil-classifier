# predict.py
import argparse
import torch
from torchvision import models
from utils import get_transforms, pil_loader

def load_checkpoint(path, device=None):
    device = device or (torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    checkpoint = torch.load(path, map_location=device)
    class_names = checkpoint['class_names']
    num_classes = len(class_names)
    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model, class_names, device

def predict(image_path, model, class_names, device, topk=3):
    transform = get_transforms(train=False)
    img = pil_loader(image_path)
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        probs = torch.nn.functional.softmax(out, dim=1).cpu().numpy()[0]
    idxs = probs.argsort()[::-1][:topk]
    return [(class_names[i], float(probs[i])) for i in idxs]

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('image', type=str)
    p.add_argument('--model', type=str, default='models/soil_model.pth')
    p.add_argument('--topk', type=int, default=3)
    args = p.parse_args()

    model, class_names, device = load_checkpoint(args.model)
    preds = predict(args.image, model, class_names, device, topk=args.topk)
    print('Predictions:')
    for name, prob in preds:
        print(f'- {name}: {prob:.4f}')
