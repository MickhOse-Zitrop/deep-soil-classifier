# soil_app.py
import streamlit as st
from PIL import Image
import torch
from torchvision import models
from utils import get_transforms
import io

st.set_page_config(page_title='Soil Classifier', layout='centered')

@st.cache_resource
def load_model(path='models/soil_model.pth'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(path, map_location='cpu')
    class_names = checkpoint['class_names']
    num_classes = len(class_names)
    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model, class_names, device

st.title('Классификатор типов почв')
st.write('Загрузите фото почвы — модель предскажет её тип.')

col1, col2 = st.columns([1, 2])
with col1:
    uploaded = st.file_uploader('Загрузите фото (jpg/png)', type=['jpg', 'jpeg', 'png'])
    topk = st.number_input('Top K', min_value=1, max_value=10, value=3)
with col2:
    st.write('Модель: ResNet18 (transfer learning)')
    st.write('Аугментация выполняется в фазе обучения')

# Load model
try:
    model, class_names, device = load_model()
except Exception as e:
    st.error('Не удалось загрузить модель. Убедитесь, что models/soil_model.pth существует.')
    st.stop()

if uploaded is not None:
    image = Image.open(io.BytesIO(uploaded.read())).convert('RGB')
    st.image(image, caption='Загруженное изображение', use_container_width=True)

    if st.button('Классифицировать'):
        transform = get_transforms(train=False)
        x = transform(image).unsqueeze(0).to(device)
        with st.spinner('Предсказание...'):
            with torch.no_grad():
                out = model(x)
                probs = torch.nn.functional.softmax(out, dim=1).cpu().numpy()[0]
                idxs = probs.argsort()[::-1]

        st.success(f'Предсказанный класс: **{class_names[idxs[0]]}** ({probs[idxs[0]]:.3f})')
        st.write('Top probabilities:')
        for i in range(min(topk, len(class_names))):
            st.write(f'- {class_names[idxs[i]]}: {probs[idxs[i]]:.3f}')
