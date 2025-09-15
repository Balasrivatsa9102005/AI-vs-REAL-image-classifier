import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

@st.cache_resource
def load_model():
    model = models.resnet50(pretrained=False)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 2)
    )
    model.load_state_dict(torch.load(
    r"C:\Users\balas\IMG Classifier AI VS REAL\ai_vs_real_classifier.pth", 
    map_location="cpu"
))

    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

st.title("🤖 AI vs Real Image Classifier")
st.write("Upload an image and I'll tell you if it's **AI-generated** or **Real**.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)


    
    img_tensor = transform(image).unsqueeze(0)

    
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = probs.argmax(dim=1).item()

    labels = ["AI-Generated", "Real"]
    prediction = labels[pred_class]
    confidence = probs[0][pred_class].item() * 100

    st.subheader(f"🔮 Prediction: **{prediction}**")
