import gradio as gr
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DeepFakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(7),
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = DeepFakeModel().to(device)
model.load_state_dict(torch.load("DeepFakeCNN.pth", map_location=device))
model.eval()

def dummy_load_and_predict(img_path):
    img = Image.open(img_path)
    img_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    img = img_transforms(img)
    img = img.unsqueeze(0)
    img = img.to(device)
    prediction = model(img)
    prediction = torch.sigmoid(prediction)
    prediction = prediction.item()
    if prediction < 0.5:
        return "DEEPFAKE ", str(round((1-prediction)*100, 2)) + '%'
    else:
        return "REAL", str(round((prediction)*100, 2)) + '%'


def process_image_and_predict(img_path):
    if img_path is None:
        return "No Image Uploaded", "Please upload a image or select the sample."
    
    prediction, details = dummy_load_and_predict(img_path)
    return prediction, details

with gr.Blocks(theme=gr.themes.Soft(), title="Deepfake Detection Demo") as demo:
    gr.Markdown("# 🔍 Deepfake Video Detection Platform")
    gr.Markdown(
        "Upload a video or select the sample to run our neural network "
        "and determine its authenticity."
    )
    
    with gr.Row():
        with gr.Column(scale=2): # Left Side: Input & Samples
            image_input = gr.Image(label="Upload Image", type="filepath")
            run_btn = gr.Button("Analyze Image", variant="primary")

        with gr.Column(scale=1): # Right Side: Results
            gr.Markdown("### 📊 Detection Results")
            label_output = gr.Label(label="Classification", show_label=False)
            text_output = gr.Textbox(label="Analysis Details", lines=3, show_label=False)

    # Link the button click to the processing function
    run_btn.click(
        fn=process_image_and_predict, 
        inputs=image_input, 
        outputs=[label_output, text_output]
    )

if __name__ == "__main__":
    demo.launch()