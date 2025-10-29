from flask import Flask, render_template, request
import os
from PIL import Image
import torch
from torchvision import models, transforms
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Folder to save uploaded images
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load pretrained ResNet model once globally
model = models.resnet50(pretrained=True)
model.eval()

# Image transform (ResNet expects this format)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


def calculate_similarity(img1_path, img2_path):
    """Compute cosine similarity between image embeddings."""
    def get_embedding(image_path):
        img = Image.open(image_path).convert('RGB')
        img_t = transform(img).unsqueeze(0)
        with torch.no_grad():
            features = model(img_t)
        return features.flatten().numpy()

    feat1 = get_embedding(img1_path)
    feat2 = get_embedding(img2_path)
    similarity = cosine_similarity([feat1], [feat2])[0][0]
    return round(similarity * 100, 2)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/compare', methods=['POST'])
def compare():
    if 'image1' not in request.files or 'image2' not in request.files:
        return "Please upload both images."

    img1 = request.files['image1']
    img2 = request.files['image2']

    if img1.filename == '' or img2.filename == '':
        return "Please select both images before uploading."

    path1 = os.path.join(app.config['UPLOAD_FOLDER'], img1.filename)
    path2 = os.path.join(app.config['UPLOAD_FOLDER'], img2.filename)
    img1.save(path1)
    img2.save(path2)

    similarity = calculate_similarity(path1, path2)

    # Display different messages based on similarity
    if similarity > 90:
        message = "These images are almost identical."
    elif similarity > 60:
        message = "These images look somewhat similar."
    else:
        message = "These images are quite different."
    image1_url = 'uploads/' + img1.filename
    image2_url = 'uploads/' + img2.filename

    return render_template(
        'result.html',
        image1=image1_url,
        image2=image2_url,
        similarity=similarity,
        message=message
    )




if __name__ == '__main__':
    app.run(debug=True)
