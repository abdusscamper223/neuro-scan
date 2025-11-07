
from flask import Flask, render_template, request, redirect, url_for, send_file
import os
import cv2
import numpy as np
import datetime
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import tensorflow as tf

MODEL_PATH = "brain_tumor_classifier_resnet_10_epochs.h5"
CENTROID_FILE = "centroids.npy"
IMAGE_SIZE = (224, 224)

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
REPORT_FOLDER = "static/reports"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model = load_model(MODEL_PATH)
CLASS_NAMES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
TUMOR_INFO = {
    "Glioma": """
        <b>Overview:</b> Gliomas are tumors that originate from the glial cells of the brain — the supportive tissue that surrounds neurons. 
        They can range from slow-growing (benign) to highly aggressive (malignant).<br><br>
        
        <b>Common Symptoms:</b><br>
        • Persistent headaches, often worse in the morning<br>
        • Seizures or convulsions<br>
        • Nausea or vomiting<br>
        • Weakness or numbness in limbs<br>
        • Difficulty with speech, memory, or coordination<br><br>
        
        <b>Radiological Characteristics:</b><br>
        • Irregular or infiltrative mass with indistinct borders<br>
        • Mixed signal intensities on MRI (T1 hypointense, T2 hyperintense)<br>
        • Edema (swelling) surrounding the lesion<br><br>
        
        <b>Clinical Note:</b> High-grade gliomas (like glioblastoma) tend to grow quickly, while low-grade gliomas progress slowly.
    """,

    "Meningioma": """
        <b>Overview:</b> Meningiomas arise from the meninges — the protective layers covering the brain and spinal cord. 
        Most are benign and slow-growing, though they can cause problems by pressing on brain structures.<br><br>
        
        <b>Common Symptoms:</b><br>
        • Headaches and vision changes<br>
        • Seizures<br>
        • Weakness or numbness in arms or legs<br>
        • Difficulty with balance or speech<br><br>
        
        <b>Radiological Characteristics:</b><br>
        • Well-defined, extra-axial (outside brain tissue) lesion<br>
        • “Dural tail” sign on contrast MRI<br>
        • Often located near the skull base or convexity<br><br>
        
        <b>Clinical Note:</b> Most meningiomas are surgically resectable with excellent prognosis. Some may recur if incompletely removed.
    """,

    "Pituitary": """
        <b>Overview:</b> Pituitary tumors form in the pituitary gland — the “master gland” at the base of the brain that controls hormone secretion. 
        Most are benign adenomas.<br><br>
        
        <b>Common Symptoms:</b><br>
        • Vision problems (especially loss of peripheral vision)<br>
        • Hormonal imbalance: fatigue, weight gain, or menstrual irregularities<br>
        • Headache behind the eyes<br>
        • Possible growth or lactation changes (depending on hormone affected)<br><br>
        
        <b>Radiological Characteristics:</b><br>
        • Midline mass in the sella turcica region<br>
        • Well-circumscribed and may show contrast enhancement<br><br>
        
        <b>Clinical Note:</b> Pituitary adenomas are often treated medically if hormone-secreting, or surgically if compressive.
    """,

    "No Tumor": """
        <b>Overview:</b> The MRI scan does not show any abnormal masses or tumor-like structures.<br><br>
        
        <b>Observation:</b><br>
        • Normal brain morphology and symmetry<br>
        • No abnormal contrast enhancement<br>
        • Ventricles and sulci appear within normal limits<br><br>
        
        <b>Advice:</b> While the scan appears normal, clinical symptoms should still be discussed with a physician if persistent (e.g., headaches or dizziness).
    """
}


feature_layer = None
for layer in model.layers[::-1]:
    if isinstance(layer, GlobalAveragePooling2D) or 'global_average_pool' in layer.name:
        feature_layer = layer.name
        break

feature_extractor = Model(inputs=model.input, outputs=model.get_layer(feature_layer).output)

centroids = np.load(CENTROID_FILE) if os.path.exists(CENTROID_FILE) else None


def validate_mri(file_path):
    try:
        img = cv2.imread(file_path)
        if img is None:
            return False, "Invalid image file.", {}

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

        color_std = np.std(img, axis=2).mean()

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edge_strength = np.mean(np.sqrt(sobelx**2 + sobely**2))

        hist = cv2.calcHist([gray.astype(np.uint8)], [0], None, [256], [0, 256])
        hist = hist.ravel() / hist.sum()
        entropy = -np.sum(hist * np.log2(hist + 1e-9))

        contrast = float(np.std(gray))

        details = {
            "color_std": round(color_std, 2),
            "edge_strength": round(edge_strength, 2),
            "entropy": round(entropy, 2),
            "contrast": round(contrast, 2),
        }

        
        COLOR_STD_THRESHOLD = 8.0     
        EDGE_THRESHOLD = 10.0      
        ENTROPY_RANGE = (3.0, 9.0) 
        CONTRAST_RANGE = (5, 120)  
        if (
            color_std > COLOR_STD_THRESHOLD
            or edge_strength < EDGE_THRESHOLD
            or not (ENTROPY_RANGE[0] < entropy < ENTROPY_RANGE[1])
            or not (CONTRAST_RANGE[0] < contrast < CONTRAST_RANGE[1])
        ):
            return False, "Please insert only MRI images.", details

        
        return True, f"Validated: MRI confirmed (Color={details['color_std']}, Edge={details['edge_strength']})", details

    except Exception as e:
        return False, f"Error validating image: {str(e)}", {}

def predict_tumor(file_path):
    img = image.load_img(file_path, target_size=IMAGE_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)
    pred_class = CLASS_NAMES[np.argmax(preds)]
    confidence = float(np.max(preds) * 100)
    return pred_class, confidence

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return redirect(url_for('home'))

    file = request.files['image']
    if file.filename == '':
        return redirect(url_for('home'))

    # Save file
    safe_name = f"{int(datetime.datetime.now().timestamp())}_{file.filename}"
    file_path = os.path.join(UPLOAD_FOLDER, safe_name)
    file.save(file_path)

    # Step 1: Validate MRI
    is_valid, message, details = validate_mri(file_path)
    if not is_valid:
        return render_template(
            "result.html",
            prediction="MRI image not detected",
            confidence=0,
            info=message,
            image_url=safe_name,
            image_name=safe_name,
            details=details
        )

    # Step 2: Predict Tumor
    prediction, confidence = predict_tumor(file_path)
    info_text = f"{message} (Color={details.get('color_std',0):.2f}, Edge={details.get('edge_strength',0):.2f})"
    info_text += f"<br><br><b>Details:</b> {TUMOR_INFO.get(prediction, '')}"

    return render_template(
        "result.html",
        prediction=prediction,
        confidence=round(confidence, 2),
        info=info_text,
        image_url=safe_name,
        image_name=safe_name,
        details=details
    )


@app.route("/generate_report", methods=["POST"])
def generate_report():
    from datetime import datetime, date
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib import colors
    from reportlab.lib.units import inch

    # Collect form data from the modal
    patient_name = request.form.get("patient_name")
    dob = request.form.get("dob")
    image_name = request.form.get("image_name")
    prediction = request.form.get("prediction")
    confidence = request.form.get("confidence")

    # Calculate age
    birth_date = datetime.strptime(dob, "%Y-%m-%d").date()
    today = date.today()
    age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))

    # File path for the generated PDF
    pdf_path = f"{REPORT_FOLDER}/{patient_name.replace(' ', '_')}_report.pdf"

    # Create PDF canvas
    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4

    # === Header ===
    c.setFont("Helvetica-Bold", 20)
    c.setFillColor(colors.purple)
    c.drawString(50, height - 70, "🧠 NeuroScan-AI: Brain Tumor MRI Report")

    # === Patient Info Section ===
    c.setFont("Helvetica", 12)
    c.setFillColor(colors.black)
    c.drawString(50, height - 120, f"Patient Name: {patient_name}")
    c.drawString(50, height - 140, f"Age: {age} years")
    c.drawString(50, height - 160, f"Date: {datetime.now().strftime('%d-%m-%Y %H:%M')}")

    # === Diagnosis Section ===
    c.setFont("Helvetica-Bold", 13)
    c.setFillColor(colors.darkblue)
    c.drawString(50, height - 200, f"Prediction: {prediction}")
    c.drawString(50, height - 220, f"Confidence: {confidence}%")

    # === Divider Line ===
    c.setStrokeColor(colors.gray)
    c.line(50, height - 240, width - 50, height - 240)

    # === Tumor Info Description ===
    tumor_details = TUMOR_INFO.get(prediction, "No additional information available.")
    text_obj = c.beginText(50, height - 270)
    text_obj.setFont("Helvetica", 11)
    text_obj.setFillColor(colors.black)
    for line in tumor_details.replace("<br>", "\n").replace("<b>", "").replace("</b>", "").splitlines():
        text_obj.textLine(line.strip())
    c.drawText(text_obj)

    # === Footer ===
    c.setFont("Helvetica-Oblique", 10)
    c.setFillColor(colors.darkgray)
    c.drawString(50, 60, "Note: This is an assistive report generated by NeuroScan-AI and not a medical diagnosis.")
    c.drawString(50, 45, "Always consult a certified radiologist or physician for accurate evaluation.")

    c.showPage()
    c.save()

    return send_file(pdf_path, as_attachment=True)



if __name__ == "__main__":
    app.run(debug=True)
