# 🧠 NeuroScan-AI
**AI-Powered Brain Tumor Classification System**

NeuroScan-AI is a Flask-based web application that uses a pre-trained **ResNet50 CNN model** to classify brain MRI scans into:
- Glioma  
- Meningioma  
- Pituitary Tumor  
- No Tumor  

Features of this model 
- it is light weight highly efficient model 
- Runs without any Grapic card 
- based on the computational Cost of CPU only 

Future Enhancements
- Grad-CAM visualization for tumor localization
- User authentication & scan history tracking
- DICOM image support
- Analytical dashboard for clinical insights

The system also includes:
- 🧾 PDF report generation  
- 🩻 MRI validation (rejects non-MRI images)  
- 🌈 Grad-CAM ready architecture for visual explanations  
- 👤 User-friendly interface built with HTML + CSS (glassmorphism style)

---

## 🚀 How to Run
```bash
# Clone this repo
git clone https://github.com/<abdusscamper223>/NeuroScan-AI.git
cd NeuroScan-AI

# Install dependencies
pip install -r requirements.txt

# Run the Flask app
python app.py
# neuroscan
