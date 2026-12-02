# Digital 3D Heart Modelling

An AI-assisted cardiac imaging project that explores automated heart segmentation, 3D reconstruction, cardiac feature extraction, and experimental abnormality screening from MRI volumes.

**Live application:** [https://digital-3-d-heart-modelling.vercel.app](https://digital-3-d-heart-modelling.vercel.app)
**Backend API:** [https://digital-3d-heart-modelling.onrender.com](https://digital-3d-heart-modelling.onrender.com)
**GitHub repository:** [https://github.com/Hithashree03-hs/Digital-3D-Heart-Modelling](https://github.com/Hithashree03-hs/Digital-3D-Heart-Modelling)

## Project Overview

Digital 3D Heart Modelling combines medical image processing, deep learning, and interactive 3D visualization to create patient-specific cardiac models from compatible MRI volumes.

The project includes a Python-based analysis backend and a React-based web interface for exploring reconstructed cardiac structures.

## Features

- **MRI preprocessing:** Loads and prepares compatible NIfTI cardiac MRI volumes.
- **Heart segmentation:** Uses a trained U-Net model to segment cardiac structures.
- **3D reconstruction:** Applies surface reconstruction techniques to generate 3D cardiac models.
- **Feature extraction:** Calculates geometric and volumetric measurements of cardiac structures.
- **Morphological analysis:** Compares extracted measurements with a reference cohort.
- **Experimental septal defect screening:** Includes machine-learning models for ASD and VSD screening.
- **3D visualization:** Provides an interactive browser-based heart visualization.
- **Model export:** Supports 3D model outputs such as STL and PLY, along with JSON analysis results.

## Technology Stack

**Backend and image processing**

- Python
- FastAPI
- PyTorch
- NumPy
- NiBabel
- scikit-image
- scikit-learn
- Trimesh

**Frontend and visualization**

- React
- JavaScript
- Three.js
- Vite

## Screenshots

### 3D Heart Visualization

![3D Heart Model](../screenshots/heart-model.png)

### Cardiac Feature Analysis

![Feature Analysis 1](../screenshots/feature-analysis-1.png)

![Feature Analysis 2](../screenshots/feature-analysis-2.png)

![Feature Analysis 3](../screenshots/feature-analysis-3.png)

### Septal Defect Screening

![Septal Defect Screening](../screenshots/septal-defect-screening.png)

## Repository Structure

```text
Digital-3D-Heart-Modelling/
├── abnormality_analysis/
├── backend/
│   ├── model/
│   ├── reference/
│   ├── services/
│   ├── app.py
│   ├── pipeline.py
│   └── requirements.txt
├── feature_extraction/
├── preprocessing/
├── reconstruction/
├── segmentation/
├── visualization/
├── website/
│   ├── public/
│   └── src/
├── screenshots/
├── .gitattributes
├── .gitignore
└── README.md
```

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/Hithashree03-hs/Digital-3D-Heart-Modelling.git
cd Digital-3D-Heart-Modelling
```

### 2. Set up the Python backend

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install backend dependencies:

```bash
python -m pip install -r backend/requirements.txt
```

Start the backend:

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

The API will be available at `http://127.0.0.1:8000`.

### 3. Set up the frontend

Open another terminal:

```bash
cd website
npm install
npm run dev
```

Build the frontend for production:

```bash
npm run build
```

## Dataset

The medical imaging dataset is not included in this repository because of its size.

To run the complete MRI analysis pipeline, obtain the compatible HVSMR dataset separately and place the required MRI volumes in the expected dataset directory:

```text
dataset/
└── HVSMR/
    └── cropped/
        └── cropped/
```

The application requires compatible 3D NIfTI volumes (`.nii` or `.nii.gz`).

## Model Weights

The trained U-Net checkpoint is managed using Git Large File Storage (Git LFS). Install Git LFS and pull the model files after cloning:

```bash
git lfs install
git lfs pull
```

## Important Note

This project is intended for educational and research purposes. Its experimental screening outputs are not clinically validated and must not be used as a substitute for professional medical diagnosis or treatment.

## Author

**Hithashree H S**

- [GitHub](https://github.com/Hithashree03-hs)
- [LinkedIn](https://linkedin.com/in/hithashree-hs)
