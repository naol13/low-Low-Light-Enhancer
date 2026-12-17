# Low-Light Image Enhancer

A local web app that enhances low-light photos with two MIRNet checkpoints and lets you compare the results.

## Features

- Upload an image by browsing or dragging and dropping it.
- Compare original MIRNet and fine-tuned MIRNet output.
- View image dimensions, format, file size, output sizes, and inference times.
- Download either enhanced result.

## Screenshots

### Fine-tuned MIRNet output

![Fine-tuned MIRNet enhancement and image processing details](screenshots/finetuned-result.png)

### Original MIRNet output

![Original MIRNet enhancement and image processing details](screenshots/original-result.png)

### Side-by-side model comparison

![Side-by-side comparison of original and fine-tuned MIRNet](screenshots/side-by-side.png)

## Requirements

- Python 3.11
- Git LFS (to download the model files from this repository)

## Run locally

Install the Python dependencies and start the app:

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 app.py
```

Open [http://127.0.0.1:4173](http://127.0.0.1:4173) in your browser.

The app loads these model files from the project directory:

- `normalized_mirnet_original.h5`
- `normalized_mirnet_finetuned.h5`

The model files are stored using Git LFS. Install Git LFS and clone the repository to retrieve them. CPU inference can take some time, especially for large images.
