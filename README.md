# April Face Recognition

A notebook-first computer vision project that recognises a fixed set of registered people using transfer learning with FaceNet's `InceptionResnetV1` backbone, then uses cosine similarity to reject faces that do not match the registered gallery.

**Project status:** Learning / experimentation prototype. This repository contains the research notebook; it is not a deployed web app, webcam application, or production identity-verification system.

## What the project does

The notebook implements two related experiments:

1. **Closed-set classification:** a pretrained face-embedding model is used as a feature extractor, and a linear classification head is trained to predict one of the identities present in the training folders.
2. **Open-set recognition:** the fine-tuned model creates one reference prototype per registered identity. A query face is matched to the closest prototype using cosine similarity. If the best similarity is below the configured threshold (`0.60` in the recorded experiment), the face is treated as **Unknown**.

## Model and pipeline

- **Backbone:** `InceptionResnetV1` from `facenet-pytorch`, initialised with VGGFace2 pretrained weights.
- **Input:** already-cropped face images, prepared as 160 × 160 RGB images.
- **Preprocessing:** preserve aspect ratio, pad with black pixels, convert to tensors, then normalise using mean `127.5 / 255` and standard deviation `128 / 255` per channel.
- **Embedding:** 512-dimensional feature vector.
- **Training:** first freeze the pretrained backbone and train a linear classifier; then fine-tune the backbone's final projection layer (`last_linear`) together with the classifier.
- **Reference gallery:** average and L2-normalise the training embeddings for each registered identity.
- **Decision rule:** choose the identity with the highest cosine similarity when its score is at least `0.60`; otherwise return **Unknown**.

```mermaid
flowchart TD
    A[Prepared face image] --> B[160 x 160 RGB preprocessing]
    B --> C[InceptionResnetV1 backbone]
    C --> D[512-dimensional embedding]
    D --> E[Cosine similarity against reference prototypes]
    E --> F{Best similarity >= 0.60?}
    F -->|Yes| G[Registered identity]
    F -->|No| H[Unknown]
```

## Recorded experiment results

The values below are taken from the uploaded notebook's saved execution outputs. They describe that particular run and dataset only.

| Experiment | Evaluation set | Notebook result |
|---|---:|---:|
| Frozen-backbone classifier | 154 known test images | 154 / 154 correct (100.00%); loss 0.1530 |
| Fine-tuned classifier | 154 known test images | 154 / 154 correct (100.00%); loss 0.0419 |
| Threshold-based known-face acceptance | 154 known test images | 153 correctly accepted; 1 rejected as Unknown; 0 accepted with the wrong identity |
| Unknown-face rejection | 500 LFW unknown test images | 500 / 500 rejected; observed false-acceptance rate 0.00% |

For the unknown-person evaluation, the notebook downloads the Labeled Faces in the Wild (LFW) dataset through scikit-learn, selects 200 identities, and keeps the validation and test identity groups separate. Five images per identity are used, giving 500 unknown validation images and 500 unknown test images.

**Important interpretation:** these are small experimental results, not evidence of 100% real-world accuracy. The registered-person dataset is private and limited in scope; performance can change with lighting, pose, camera quality, demographic variation, image quality, and different datasets. A zero false-accept count on 500 images does not prove that the system will never accept an unknown person.

## Training performance

The following learning curves show the training and validation loss and accuracy over 50 epochs.

![Training and validation loss and accuracy curves](reports/learning_curves.png)

**Interpretation:** Both training and validation loss decrease over the epochs, while both accuracy curves rise and approach 100%. The close alignment of the curves is encouraging for this run, but the final performance should still be judged using a separate test set and broader evaluation.

## Repository structure

```text
april-face-recognition/
├── README.md
├── GITHUB_SETUP.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── April_Face_Recognition.ipynb
├── data/
│   └── README.md
├── models/
│   └── README.md
└── reports/
    └── README.md
```

The notebook is kept in `notebooks/` because the current implementation is a Google Colab/Jupyter workflow. The `data/`, `models/`, and `reports/` folders contain instructions only; private images, generated model files, and run outputs are intentionally not included.

## Run the notebook

### Recommended environment

The original notebook was run in Google Colab with a Tesla T4 GPU. The saved notebook output recorded Python 3.13.15, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, and `facenet-pytorch` 2.5.3. These are the versions recorded by that run, not a promise that every local environment will use the same versions.

A GPU is recommended. CPU execution may be much slower.

### 1. Install dependencies

For a local environment, install a compatible PyTorch / torchvision pair for your operating system and CUDA setup using the official PyTorch selector:

https://pytorch.org/get-started/locally/

Then install the remaining packages:

```bash
pip install -r requirements.txt
```

The notebook itself also contains a cell that installs `facenet-pytorch==2.5.3`.

### 2. Prepare the registered-person dataset

The notebook expects a ZIP file at this Google Drive path:

```text
MyDrive/
└── April_Face_Recognition/
    └── april_faces_colab.zip
```

Inside the ZIP, the notebook expects this folder layout:

```text
prepared_padded/
├── train/
│   ├── person_01/
│   └── person_02/
├── val/
│   ├── person_01/
│   └── person_02/
└── test/
    ├── person_01/
    └── person_02/
```

Use the same identity-folder names in `train`, `val`, and `test`. The notebook reads those folder names as class labels. The registered-person images should already be cropped/padded to 160 × 160 pixels and saved as image files. See [`data/README.md`](data/README.md).

The dataset is **not** included in this GitHub repository.

### 3. Run in Google Colab

1. Open `notebooks/April_Face_Recognition.ipynb` in Google Colab.
2. Select a GPU runtime if one is available.
3. Upload `april_faces_colab.zip` to the Drive path shown above.
4. Run the notebook cells in order.
5. The notebook writes checkpoints, evaluation JSON files, and the packaged `.pt` model to the Google Drive experiment folder.

The notebook uses `google.colab` to mount Drive and download the final model. Running it outside Colab requires adapting those Drive-specific cells and paths.

## What is not included

- The registered-person face dataset or any face images.
- Model checkpoints (`.pt` / `.pth`), embeddings, or reference galleries.
- Raw experiment folders or per-image prediction manifests.
- A real-time camera interface, face-detection stage, REST API, or deployment code.

The model expects face crops as input; the notebook does not implement a complete face-detection-and-tracking system.

## Privacy and responsible use

Face images and face embeddings are biometric information. Only use images of people who have knowingly agreed to this use. Do not commit raw face images, dataset ZIP files, embeddings, model checkpoints, or reports containing identifiable people to a public repository. Keep any repository containing sensitive or identifying project material private, and review the dataset and pretrained-weight terms before redistributing them.

The notebook copy in this repository has its saved cell outputs cleared and removes the hard-coded list of personal names from the model-packaging cell. You should still inspect the notebook and repository contents before publishing.

## Skills demonstrated

- Python and Jupyter / Google Colab
- PyTorch and `torchvision`
- Convolutional neural networks through a pretrained Inception-ResNet architecture
- Transfer learning and partial fine-tuning
- Face embeddings and cosine-similarity matching
- Multi-class classification and open-set / unknown-person rejection
- Train / validation / test evaluation, confusion matrices, and loss / accuracy tracking
- Dataset split checks and duplicate-image checks

This project does **not** demonstrate NLP, LLMs, fine-tuning of language models, LoRA, quantization, or RAG. Keep those as separate portfolio projects rather than listing them as features of this repository.

## Next improvements

- Add a small, separate inference script that loads the packaged checkpoint and predicts one supplied face crop.
- Add tests for preprocessing, class-order consistency, and unknown-person threshold behaviour.
- Evaluate on a larger, consented dataset with a documented identity-disjoint split.
- Measure false-accept and false-reject rates across more conditions before considering any real-world use.
- Modularise the notebook into `src/` modules only when those modules are implemented and tested.
