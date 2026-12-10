# Dataset instructions

The registered-person dataset is private and is not stored in this repository.

The notebook expects this Google Drive archive:

```text
MyDrive/April_Face_Recognition/april_faces_colab.zip
```

The ZIP must contain:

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

Use exactly the same class-folder names in all three splits. The notebook uses these names as class labels. Place already-cropped, 160 × 160 face images in the class folders.

Do not add real face images, the ZIP archive, personal identity manifests, or other biometric data to Git. Only use images with the subjects' informed permission.
