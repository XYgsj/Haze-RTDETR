# Dataset preparation

Raw datasets are intentionally not shipped with the repository.

## Expected layout

### VisDrone

```text
datasets/
└── VisDrone/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
```

Use `configs/datasets/visdrone.yaml`.

### Hazy vehicle dataset

```text
datasets/
└── hazy_vehicle/
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── val/
    │   ├── images/
    │   └── labels/
    └── real_world/
        ├── images/
        └── labels/
```

Use `configs/datasets/hazy_vehicle.yaml`.

## Notes

- Keep only lightweight YAML templates in Git.
- Store raw images, labels, caches, and converted annotations locally or on official dataset hosting.
- If your paper uses a custom split, document the split generation procedure in `docs/REPRODUCIBILITY.md`.

