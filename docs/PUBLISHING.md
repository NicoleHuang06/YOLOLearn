# GitHub Publishing Checklist

This checklist helps keep the repository readable, reproducible, and safe to publish.

## Before Pushing

- Keep source code, configs, notes, and small sample assets in Git.
- Do not commit raw videos, extracted frames, LabelImg workspaces, generated datasets, model weights, or training outputs.
- Make sure `.gitignore` is active before staging files.
- Run a quick syntax check on changed Python scripts.
- Open `README.md` and confirm the main commands still match the current project.

## Suggested Public Repository Shape

```text
myyolo/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
├── scripts/
├── samples/
├── pngs/
├── docs/
│   └── PUBLISHING.md
└── mynotes.md
```

The public repository should tell the story of the learning process:

- what the detection task is
- how the data was collected
- how labeling was done
- how the dataset was built
- what training settings were used
- what the model achieved
- how to run inference
- what could be improved next

## Files Worth Keeping Public

- `README.md`
- `requirements.txt`
- `configs/data.yaml`
- `scripts/*.py`
- `samples/bus.jpg`
- `pngs/*.png`
- `datasets/my_dataset/dataset_summary.json`

## Files Better Kept Out of Git

- `datasets/raw_videos/`
- `datasets/extracted_frames/`
- `datasets/labelimg_workspace/`
- `datasets/my_dataset/images/`
- `datasets/my_dataset/labels/`
- `datasets/my_dataset/dataset_manifest.csv`
- `outputs/`
- `runs/`
- `*.pt`
- `*.onnx`
- `*.engine`

## Optional Improvements

- Add a small `samples/` demo image that is safe to publish.
- Add screenshots of training curves and prediction examples.
- Add a short `docs/DATASET.md` explaining the classes and labeling rules.
- Add a license file after deciding the license, such as MIT or Apache-2.0.
- Rename scripts if needed for consistency. For example, `built_dataset.py` could later become `build_dataset.py`.
