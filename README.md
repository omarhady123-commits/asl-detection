# ASL Letter Recognition

This project reads American Sign Language letters from a webcam. It shows the letter it thinks you are signing, with a confidence number.

## How it works

1. MediaPipe finds your hand in the camera image and gives 21 hand points.
2. The points are made independent of hand position, size and left/right hand. A small PyTorch neural network also uses the distances between the points to guess the letter.
3. The app shows a mirrored picture (like a mirror) with the letter, a box around the hand, and the confidence. The network always sees the original, not mirrored, image.

## Install

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS/Linux, use `source .venv/bin/activate` instead of the PowerShell line.

The MediaPipe hand model (`models/hand_landmarker.task`) is downloaded automatically on the first run.

## Run

```bash
 .\.venv\Scripts\python.exe app/asl_webcam.py 
```

Press **q** to quit.

## Tips

* Use your **right hand**.
* Use **good light** on your hand.
* Use a **plain background** so the hand stands out.

## Results

Numbers from `results/metrics.json`:

* Same-source test accuracy: **92.9%** (0.929384965831435)
* External Roboflow test accuracy: **72.4%** (0.7239884393063584)

![Confusion matrix](results/confusion_matrix.png)

## Limits

* **J** and **Z** need movement, so a still image is weak: recall is 0.247 for J and 0.0 for Z.
* **M, N, S, T, A** can be confused with each other. For example, N recall is 0.358 and T recall is 0.255.

## Datasets and credit

The datasets are **not included** in this repository. We only kept small feature cache files locally (they are ignored by Git).

* [ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) on Kaggle, by grassknoted.
* [Images of American Sign Language (ASL) Alphabet Gestures](https://data.mendeley.com/datasets/48dg9vhmyk/1) on Mendeley Data, CC BY 4.0.
* [American Sign Language Letters](https://universe.roboflow.com/david-lee-d0rhs/american-sign-language-letters) on Roboflow Universe, by David Lee.
