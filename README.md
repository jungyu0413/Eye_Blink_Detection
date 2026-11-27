<h2 align="center">Study on Facial Composite Feature Analysis for Determining<br>Subject Anxiety Levels on Low-Power Computing Modules</h2>

<p align="center">
  <a href="https://jungyu0413.github.io/"><strong>JunGyu Lee</strong></a>
  &nbsp;·&nbsp;
  <strong>Sanghyun Alex Lee</strong>
  &nbsp;·&nbsp;
  <a href="https://vig.kist.re.kr"><strong>Gi Pyo Nam</strong></a>
  <br>
  Summer Annual Conference of IEIE, 2024 · Real-time eye-blink detection module
</p>

<p align="center">
  <a href="https://jungyu0413.github.io/Eye_Blink_Detection/"><strong><code>Project Page</code></strong></a>
  <a href="https://www.dbpia.co.kr/Journal/articleDetail?nodeId=NODE11890880"><strong><code>IEIE Paper</code></strong></a>
  <a href="#-citation"><strong><code>Citation</code></strong></a>
</p>

<div align="center">
  <br>

https://github.com/user-attachments/assets/9228df9f-86e8-4f5d-967c-6aa1deca2729

  <em>Real-time eye-blink detection from a webcam: facial landmarks from Pixel-in-Pixel Net give the eye aspect ratio, and its dips are counted as blinks.</em>
</div>

<br>

## 📝 Abstract

Recent studies have utilized external biosignals, particularly those observable on the human face such as
expressions and eye blinks, for the analysis of a subject's level of anxiety. This paper presents the first
comprehensive system for contact-free prediction of various facial features from RGB images, surpassing traditional
methods reliant on prior knowledge or significant computing power. Our approach introduces modules for analyzing
variations in facial features, such as eye blinks, pupil movement, and expressions, developed to operate effectively
in low-end hardware environments with limited computing power. Each module has been validated on its respective
benchmark dataset, demonstrating comparability with or even exceeding the State-Of-The-Art. A method for deriving a
composite anxiety score based on the combination of biological signal changes is further proposed, with additional
validation on a privately-conducted user study.

<br>

## 🧭 Method

This repository provides the **eye-blink detection module** of the system, the physiological signal that feeds the
anxiety score.

* **Face detection**: [FaceBoxes](https://github.com/zisianw/FaceBoxes.PyTorch) locates the face in every frame.
* **Facial landmarks**: [Pixel-in-Pixel Net](https://arxiv.org/abs/2003.03771) (ResNet-18, WFLW) localises the eye contour; it is accurate in unconstrained scenes and light enough for embedded boards.
* **Blink detection**: The eye aspect ratio (EAR) of both eyes is computed from the eye landmarks; after a short calibration of the subject's mean EAR, dips below it are counted as blinks and the count is shown live.
* **Low-power operation**: The whole pipeline runs in real time on CPU-only or edge hardware; the demo reports its average frames per second when it exits.

<br>

## 📺 Media Coverage

The system was featured in national news on the customs' anxiety-screening pilot.

**MBC Newsdesk** (May 2023)

https://github.com/user-attachments/assets/a2561a22-e9de-4e14-b933-e1851d211c5d

**JTBC News, D:Issue** (April 2023)

https://github.com/user-attachments/assets/b1eec16e-8bb2-493a-8ac3-433b92a5d2bc

<br>

## 🛠️ Setup

**Environment.** Python 3.8 or later with PyTorch and OpenCV:

```bash
git clone https://github.com/jungyu0413/Eye_Blink_Detection.git && cd Eye_Blink_Detection
pip install torch torchvision opencv-python numpy
```

**Weights.** The FaceBoxes detector (`src/weights/FaceBoxesV2.pth`) and the Pixel-in-Pixel Net landmark model
(`src/weights/epoch59.pth`, WFLW configuration in `src/experiments/WFLW/`) are included. The detector is loaded by an
absolute path in [`src/clean_realtime_module.py` line 10](src/clean_realtime_module.py#L10); point it at your copy
of `src/weights/FaceBoxesV2.pth`.

<br>

## 🚀 Inference

```bash
cd src
python main.py        # opens webcam 0, draws the eye landmarks, EAR and blink count
```

Press `Esc` to stop; the average FPS and the final blink count are printed on exit. [`src/clean_module.py`](src/clean_module.py) loads the landmark network and
[`src/clean_realtime_module.py`](src/clean_realtime_module.py) runs detection, landmarks and the EAR update for one
frame, so the module can be dropped into another capture loop.

<br>

## 🗂️ Code Structure

<details>
<summary>Click to expand</summary>

```
Eye_Blink_Detection/
├── src/
│   ├── main.py                   # webcam demo
│   ├── clean_module.py           # loads Pixel-in-Pixel Net
│   ├── clean_realtime_module.py  # per-frame detection, landmarks and EAR
│   ├── clean_ear_utils.py        # eye aspect ratio and blink counting
│   ├── detector.py, faceboxes_detector.py, functions.py, networks.py
│   ├── utils/                    # FaceBoxes prior boxes and NMS
│   ├── experiments/WFLW/         # Pixel-in-Pixel Net configuration
│   ├── weights/                  # FaceBoxesV2.pth, epoch59.pth, meanface.txt
│   └── src/                      # gaze-estimation code (MPIIGaze / UnityEyes models)
└── docs/                         # project page
```

</details>

<br>

## 📖 Citation

If you find this work useful for your research, please cite our paper.

```bibtex
@inproceedings{lee2024anxiety,
  title     = {Study on Facial Composite Feature Analysis for Determining Subject Anxiety Levels on Low-Power Computing Modules},
  author    = {Lee, JunGyu and Lee, Sanghyun Alex and Nam, Gi Pyo},
  booktitle = {Summer Annual Conference of IEIE},
  year      = {2024}
}
```

<br>

## 📄 License

The code written for this project is released under the [MIT](LICENSE) license. Third-party components keep their
own licenses: the FaceBoxes utilities (NMS code © Microsoft, MIT), [Pixel-in-Pixel Net](https://github.com/jhb86253817/PIPNet)
and the dlib landmark models under `src/src/models/`.

## 🙏 Acknowledgements

The landmark detector builds on [Pixel-in-Pixel Net](https://github.com/jhb86253817/PIPNet) and the face detector on
[FaceBoxes.PyTorch](https://github.com/zisianw/FaceBoxes.PyTorch). We thank the authors for releasing their code.
