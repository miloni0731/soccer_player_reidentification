<img src="assets/cover.svg" width="100%" alt="Follow every player">

<h3 align="center">Give it a match video. It finds the players and follows them.</h3>

<p align="center"><img src="https://img.shields.io/badge/Python-1C7A55?style=flat-square" alt="Python"> <img src="https://img.shields.io/badge/YOLO-1C7A55?style=flat-square" alt="YOLO"> <img src="https://img.shields.io/badge/OpenCV-1C7A55?style=flat-square" alt="OpenCV"> <img src="https://img.shields.io/badge/NumPy-1C7A55?style=flat-square" alt="NumPy"></p>

It spots the players, goalkeepers, referees and the ball in every frame, draws a box around each one, and follows them from one frame to the next.

<img src="assets/steps.svg" width="100%" alt="How it works, in four steps">

## What works, and what is next

| | |
|:--|:--|
| ✅ **Finding** | Players, goalkeepers, referees and the ball. About 14 players per frame in the sample |
| ✅ **Following** | Each one keeps its number while it is found in every frame |
| ✅ **Saving** | A labelled video, and a JSON file with every position |
| 🔧 **Remembering** | A player missed for even one frame gets a new number. The sample hands out 514 |
| 🔧 **Teams** | Splitting players by shirt colour is written, but not connected |

Remembering players who leave and come back is the main thing left to do. A first version is in [`src/reidentifier.py`](src/reidentifier.py), but it is not connected yet.

A sample result from a 352-frame clip is in [`results.json`](data/output/reports/results.json).

## The process, step by step

1. **Read the video.** OpenCV opens the clip and hands over 32 frames at a time, which is quicker than one by one.
2. **Find everyone.** YOLO looks at each frame and returns a box, a label (player, goalkeeper, referee or ball) and how sure it is.
3. **Match to the last frame.** For each box, the tracker finds the closest box from the frame before, measured from centre to centre. Closer than 80 pixels means the same person, so the number stays.
4. **Give new numbers.** If nothing is close enough, it is treated as someone new.
5. **Draw and save.** Boxes and labels are drawn on the video, each player is saved as a small picture, and all positions go into a JSON file.

## What I used, and why

| | What it is | What it does here |
|:--|:--|:--|
| **Object detection** | Finding what is in a picture, and where | The first half of the job |
| **Tracking** | Linking the same object from frame to frame | The second half of the job |
| **Re-identification** | Recognising someone again after they were out of view | The goal of the next version |
| **YOLO** | A fast detection model that looks at the whole picture once | Finds the players and the ball |
| **OpenCV** | A toolkit for working with images and video | Reads, draws on and saves the video |
| **Bounding box** | The rectangle around a detected object | What the tracker compares |
| **Optical flow and Kalman filter** | Ways to estimate how something moves and where it will be next | Written in `src/optical_flow.py`, not connected yet |
| **Colour histogram** | A count of the colours in a picture | Written to compare shirts, not connected yet |

## Run it yourself

<details>
<summary><b>Show the steps</b></summary>

<br>

```bash
git clone https://github.com/miloni0731/soccer_player_reidentification.git
cd soccer_player_reidentification
python -m venv .venv
.venv\Scripts\activate        # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Add your own video, and YOLO weights trained on football (classes: player, goalkeeper, referee, ball). They are too large to include here.

```bash
python -m src.main --input data/match.mp4 --output data/output --model models/yolov11.pt --save_video --save_json
```

Frames are read in groups of 32, and a last incomplete group is skipped.

</details>

---

<p align="center">Built in 2025 for a problem set by Liat.ai<br><b>Miloni Panchal</b> &nbsp;·&nbsp; <a href="https://miloni0731.github.io">Website</a> &nbsp;·&nbsp; <a href="https://www.linkedin.com/in/miloni-panchal/">LinkedIn</a> &nbsp;·&nbsp; <a href="https://github.com/miloni0731">More projects</a></p>
