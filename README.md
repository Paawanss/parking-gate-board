# parking-gate-board

**A gate board that tells a driver exactly where to go: which block, and which slot number.**

> This is a demo that replays recorded photos from one day. It is not a live camera, and it is a student prototype.

![App screenshot](docs/app.png)

## The problem

A sign that says "23 spots free" doesn't say where they are, so drivers keep circling. This project shows the location too.

## What it does

A photo of the parking lot goes in. The program checks every parking slot, decides if it is free or taken, and then shows a board like this (the format is from an earlier run of the program):

```
PARKING - FREE SLOTS
Block A: 14 free   1, 2, 3, 4, 8, 9, 10, 12, 13 +5
Block B:  8 free   1, 2, 3, 7, 8, 11, 15, 22
Block C:  1 free   3
Block D:  full
Block E: 10 free   1, 2, 4, 5, 6, 7, 8, 9, 11 +1

GO TO: Block B, slot 22
```

The web page replays a whole day (29 Oct 2012, 06:17 to 19:38). You can drag a time slider and watch the board change. A chart under it compares the board's free count with the true free count, so you can see where the program is wrong.

## How well does it work?

I tested it on **5 whole days that the program never saw while learning** (71,178 slots).

- **About 99 out of 100 slots are called correctly (99.1%).** Always guessing the more common answer would give about 50%.
- **The serious mistake is rare.** Showing a taken slot as free happened for 12 out of about 35,600 taken slots.
- **The board is set to be careful.** It would rather hide a free slot than send you to a taken one. The price: it hides about 2 in every 100 free slots (658 of about 35,600).
- **On the replay day, the board's free count was off by less than 1 slot on average** (worst case: 10 slots, at 16:58).

## Please read: what this does not show

- **One parking lot only.** It is in Brazil, photos are from 2012, sunny, in daylight. I did not test rain, night, a basement, or Indian parking.
- **The slots were marked by hand by the dataset authors.** The program does not find slots by itself.
- **Block letters and slot numbers are made up by this project.** The dataset has no block names.
- **The "go to" suggestion is weak.** I guessed where the gate is, and "closest" is measured on the photo, not on the road. In one test it suggested a slot in a back row. I measured how accurate the free/taken calls are, but not how good the suggestions are.
- **Weak spot: low sun.** The worst frames are around 07:45 and 16:40, and all their mistakes were free slots shown as taken. At 16:58 several wrong slots sit along the edge of a big shadow. I suspect the shadow edge confuses the program, but I did not test that.

![Worst frame](docs/worst_1658.jpg)

*Blue outlines: free slots that the program called taken (16:58, 29 Oct).*

## Run it

Tested on macOS with Python 3.13 (the library FiftyOne needs Python 3.10 to 3.13).

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The demo photos are not stored in this repo (see "Data and credit"). Download them once and build the replay. This downloads about 800 MB:

```bash
python 06_make_replay.py
streamlit run app.py
```

Run the app from this folder, because it looks for `replay.json` and `demo_images/` here.

<details>
<summary><b>How it works, step by step</b></summary>

1. Each photo comes with 100 slot outlines drawn by the PKLot authors, and a free/taken label for each.
2. Each slot is cut out, shrunk to 32×32 pixels and turned into HOG features (a summary of edge directions).
3. A random forest (200 trees) learns from 8,392 slots and says "free" or "taken" with a confidence.
4. A slot counts as free when the confidence of "taken" is below 0.3. This threshold was picked using the validation days only.
5. Slots are grouped into 5 rows by their height in the photo (k-means), named A to E from top to bottom, and numbered left to right.
6. The slot closest to the gate position, among the free ones, is the "go to" suggestion.

| Script | What it does |
|---|---|
| `01_count_days.py` | Downloads 2,400 images and counts the sunny days at the PUCPR lot |
| `02_check_labels.py` | Counts the label types per day (found the "unknown" days) |
| `03_busy_days.py` | Shows how full the lot is during each day, used to choose test days |
| `04_make_features.py` | Cuts out the slots and saves features to `features.npz` |
| `05_train_eval.py` | Trains the model, saves `model.joblib`, prints accuracy per day and per threshold |
| `06_make_replay.py` | Runs the model on every photo of 29 Oct and saves `replay.json` and `demo_images/` |
| `07_error_analysis.py` | Outlines the wrong slots in the five worst frames |
| `app.py` | The Streamlit gate board |

</details>

<details>
<summary><b>Detailed results</b></summary>

**Data:** PKLot, PUCPR lot, sunny days only. 21 usable days. Whole days go into one set only, because photos are taken every 5 minutes and look almost the same.

| Set | Days | Images | Slots | Accuracy if always guessing the bigger class |
|---|---|---|---|---|
| Train | 14 | 84 (6 per day, spread through the day) | 8,392 | - |
| Validation | 2 | 181 | 18,093 | 67% |
| Test | 5 | 712 | 71,178 | 50% |

**Accuracy** at two thresholds:

| Set | Threshold 0.5 | Threshold 0.3 (used by the board) |
|---|---|---|
| Validation | 99.3% | 99.3% |
| Test | 99.4% | 99.1% |

**Test set mistakes** (about 35,600 free and 35,600 taken slots):

| | Taken slot shown as free | Free slot shown as taken |
|---|---|---|
| Threshold 0.5 | 272 | 121 |
| Threshold 0.3 | 12 | 658 |

**Test accuracy per day** (threshold 0.5), so nearly empty days can't hide a weak result:

| Day | Slots | Share taken | Accuracy |
|---|---|---|---|
| 2012-09-17 | 14,696 | 0.67 | 98.9% |
| 2012-09-18 | 14,790 | 0.62 | 99.8% |
| 2012-10-27 | 15,599 | 0.18 | 99.4% |
| 2012-10-29 | 16,093 | 0.69 | 99.5% |
| 2012-11-10 | 10,000 | 0.26 | 99.9% |

**Replay day:** 29 Oct is one of the five test days. The board's free count differs from the dataset labels by 0.88 slots on average (maximum 10, at 16:58), counting only labelled slots.

**Low-sun errors:** in the five worst frames (07:42 to 07:52 and 16:38 to 16:58) every mistake was a free slot shown as taken. The wrong slots were on average brighter than the correct ones (176 against 138 on a 0 to 255 scale).

**Other limits:**
- Days next to each other are not fully independent: a car can stay parked for days, so a little leakage may remain at the edges of the split (for example, 15 Sep in training and 17 Sep in test).
- Three days (30 Oct, 6 Nov, 7 Nov) were left out because most of their slots have no usable label ("unknown" in the dataset).
- An earlier version of this project reported 98.6% on a test set that included several almost-empty days. That number was flattered by easy images, which is why this version reports results per day and compares with the "always guess" baseline.

</details>

## Data and credit

Data: **PKLot** (Almeida, Oliveira, Britto Jr., Silva Jr., Koerich), loaded through the `Voxel51/PKLot` copy on Hugging Face. Check the original dataset page for the current licence and citation before reusing it. I did not upload the dataset photos here, so `06_make_replay.py` fetches them. I followed the dataset authors' own rule that photos from the same day belong to only one set.

## Next steps

- Test on the other PKLot lots and on cloudy and rainy photos.
- Train on more early-morning and late-afternoon photos and check whether the shadow errors drop.
- Replace "closest on the photo" with a real walking or driving route.
- Film and label a real covered parking area. The PKLot authors report no night photos at all.
