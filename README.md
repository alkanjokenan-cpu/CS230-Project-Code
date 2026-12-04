# Capturing Cardiac–Behavioral Coupling in Freely-Moving Zebrafish Using Neural Networks

Code for the CS230 final report. We take short windows of heart rate from a freely
swimming larval zebrafish while it is still, and classify each window as **baseline**,
**pre-bout** (just before the fish starts a swim bout) or **post-bout** (just after a
bout ends).

| File | What it does | Report section |
|---|---|---|
| `preprocess.py` | Cuts every recording into labeled heart-rate windows; picks the held-out test recordings and the cross-validation folds | Dataset |
| `models.py` | The five models: majority class, logistic regression, MLP, 1-D CNN, LSTM | Methods |
| `train.py` | Cross-validates every model at every window length, then tests each once on the held-out recordings | Experiments and Results |

## Input

A folder with one `<recording>_hr.npz` file per recording, written by our heart-rate
extraction pipeline (SLEAP keypoints → heart signal → heartbeats; swim-bladder speed →
bouts). That pipeline and the recordings are NOT included here. Each file holds:

| Key | Contents |
|---|---|
| `frame_t` | time of every video frame (s) |
| `stationary` | per frame: `True` when the fish is not moving |
| `rr_t`, `hr_bpm` | time (s) and heart rate (beats/min) at each heartbeat |
| `grid_hr`, `grid_stationary` | heart rate on a regular time grid, and which grid points are stationary (used for z-scoring) |
| `bout_onset_t`, `bout_offset_t` | start and end of every swim bout (s) |
| `meta_json` | JSON with the recording name (`rec`) and duration (`duration_s`) |

## Running

```bash
pip install -r requirements.txt
python preprocess.py hr_dataset                        # dataset table
python train.py hr_dataset                             # every model at 0.5, 0.75, 1, 1.5, 2 s
python train.py hr_dataset --wins 0.75,1.5 --seeds 5   # fewer window lengths, more seeds
```

`train.py` prints the cross-validated, held-out test and training accuracy of every
model at every window length, names the configuration chosen by cross-validation, and
saves the numbers to `results.csv`.

## Reproducibility

All of the random choices are seeded: the test recordings, the folds, the baseline
subsampling, and the networks' initialization, batch order and early-stopping
recordings (seeds 0, 1 and 2 for the MLP, CNN and LSTM). Given the same exports, the
scripts rebuild the report's windows, split and folds exactly as the original run. Note that network accuracies can
shift slightly with other PyTorch or scikit-learn versions or CPUs.
