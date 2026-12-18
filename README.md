# AFM Digital Twin Hackathon: submission (problems 1-5)

One script per problem. Each runs on its own, with no input during the run, on the AFM digital twin.

The two-page report describing the approach is [`Hackathon3_3-01.pdf`](Hackathon3_3-01.pdf).

| Script | Problem | Output |
|---|---|---|
| `submit_p1.py` | 1. Best image under the 10 nN force cap | final image (run id) |
| `submit_p2.py` | 2. Stable repulsive mode at the lowest force | final image (run id) |
| `submit_p3.py` | 3. Fastest attractive-mode scan | final image (run id) and its scan rate |
| `submit_p4.py` | 4. Self-tuning integral gain, line by line | the image scanned while tuning (run id), lines to settle |
| `submit_p5.py` | 5. Blind tip estimation | tip shape, radius (nm), half-angle (deg) |

`lib/` holds the shared code and the force model; the scripts load it themselves.

## Requirements

Python 3.10 or later with `numpy scipy scikit-learn joblib requests pandas h5py`.

## Inputs

* **API key:** put it in `API_KEY` at the top of a script, or set the environment variable `AFM_KEY`.
* **Problems 1-4:** first set the predefined conditions on the twin: sample, probe, scan size, points and lines. Each
  script reads them from the twin, measures its own tune sweep and sets its own drive frequency. Then run, e.g.:

      python submit_p1.py

* **Problem 5** analyses scans it is given and never scans:

      python submit_p5.py --h5 images.h5 [--h5 other.h5 ...]   # downloaded image files (Height and scan size only)
      python submit_p5.py --run RUN_ID [--run RUN_ID ...]      # existing image runs on the twin

  Several scans of the same tip are combined into one estimate.

## Outputs and how to evaluate

Each script prints its progress and ends with one line `RESULT {json}`, also written to `result_pN.json` next to it.

* **Problems 1-4:** `run_id` is the final image on the twin. Evaluate that run: MaxForce at or below 10 nN, and Height
  against Truth (problems 1, 3); repulsive share and MaxForce (problem 2); feedback error, trace-retrace and
  `settle_lines` (problem 4). Problem 3 also reports `rate_hz`, the scan rate of the final image.
* **Problem 5:** `shape` (`sphere` or `punch`), `radius_nm` and `half_angle`, to compare with the true tip.

During the run the scripts read only Amplitude, Phase, Deflection, Height and ZSensor; MaxForce, MinForce, NormMean
and Truth are never read, and problem 5 never reads the tip parameters stored in an image file.
