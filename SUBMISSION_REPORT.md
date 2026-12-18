# AFM Digital Twin Hackathon: submission report (problems 1–5)

*Final version, 17 Dec 2026, evening (section 8d lists the evening's changes). The code in `submission/` is built from
the development files by `make_submission.py`.*

---

## 1. What is submitted and how to run it

`submission/` holds one script per problem plus the shared code they use:

| Script | Problem | What it does |
|---|---|---|
| `submit_p1.py` | 1. Best image under the 10 nN cap | Soft probes: tunes amplitude, setpoint and gain, then images. Stiff probes (k > 10 N/m): attractive mode driven above resonance |
| `submit_p2.py` | 2. Stable repulsive mode at the lowest force | Finds the lightest repulsive operating point and images there |
| `submit_p3.py` | 3. Fastest attractive-mode scan | Drives above resonance, reaches attractive mode, raises the scan rate while the image stays good, images at the fastest |
| `submit_p4.py` | 4. Self-tuning integral gain | Chooses the gain line by line while the image is scanned |
| `submit_p5.py` | 5. Blind tip estimation | Estimates tip radius, half-angle and shape from GIVEN scans (`--h5` files or `--run` ids); never scans (section 7) |

**To run:**
1. Put the API key in `API_KEY` at the top of the script (or set `$AFM_KEY`).
2. Choose the sample, probe and scan size on the twin (the "predefined conditions").
3. Run, for example, `python submit_p1.py`.

Each script reads the scan size and resolution from the twin's current settings and runs with no further input. It
prints its progress and a final line `RESULT {json}` (also written to `result_pN.json`).

Packages: numpy, scipy, scikit-learn, joblib, requests, h5py (problem 5's file mode only).

**Rules followed** (from the organisers' emails):
* At runtime the scripts read **only Amplitude, Phase, Deflection, Height and ZSensor**, plus the probe's spring
  constant and the tune sweep (to set the drive frequency) from the settings. MaxForce, MinForce, NormMean and Truth are never read: the build fails if any of these
  names appears in a submitted file.
* The first pixel of each line is ignored in every force check, as the organisers ignore it in judging.

---

## 2. Shared building blocks

**Force safety without MaxForce** (`afm_common.line_force`, `force_model.joblib`):
* **A learned estimate of each line's peak force** from a summary of its allowed channels: lowest relative amplitude,
  phase dips and spread, deflection swings × k, steepest height slope, and the spring constant. It is a
  gradient-boosted classifier, trained on 132 runs of the twin with MaxForce as the label (training only).
  * Held-out runs: it flags 92% of lines above 8 nN and 107 of 111 lines at 4–8 nN, with false alarms on 0.2% of
    safe lines.
  * Held out by sample type it is weaker, so it is one layer of several.
* **A model-free flip guard:** once a scan runs in attractive mode at a large amplitude, a line whose phase falls below
  50% attractive counts as dangerous. That is the one danger the model reliably misses.
* **Cautious searching:**
  * steps shrink as the estimated force rises, and a flagged line returns the search to the last safe setting;
  * after a flag, it never taps firmer than that setting again and takes no long leaps;
  * if the safe setting is flagged too, one light release line follows.
* **Final images are not stopped on the force estimate** (since 17 Dec evening, section 8d). Safety comes from the
  settings: every search stays inside the amplitude and setpoint region that training data showed to be safe, and the
  final image uses settings chosen there. Stopping a final image on the estimate falsely discarded a 0.5 nN image of a
  single groove three times, and a genuine crash is already too late. (Problem 4 keeps its own rescan rule.)

**Measurements from allowed channels only:** trace–retrace (Height), feedback error (Amplitude) and attractive share
(Phase) are computed by the scripts. They agree with the server's own numbers: phase and attractive share exactly,
trace–retrace within 1–5%.

**The amplitude finding (the most useful physics result):** in this twin, at a light setpoint (ratio ≈ 0.96), a
**larger** free amplitude makes the tip float in the **attractive** regime and a **smaller** one keeps it tapping
**repulsively**. On a soft sinusoid with AC240: 3.4 nm amplitude was 100% repulsive, 5.5 nm 64% attractive and
8.2 nm 95–98% attractive. Problems 2 and 3 both rely on this.

---

## 3. Problem 1: best image under the force cap

**The script first checks the probe's spring constant.**
* **Stiff probes (k > 10 N/m: AC160, AC55):** attractive-mode imaging, using problem 3's method at base speed
  (section 5): drive 10% above resonance, find attractive mode, raise the amplitude while tracking improves, try
  gains, then take the final image. Adopted on 17 Dec (section 8c). On held-out TipCheck/AC160 it gave a better
  image (11.6 against 15.3 nm) with **no line over the cap** (previously 3) in a third of the time.
* **Soft probes (AC240):** the tuner below, which images better there (0.90 against 1.23 nm on the sinusoid).

The tuner:

1. **Gentle start:** a small amplitude (scaled by 3.43/k for stiffer probes), ratio 0.90, gain 10.
   * If even that is flagged, halve the amplitude (up to 4×).
   * If it is still flagged, raise the amplitude at a light setpoint until the phase is attractive, then keep that
     amplitude and setpoint as floors for the rest of the run.
2. **Noise:** repeats of the start setting give the line-to-line noise of trace–retrace.
3. **Explore:** a ring of settings (amplitude, setpoint ratio, gain) around the start, on a smaller search window at
   the final image's tip speed and pixel size.
4. **Stop early** when any of these holds:
   * best trace–retrace ≤ 1.5% of the measured height range (the noise floor);
   * ≤ 2.5% after exploring, so the optimisation stage is skipped (it rarely helped there);
   * the best settings' profiles agree within noise;
   * improvements have dried up.
5. **Otherwise, safe Bayesian optimisation:** Gaussian-process models of trace–retrace and force, with expected
   improvement over settings the force model is confident about (up to 12).
6. **Choose** the smallest amplitude within noise of the best, **verify** with extra lines, then take the **final image**.

**Evidence (judge test on the twin, true MaxForce measured by the judge, first pixel excluded):** valid on TipCheck
with AC240 (max 2.0 nN, no line over the cap anywhere) and on a 2 µm soft sinusoid (error 0.89 nm, max 0.13 nN). With
MaxForce available (overnight, 46 random cases) it completed every case, with a median error of 1.5 nm in about
2 minutes of search.

**Weak spots:** flat **punch** tips on AC240 (crashes are rare edge events or bistable, and the allowed channels
cannot reliably detect them; section 8c). On TipCheck with AC160 the stiff-probe route gives valid images, but
tracking of the 110 nm pyramids stays poor (11–17 nm error).

## 4. Problem 2: stable repulsive mode at the lowest force

1. **Amplitude schedule, smallest first:** ×1, 0.6, 0.36, 0.22 of the start amplitude, then ×1.6 as a last resort.
2. **Creep:** at each amplitude, from light tapping (ratio 0.95) lower the ratio by 0.03 per line until a line is
   repulsive (phase < 90° on ≥ 98% of its pixels), staying below an estimated 4 nN.
3. **Confirm** on 3 consecutive lines, **lighten** while it stays repulsive (lowest force), then step 0.05 firmer as a
   margin against flipping.
4. **Final image** with a firm engage line at the chosen ratio, since a light engage can land on the attractive
   branch, which then persists.

**Evidence:** three samples (stiff/soft AC160, soft sinusoid AC240, blazed AC160) all valid and **99.8–100%
repulsive at 0.28–1.6 nN**, with no line over the cap anywhere. The sinusoid failed every earlier version: the old
search grew the amplitude and stayed attractive.

**Weak spots:** punch tips; the minimum force is −2.6 to −3.8 nN (adhesion as the tip leaves), and how much the judges
penalise that is unknown.

## 5. Problem 3: fastest attractive-mode scan

0. **Drive above resonance** (adopted 17 Dec): a tune sweep finds the resonance peak, and the drive is set 10% above
   it (where the amplitude has fallen to 90% on the right of the peak), as Asylum's guide advises for attractive
   mode. The twin's auto-tune drives just *below* the peak, the repulsive side, which is why the old method needed
   very large amplitudes on AC240 and never reached attractive mode on AC160.
1. **Reach attractive mode:** light setpoint (ratio 0.96) and amplitude × 1.5 per step until ≥ 90% of pixels have
   phase > 90°. Then keep raising the amplitude while trace–retrace improves by more than 10% (tolerating one
   step without improvement), go back to the best, and try firmer setpoints that stay ≥ 90% attractive. Each step
   is guarded; it stops if a line is flagged.
2. **Speed ladder** ×1, 2, 4, 8 of the base rate (capped at 10 Hz). At each speed, gains rising with speed are tried. A
   speed passes on its best trial if trace–retrace ≤ 2% of the height range and every line stayed attractive.
3. **Flips:** a line falling below 50% attractive is dangerous. That trial stops, and later trials stay below the
   flipping gain ÷ 1.2 (it is the gain, not the speed, that flips it).
4. **Final image** at the fastest passing speed, watched with the flip guard on.
5. **No attractive mode, no answer** (added 17 Dec, evening): if step 1 never reaches ≥ 90% attractive at +10 %, the
   script follows Asylum's advice for when attractive mode will not hold, in rounds further right each time (+20 %,
   +30 %, +40 %). Each round tries the start amplitude, ½ and ¼ of it, then 2× and 4×, then firmer setpoints (0.90,
   0.85), 2 guarded lines each. A flagged line rules out that amplitude and anything firmer; a second flag ends the
   retries. If the final image is still below 90% attractive, the result says so:
   `ok: false`, "attractive mode not reached". The image is kept, but it is not presented as an attractive-mode
   answer. Until then, a repulsive image was reported as success (held-out case 101 in the morning, section 8b).
   Problem 1's stiff-probe route uses this method too, but needs no attractive image, so the flag is off there.

**Evidence (held-out cases, adopted method, full size):**

| Case | Probe | Old method (morning) | Adopted method |
|---|---|---|---|
| 101 stiff/soft | AC160 | ❌ under the cap but **0% attractive** (a repulsive image) | valid, **100% attractive**, 0.28 nN |
| 106 TipCheck | AC160 | ❌ 10.2 nN, 0% attractive | ✅ valid, **100% attractive**, 6 nN |
| 103 sinusoid | AC240 | 96% attractive, 4×, error 17% of spread (misses 15%) | **passes**: 100% attractive, 2×, 0.98 nm |
| 104 blazed | AC240 | 100%, 2×, 3.97 nm, 3.4 nN | 100%, 2×, **2.46 nm, 0.39 nN** |

**Weak spots:** the organisers' fidelity threshold is not stated (we use error ≤ 15% of the surface spread). Under a
looser threshold, the old method's faster 4× scan on case 103 would have scored better. On tall, stiff samples
(TipCheck/AC160) the image is valid and attractive but far from the fidelity threshold.

## 6. Problem 4: self-tuning integral gain

1. **Engage** gently, then image with gentle tapping (scaled for the probe).
2. **Climb:** gain × 2 per line while trace–retrace improves by more than 5% (× 1.4 until 17 Dec; the faster climb
   saved 3 lines on high-gain samples, section 8c).
3. **Settle:** when it stops improving, or ringing appears (the feedback error jumps while trace–retrace rises), return
   to the best gain (one step lower if ringing) and hold it. That line is reported as "lines to settle".
4. **Track:** every 10 lines, try ±15% for one line and keep it only if clearly better.
5. **Safety:** at the first flagged line, rescan the whole image with 4× (then 8×) the lines and lighter tapping,
   starting from the gain already learned. The image always completes.

**Evidence:** valid on all four samples tested (TipCheck AC240, stiff/soft AC160, sinusoid AC240, blazed AC160), at
most 1.2–1.5 nN, **settling in 3–9 lines** (3–6 with the faster climb), about 1 minute per 16-line image.

## 7. Problem 5: blind tip estimation

**Reading of the task:** the organisers test with "a series of randomly generated scans… do as well as you can with
the pixels you are given". So problem 5 is treated as **data analysis**: scans in, radius, half-angle and shape
(sphere or punch) out.

**Analysis only** (`submit_p5.py`, since 17 Dec evening): the script never scans. It needs the scans to analyse:
`--h5 images.h5` (downloaded files) and/or `--run RUN_ID` (image runs on the twin, read only), each repeatable. With
neither, it prints its usage and exits. (Until 17 Dec it scanned the selected sample itself when given no input; that
path is kept only as a development tool, `submit_p5scan.py`, which the judge test uses to make a scan before running
the entry on it.)
  Only the Height images and the scan geometry are read, never a file's tip parameters (an `images.h5` stores the true
  tip under "Lever & tip"). Several scans of one tip are combined: median radius and angle, and a confidence-weighted
  shape vote.

**Method, routed by what the image offers:**
1. **Prepare:** level, drop the first pixel, take the lower of trace and retrace pixel by pixel (feedback lag only
   ever blunts), and resample to square pixels.
2. **Gratings** (lamellar, stiff/soft, blazed, sinusoidal; recognised because one averaged profile explains the
   image): fit the averaged profile as an ideal square wave, sawtooth or sine **imaged through a sphere- or
   punch-capped cone**, with a global optimiser. The best-fitting model also identifies the family.
   * **Verified:** the twin's image of a lamellar grating equals its true surface dilated by the true tip within about
     1 nm rms.
   * **Radius trusted only if** one model fits clearly best (residual < 0.6× the runner-up's), the scan holds at least
     1.8 periods, and the fit is not at a parameter bound. Otherwise the typical radius (20 nm) is used.
   * **A radius below about 3 pixels is unresolved:** report no more than the typical radius.
   * **Square-wave fits are divided by 1.4:** they overestimate on average, because stiff/soft's soft grooves let the
     tip sink in, and stiff/soft cannot be told from lamellar in the image.
   * **Half-angle:** the typical value (25°). On real scans it beat the fitted angles, which trade off against the
     tilt and the sample's facets.
   * **Shape:** "punch" only on clear evidence (the punch fit better by > 0.15 nm rms and a fitted radius > 25 nm).
3. **Summits on a tall sample** (TipCheck, relief > 30 nm): the **peak stack**. Align the summits on their apex (or
   plateau centre), take a low percentile, and fit sphere and punch cones.
   * **Subtract TipCheck's own apex radius (6 nm):** a rounded tip imaging a rounded apex shows the sum of the radii.
   * **Report at most 30° for the half-angle:** the pyramid faces cap what the image can show, at about 35°.
4. **Tall features without summits** (coarse TipCheck): the blind-reconstruction bound, close to the tip on so
   sharp a sample. **Low relief or distorted images:** the typical tip (sphere, 20 nm, 25°).

**Evidence** (real scans with known tips, imaged with problem 1's settings; rules were developed on cases 301–316,
then checked on **fresh cases 317–328**, which no rule was tuned on):

| Real scans | Radius: median factor / mean \|log error\| | Half-angle error | Shape correct |
|---|---|---|---|
| Fresh cases 317–327 (37 scans): typical tip for every scan | ×2.40 / 0.85 | — | — |
| **Fresh cases 317–327: submitted estimator** | **×1.80 / 0.82** | 7.7° | 43% |
| All 73 scans: typical tip for every scan | ×2.41 / 0.91 | — | — |
| **All 73 scans: submitted estimator** | **×2.00 / 0.77** | 7.3° | 49% |
| TipCheck alone (8 scans) | **9%** median radius error | 5.8° | 88% |

* **Strong:** TipCheck. The apex correction was checked on a fresh case: a 15 nm tip gave 13.3, 12.5 and 15.8 nm.
  Clean gratings are also good (a lamellar 58 nm sphere read as 67 nm before correction; sinusoids within 3–10%).
* **Weak, and the limits are understood:**
  * tips sharper than the pixels or than the sample's own features (a 3 nm tip at 15.6 nm pixels; an 11 nm punch on a
    sinusoid whose valleys curve at about 400 nm) cannot be measured;
  * punch tips distort the images problem 1 can take;
  * the shape is near chance unless a large punch's flat end shows.

**Side result** (if problem 5 may control the twin): AC force curves identify the shape. The amplitude starts dropping
about 7.8 nm above the turnaround for a sphere and about 21 nm for a punch, independent of sample stiffness. A rule
fixed in advance scored 11 of 12 on a blind set and 22 of 24 overall; every miss was on TipCheck. The pull-off force
also gives a sphere's radius (precise on flat samples, in-sample).

---

## 8. How the entries were tested

* **`judge_test.py`:** sets up each test case as a judge would (probe, tip, sample, Auto Tune, scan size), runs the
  entry as a **separate process with no input**, then:
  * checks **every line of every scan the entry made** against 10 nN (first pixel excluded);
  * scores against the truth (only the test reads Truth);
  * checks that no entry file names a forbidden channel.
* **Test sets:**
  * 8 development cases (all six sample families, all three probes, 200 nm – 2 µm, sphere and punch tips);
  * a stratified **held-out set** of 8 random cases, not yet run;
  * force-curve research sets;
  * a problem-5 dataset of random tips (3–100 nm, both shapes) on random samples.
* **Mock checks** before every twin run, and an unattended queue runner for twin checks.

## 8b. Held-out evaluation (unseen cases, problems 1–4)

The fairest measure: random cases that no part of the method was developed on (stratified: all families, sphere and
punch tips, AC240 / AC160 / AC55), imaged at the judges' resolution (128 × 64). Each entry runs as a separate process;
every line of every scan is checked against 10 nN (first pixel excluded). Results as of 17 Dec, morning:

| Case | Problem 1 | Problem 2 | Problem 3 | Problem 4 |
|---|---|---|---|---|
| 101 stiff/soft, AC160, 1 µm, punch 12 nm | ✅ 0.22 nN, err 6.29 nm | ✅ 0.38 nN, 99% repulsive | ❌ 0.45 nN but **0% attractive**: a repulsive image, not an answer (reported as success at the time) | ✅ 0.36 nN, settled in 3 lines |
| 102 lamellar, AC240, 2 µm, punch 25 nm | ❌ 4.5e+02 nN, err 10.05 nm (33 lines > 10 nN) | ❌ 17 nN, 100% repulsive (1 lines > 10 nN) | not run | not run |
| 103 sinusoid, AC240, 2 µm, sphere 35 nm | ✅ -0.0016 nN, err 0.55 nm | ✅ -0.0009 nN, 100% repulsive | ✅ 1.3 nN, 96% attractive, 32.0 s | ✅ -0.0009 nN, settled in 8 lines |
| 104 blazed, AC240, 2 µm, sphere 23 nm | ✅ -0.00084 nN, err 1.92 nm | ✅ 0.054 nN, 100% repulsive | ✅ 3.4 nN, 100% attractive, 64.0 s | ✅ 0.076 nN, settled in 9 lines |
| 106 TipCheck, AC160, 500 nm, sphere 33 nm | ✅ 0.5 nN, err 15.33 nm (3 lines > 10 nN) | failed: no repulsive point below 4 nN | ❌ 10 nN, 0% attractive, 64.0 s (1 lines > 10 nN) | ❌ 0.73 nN, settled in 4 lines (2 lines > 10 nN) |

(Case 102 stopped after problem 2 to save time: punch tips are the known failure. Case 105, flat with a 2 µm punch, was not run.)

**So far, on unseen cases: 12 of 18 entries valid.** (This read 13 of 18 until 17 Dec evening: case 101's problem 3
image was under the cap but 0% attractive, so it does not answer problem 3. The entry now flags that case as a
failure; section 5, step 5.)
* **The failures are the two known weak spots:** the punch-tip lamellar case (102: problems 1 and 2), and TipCheck
  with the stiff AC160 probe (106: no repulsive point for problem 2, one line at 10.2 nN for problem 3, crash lines
  during problem 4's image). Plus the stiff probe's lack of attractive mode (101: problem 3 repulsive). Cases 103
  and 104 pass every problem tried. With the methods adopted later on 17 Dec, 101 and 106 reach 100% attractive
  (section 5).
* **Problem 3 reached attractive mode on both unseen AC240 samples:** the sinusoid (96% attractive, 4× speed) and the
  blazed grating (100% attractive, 2× speed). On the stiff AC160 probe it imaged safely but repulsively, which is a failure for problem 3, not a pass.
* **Problem 2's repulsive images at near-zero force** (cases 103 and 104) are repulsive by phase. Whether the judges
  also require real contact is not known.

## 8c. Follow-up experiments (17 Dec, after the held-out evaluation)

All on development cases only (the held-out cases stay unseen). True MaxForce was used to measure, never in an entry.

**Operating maps** (`map_experiment.py`): a held scan stepping free amplitude (¼–16× the usual start) × setpoint
ratio (0.99–0.80), two lines per setting, recording the true peak force, attractive share and trace–retrace.
* *Punch on lamellar (case 2):* safe almost everywhere up to 4× amplitude (0.9–3.4 nN); danger only at 8–16×.
  Its failures are **rare events**: isolated crashes when the flat face meets a step edge, which a short search
  never sees.
* *Punch on soft flat (case 6):* **bistable pockets.** Safe and catastrophic settings sit side by side
  (0.3 nN against 300 nN). Half the usual amplitude was the most robust pocket.
* *AC160 (cases 3, 7):* never attractive at the auto-tuned drive frequency, at any amplitude the drive allows.
  Tracking needs ≥ 2× amplitude, and force rises with it (2 nN at 2×, 5 nN at 4×, 7–8 nN at 8×).

**Human best practice compared** (Asylum Research's AC-mode guide): the gain rule (raise until it rings, back
off) and the trace–retrace criterion are the textbook method, which our automation rediscovered. The clear
difference was attractive mode. Asylum drives **at or above resonance with a small amplitude**; our searches
kept the auto-tuned frequency, which sits just *below* the peak (as Asylum's −5% default for repulsive mode
does). Mapping that recipe (`map_freq.py`) changed the picture:

| Case | At the auto-tuned frequency | At or above the resonance peak |
|---|---|---|
| 3: stiff/soft, AC160 | never attractive | **21** safe (< 6 nN), ≥ 90% attractive settings; best 3.6 nN, 1.4 nm |
| 7: TipCheck, AC160 | never attractive; 5–20 nm trace–retrace | **26** safe attractive settings; 1.4 nm at 5.6 nN |
| 4: sinusoid, AC240 | attractive only at large amplitude | **all 64** settings safe and attractive, ≈ 0 nN |

So **AC160 attractive mode is reachable;** the earlier "instrument limit" conclusion was wrong.

**A/B tests of entry changes** (same batch, same cases, 16-line images unless noted). The variants are test
scripts only, kept outside the submission; **the submission is exactly one script per problem**, and a variant's
method enters it only by replacing the method in that script.
* **Problem 4, faster gain climb (×2 per line instead of ×1.4): adopted.** Settling lines: case 4 9 → 6,
  cases 1 and 5 unchanged, case 3 3 → 4. The held-out cases 103 and 104 climbed to gain 27–38 in 8–9 lines and
  would save about 3. It costs one ringing line before stepping back.
* **Problem 1, lean search: not adopted.** 10–25% faster on two cases, no gain on two, slightly worse error on
  one.
* **Problem 3, drive above resonance: adopted.** Driving at the estimated peak worked when the sweep placed it
  correctly, but one sweep locates the peak only to about 30 Hz: one run landed just below it and was 3%
  attractive. Driving at +10% (where the amplitude has fallen to 90% on the right of the peak, Asylum's recipe)
  removes that risk. Once attractive, the method also keeps raising the amplitude while tracking improves.

  | Case | Old method | Exact peak | **Adopted: +10% above resonance** |
  |---|---|---|---|
  | 3 stiff/soft, AC160 | 0.2% attractive, 4.99 nm | 95% (once 3%) | **99.4%**, 4.53 nm, 1.2 nN |
  | 5 blazed, AC160 | 0% attractive, 0.96 nm | 93%, 2.14 nm | **100%**, 1.06 nm, 1.5 nN |
  | 4 sinusoid, AC240 | 99%, 2× speed, fails fidelity | passes at 2× | **passes** at 1×, 100% |

  Lowering the setpoint after reaching attractive mode (the map's tracking lever) was tried: it helped tracking
  but cost attractive share on AC160, so the method keeps a firmer setpoint only if it stays ≥ 90% attractive.
* **Problem 1 on stiff probes (k > 10 N/m): attractive-mode imaging above resonance, adopted.** The single
  problem-1 script now checks the probe's spring constant. Stiff probes get problem 3's method at base speed
  (drive +10% above resonance, attractive amplitude climb, gain trial); soft AC240 probes keep the tuner.

  | Case | Probe | Tuner (old) | Attractive route (adopted for stiff probes) |
  |---|---|---|---|
  | 3 stiff/soft | AC160 | 4.41 nm, 161 s | 4.50 nm, **75 s** |
  | 5 blazed | AC160 | 1.63 nm | **1.25 nm** at 0.84 nN |
  | 7 TipCheck (full size) | AC160 | ❌ 164 nN | **✅ valid** (0.74 nN), but 17 nm error and a hard stop in the first attempt |
  | 8 stiff/soft | AC55 | 6.21 nm, 20 min | **5.58 nm, 5 min** |
  | 1 TipCheck | AC240 | 8.68 nm, 151 s | 8.46 nm, 93 s (not adopted: AC240 keeps the tuner) |
  | 4 sinusoid | AC240 | **0.90 nm** | 1.23 nm |

* **Punch retakes:** the second final-image retake used to double the amplitude, which never rescued an image
  (20 tries overnight). It now halves the amplitude at the lightest setpoint, the safest map pocket. That made no
  difference on cases 2 and 6, for two deeper reasons:
  * *case 2:* the force estimate missed real 500+ nN crashes in the first retake;
  * *case 6:* the attractive-flip guard stopped an image whose true peak force was only 3.5 nN. On this soft
    sample the flip was harmless; on hard samples, where the guard was learned, it meant 79–112 nN.
* **Retraining the force estimate** on today's 100 runs (held-out runs excluded): **not adopted.** It caught
  186/190 dangerous lines against 184 for the current model, but raised 19 false alarms against 2. On the
  punch–lamellar failures it either missed the crashes or flagged nearly every safe line too. **The allowed
  channels do not separate punch-on-step crashes from safe lines;** more data does not change that.

## 8d. Evening changes (17 Dec), each checked on the twin before adoption

Every entry now **sets its own drive frequency** at start-up (−5 %, left of the peak, Asylum's repulsive setting) rather
than relying on the judge's Auto Tune; problem 3 and problem 1's stiff-probe route override it with +10 %.

| Change | Twin evidence | Status |
|---|---|---|
| **Problem 1: accuracy first.** Before the final image, Trace–Retrace is measured at ×1, ½ and ¼ speed (same tip speed and pixel size as the final image) and the scan slows while it improves by > 10 % | flat smooth 0.072 → 0.063 nm; sinusoid 0.898 → 0.884 nm and mode hopping 30 % → 1 % of pixels; stiff/soft unchanged (stayed at ×1) | adopted |
| **Final images not stopped on the force estimate** (all problems but 4) | single groove (20 nm, AC240): was invalid after three false alarms (true max 0.52 nN); now valid, complete, 0.55 nN | adopted |
| **Problem 2: own sweep, −5 % drive, fallbacks to −10 % and −20 %** | cases 3, 4, 5, 7: all valid, 99.7–100 % repulsive, 0–1.4 nN; TipCheck/AC160 (case 7) valid for the first time (after one retake, 14 min) | adopted |
| **Problem 3: speed ladder 0.8 / 1.5 / 3 / 4.5 / 6 / 8.2 Hz**, moving up as soon as lines are good with force headroom (< 4 nN), and a fast final image watched for quality that steps down a speed if it degrades | sinusoid AC240: passes at **1.5 Hz** (10.7 s for 16 lines; was 0.5–1 Hz); AC160 cases imaged at 0.8 Hz, not passing | adopted |
| **Problem 3: wider setpoint step** (amplitude ×1/2/3 × ratio 0.88/0.80/0.72, kept only if ≥ 90 % attractive and under 6 nN) | stiff/soft AC160: error 4.83 → 3.76 nm, Trace–Retrace 4.5 → 2.6 nm (3.9 nN); blazed AC160 0.98 → 0.96 nm | adopted (also improves problem 1's stiff route) |
| **Problem 3: retries before giving up** (+20/+30/+40 %, 7 settings each), then `ok: false` if never attractive | mock: all paths correct; twin cases reached attractive mode at +10 % without needing them | adopted |
| **Problem 5: analysis only** (`--h5` / `--run` required; no scanning); result holds only shape, radius and half-angle | tested on a downloaded image file | adopted |

**Test bench with a known floor** (new cases 21–23): a flat smooth sample, where the ideal error is ~0, and a single 20 nm
groove, where only the tip's shape at the two edges is unavoidable. Problem 1 reaches **0.06–0.07 nm** on the flat sample.
On the groove, 88 % of pixels are within **0.2 nm** of the true surface (median 0.035 nm, with the plane fitted to the
flat regions); the RMS error, 3.7–4.0 nm, comes from the pixels at the two edges.

## 9. Known limitations, honestly

* **The force estimate misreads large clean steps as crashes.** It no longer stops final images, but searches still back
  off on it, and problem 4 still rescans on it.
* **The search window can miss the sample's relief** (a 400 nm window on one plateau of a 1 µm groove), so the chosen
  gain can be too low for the steps in the final image.
* **Stiff probes (AC160) in attractive mode** now reach attractive mode, but their images do not meet the fidelity
  threshold even at 0.8 Hz.
* **TipCheck with AC160 at 1 µm (problem 1):** one run tonight exceeded the 40-minute test limit after scans reaching 809 nN.
* **Problem 3's fidelity threshold is our assumption** (RMS error ≤ 15 % of the surface's height spread; in the script,
  Trace–Retrace ≤ 2 % of the height range); the organisers did not state one.

* **Punch tips** remain the main safety failure for problems 1–4. Maps (section 8c) show safe settings exist,
  but crashes are rare edge events, or bistable, and the allowed channels cannot reliably detect them.
* **TipCheck with stiff probes (AC160) at 1 µm:** search crashes the force estimate misses.
* **The above-resonance drive** (problems 1 on stiff probes, and 3) was adopted on 17 Dec. It was tested on 4
  development and 4 held-out cases, fewer than the older methods.
* **The force estimate is weaker on sample types it has not seen**, so its accuracy on new samples is uncertain.
* **Problem 5's shape call and its smooth-sample estimates are weak.**
* **The held-out evaluation (section 8b)** covers 18 entries on 5 unseen cases with the morning's methods; the
  adopted changes were re-checked on 4 of those cases (sections 3, 5 and 8c), not all 18 entries.
