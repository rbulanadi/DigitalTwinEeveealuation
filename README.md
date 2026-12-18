# Submission: AFM Digital Twin Hackathon, problems 1-5

One script per problem. Put your API key in API_KEY at the top of each submit_pN.py (or set $AFM_KEY),
choose the sample, probe and scan size on the twin, then run (afm_client.py is included):

    python submit_p1.py    # best image under the 10 nN cap
    python submit_p2.py    # stable repulsive mode at the lowest force
    python submit_p3.py    # fastest attractive-mode scan
    python submit_p4.py    # self-tuning integral gain, line by line
    python submit_p5.py --h5 images.h5 [--h5 ...]    # blind tip estimation from given image files (no scanning)
    python submit_p5.py --run RUN_ID [--run ...]     # ... or from existing image runs on the twin

The method for each problem, the evidence from the twin and the known limitations are in SUBMISSION_REPORT.md.
One entry per problem: these five scripts are the whole submission.

Each prints its progress and a final line `RESULT {json}` (also saved as result_pN.json): the final image's
run id, the settings used and timings; for problem 5 the tip estimate.

Channels: the scripts read only what a real microscope has: Height, Amplitude, Phase and Deflection (and the
probe's spring constant from the settings). They never read Truth, MaxForce, MinForce or NormMean.

Force safety without MaxForce: force_model.joblib judges each scan line from a summary of its Amplitude, Phase,
Deflection and Height (lowest relative amplitude, phase dips, deflection swings, steepest slope) and the probe's
spring constant: a gradient-boosted classifier trained on 100 runs of the twin (6,142 lines), where MaxForce was
used as the label for training only (see train_force_lines.py). On held-out runs it flagged 84 % of the lines
above 8 nN and all lines between 4 and 8 nN, with false alarms on 0.2 % of safe lines. A flagged line makes the
search back off at once; final images are watched line by line and retaken more gently (more lines, lighter
tapping, higher gain) if a line is flagged. The search also walks cautiously (smaller steps as force rises, never
firmer than a setting that was flagged), which covers part of the lines the estimate misses.

Packages: numpy, scipy, scikit-learn (the version used to train force_model.joblib: see below), joblib, requests.

Trained with scikit-learn 1.8.0.
