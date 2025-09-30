Vocal Tract Biometrics 

Overview
This project is a lightweight, prototype focused on vocal-tract parameter modeling and evaluation. Instead of voiceprints from raw audio, we generate person-specific anatomical proxies (e.g., vocal tract length, formant statistics, nasal coupling, glottal settings) and train a small classifier for subject verification/identification. The emphasis is on the concept and measurement pipeline, not on processing real audio.

Intuition
- Even if a person mimics voice timbre or prosody, they cannot mimic the exact physiology of the vocal tract. We simulate stable, person-specific anatomical proxies and train recognition on those instead of acoustic waveforms.

Outputs (exactly 5 files)
Running the pipeline produces the following five files under outputs/:
1) subjects_overview.csv: Per-subject simulated parameters and summary features.
2) verification_trials.csv: 5 verification trials with scores and labels.
3) confusion_matrix.png: Confusion matrix for multi-class identification.
4) roc_curve.png: ROC curve for verification with AUC.
5) report.txt: Concise metrics summary to cite.

Dataset Reference (not used, cited only)
- Name: VCTK Corpus (Centre for Speech Technology Research, University of Edinburgh)
- Link: https://datashare.ed.ac.uk/handle/10283/3443
- Usage here: Referenced for context; no samples are downloaded or used. All results are from simulation.

Lightweight Stack
- Python 3.9+ (tested on Linux)
- numpy, pandas, scikit-learn, matplotlib

Quickstart
1) Create a virtual environment (recommended)
   python3 -m venv .venv
   source .venv/bin/activate

2) Install deps
   pip install -r requirements.txt

3) Run the simulated pipeline
   python run.py

4) Inspect outputs
   ls -1 outputs/

Reproducibility
- The pipeline uses a fixed random seed by default; change SEED in run.py to vary synthetic subjects and trials.

Citation (example wording for your paper)
“We evaluate a simulated Vocal Tract Biometrics prototype that models person-specific anatomical proxies (vocal tract length, formant distributions, nasal coupling, glottal parameters). No real audio or third-party data is used; priors are informed by public corpora (e.g., VCTK) but all experiments use synthetic parameters only.”


