# AI Detective — independent AML research project

This project uses the official AwA2 binary class-attribute knowledge base to simulate question-answer episodes for known animal classes. Training and evaluation use the attribute matrix and simulated replies. Animal portraits in the game are display assets. M0 random and M1 greedy information gain stop at a fixed posterior threshold (0.95) or budget. M2 progress-only Q-learning, M3 posterior-aware Q-learning, M4 entropy-shaped Q-learning, M5 noise-aware entropy-shaped Q-learning use ranked information-gain actions (top five plus stop). M5 also incorporates unknown-answer frequency in the state. Thus M2 is a ranked-action baseline, not an unrestricted Q-learning policy. M5 receives the configured simulated noise rate, an oracle assumption; it does not estimate unknown real-world noise. Report these distinctions and simulated evaluation limitations. The state is approximate, not a complete Markov state. The attribute matrix is shared between training and evaluation; independent response episodes test known classes only. M4 vs M5 changes both likelihood and state, not a single-factor ablation. The fixed threshold is not tuned. All methods use the same evaluation response episodes; metrics are descriptive across seeds. The completed experiment includes 120 runs. Find the measured results in analysis/summary.csv and the illustrated proposal and slides in Submission/.

## KMUTT SLURM setup
From your home directory create `ai_detective/{src,slurm,app,tests,datasets,results,analysis,logs}` and drag each file into its matching folder. Keep requirements.txt and README.md in the project root.

```bash
# Run from the project root on the university login node.
cd ~/ai_detective
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p datasets results analysis logs
python src/prepare_data.py
python -m unittest discover -s tests -v
sbatch slurm/smoke.sbatch
```
If the download fails, manually download AwA2-base.zip from https://cvml.ista.ac.at/AwA2/ and drag it into datasets, then run `python src/prepare_data.py --archive datasets/AwA2-base.zip`. The downloader requires the original archive containing classes.txt, predicates.txt and predicate-matrix-binary.txt. The URL was not live-tested here.

```bash
# After the smoke job succeeds, pilot four noise levels.
EPISODES=1000 EVAL_EPISODES=300 RESULTS_DIR=pilot_results sbatch --array=0,30,60,90 slurm/experiments.sbatch
# Only after checking pilot runtimes, errors and results:
python src/aggregate.py --results pilot_results --out pilot_analysis --expected 4
# Full experiment: 120 jobs, four learned policies per job.
sbatch slurm/experiments.sbatch
# After all 120 jobs complete:
python src/aggregate.py --expected 120
```
The full run is ambitious; if pilot timing is excessive, use `EPISODES=10000 EVAL_EPISODES=1000 sbatch --array=0-119%8 slurm/experiments.sbatch` instead, documenting the changed scope. Do not mix pilot and final results. CPU partition and limits are based on the previous project; confirm them on the cluster.

## Local interactive game
From the project root on this Mac, run:

```bash
# Use the project environment to open the updated interactive game.
.venv/bin/python -m streamlit run app/app.py
```

The default is M5 with 10% simulated flips and 10% unknown replies during training (seed 11). Open the sidebar to switch policy or configuration. Think of an animal from the supported list and answer each question. The app shows the conversation and final prediction. The giraffe, moose, tiger and cow have bundled illustrative portraits. Other animal photos use Wikipedia when available. Offline games can finish without a photo. Feedback stays in the current session.

Open the individual files in Submission/ for the latest materials. The rehearsal video has timed captions and no narration.
# AI-Detective
