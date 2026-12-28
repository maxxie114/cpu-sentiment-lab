# Archived SST models on IMDb

User-requested follow-up to the 30-model SST evaluation. CPU-only local run;
no Hyperagent, training, tuning, model selection, or purchases.

Score all 30 frozen Safetensors checkpoints on all 25,000 official IMDb test
reviews, using the pinned revision and SHA-256 already recorded by the project.
Freeze all models and evaluation settings before reading examples or labels.
Use each model's native 64-token input (62 content tokens plus special tokens),
raw review text, standard uncased WordPiece tokenization and right truncation.
No review chunking, vote ensemble or learned aggregation is introduced.

Report every endpoint and the equal-weight mean across ten models per treatment.
Repeated predictions of the same reviews are not independent samples. A lower
transfer score does not contradict an IMDb-trained full-review baseline's score.
The historical IMDb baseline is 22,993/25,000 = 91.972%, but is not retrained here.
This is a domain-transfer diagnostic, not a fresh project-level holdout: IMDb's
test results were already used in the earlier research history. No promotion
or hyperparameter selection follows this evaluation.

Source and model commitments are saved privately before any forward pass.
Each endpoint is run once, with finite-logit and independent correct-count checks.
The script refuses a repeated run by exclusively creating its freeze marker.
A partial run is preserved and requires explicit recovery rather than silent replay.
