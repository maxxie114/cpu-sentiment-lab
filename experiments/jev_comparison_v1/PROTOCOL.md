# Jev sentiment comparison

User authorized use of the existing chatbot Jev API key for a sentiment
comparison. The key is read over the already authorized SSH connection into
memory only, never logged, written to disk, passed in command-line arguments,
or committed. Only public benchmark text and the fixed question go to TypeSafe.
Gold labels, credentials, bot chats and other files are not included in requests.

A synthetic positive sentence confirmed API access and resolved the chatbot's
`jev-latest` alias to **jev-1.14.0**. Pin that version for every benchmark call.
Do not change the prompt, model, sample, or thresholds based on results.

- SST: all 6,047 original training-root sentences, with data/order commitments
  checked against the previous frozen evaluation. Compare with saved two-seed
  Transformer decisions on the same sentences and the existing lexical baselines.
- IMDb: 1,000 rows, 500 per class, chosen by lowest SHA-256 of the prespecified
  salt plus row index within each class. Freeze row IDs before Jev inference.
- IMDb has two conditions: full raw review and a raw-text prefix whose token IDs
  exactly match the Transformer's first 62 content WordPieces. Score both against
  the existing Transformer predictions for those exact 1,000 rows.
- One positive/negative Choice question, zero examples, no fine-tuning. No labels
  are sent. Preserve every returned decision and report coverage and errors.
- Eight workers, at most eight requests/second, two attempts maximum per case.
  Honor Retry-After, stop on authentication/payment errors, at most 16,100 attempts
  and 20 million reported input tokens. The token ceiling is approximately $0.84
  at the published $0.042/M input-token rate; it is not a provider billing lock.
- Save results incrementally. An explicit resume skips saved rows; never silently
  rerun successful decisions. Errors count as wrong in the primary denominator.
- No Hyperagent use, model training, fallback provider, purchases or top-ups.

This is a pretrained API model comparison, not a from-scratch training comparison.
Jev's training data and benchmark overlap are unknown. The SST folds and IMDb test
have already informed the project's research history. The sampled IMDb estimate
must not be presented as a full 25,000-review Jev score. Repeated Transformer
predictions on a review do not create independent examples. Full-review and prefix
conditions separate available-input effects for Jev, but do not isolate architecture.

[Official model IDs and pricing](https://docs.typesafe.ai/models), checked December
28, 2026. The promotional Jev 1.16 rate does not apply to this pinned 1.14 run.

Use the isolated final-evaluation Python environment. Set the SSH host using
JEV_CREDENTIAL_SSH_HOST, then run run.py prepare, run, and report with --archive,
--imdb and --out pointing to the private local artifact directories. The frozen
question, source hash, selected row IDs, token accounting and aggregate results
are publishable; secrets and row-level benchmark text remain outside git.
