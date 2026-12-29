# Common patterns, input-routed specialists, and specialist compression

Frozen before training. Local Jetson only, no paid APIs or new pretrained models.
The preceding standalone phrase Transformer scored 22,990/25,000 IMDb and
1,455/1,821 SST. The classical teacher scored 22,993 and 1,439. These known,
reused benchmarks motivate this adaptive study; no test errors enter training.

## Hypotheses and limits

1. Authored sentiment patterns shared across short and long text may teach useful
   invariances beyond imitating movie-review style. Generate 10,000 weakly labelled
   examples across direct evaluation, contrast, negation, changed expectations and
   irrelevant context, with both polarities and 0/2/12 neutral context sentences.
   These are template combinations, NOT 10,000 independent human judgments or
   LLM-generated diverse examples. Explicit final judgments make labels interpretable
   but may enable shortcuts. Never claim general linguistic understanding from them.
2. Two dense specialist heads on one shared attention backbone may resolve domain
   tradeoffs. Expert 0 gets extra SST supervision, expert 1 extra IMDb supervision.
   A learned soft gate sees only the representation, never a dataset ID at inference.
   Both heads run. This is a small dense mixture, NOT sparse billion-parameter MoE,
   an ensemble of separately pretrained Transformers, or an oracle domain router.
3. Compressing the better validation-ranked specialist mixture into one head may
   retain complementary behavior without multiple heads at inference. The specialist
   supplies training targets only. This is output distillation, not arithmetic
   merging of incompatible architectures or a claim of lossless model fusion.

The existing phrase tokenizer loses global order beyond trigrams. This experiment
does not remove that architectural limitation. Teacher training-derived vocabulary
and old supervision are inherited; no teacher runs at inference.

## Fixed matched study

Start every arm from parent SHA
`9e18e8e264775b777da22dbcf705dd356d87e3e98fd0c66adefb76b72fc77b1e`.
Clone its classification head to initialize one or two heads; initial predictions
must match the parent. Routing starts uniform. Fine-tune the shared backbone.

Four arms: control (one head, real replay); patterns (one head plus patterns);
experts (two heads, real replay); combined (two heads plus patterns).
Then a fifth compression arm starts from the same parent, one head, with the
better of experts/combined as frozen training-only teacher. Choose that teacher
using worst per-domain validation gain over classical, then mean accuracy, loss,
and arm name. If combined wins, compression also uses patterns. No endpoint search.

Each arm: seed 20270102, 1,000 updates, AdamW, backbone LR 0.00002,
head/router LR 0.0002, weight decay .001, clip 1, BF16 training and FP32 evaluation.
Each update replays 16 SST roots + 16 SST phrases + 16 IMDb gold + 16 IMDb pool.
Base loss: BCE(gold where available, otherwise teacher soft label) +
1.0*MSE(logit, clipped classical margin [-8,8]). Two-head arms add
0.1*BCE(correct-domain head, target) + 0.02*CE(router, training domain).
Pattern arms additionally use 16 synthetic examples and 0.10*mean BCE on their
weak labels. Compression adds 0.5*MSE(student logit, frozen specialist mixture
logit) on real examples. Same real-data schedule across arms; synthetic data do
not replace real replay. No per-feature auxiliary targets or heads are needed.

Save steps 500/750/1,000. The ONE candidate per arm is their equal float64
parameter average cast to float32. Weight averaging is within aligned trajectories;
it does not average unrelated independently initialized models. All weights retained.
Maximum 45 minutes overall, 30% CUDA allocator budget, two CPU threads.

## Data and selection boundaries

Generate 2,000 diagnostic examples using held-out sentence templates. Exclude exact
text and token-set overlaps with synthetic training and real development; reject
contradictory token-equivalent synthetic labels. Report retained counts. Synthetic
templates, vocabularies and semantic families remain related: this is a diagnostic,
not a new independent natural-language benchmark. Score family and length slices.
These synthetic scores never select the official-test candidate.

Eligibility requires IMDb >=2,873/3,078 and SST >=702/872 on development. Rank
eligible candidates by minimum per-domain gain over classical teacher, then mean
accuracy, lower mean loss, then arm name. At most ONE candidate receives official
test evaluation after its weights are hashed and nomination saved. If no candidate
qualifies, do not open tests. Strict success remains >22,993 IMDb AND >1,439 SST.
Do not replace the existing model based on an average alone. Reused validation
and test benchmarks make this adaptive research, not fresh confirmatory evidence.

References: [CheckList](https://aclanthology.org/2020.acl-main.442/),
[Mixture of Experts](https://arxiv.org/abs/1701.06538),
[distillation](https://arxiv.org/abs/1503.02531). These inspire the hypotheses;
this lightweight study is not a reproduction of their published results.
