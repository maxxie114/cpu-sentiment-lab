[Reading index](../CHRONOLOGICAL_RESEARCH_INDEX.md) · [Complete report](../CHRONOLOGICAL_RESEARCH_REPORT.md)

<a id="verified-git-timeline"></a>

# Appendix A. Verified publication timeline and complete method crosswalk

The following 74 milestones follow the main branch’s **first-parent integration order**, verified from Git at the evidence cutoff. Times are PST, not the UTC activity times in the main narrative. A merge can contain work performed earlier or concurrently. A pre-fit milestone is not counted as another trained model; a resumed run is not a fresh independent run. Source links point to the final archived edition, which may include later corrections. The manifest separately records each document’s last modification.

| # | Integrated, PST | Milestone | Status | Commit |
|---:|---|---|---|---|
| 01 | 2026-12-26 00:54:31 | [The initial contract: a small CPU classifier](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-01) | Protocol | [6a306b6](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6a306b608eb71197ee9f5809641237b363b1db45) |
| 02 | 2026-12-26 01:16:24 | [First measured baseline, scratch model and pretrained comparison](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-02) | Completed; baseline competitive | [34fac9f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/34fac9f875958756cf2ba27425edf8529f850a39) |
| 03 | 2026-12-26 01:21:51 | [Reward refinement and categorical GRPO-style objectives](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-03) | Negative at matched endpoint | [3ed2cad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3ed2cadd4f4adf161238a4b96b83a8d0cf68bdc7) |
| 04 | 2026-12-26 11:28:27 | [More labeled phrases: the first clear scratch improvement](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-04) | Improved; secondary benchmark | [a69418a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a69418a8fcb81e4a32477b241f2cd8e04977e576) |
| 05 | 2026-12-26 12:53:38 | [Logit distillation from a strong sentiment teacher](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-05) | Dev gain; no test gain | [e03c313](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e03c313d48a6399d75e97e18b42798b2d028ea22) |
| 06 | 2026-12-26 14:20:35 | [Larger students, hidden-feature transfer and auxiliary continuation](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-06) | Recommended checkpoint produced; attribution limited | [2cd38aa](https://github.com/maxxie114/sentiment-transformer-experiment/commit/2cd38aacb3177b68aa14ce6c3bc8e4e2584ed970) |
| 07 | 2026-12-26 14:48:32 | [Renaming the portfolio project](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-07) | Repository change; no experiment | [e3c4d26](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e3c4d26f695edaf608ece7d00592f04f665a7ef0) |
| 08 | 2026-12-26 15:27:25 | [Parallel questions: SST continuation, IMDb review models and Yelp transfer](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-08) | IMDb success; SST target unresolved | [902282f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/902282f9f1fa9fbfcf6eca25c97c7629fb1bd4c1) |
| 09 | 2026-12-26 15:33:09 | [Selecting high-confidence teacher examples](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-09) | Exploratory positive signal | [76de68d](https://github.com/maxxie114/sentiment-transformer-experiment/commit/76de68dad62fada3018a7b392773b9955956966c) |
| 10 | 2026-12-26 15:59:17 | [Replaced-token pretraining and sentiment-tree pairs](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-10) | Pretext null; tree-pair effect small | [70796dd](https://github.com/maxxie114/sentiment-transformer-experiment/commit/70796ddab652b19654f06e84d6118f91a12c8cd3) |
| 11 | 2026-12-26 16:42:23 | [Local order, hard-example selection, interpolation and counterfactual pairs](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-11) | Mixed exploratory results; no promotion | [8319200](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8319200a640e86ea1cffd9a2104bbc04c539e96b) |
| 12 | 2026-12-26 17:07:48 | [Dropout consistency and frozen-self anchoring](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-12) | No R-Drop accuracy gain | [560b912](https://github.com/maxxie114/sentiment-transformer-experiment/commit/560b912c4540922d9a6acc53db7209689931c095) |
| 13 | 2026-12-26 17:14:37 | [Replacing the student anchor with the original teacher](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-13) | Negative comparison | [d643b40](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d643b40a72d4178d0cf3c4af6f867e93987b899a) |
| 14 | 2026-12-26 17:24:30 | [Supervised contrastive geometry](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-14) | Negative comparison | [a4bcb5a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a4bcb5a6f2f6bb12ba5a2fe3dd4545e69bb672b5) |
| 15 | 2026-12-26 17:32:12 | [Instance contrastive learning: two views of one sentence](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-15) | Seed-sensitive exploratory signal | [aa815c0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/aa815c07f3b5053ba3278527ecf9080bb2fc43f4) |
| 16 | 2026-12-26 17:48:47 | [Replicating instance contrastive continuation](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-16) | Small, uncertain gain | [95f2f57](https://github.com/maxxie114/sentiment-transformer-experiment/commit/95f2f57f8b29b8be302999b1422df8433d944ac0) |
| 17 | 2026-12-26 18:00:47 | [Testing instance loss on a different lineage](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-17) | Negative cross-lineage result | [cc72e3e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/cc72e3eb486351b0b58f19096222b43c459eac0c) |
| 18 | 2026-12-26 18:37:36 | [True sibling composition versus swapped siblings](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-18) | Small, uncertain effect | [258e6c5](https://github.com/maxxie114/sentiment-transformer-experiment/commit/258e6c557e92dc7ed765a2070482914de6c11ee3) |
| 19 | 2026-12-26 18:52:14 | [Human phrase labels versus teacher phrase targets](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-19) | No clear winner | [fb4e396](https://github.com/maxxie114/sentiment-transformer-experiment/commit/fb4e39632403f4f483fc4188856e30cc11e71e50) |
| 20 | 2026-12-26 19:04:18 | [A fixed mixture of four training-target sources](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-20) | Negative result | [e5f26b0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e5f26b0c51f32d56197a3a3c146a69f2bd563463) |
| 21 | 2026-12-26 19:27:51 | [Broader phrase coverage, failed feasibility and a reduced design](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-21) | Small gain with substantive caveats | [122ba7c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/122ba7ccb8c4cc6204110847d99f65b92029338f) |
| 22 | 2026-12-26 19:48:09 | [Symmetric screening of old and broad phrase sources](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-22) | Negative follow-up; metadata corrected | [5f2e013](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5f2e01335e2dd8de38516bb241c63e19dee32cd4) |
| 23 | 2026-12-26 20:04:12 | [Two-checkpoint parameter averaging](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-23) | Negative result | [8300039](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8300039993b851443c2954937e7c1fd6b98653f7) |
| 24 | 2026-12-26 22:25:59 | [Fresh initialization instead of repeated continuation](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-24) | Pre-fit protocol | [4ce0c21](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4ce0c21e4723af19c5e2ccc3e56fd97d59646a8a) |
| 25 | 2026-12-26 22:57:19 | [Full-root continuation with starting-point regularization](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-25) | Small positive paired effect; target unmet | [a4ba317](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a4ba317b3d4a018e1f917f5d008e29396cc2f58a) |
| 26 | 2026-12-26 23:00:28 | [A frozen-study evaluator and independent arithmetic audit](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-26) | Evaluation infrastructure | [c1be6c1](https://github.com/maxxie114/sentiment-transformer-experiment/commit/c1be6c1343146baf134de4e0384792067c057bcb) |
| 27 | 2026-12-26 23:42:40 | [Investigating the teacher–student transfer gap](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-27) | Diagnostic; not an accuracy experiment | [b3e4a8f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/b3e4a8f8afa4064ef2e2aa16c3e14462c683e1f2) |
| 28 | 2026-12-27 00:01:55 | [Designing aligned versus rotated confidence targets](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-28) | Source and tests only | [a2bea34](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a2bea345b17485e0a928ad15e02e09566f14d388) |
| 29 | 2026-12-27 00:59:40 | [Nine fresh students: replay, rescored edits and annealing](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-29) | Negative editing result | [7169511](https://github.com/maxxie114/sentiment-transformer-experiment/commit/71695111b6dadce193b4892c6a15efe1fc6c58d2) |
| 30 | 2026-12-27 01:02:38 | [Binding confidence continuations to audited parents](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-30) | Execution lock | [6d0a9dc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6d0a9dccb8ca409b58f645b1b3c36b3c1e73c313) |
| 31 | 2026-12-27 01:15:21 | [Confidence assignment changes probabilities more than accuracy](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-31) | Near-zero accuracy effect | [4564626](https://github.com/maxxie114/sentiment-transformer-experiment/commit/456462629b6a86a7aaff0e3dddc6752123fa8b72) |
| 32 | 2026-12-27 01:21:49 | [Doubling contextual depth](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-32) | Pre-fit capacity test | [0f57a09](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0f57a097312345c3d955652bff3807764933c832) |
| 33 | 2026-12-27 01:59:42 | [Six-block recovery at update 2,990](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-33) | Operational interruption | [3615885](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3615885d20b11f94f1a2c648ac60beeebc106ce6) |
| 34 | 2026-12-27 02:12:57 | [Completing the first six-block seed](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-34) | Training complete; not yet panel result | [a24dae4](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a24dae4dd4ca7d5e9f056c6319a0c2a8bbebb86c) |
| 35 | 2026-12-27 03:21:38 | [Six blocks versus three: more cost, lower mean accuracy](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-35) | Negative capacity result | [240defb](https://github.com/maxxie114/sentiment-transformer-experiment/commit/240defb23f1a42e6c63b02d515eb6a67e5f3962c) |
| 36 | 2026-12-27 03:30:09 | [Separating token identity from teacher context](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-36) | Training-only diagnostic and protocol | [065b027](https://github.com/maxxie114/sentiment-transformer-experiment/commit/065b027dcb10b0cadfacdf9113975a41918dc514) |
| 37 | 2026-12-27 04:10:56 | [First two type-context runs completed](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-37) | Execution milestone | [e917d65](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e917d650a317b190d88991aa099e69eb0d7a56bb) |
| 38 | 2026-12-27 04:36:06 | [Type-context correction fails to improve the mean](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-38) | Negative representation intervention | [70c28e8](https://github.com/maxxie114/sentiment-transformer-experiment/commit/70c28e8727b61f60e8b9071f49f994c409448374) |
| 39 | 2026-12-27 04:44:23 | [Vocabulary-only lexical priming before the task](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-39) | Pre-fit optimization intervention | [43f0a33](https://github.com/maxxie114/sentiment-transformer-experiment/commit/43f0a33c31bc41bfd00e7914ff309501dcdc0cf7) |
| 40 | 2026-12-27 04:48:00 | [Why the lexical objective looked poorly transferred](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-40) | Training-only diagnostic | [873cac2](https://github.com/maxxie114/sentiment-transformer-experiment/commit/873cac2389f19f4e83a097ca2351a7c9ea7d720d) |
| 41 | 2026-12-27 05:23:22 | [Lexical priming completes two seeds](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-41) | Execution milestone | [4340bea](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4340bea844da76ac6aaeef1ccce17d8fd8ea3fd7) |
| 42 | 2026-12-27 05:50:45 | [Full teacher embeddings versus a PCA projection](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-42) | Training-fold linear diagnostic | [966c24e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/966c24e18fced509ac59845993c1e94206a05859) |
| 43 | 2026-12-27 05:55:43 | [Priming and lexical transport: better geometry, limited accuracy](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-43) | Small uncertain gains; exploratory high-water mark | [f17cf9c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/f17cf9c96460cec8341110a42dc0677a3466790c) |
| 44 | 2026-12-27 06:00:05 | [A synthetic connective interaction the teacher understood](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-44) | Behavioral screen passed | [9e5fd0a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/9e5fd0aac217af8f5cf8f82fc4e8de763c10398c) |
| 45 | 2026-12-27 06:04:29 | [Transferring connective interaction with an ablated control](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-45) | Pre-fit behavioral intervention | [8ef9099](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8ef9099205ff7ac2f1f0a9fa9a8329da92342caf) |
| 46 | 2026-12-27 06:14:12 | [The behavior transfers, but real-sentence accuracy declines](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-46) | Behavioral success; classification failure | [bc0d277](https://github.com/maxxie114/sentiment-transformer-experiment/commit/bc0d2778ceac9d2da95cc24db807dfde81bcb704) |
| 47 | 2026-12-27 06:18:59 | [Cached error overlap and parameter displacement](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-47) | Diagnostic; no new inference | [630f804](https://github.com/maxxie114/sentiment-transformer-experiment/commit/630f8046e3b2a5e5f6d60650f0f725d541ff61a7) |
| 48 | 2026-12-27 06:22:29 | [Centering the learned contrast back on the parent](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-48) | Negative primary result | [a8cc38b](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a8cc38b9dc476a813af8cc3867a595cbed4d8701) |
| 49 | 2026-12-27 06:25:26 | [Phrase containment exposes a weakness in internal evaluation](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-49) | Training-only exposure audit | [e57577a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be) |
| 50 | 2026-12-27 06:29:35 | [A matched Transformer phrase-exposure experiment](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-50) | Pre-fit structural test | [6791e35](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e) |
| 51 | 2026-12-27 06:49:47 | [The apparent 90% result is a phrase-exposure effect](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-51) | Diagnostic success; not target achievement | [d4576bd](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d4576bd8d7ccb67e6a6667cd2b792f6d06c260d0) |
| 52 | 2026-12-27 06:55:30 | [When the exposed phrase disagrees with the whole sentence](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-52) | Mechanistic diagnostic | [aee1c99](https://github.com/maxxie114/sentiment-transformer-experiment/commit/aee1c99b8c574183f86799b1c51709fd3d0d8004) |
| 53 | 2026-12-27 06:58:34 | [Character spelling features fail the ordinary-baseline gate](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-53) | Screen rejected | [ec06aad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/ec06aad035136d7a5a2d442ff494e7cb46848fd5) |
| 54 | 2026-12-27 07:01:53 | [Equalizing phrase-family influence](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-54) | Pre-fit weighting rule | [3e6021c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3e6021c66f8cfbc42974dc6b6cce2710fae225c0) |
| 55 | 2026-12-27 07:05:19 | [Family weighting lowers loss but fails accuracy criteria](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-55) | Negative pilot | [0c0cac3](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0c0cac3bf3081a675e21d0b73704a3edc2c4d5d5) |
| 56 | 2026-12-27 07:10:41 | [What would count as independent 90% evidence?](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-56) | Planning calculation; no data collection | [948890e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/948890e74a5945fbd65f2ff2b228c582a4eb2dcf) |
| 57 | 2026-12-27 07:13:59 | [Sharing lexical structure inside a compact Transformer](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-57) | Pre-fit parameterization | [7d0295e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/7d0295e2a009c23de7d463c5e0ed59e3378f09cc) |
| 58 | 2026-12-27 07:19:05 | [Lexical sharing beats rotation, but not by enough over ordinary training](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-58) | Screen rejected | [713472d](https://github.com/maxxie114/sentiment-transformer-experiment/commit/713472d52c57a1c3686ae58a248b91224236dfe0) |
| 59 | 2026-12-27 07:29:25 | [A lexical teacher contains useful signal beyond the compact student](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-59) | Positive diagnostic gate | [4a9514a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4a9514afc9c98bb523fe7a6f149c03ba891e8155) |
| 60 | 2026-12-27 07:33:01 | [Nested lexical cross-fitting for a standalone student](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-60) | Pre-fit transfer protocol | [59f6bdc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/59f6bdc906c650b332a5fa29e8d3146dc1ef3ef9) |
| 61 | 2026-12-27 07:38:06 | [Nested lexical supervision passes the pilot](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-61) | Positive internal result | [5ab90ad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5ab90ad67a707bc23f84482186c55eadfc0fcf1d) |
| 62 | 2026-12-27 07:45:31 | [Replicating across the other four folds](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-62) | Pre-fit replication | [5434751](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5434751dbc3ecc568a87c6356d404b96e2be99ce) |
| 63 | 2026-12-27 08:14:41 | [Nested lexical supervision replicates across four folds](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-63) | Positive internal replication | [4b12a90](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4b12a900828208d70007c24751f231642c8a600b) |
| 64 | 2026-12-27 08:22:16 | [Does the gain mean imitation of one specific lexical rule?](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-64) | Cached diagnostic; mechanism qualified | [e224022](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e224022160b532f5096a3fb0729e37a88970c3c1) |
| 65 | 2026-12-27 08:25:13 | [Keeping target values but changing their ranking](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-65) | Pre-fit ordering comparison | [9ffb2b0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/9ffb2b02482f065bd0ddc7ea7ab831b224ac1c28) |
| 66 | 2026-12-27 08:29:54 | [Plain ranking and ratio ranking essentially tie in observed accuracy](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-66) | Negative improvement test | [1d0c866](https://github.com/maxxie114/sentiment-transformer-experiment/commit/1d0c8662970edacfc3aeef4395048242365610f2) |
| 67 | 2026-12-27 08:34:50 | [Where does nested supervision help: familiar versus novel word pairs?](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-67) | Cached subgroup analysis | [84b8eda](https://github.com/maxxie114/sentiment-transformer-experiment/commit/84b8eda6ce17768d90fd02d17484e06b24d47b1e) |
| 68 | 2026-12-27 08:37:59 | [Connected components reveal residual structural dependence](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-68) | Structural audit and new split design | [43605a7](https://github.com/maxxie114/sentiment-transformer-experiment/commit/43605a74026e17f1dd0199575c90d375c7b3b2f1) |
| 69 | 2026-12-27 08:43:24 | [Checking whether one component explains the replicated gain](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-69) | Positive sensitivity result; not new validation | [dfd65e8](https://github.com/maxxie114/sentiment-transformer-experiment/commit/dfd65e85cb07407d85b1c2458b41cd815cc87a89) |
| 70 | 2026-12-27 08:50:58 | [Whole-component grouping lowers lexical performance](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-70) | Diagnostic loss under stricter rosters | [dffd0dc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/dffd0dc11a2e12a8bcf54f9d309cc90727742b3c) |
| 71 | 2026-12-27 08:56:49 | [Restoring rootless components recovers only part of the loss](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-71) | Limited diagnostic recovery | [e50d8b2](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e50d8b2da2fedc06e0b884f7a09d1f983f714786) |
| 72 | 2026-12-27 09:01:34 | [Full grouped-student preflight: structurally ready, storage blocked](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-72) | Engineering preflight; no real fit | [30daefc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/30daefcdcd11c7f633acd50d1b2cfbdfe4324640) |
| 73 | 2026-12-27 09:08:45 | [A complete grouped execution adapter](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-73) | Synthetic engineering success | [3a5c1d7](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3a5c1d7ad18034b3b931ebfbf2c5a95983bddea6) |
| 74 | 2026-12-27 10:40:21 | [Production training completes; cancellation, export and archival delivery](../CHRONOLOGICAL_RESEARCH_REPORT.md#milestone-74) | Completed and archived; accuracy unknown | [ebf62d6](https://github.com/maxxie114/sentiment-transformer-experiment/commit/ebf62d67ba1bbbdd0b63fb111078308b07d82064) |

<a id="milestone-01"></a>

## A.01. The initial contract: a small CPU classifier

**Integrated:** 2026-12-26T00:54:31-08:00 (PST). **Status:** Protocol. [Commit 6a306b6](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6a306b608eb71197ee9f5809641237b363b1db45).

The original goal was a public portfolio experiment with real training, reproducible evaluation and a usable sentiment interface. The proposed 100 M scale was a ceiling; hardware benchmarking would decide the actual size. Three candidates were required: a strong lexical baseline, a randomly initialized Transformer and a pretrained small BERT. This distinction matters because the later ambition of 90–100% accuracy did not erase the requirement to identify imported knowledge. The protocol also required reporting failures, seeds, latency and uncertainty, not just selecting a best-looking number.

**Primary records in this milestone:**

- [docs/experiment-protocol.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/experiment-protocol.md)

<a id="milestone-02"></a>

## A.02. First measured baseline, scratch model and pretrained comparison

**Integrated:** 2026-12-26T01:16:24-08:00 (PST). **Status:** Completed; baseline competitive. [Commit 34fac9f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/34fac9f875958756cf2ba27425edf8529f850a39).

The first result established the reference point for the entire project. TF-IDF plus logistic regression reached 81.33% test accuracy, fine-tuned BERT 81.27%, and the scratch Transformer 78.64%. The lexical model got one more test example right than BERT. Development selection nevertheless favored BERT at 81.65%, so selecting it before the test was coherent with the recorded rule. The scratch model used 1,295,874 parameters and peaked at 77.41% dev. This was not a fair estimate of pretraining alone: architecture, tokenizer, size and upstream data all differed. The 479.9 seconds of timed fitting/benchmark steps are execution measurements, not a Hyperagent bill. The included error probes show why a binary classifier with a high softmax score is not a reliable conversational assistant.

**Primary records in this milestone:**

- [docs/DATA_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/DATA_CARD.md)
- [docs/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/MODEL_CARD.md)
- [reports/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/RESULTS.md)
- [reports/commands.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/commands.md)
- [reports/local-review.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-review.md)
- [reports/protocol.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/protocol.md)

<a id="milestone-03"></a>

## A.03. Reward refinement and categorical GRPO-style objectives

**Integrated:** 2026-12-26T01:21:51-08:00 (PST). **Status:** Negative at matched endpoint. [Commit 3ed2cad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3ed2cadd4f4adf161238a4b96b83a8d0cf68bdc7).

The first attempt to improve the trained scratch model changed the objective rather than the corpus. Continued CE, pure GRPO-style updates, a faster GRPO variant and GRPO plus CE all started from the same frozen weights. Three paired seeds and 346 final optimizer updates made the endpoint comparison meaningful. Continued CE averaged 77.56% dev; pure GRPO 76.95%; both faster GRPO and GRPO+CE 77.37%. A selected intermediate faster-GRPO checkpoint reached 77.87%, but that did not overturn the final-budget result. The reward was derived from already available labels. With 93.69% zero-variance reward groups in the faster arm, sampling often supplied little within-group learning signal. This was an actual reward-learning trial with a negative primary result, not an untried suggestion to “use RL.”

**Primary records in this milestone:**

- [docs/reward_design.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/reward_design.md)
- [reports/rft/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/RESULTS.md)
- [reports/rft/local-review.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/rft/local-review.md)

<a id="milestone-04"></a>

## A.04. More labeled phrases: the first clear scratch improvement

**Integrated:** 2026-12-26T11:28:27-08:00 (PST). **Status:** Improved; secondary benchmark. [Commit a69418a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a69418a8fcb81e4a32477b241f2cd8e04977e576).

The next intervention attacked data scarcity. The recipe expanded 6,920 roots to 67,079 deduplicated labeled phrases and roots and added consolidation on full sentences. The revised roots-only control reached 77.29% dev, whereas the expanded recipe averaged 81.61% over three seeds. The frozen median seed scored 80.29% on the previously used test. This is the clearest early practical improvement, but it combines supervision coverage and additional optimizer work; it does not isolate a better architecture. Training accuracy near saturation while dev lagged also argued against simply fitting the original small corpus longer. The record includes duplicate/conflict filtering and unknown-token counts because these changes altered what information the student could learn.

**Primary records in this milestone:**

- [docs/scratch-plus.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/scratch-plus.md)
- [reports/scratch-plus/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/scratch-plus/RESULTS.md)

<a id="milestone-05"></a>

## A.05. Logit distillation from a strong sentiment teacher

**Integrated:** 2026-12-26T12:53:38-08:00 (PST). **Status:** Dev gain; no test gain. [Commit e03c313](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e03c313d48a6399d75e97e18b42798b2d028ea22).

A 66,955,010-parameter DistilBERT sentiment teacher provided softened targets for randomly initialized 1.31 M students. The study varied teacher weight and temperature, then replicated the selected recipe and a matched CE control. Mean dev rose from 81.61% to 82.15%, but the frozen distilled student scored 79.96% on the secondary test, below CE at 80.29%. The paired difference was −0.33 pp with interval [−1.87,+1.21]. The teacher scored 90.94% dev and 92.26% test. Those figures established a transfer gap, not a promise that a small student could copy the teacher's ability from two output probabilities. The study consumed 23.82 minutes of charged wall compute under its own accounting, separate from agent-token spending.

**Primary records in this milestone:**

- [docs/kd/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/MODEL_CARD.md)
- [docs/kd/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/PROTOCOL.md)
- [docs/kd/RELEASE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/kd/RELEASE.md)
- [reports/kd/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/kd/RESULTS.md)

<a id="milestone-06"></a>

## A.06. Larger students, hidden-feature transfer and auxiliary continuation

**Integrated:** 2026-12-26T14:20:35-08:00 (PST). **Status:** Recommended checkpoint produced; attribution limited. [Commit 2cd38aa](https://github.com/maxxie114/sentiment-transformer-experiment/commit/2cd38aacb3177b68aa14ce6c3bc8e4e2584ed970).

This stage enlarged the student and added projected hidden representations rather than relying only on class logits. Core CE, logit and feature arms were matched, and the report preserves the interrupted CE seed-29 execution instead of pretending it never happened. The feature seed-17 student scored 81.71% on the secondary test versus 80.56% CE and 79.85% logits. Its +1.15 pp comparison with CE had an interval crossing zero. A separately selected IMDb continuation reached 82.76% and became v0.5.0. Its comparator, selection rule, train-internal gate amendment and skipped optional refinement are important: the deployment choice and the primary feature-transfer attribution are different questions. High internal scores around 93% did not imply corresponding original-dev performance because the internal data had different exposure and selection properties.

**Primary records in this milestone:**

- [docs/repr/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/repr/MODEL_CARD.md)
- [docs/repr/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/repr/PROTOCOL.md)
- [reports/repr/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/repr/RESULTS.md)

<a id="milestone-07"></a>

## A.07. Renaming the portfolio project

**Integrated:** 2026-12-26T14:48:32-08:00 (PST). **Status:** Repository change; no experiment. [Commit e3c4d26](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e3c4d26f695edaf608ece7d00592f04f665a7ef0).

The repository was renamed from CPU Sentiment Lab to Sentiment Transformer Experiment. This was a presentation change, not a new model, dataset or training run. Historical module names and local paths can still contain cpu_sentiment or cpu-sentiment-lab. They refer to the same project lineage and should not be counted as separate experiments. No accuracy is associated with this milestone.

This milestone changed repository presentation without adding a standalone scientific result record.

<a id="milestone-08"></a>

## A.08. Parallel questions: SST continuation, IMDb review models and Yelp transfer

**Integrated:** 2026-12-26T15:27:25-08:00 (PST). **Status:** IMDb success; SST target unresolved. [Commit 902282f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/902282f9f1fa9fbfcf6eca25c97c7629fb1bd4c1).

This delivery contains several distinct experiments. Six SST continuation recipes tested replay, anchoring, ordinal labels, dropout and surface detokenization; the best observed original-dev continuation was 81.77%, only one sentence above its 81.65% starting checkpoint. On Yelp sentences that continuation scored 81.30% versus the incumbent's 82.60%. Separately, word/character lexical models, Naive-Bayes-style feature weighting, negation features, pseudo-labeling and sparse neural variants were developed on IMDb reviews. The frozen classical model scored 91.97% and the sparse neural model 91.76% on the official 25,000-review test. This was real >90% performance on a different problem, not the SST Transformer target. Initial tokenizer/serialization failures and memory pressure are recorded as operational failures, with sequential recovery rather than invented successful runs.

**Primary records in this milestone:**

- [docs/research/MODEL_CARD.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/MODEL_CARD.md)
- [docs/research/PROTOCOL.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/PROTOCOL.md)
- [reports/research/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/research/RESULTS.md)

<a id="milestone-09"></a>

## A.09. Selecting high-confidence teacher examples

**Integrated:** 2026-12-26T15:33:09-08:00 (PST). **Status:** Exploratory positive signal. [Commit 76de68d](https://github.com/maxxie114/sentiment-transformer-experiment/commit/76de68dad62fada3018a7b392773b9955956966c).

Two same-sized cohorts of 13,197 cached training snippets were matched by teacher polarity and token-length bins. One used stable random selection; the other preferred larger absolute teacher margins. High-margin selection reached 82.22% original SST dev versus 81.08% for the random control, a ten-sentence gain. Because this was reused dev and a screened starting model, it was a lead for further investigation, not fresh validation. Teacher confidence was a heuristic; the comparison did not establish calibration or guarantee that the easiest teacher examples are always most useful. The later disagreement experiment would test a different selection intuition.

**Primary records in this milestone:**

- [reports/confidence/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/confidence/RESULTS.md)

<a id="milestone-10"></a>

## A.10. Replaced-token pretraining and sentiment-tree pairs

**Integrated:** 2026-12-26T15:59:17-08:00 (PST). **Status:** Pretext null; tree-pair effect small. [Commit 70796dd](https://github.com/maxxie114/sentiment-transformer-experiment/commit/70796ddab652b19654f06e84d6118f91a12c8cd3).

A fresh matched pair tested replaced-token detection on 36,000 unlabeled movie snippets before downstream sentiment training. The pretext task improved its own balanced accuracy, but both resulting students scored 692/872, or 79.36%, on original dev. Thus learning a pretext objective did not automatically improve sentiment. The extra pretext data and compute were not matched to a supervised alternative. A separate parent/child comparison used real tree relationships versus shuffled same-label children: 81.54% versus 81.19%. Its small difference and overlapping error slices did not establish a general compositional solution. The chapter keeps these experiments separate from the earlier confidence-selection result repeated for context.

**Primary records in this milestone:**

- [docs/research/SST_PRETEXT_NEXT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PRETEXT_NEXT.md)
- [docs/research/SST_TREE_PAIR.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_TREE_PAIR.md)
- [reports/pretext/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/pretext/RESULTS.md)

<a id="milestone-11"></a>

## A.11. Local order, hard-example selection, interpolation and counterfactual pairs

**Integrated:** 2026-12-26T16:42:23-08:00 (PST). **Status:** Mixed exploratory results; no promotion. [Commit 8319200](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8319200a640e86ea1cffd9a2104bbc04c539e96b).

This milestone combines four interventions. A signed local-neighbor adapter was intended to expose word-order information, but averaged 82.61% dev versus replay 82.84% and a symmetric adapter 83.14%. The signed mechanism did not beat either control. Teacher/student disagreement sampling was worse than stratified random selection: the random arms reached 83.60% and 83.94%, while disagreement reached 81.08% and 82.11%. A fixed weight interpolation between compatible descendants offered no new winning endpoint. Authentic counterfactual sentence pairs were compared with shuffled pairs, with small and inconsistent differences. Synthetic order probes remained weak and were not human-labeled evaluation. This stage produced the seed 201 lineage used repeatedly later, but its nomination must not be confused with a new independent benchmark.

**Primary records in this milestone:**

- [docs/research/SST_COUNTERFACTUAL_TRAIN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COUNTERFACTUAL_TRAIN.md)
- [docs/research/SST_DISAGREEMENT_SAMPLING.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_DISAGREEMENT_SAMPLING.md)
- [docs/research/SST_LOCAL_ORDER.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_LOCAL_ORDER.md)
- [docs/research/SST_LOCAL_ORDER_PROVENANCE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_LOCAL_ORDER_PROVENANCE.md)
- [docs/research/SST_WEIGHT_PATH.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_WEIGHT_PATH.md)
- [reports/local-order/RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/local-order/RESULTS.md)

<a id="milestone-12"></a>

## A.12. Dropout consistency and frozen-self anchoring

**Integrated:** 2026-12-26T17:07:48-08:00 (PST). **Status:** No R-Drop accuracy gain. [Commit 560b912](https://github.com/maxxie114/sentiment-transformer-experiment/commit/560b912c4540922d9a6acc53db7209689931c095).

R-Drop adds agreement pressure between two dropout views. Its control already performed the two encoder passes, allowing the comparison to focus on the added consistency objective. Both seeds tied their controls exactly in correct counts: 731/872 and 727/872. A separate gold-only comparison against the frozen-self anchor lost one sentence for seed 401 and tied for seed 409. These results showed no robust improvement from the additional consistency term. Equal accuracy counts do not imply identical individual predictions. The records also document recovery behavior and distinguish a continuation from a fresh random start.

**Primary records in this milestone:**

- [docs/research/RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/RECOVERY.md)
- [docs/research/SST_RDROP_CONTINUATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_RDROP_CONTINUATION.md)
- [docs/research/SST_RDROP_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_RDROP_RESULTS.md)

<a id="milestone-13"></a>

## A.13. Replacing the student anchor with the original teacher

**Integrated:** 2026-12-26T17:14:37-08:00 (PST). **Status:** Negative comparison. [Commit d643b40](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d643b40a72d4178d0cf3c4af6f867e93987b899a).

The next question was whether the stronger original teacher should replace frozen-student root targets during continuation. Both teacher-target arms scored 726/872, or 83.26%, versus the reused student-anchor controls at 731 and 727 correct. The contrast was negative for both seeds. A strong teacher can still be a poor replacement for an anchor that preserves useful task-specific behavior in a particular continuation recipe. This did not prove teacher supervision generally harmful; it tested a narrow substitution after a substantial inherited training history. The independent-source roster in this milestone was planning material, not evidence that a new external test had been collected and evaluated.

**Primary records in this milestone:**

- [docs/research/INDEPENDENT_SOURCE_ROSTER.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/INDEPENDENT_SOURCE_ROSTER.md)
- [docs/research/SST_TEACHER_ROOT_ABLATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_TEACHER_ROOT_ABLATION.md)
- [docs/research/TEACHER_ROOT_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/TEACHER_ROOT_RECOVERY.md)

<a id="milestone-14"></a>

## A.14. Supervised contrastive geometry

**Integrated:** 2026-12-26T17:24:30-08:00 (PST). **Status:** Negative comparison. [Commit a4bcb5a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a4bcb5a6f2f6bb12ba5a2fe3dd4545e69bb672b5).

The student received an auxiliary objective pulling representations of the same sentiment class together. Both continuations used the existing gold-label and self-anchor losses and the same root schedule. Adding supervised contrastive loss at weight 0.1 and temperature 0.3 produced 729/872 and 724/872, below controls at 731 and 727. The extra similarity computation increased FLOPs even though update counts and encoder passes were matched. The result therefore offered no reason to attribute a practical benefit to this geometry under the tested recipe. It did not rule out all contrastive training, and it led to a different notion of positives in the next experiment.

**Primary records in this milestone:**

- [docs/research/SST_SUPCON_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SUPCON_RECOVERY.md)
- [docs/research/SST_SUPCON_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SUPCON_RESULTS.md)
- [docs/research/SST_SUPCON_ROOT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SUPCON_ROOT.md)

<a id="milestone-15"></a>

## A.15. Instance contrastive learning: two views of one sentence

**Integrated:** 2026-12-26T17:32:12-08:00 (PST). **Status:** Seed-sensitive exploratory signal. [Commit aa815c0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/aa815c07f3b5053ba3278527ecf9080bb2fc43f4).

Instead of treating all same-label sentences as positives, instance InfoNCE paired the two dropout views of each sentence. Other sentences became negatives, including potentially semantically similar examples. One continuation lost two correct decisions relative to its control, while the other gained six and reached 84.06% dev. That inconsistency motivated a replication rather than a promotion. The point of the mechanism was to preserve sentence identity under dropout; the classification result could not be inferred from the contrastive objective alone. These two continuations shared the seed 201 base and were not independent initializations.

**Primary records in this milestone:**

- [docs/research/SST_INSTANCE_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_RECOVERY.md)
- [docs/research/SST_INSTANCE_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_RESULTS.md)
- [docs/research/SST_INSTANCE_ROOT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_ROOT.md)

<a id="milestone-16"></a>

## A.16. Replicating instance contrastive continuation

**Integrated:** 2026-12-26T17:48:47-08:00 (PST). **Status:** Small, uncertain gain. [Commit 95f2f57](https://github.com/maxxie114/sentiment-transformer-experiment/commit/95f2f57f8b29b8be302999b1422df8433d944ac0).

Two new continuation seeds compared the real instance objective with a sham that retained the same computation. Seed 419 tied at 728/872; seed 421 improved from 729 to 731. The mean effect was +0.11 pp with interval [−0.46,+0.69]. This narrowed the earlier impression of a strong gain: a positive result in one seed did not reproduce as a substantial average advantage. The train-internal nominee did not replace the fixed independent-evaluation candidate or the published v0.5.0 recommendation. The safe-resume work is part of this milestone's engineering contribution, not additional accuracy evidence.

**Primary records in this milestone:**

- [docs/research/SST_INSTANCE_REPLICATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_REPLICATION.md)
- [docs/research/SST_INSTANCE_REPLICATION_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_REPLICATION_RECOVERY.md)
- [docs/research/SST_INSTANCE_REPLICATION_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_REPLICATION_RESULTS.md)

<a id="milestone-17"></a>

## A.17. Testing instance loss on a different lineage

**Integrated:** 2026-12-26T18:00:47-08:00 (PST). **Status:** Negative cross-lineage result. [Commit cc72e3e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/cc72e3eb486351b0b58f19096222b43c459eac0c).

The same contrastive idea was transferred to a different starting lineage to test whether the earlier signal depended on a favorable ancestor. One pair tied at 688/872, and the other scored 686 versus 689. The mean effect was −0.17 pp. The lower absolute scores are contextual rather than a matched comparison with seed 201: changing the parent changes the experiment. The important conclusion is that the added instance objective did not reliably help this lineage either. Sham and treatment computed the same contrastive graph, with the weight switched from zero to 0.1.

**Primary records in this milestone:**

- [docs/research/SST_INSTANCE_TRANSFER.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_TRANSFER.md)
- [docs/research/SST_INSTANCE_TRANSFER_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_TRANSFER_RECOVERY.md)
- [docs/research/SST_INSTANCE_TRANSFER_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_INSTANCE_TRANSFER_RESULTS.md)

<a id="milestone-18"></a>

## A.18. True sibling composition versus swapped siblings

**Integrated:** 2026-12-26T18:37:36-08:00 (PST). **Status:** Small, uncertain effect. [Commit 258e6c5](https://github.com/maxxie114/sentiment-transformer-experiment/commit/258e6c557e92dc7ed765a2070482914de6c11ee3).

This experiment used genuine parent/left/right-child relationships from SST trees, compared with grade-matched swapped siblings. Five-grade annotations supplied an auxiliary ordinal relationship, but the deployed task remained binary sentiment. True relationships gained two correct decisions for one continuation and tied for the other, for +0.11 pp on reused dev. The interval crossed zero. The same inputs, supervised losses and paired randomness made this more interpretable than simply adding tree data without a control, but the measurement did not establish a compositional breakthrough. Training-label structure was the intervention; neither the primary benchmark nor the student was replaced with a five-class teacher.

**Primary records in this milestone:**

- [docs/research/SST_COMPOSITION_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COMPOSITION_RECOVERY.md)
- [docs/research/SST_COMPOSITION_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COMPOSITION_RESULTS.md)
- [docs/research/SST_COMPOSITION_TRIPLES.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_COMPOSITION_TRIPLES.md)

<a id="milestone-19"></a>

## A.19. Human phrase labels versus teacher phrase targets

**Integrated:** 2026-12-26T18:52:14-08:00 (PST). **Status:** No clear winner. [Commit fb4e396](https://github.com/maxxie114/sentiment-transformer-experiment/commit/fb4e39632403f4f483fc4188856e30cc11e71e50).

The selected 1,206 training phrases contained 603 examples of each binary class. The comparison asked whether their human labels or teacher probabilities made better continuation targets. Gold targets gained two decisions for seed 461 and lost four for seed 467, averaging −0.11 pp against teacher targets. Neither target type was established as superior. Later audits clarified that conflict screening at this point applied to the selected endpoints, not all occurrences across the whole tree corpus. That distinction matters when interpreting later source-coverage experiments; the original measured score is retained rather than retroactively rewritten.

**Primary records in this milestone:**

- [docs/research/SST_PHRASE_TARGETS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_TARGETS.md)
- [docs/research/SST_PHRASE_TARGETS_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_TARGETS_RECOVERY.md)
- [docs/research/SST_PHRASE_TARGETS_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_TARGETS_RESULTS.md)

<a id="milestone-20"></a>

## A.20. A fixed mixture of four training-target sources

**Integrated:** 2026-12-26T19:04:18-08:00 (PST). **Status:** Negative result. [Commit e5f26b0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e5f26b0c51f32d56197a3a3c146a69f2bd563463).

Combining target sources was intended to provide more useful supervision than one teacher alone. This was a mixture of training targets, not an inference ensemble. Both mixture continuations lost accuracy relative to the existing teacher-target controls: 727 versus 730 correct, and 726 versus 731. The mean difference was −0.46 pp, with a conditional reused-dev interval below zero. This is a negative result for the frozen mixture under this recipe, not a general theorem that ensembles fail. The source notes preserve target construction and the exact controls so that the failed idea can be understood without selecting another mixture after seeing the outcome.

**Primary records in this milestone:**

- [docs/research/SST_ENSEMBLE_TARGETS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_ENSEMBLE_TARGETS.md)
- [docs/research/SST_ENSEMBLE_TARGETS_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_ENSEMBLE_TARGETS_RECOVERY.md)
- [docs/research/SST_ENSEMBLE_TARGETS_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_ENSEMBLE_TARGETS_RESULTS.md)

<a id="milestone-21"></a>

## A.21. Broader phrase coverage, failed feasibility and a reduced design

**Integrated:** 2026-12-26T19:27:51-08:00 (PST). **Status:** Small gain with substantive caveats. [Commit 122ba7c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/122ba7ccb8c4cc6204110847d99f65b92029338f).

The initial 1,206-slot coverage construction did not meet its stated constraints. A separately declared reduced comparison used 1,205 matched slots and four new continuations, rather than passing off the incomplete design as successful. Broader phrases gained +0.17 pp on reused dev, an uncertain effect. Post-run audits found that disjoint designated witness roots did not imply disjoint tree content: 51 broad phrase keys occurred in 72 old-source trees. The old and broad cohorts also used different conflict-screening scopes. Canonical text matching was not raw-text equality, and the SciPy version was observed later rather than fully pinned before selection. These qualifications are part of the result, not footnotes that can be dropped when citing the gain.

**Primary records in this milestone:**

- [docs/research/SST_PHRASE_COVERAGE_AMENDMENT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_AMENDMENT.md)
- [docs/research/SST_PHRASE_COVERAGE_AUDIT_ADDENDUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_AUDIT_ADDENDUM.md)
- [docs/research/SST_PHRASE_COVERAGE_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_DESIGN.md)
- [docs/research/SST_PHRASE_COVERAGE_ERRATA.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_ERRATA.md)
- [docs/research/SST_PHRASE_COVERAGE_LABEL_AUDIT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_LABEL_AUDIT.md)
- [docs/research/SST_PHRASE_COVERAGE_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_RECOVERY.md)
- [docs/research/SST_PHRASE_COVERAGE_REDUCED_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_REDUCED_DESIGN.md)
- [docs/research/SST_PHRASE_COVERAGE_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_PHRASE_COVERAGE_RESULTS.md)
- [reports/phrase-coverage/corrections/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/phrase-coverage/corrections/README.md)

<a id="milestone-22"></a>

## A.22. Symmetric screening of old and broad phrase sources

**Integrated:** 2026-12-26T19:48:09-08:00 (PST). **Status:** Negative follow-up; metadata corrected. [Commit 5f2e013](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5f2e01335e2dd8de38516bb241c63e19dee32cd4).

To address the preceding asymmetry, both cohorts underwent the same neutral/conflict and cross-tree screening. The final comparison retained 756 pairs, balanced at 378 per class, and ran four new 24-update continuations. The broader source averaged −0.17 pp against the old source. Its best endpoint reached 735/872, but the paired effect was not positive. Later corrections documented five metadata files missing from the direct input manifest, added tests after the run, and uncertainty about the timing of a parallel feasibility review. The scores did not change; the strength of the provenance claim did. A public package and a later content audit do not retroactively prove blind preregistration.

**Primary records in this milestone:**

- [docs/research/SST_SYMMETRIC_SCREEN_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_DESIGN.md)
- [docs/research/SST_SYMMETRIC_SCREEN_METADATA_ERRATUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_METADATA_ERRATUM.md)
- [docs/research/SST_SYMMETRIC_SCREEN_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_RECOVERY.md)
- [docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_RESULTS.md)
- [docs/research/SST_SYMMETRIC_SCREEN_TIMING_ERRATUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_SYMMETRIC_SCREEN_TIMING_ERRATUM.md)
- [reports/symmetric-screen/corrections/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/reports/symmetric-screen/corrections/README.md)

<a id="milestone-23"></a>

## A.23. Two-checkpoint parameter averaging

**Integrated:** 2026-12-26T20:04:12-08:00 (PST). **Status:** Negative result. [Commit 8300039](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8300039993b851443c2954937e7c1fd6b98653f7).

Compatible update-16 and update-24 states were averaged to test whether a smoother point on each trajectory would classify better. Across four related trajectories, averaging lost a mean 0.14 pp relative to the final checkpoint. This was weight averaging, not probability ensembling and not a complete stochastic-weight-averaging training schedule. The update-16 states had an additional provenance qualification: they were verified against previously published intermediate archives, but were not independently bound by the predecessor's final freeze itself. Replay also required reconstructing the exact source inventory and a missing test fixture. The preserved result is no benefit under this specific two-point construction.

**Primary records in this milestone:**

- [docs/research/SST_CHECKPOINT_AVERAGE_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_DESIGN.md)
- [docs/research/SST_CHECKPOINT_AVERAGE_PROVENANCE_ERRATUM.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_PROVENANCE_ERRATUM.md)
- [docs/research/SST_CHECKPOINT_AVERAGE_RECOVERY.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_RECOVERY.md)
- [docs/research/SST_CHECKPOINT_AVERAGE_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_CHECKPOINT_AVERAGE_RESULTS.md)

<a id="milestone-24"></a>

## A.24. Fresh initialization instead of repeated continuation

**Integrated:** 2026-12-26T22:25:59-08:00 (PST). **Status:** Pre-fit protocol. [Commit 4ce0c21](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4ce0c21e4723af19c5e2ccc3e56fd97d59646a8a).

After many small changes to a single lineage, the program prepared a new nine-arm study: three fresh seeds, each with clean replay, teacher-rescored edits and edits with teacher-weight annealing. The intended advantage was a clearer test of training interventions without inheriting a repeatedly selected continuation endpoint. Edited inputs did not receive invented human labels. All arms would receive 5,082 updates and final-only scoring after a full freeze. This chapter records the design and resumable trainer only; the later nine-arm chapter contains the measured outcome. Its code publication time is not the completion time of all nine fits.

**Primary records in this milestone:**

- [experiments/fresh_seed_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/README.md)
- [experiments/fresh_seed_v1/study/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/study/DESIGN.md)

<a id="milestone-25"></a>

## A.25. Full-root continuation with starting-point regularization

**Integrated:** 2026-12-26T22:57:19-08:00 (PST). **Status:** Small positive paired effect; target unmet. [Commit a4ba317](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a4ba317b3d4a018e1f917f5d008e29396cc2f58a).

Eight new 126-update continuations compared a pull toward seed 201 weights with matched zero-penalty controls. L2-SP improved all four pairs, raising the mean from 83.400% to 83.716%, a +0.315 pp effect. Only ten distinct dev sentences changed correctness in any pair, and the best endpoint was 731/872. Mean log loss slightly worsened. The measured gain is useful as a narrow regularization observation, but it neither closed the gap to 90% nor supplied independent evidence. Post-run plan inspection also corrected the impression of exactly class-balanced phrase batches: the actual plans were concatenated permutations, shared by both conditions. Runtime and parameter-distance diagnostics are preserved alongside that qualification.

**Primary records in this milestone:**

- [docs/research/SST_FULL_ROOT_L2SP_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_L2SP_DESIGN.md)
- [docs/research/SST_FULL_ROOT_PENALTY_DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PENALTY_DESIGN.md)
- [docs/research/SST_FULL_ROOT_PENALTY_RESULTS.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PENALTY_RESULTS.md)
- [docs/research/SST_FULL_ROOT_PRESTUDY_DIAGNOSTIC.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_FULL_ROOT_PRESTUDY_DIAGNOSTIC.md)
- [docs/research/SST_L2SP_RUNTIME.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/research/SST_L2SP_RUNTIME.md)

<a id="milestone-26"></a>

## A.26. A frozen-study evaluator and independent arithmetic audit

**Integrated:** 2026-12-26T23:00:28-08:00 (PST). **Status:** Evaluation infrastructure. [Commit c1be6c1](https://github.com/maxxie114/sentiment-transformer-experiment/commit/c1be6c1343146baf134de4e0384792067c057bcb).

The nine-arm study needed a separate evaluator that would verify the entire frozen panel before opening development predictions. This milestone added that machinery and an independent arithmetic path. It is important to distinguish engineering completeness from statistical independence: a second implementation can catch counting or binding errors, but it does not create a new dataset. No accuracy result belongs to this protocol milestone by itself. The later result reports which checkpoints were frozen, what was scored and what the independent calculation reproduced.

**Primary records in this milestone:**

- [experiments/fresh_seed_v1/EVALUATION.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/EVALUATION.md)

<a id="milestone-27"></a>

## A.27. Investigating the teacher–student transfer gap

**Integrated:** 2026-12-26T23:42:40-08:00 (PST). **Status:** Diagnostic; not an accuracy experiment. [Commit b3e4a8f](https://github.com/maxxie114/sentiment-transformer-experiment/commit/b3e4a8f8afa4064ef2e2aa16c3e14462c683e1f2).

The audit asked why a teacher around 91% dev was not producing similarly strong students. One concrete finding was target compression: 61,862 of 66,215 primary examples had teacher margins outside the ±5 cap, and 61,728 both saturated and agreed with gold. Among 8,534 edited pairs, 8,086 had identical margins after clipping even though raw margins differed. That means many apparently different teacher class targets conveyed the same capped probability. The student also received only projected portions of the teacher's representations and a limited training schedule. These observations motivated a controlled confidence-assignment test; they did not establish that removing clipping or increasing teacher weight would solve the gap. Gradient clipping rates and context coverage were diagnostics, not new accuracy scores.

**Primary records in this milestone:**

- [experiments/transfer_gap_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/transfer_gap_v1/README.md)

<a id="milestone-28"></a>

## A.28. Designing aligned versus rotated confidence targets

**Integrated:** 2026-12-27T00:01:55-08:00 (PST). **Status:** Source and tests only. [Commit a2bea34](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a2bea345b17485e0a928ad15e02e09566f14d388).

The new root-stage design kept teacher sign and confidence histograms matched while changing which sentence received which confidence. Capped targets, aligned transformed confidence and a within-stratum rotation would be compared with the existing gold-only continuation. The main question was whether sentence-specific confidence mattered, not whether making every target more certain helped. This handoff contained source and synthetic tests only. It explicitly required a later execution lock bound to real completed parents before fitting. Treating its existence as an executed experiment would inflate the experiment count.

**Primary records in this milestone:**

- [experiments/confidence_control_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/README.md)
- [experiments/confidence_control_v1/confidence-v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/confidence-v1/DESIGN.md)

<a id="milestone-29"></a>

## A.29. Nine fresh students: replay, rescored edits and annealing

**Integrated:** 2026-12-27T00:59:40-08:00 (PST). **Status:** Negative editing result. [Commit 7169511](https://github.com/maxxie114/sentiment-transformer-experiment/commit/71695111b6dadce193b4892c6a15efe1fc6c58d2).

All nine fresh runs completed 5,082 updates. Clean replay averaged 79.47% original dev, teacher-rescored edits 79.20%, and edits with annealing 79.63%. The primary edit-minus-replay effect was −0.268 pp; annealing versus edit was +0.420 pp but varied by seed and worsened mean log loss. The highest endpoint was 706/872, or 80.96%, below the older selected lineage. These results do not isolate the reason the old lineage was stronger, because its history differed. They do reject the idea that this narrow one-token edit intervention reliably improved the fresh recipe. The study recorded 45,738 updates and about 9,785 summed training-segment wall seconds, with separate cache and scoring costs.

**Primary records in this milestone:**

- [experiments/fresh_seed_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/fresh_seed_v1/results-v1/README.md)

<a id="milestone-30"></a>

## A.30. Binding confidence continuations to audited parents

**Integrated:** 2026-12-27T01:02:38-08:00 (PST). **Status:** Execution lock. [Commit 6d0a9dc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6d0a9dccb8ca409b58f645b1b3c36b3c1e73c313).

This milestone connected the earlier confidence design to actual completed clean-replay parents and their saved step-4,830 states. The later branches would perform the same 252 root updates, while the original gold-only endpoints remained historical controls and were not refitted. The distinction between the source-review archive and execution lock prevents a common provenance error: code written before a parent result is not automatically a fully bound run protocol. This was an adaptive follow-up, and the parent results were known before execution. No new confidence accuracy result was available yet.

**Primary records in this milestone:**

- [experiments/confidence_control_v1/execution-lock-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/execution-lock-v1/README.md)

<a id="milestone-31"></a>

## A.31. Confidence assignment changes probabilities more than accuracy

**Integrated:** 2026-12-27T01:15:21-08:00 (PST). **Status:** Near-zero accuracy effect. [Commit 4564626](https://github.com/maxxie114/sentiment-transformer-experiment/commit/456462629b6a86a7aaff0e3dddc6752123fa8b72).

Aligned confidence averaged 79.82% dev, rotated confidence 79.78%, capped targets 79.74%, and gold-only replay 79.47%. The primary aligned-minus-rotated effect was +0.038 pp: 26 repairs and 25 regressions across three runs. Aligned targets consistently improved log loss relative to rotation, but gold-only replay still had the lowest mean log loss. This is a useful example of distinct outcomes: target assignment affected probability quality more clearly than hard-label accuracy. The single deterministic rotation was shared across seeds, so the experiment did not estimate an average over arbitrary rotations. No model was promoted.

**Primary records in this milestone:**

- [experiments/confidence_control_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/confidence_control_v1/results-v1/README.md)

<a id="milestone-32"></a>

## A.32. Doubling contextual depth

**Integrated:** 2026-12-27T01:21:49-08:00 (PST). **Status:** Pre-fit capacity test. [Commit 0f57a09](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0f57a097312345c3d955652bff3807764933c832).

The next study increased the student from three to six Transformer blocks while holding training exposure and the main recipe fixed. More depth gives additional contextual computation but also more parameters and CPU work. The pre-fit document bound three candidate starts to the three old clean-replay controls. This was not a compute-matched comparison: it asked whether extra capacity was useful at equal data exposure. The result would require finishing and freezing all three candidates; synthetic feasibility and a published protocol were not enough to claim a gain.

**Primary records in this milestone:**

- [experiments/depth_six_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/README.md)
- [experiments/depth_six_v1/depth-v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/depth-v1/DESIGN.md)

<a id="milestone-33"></a>

## A.33. Six-block recovery at update 2,990

**Integrated:** 2026-12-27T01:59:42-08:00 (PST). **Status:** Operational interruption. [Commit 3615885](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3615885d20b11f94f1a2c648ac60beeebc106ce6).

The larger model exposed execution-window and recovery concerns. This milestone records a partial seed 503 state at update 2,990 and the preserved time ledger. It is an interruption record, not a scored endpoint or a new candidate selected at a favorable step. Recovery needed to preserve model, optimizer, RNG and schedule identity while charging the interrupted work appropriately. The later completion and result chapters show the outcome; this record explains why a long interval without a performance announcement did not necessarily mean no code or training activity occurred.

**Primary records in this milestone:**

- [experiments/depth_six_v1/recovery-503-step2990/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/recovery-503-step2990/README.md)

<a id="milestone-34"></a>

## A.34. Completing the first six-block seed

**Integrated:** 2026-12-27T02:12:57-08:00 (PST). **Status:** Training complete; not yet panel result. [Commit a24dae4](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a24dae4dd4ca7d5e9f056c6319a0c2a8bbebb86c).

Seed 503 reached its full endpoint with ledger verification. Completing one model was an operational milestone, but the comparison still required the other seeds and the joint evaluation rule. The record therefore does not supply a standalone selected score. Reporting this separately preserves the difference between a checkpoint existing, a run finishing and a scientific comparison being ready. It also avoids treating resumed work as a second independent experiment.

**Primary records in this milestone:**

- [experiments/depth_six_v1/completion-503/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/completion-503/README.md)

<a id="milestone-35"></a>

## A.35. Six blocks versus three: more cost, lower mean accuracy

**Integrated:** 2026-12-27T03:21:38-08:00 (PST). **Status:** Negative capacity result. [Commit 240defb](https://github.com/maxxie114/sentiment-transformer-experiment/commit/240defb23f1a42e6c63b02d515eb6a67e5f3962c).

Six blocks averaged 78.17% dev versus 79.47% for the three-block replay controls. The mean paired effect was −1.300 pp; one seed improved and two worsened. Recorded training-segment wall time rose from 3,273.24 to 5,860.40 seconds, approximately 1.79×. Extra depth therefore did not rescue this recipe. The context-coverage breakdown was supplementary and could not prove that missing vocabulary contexts caused all errors. The result did not establish that a GPU was required or that Transformers cannot do the task; it showed that simply adding contextual layers at the tested exposure was not a productive intervention.

**Primary records in this milestone:**

- [experiments/depth_six_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/depth_six_v1/results-v1/README.md)

<a id="milestone-36"></a>

## A.36. Separating token identity from teacher context

**Integrated:** 2026-12-27T03:30:09-08:00 (PST). **Status:** Training-only diagnostic and protocol. [Commit 065b027](https://github.com/maxxie114/sentiment-transformer-experiment/commit/065b027dcb10b0cadfacdf9113975a41918dc514).

Teacher hidden features can be predictable from token identity rather than context. A training-only lookup analysis found substantial token-specific structure in the projected teacher directions. The proposed intervention removed part of that type-specific direction from content-token targets, keeping the three-block student and other controls fixed. A cosine of 0.814 for a lookup versus 0.441 for a global mean was a geometry diagnostic, not a classification score. This chapter records the rationale and independent reconstruction of the target correction; the subsequent result determines whether it helped sentiment.

**Primary records in this milestone:**

- [experiments/type_context_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/README.md)
- [experiments/type_context_v1/type-context/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/type-context/DESIGN.md)

<a id="milestone-37"></a>

## A.37. First two type-context runs completed

**Integrated:** 2026-12-27T04:10:56-08:00 (PST). **Status:** Execution milestone. [Commit e917d65](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e917d650a317b190d88991aa099e69eb0d7a56bb).

The seed 503 and seed 509 candidates completed under the bounded schedule and verified execution records. These completions established that the new target construction could be trained, not that it improved accuracy. The third seed and full freeze were still required. The report preserves the execution chronology because partial completions, checkpoints and final panel results are different deliverables and should not be collapsed into a single success label.

**Primary records in this milestone:**

- [experiments/type_context_v1/training-503-509/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/training-503-509/README.md)

<a id="milestone-38"></a>

## A.38. Type-context correction fails to improve the mean

**Integrated:** 2026-12-27T04:36:06-08:00 (PST). **Status:** Negative representation intervention. [Commit 70c28e8](https://github.com/maxxie114/sentiment-transformer-experiment/commit/70c28e8727b61f60e8b9071f49f994c409448374).

The corrected-target students averaged 79.24% dev versus 79.47% replay, a −0.229 pp difference. Seed 503 improved, while seeds 509 and 521 worsened; mean log loss increased from 0.6911 to 0.7249. The result does not show that contextual representations are unimportant. It shows that this particular subtraction of token-specific teacher directions did not improve the tested students. A high reconstruction cosine was not sufficient evidence that removing the reconstructable component would help. The source tables retain covered and absent-context slices as descriptive follow-up, without turning them into a causal explanation.

**Primary records in this milestone:**

- [experiments/type_context_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/type_context_v1/results-v1/README.md)

<a id="milestone-39"></a>

## A.39. Vocabulary-only lexical priming before the task

**Integrated:** 2026-12-27T04:44:23-08:00 (PST). **Status:** Pre-fit optimization intervention. [Commit 43f0a33](https://github.com/maxxie114/sentiment-transformer-experiment/commit/43f0a33c31bc41bfd00e7914ff309501dcdc0cf7).

The next idea moved some lexical learning earlier: align the student's input embeddings to the teacher before sentiment optimization competes with that objective. This changed the optimization schedule rather than adding new sentiment labels. The intended control kept the subsequent downstream exposure fixed, while the treatment incurred additional priming work. The design specified which parameters and teacher-derived features were used. No downstream accuracy belongs to this pre-fit milestone; later measurements show whether improved alignment mattered.

**Primary records in this milestone:**

- [experiments/lexical_transfer_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/prefit/README.md)
- [experiments/lexical_transfer_v1/prefit/lexical-prime/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/prefit/lexical-prime/DESIGN.md)

<a id="milestone-40"></a>

## A.40. Why the lexical objective looked poorly transferred

**Integrated:** 2026-12-27T04:48:00-08:00 (PST). **Status:** Training-only diagnostic. [Commit 873cac2](https://github.com/maxxie114/sentiment-transformer-experiment/commit/873cac2389f19f4e83a097ca2351a7c9ea7d720d).

The diagnostic found near-perfect alignment on token IDs absent from clean training sentences, but much weaker alignment on the IDs actually used by the task. Final absent-ID cosine was about 0.996, while the occurrence-weighted overall replay cosine was about 0.372. This is consistent with competing task gradients on frequently used embeddings, but is not by itself a proof of the cause. A nearest-neighbor label-agreement probe of teacher embeddings was also training-derived, not held-out accuracy. These observations motivated priming and projection studies; they did not authorize replacing classifier performance with geometric similarity as the success metric.

**Primary records in this milestone:**

- [experiments/lexical_transfer_v1/diagnostic/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/diagnostic/README.md)

<a id="milestone-41"></a>

## A.41. Lexical priming completes two seeds

**Integrated:** 2026-12-27T05:23:22-08:00 (PST). **Status:** Execution milestone. [Commit 4340bea](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4340bea844da76ac6aaeef1ccce17d8fd8ea3fd7).

The first two lexical-priming students completed their schedules and state checks. As with earlier partial panels, the source records are execution evidence rather than a result selected from two favorable seeds. The final comparison remained contingent on all planned endpoints and a joint freeze. This chapter retains the distinction between new training work and repeated analysis of old predictions.

**Primary records in this milestone:**

- [experiments/lexical_transfer_v1/training-503-509/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/training-503-509/README.md)

<a id="milestone-42"></a>

## A.42. Full teacher embeddings versus a PCA projection

**Integrated:** 2026-12-27T05:50:45-08:00 (PST). **Status:** Training-fold linear diagnostic. [Commit 966c24e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/966c24e18fced509ac59845993c1e94206a05859).

A ridge readout on teacher-derived lexical features obtained 5,028/6,047 correct training-fold decisions using all 768 coordinates, compared with 4,954 using the leading 256 projection. The +1.224 pp difference motivated a full-coordinate transfer experiment. It was not a student Transformer accuracy result, and the teacher had upstream exposure. An independent numerical route reproduced the counts. The projected float 16 cache made the same decisions as its full-precision leading-component version, so this probe did not blame cache rounding. Feature informativeness and successful optimization into a neural student remained separate questions.

**Primary records in this milestone:**

- [experiments/lexical_transport_v1/readout/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/readout/DESIGN.md)
- [experiments/lexical_transport_v1/readout/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/readout/README.md)

<a id="milestone-43"></a>

## A.43. Priming and lexical transport: better geometry, limited accuracy

**Integrated:** 2026-12-27T05:55:43-08:00 (PST). **Status:** Small uncertain gains; exploratory high-water mark. [Commit f17cf9c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/f17cf9c96460cec8341110a42dc0677a3466790c).

Lexical priming nearly doubled occurrence-weighted final alignment, from roughly 0.372 to 0.731, but improved mean dev by only +0.344 pp to 79.82%; eight of nine net corrections came from one seed. A separate lexical-transport study updated four older L2-SP parents using leading 256 or full 768 teacher coordinates. Full transport averaged 84.002% versus 83.716% unchanged, while the leading projection averaged 84.060%. The leading-view old 467 endpoint reached 736/872, or 84.40%, the observed reused-dev high-water mark. Full coordinates did not outperform the projection on average despite the earlier linear probe. None of these observations justified a new independent accuracy claim or model recommendation.

**Primary records in this milestone:**

- [experiments/lexical_transfer_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transfer_v1/results-v1/README.md)
- [experiments/lexical_transport_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/prefit/README.md)
- [experiments/lexical_transport_v1/prefit/transport/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/prefit/transport/DESIGN.md)
- [experiments/lexical_transport_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_transport_v1/results-v1/README.md)

<a id="milestone-44"></a>

## A.44. A synthetic connective interaction the teacher understood

**Integrated:** 2026-12-27T06:00:05-08:00 (PST). **Status:** Behavioral screen passed. [Commit 9e5fd0a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/9e5fd0aac217af8f5cf8f82fc4e8de763c10398c).

The project constructed counterbalanced training-derived clauses using “but” and “although.” Swapping positive and negative fragments keeps a token bag unchanged but changes their ordering and connective role. The teacher showed a mean interaction around +0.50682, versus +0.00304 for the older student. This established a teachable behavioral gap on the constructed inputs. The 4,532 strings had no human sentence labels, so the screen was not sentiment accuracy. It licensed a controlled transfer comparison under the recorded gate, not a claim that the teacher's synthetic preference was universally correct or that learning it would improve SST.

**Primary records in this milestone:**

- [experiments/clause_interaction_v1/screen/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/screen/DESIGN.md)
- [experiments/clause_interaction_v1/screen/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/screen/README.md)

<a id="milestone-45"></a>

## A.45. Transferring connective interaction with an ablated control

**Integrated:** 2026-12-27T06:04:29-08:00 (PST). **Status:** Pre-fit behavioral intervention. [Commit 8ef9099](https://github.com/maxxie114/sentiment-transformer-experiment/commit/8ef9099205ff7ac2f1f0a9fa9a8329da92342caf).

The treatment would learn the teacher's full connective interaction, while the null control removed that interaction under the same replay structure. This sought to isolate the behavior that passed the preceding screen. Both continuations shared a parent and fixed optimization schedule. Reserved fragment combinations would test transfer within the construction process, and original dev would test whether the intervention helped the actual benchmark. The design did not assign fabricated human labels to the constructed clauses. The later outcome has to satisfy the natural-data comparison, not just reproduce a synthetic pattern.

**Primary records in this milestone:**

- [experiments/clause_interaction_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/prefit/README.md)
- [experiments/clause_interaction_v1/prefit/clause-transfer/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/prefit/clause-transfer/DESIGN.md)

<a id="milestone-46"></a>

## A.46. The behavior transfers, but real-sentence accuracy declines

**Integrated:** 2026-12-27T06:14:12-08:00 (PST). **Status:** Behavioral success; classification failure. [Commit bc0d277](https://github.com/maxxie114/sentiment-transformer-experiment/commit/bc0d2778ceac9d2da95cc24db807dfde81bcb704).

On reserved combinations, the full-target students acquired a sizeable connective interaction, around 0.206 and 0.214, compared with a near-zero parent. Yet they averaged 81.42% original dev, below the null control's 81.77% and the unchanged parent's 83.37%. Full versus null was −0.344 pp; full versus parent was −1.950 pp. This is one of the clearest demonstrations that a targeted behavioral capability and aggregate benchmark accuracy can move in different directions. The result should not be called simply a success because the synthetic screen improved, nor simply “nothing learned”: the measured behavior changed, but it did not improve the intended classifier.

**Primary records in this milestone:**

- [experiments/clause_interaction_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/results-v1/README.md)

<a id="milestone-47"></a>

## A.47. Cached error overlap and parameter displacement

**Integrated:** 2026-12-27T06:18:59-08:00 (PST). **Status:** Diagnostic; no new inference. [Commit 630f804](https://github.com/maxxie114/sentiment-transformer-experiment/commit/630f8046e3b2a5e5f6d60650f0f725d541ff61a7).

Two analyses examined already existing evidence. Across 43 distinct endpoints, the error-overlap audit showed substantial shared failures and strong correlation within the selected lineage;47 sentences were wrong for all compared models, but that is not an irreducible-error estimate. Separately, the clause study's parameter displacements were decomposed into shared movement and treatment contrasts. The common component accounted for 76.73% of mean squared displacement, and the full-minus-null directions agreed across shuffles with cosine 0.876. These are observations about errors and parameters, not a new model or a causal explanation. They motivated a fixed parent-centering construction rather than an open-ended parameter search.

**Primary records in this milestone:**

- [experiments/clause_interaction_v1/geometry/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/geometry/DESIGN.md)
- [experiments/clause_interaction_v1/geometry/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/geometry/README.md)
- [experiments/error_overlap_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/error_overlap_v1/DESIGN.md)
- [experiments/error_overlap_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/error_overlap_v1/README.md)

<a id="milestone-48"></a>

## A.48. Centering the learned contrast back on the parent

**Integrated:** 2026-12-27T06:22:29-08:00 (PST). **Status:** Negative primary result. [Commit a8cc38b](https://github.com/maxxie114/sentiment-transformer-experiment/commit/a8cc38b9dc476a813af8cc3867a595cbed4d8701).

For each clause pair, the construction P + (T − N)/2 retained the full-versus-null parameter direction while moving its midpoint back to the unchanged parentP. The negative sign was a matched control. Positive-direction models recovered some accuracy relative to the damaged full continuations, but averaged 82.91%, still below the parent's 83.37%. The primary change was −0.459 pp. This illustrates why the comparator matters: recovering from a bad intervention is not an improvement over doing nothing. The fixed continuation rule failed, and the records call for stopping this direction rather than tuning its scale against the same dev set.

**Primary records in this milestone:**

- [experiments/clause_interaction_v1/center-prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/center-prefit/README.md)
- [experiments/clause_interaction_v1/center-prefit/center-source/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/center-prefit/center-source/DESIGN.md)
- [experiments/clause_interaction_v1/center-results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/clause_interaction_v1/center-results/README.md)

<a id="milestone-49"></a>

## A.49. Phrase containment exposes a weakness in internal evaluation

**Integrated:** 2026-12-27T06:25:26-08:00 (PST). **Status:** Training-only exposure audit. [Commit e57577a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e57577a5bafca578b04e9dbf7d2a280e8e48f3be).

A full sentence omitted from fitting may still have long labeled fragments in the fit roster. Sparse count models compared keeping such exposure, removing it and dropping matched non-exposed examples. Retaining the relevant phrases under the matched placebo policy yielded 78.07% versus 75.19% for matched blocking, a +2.8775 pp difference on 6,047 training roots. This was an internal diagnostic, not official dev/test. Matching label and length narrowed the comparison but did not make all content or difficulty identical. The result motivated testing the same issue in the compact Transformer, where a much larger exposure effect appeared.

**Primary records in this milestone:**

- [experiments/training_span_audit_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_audit_v1/DESIGN.md)
- [experiments/training_span_audit_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_audit_v1/README.md)

<a id="milestone-50"></a>

## A.50. A matched Transformer phrase-exposure experiment

**Integrated:** 2026-12-27T06:29:35-08:00 (PST). **Status:** Pre-fit structural test. [Commit 6791e35](https://github.com/maxxie114/sentiment-transformer-experiment/commit/6791e35ad9af29e5184b4cbe679871200da72e0e).

The next protocol moved the exposure comparison into a small randomly initialized Transformer. Five training-root folds and two fixed starts would compare matched phrase retention and blocking with identical schedules. Its purpose was to measure sensitivity to related training inputs, not to seek a headline score on easier folds. The later result should therefore be interpreted as a controlled data-policy effect. A high retained-phrase score would not fulfill the independent 90% requirement, because the experiment intentionally preserves one form of exposure in that arm.

**Primary records in this milestone:**

- [experiments/training_span_transformer_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/prefit/README.md)
- [experiments/training_span_transformer_v1/prefit/span-net/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/prefit/span-net/DESIGN.md)

<a id="milestone-51"></a>

## A.51. The apparent 90% result is a phrase-exposure effect

**Integrated:** 2026-12-27T06:49:47-08:00 (PST). **Status:** Diagnostic success; not target achievement. [Commit d4576bd](https://github.com/maxxie114/sentiment-transformer-experiment/commit/d4576bd8d7ccb67e6a6667cd2b792f6d06c260d0).

Retaining matched phrases produced 10,994/12,094 correct paired decisions, or 90.90%, while blocking produced 9,747/12,094, or 80.59%. The +10.311 pp effect was consistent across the two starts. The denominator represents 6,047 distinct training roots observed at two starts, not 12,094 independent examples. Gains increased with the length of the retained span. This result demonstrated that a seemingly impressive internal score could depend heavily on phrase exposure; it did not establish 90% generalization. The correct response was to improve split design, not to promote the retained-phrase checkpoint as the target model.

**Primary records in this milestone:**

- [experiments/training_span_transformer_v1/results-v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/results-v1/README.md)

<a id="milestone-52"></a>

## A.52. When the exposed phrase disagrees with the whole sentence

**Integrated:** 2026-12-27T06:55:30-08:00 (PST). **Status:** Mechanistic diagnostic. [Commit aee1c99](https://github.com/maxxie114/sentiment-transformer-experiment/commit/aee1c99b8c574183f86799b1c51709fd3d0d8004).

A cached-prediction audit separated roots whose longest exchanged phrase agreed with their sentiment from those where it conflicted. For 5,373 agreeing roots, retention improved mean agreement from 82.27% to 94.82%. For 401 conflicting roots, it reduced agreement from 55.86% to 43.89%. Thus the overall benefit concealed a strong tendency toward phrase polarity, including when that polarity was wrong for the complete sentence. Agreement with the phrase label is not accuracy against the root label. This is a diagnostic association within the fixed exposure intervention, not proof that every individual prediction was caused by one phrase.

**Primary records in this milestone:**

- [experiments/training_span_transformer_v1/polarity-audit/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/polarity-audit/DESIGN.md)
- [experiments/training_span_transformer_v1/polarity-audit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_span_transformer_v1/polarity-audit/README.md)

<a id="milestone-53"></a>

## A.53. Character spelling features fail the ordinary-baseline gate

**Integrated:** 2026-12-27T06:58:34-08:00 (PST). **Status:** Screen rejected. [Commit ec06aad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/ec06aad035136d7a5a2d442ff494e7cb46848fd5).

The spelling proposal combined WordPiece identity with character trigrams and compared real spelling with a rotated spelling map and ordinary count features. Real spelling produced 4,548/6,047 correct decisions versus 4,506 rotated and 4,546 ordinary counts. It beat the weakened rotation by 42 but ordinary counts by only 2, below the fixed 31-decision threshold. Three of four screen conditions passed, but the practical comparator failed. No neural spelling experiment followed. This is an important negative result: a mechanism can outperform a deliberately disrupted control without adding useful value over a simpler existing system.

**Primary records in this milestone:**

- [experiments/training_spelling_screen_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_spelling_screen_v1/DESIGN.md)
- [experiments/training_spelling_screen_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_spelling_screen_v1/README.md)

<a id="milestone-54"></a>

## A.54. Equalizing phrase-family influence

**Integrated:** 2026-12-27T07:01:53-08:00 (PST). **Status:** Pre-fit weighting rule. [Commit 3e6021c](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3e6021c66f8cfbc42974dc6b6cce2710fae225c0).

The phrase-expansion roster gives some original sentence families more total influence than others. This protocol tested intact family-based loss weights against the same weights rotated within matched strata and an ordinary uniform baseline. The mechanism changes the relative training contribution of examples, not the evaluation labels. It was a one-fold pilot with two fixed starts, and it had to beat both controls before expansion. The next chapter records its failure, preventing this proposal from being mistaken for a successful data-balancing technique.

**Primary records in this milestone:**

- [experiments/training_family_weight_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_family_weight_v1/prefit/README.md)
- [experiments/training_family_weight_v1/prefit/family-weight/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_family_weight_v1/prefit/family-weight/DESIGN.md)

<a id="milestone-55"></a>

## A.55. Family weighting lowers loss but fails accuracy criteria

**Integrated:** 2026-12-27T07:05:19-08:00 (PST). **Status:** Negative pilot. [Commit 0c0cac3](https://github.com/maxxie114/sentiment-transformer-experiment/commit/0c0cac3bf3081a675e21d0b73704a3edc2c4d5d5).

The intact weighting yielded 1,846/2,350 correct paired decisions, versus 1,857 rotated and 1,844 uniform. The main effect was −0.468 pp against rotation, and only +0.085 pp against uniform. Log loss improved, but the required accuracy comparisons did not. The treatment lost to rotation at both starts. This result did not justify changing the exponent, trying new permutations or repeatedly rescoring the same fold until a favorable version appeared. It also illustrates that lower log loss and more balanced training influence are not substitutes for the declared endpoint.

**Primary records in this milestone:**

- [experiments/training_family_weight_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_family_weight_v1/results/README.md)

<a id="milestone-56"></a>

## A.56. What would count as independent 90% evidence?

**Integrated:** 2026-12-27T07:10:41-08:00 (PST). **Status:** Planning calculation; no data collection. [Commit 948890e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/948890e74a5945fbd65f2ff2b228c582a4eb2dcf).

The program separately examined how many genuinely independent human-labeled units would be needed for a stronger 90% claim. For 1,000 independent binary units,900 correct gives an observed 90% but a one-sided 95% lower bound of 88.30%; the stronger threshold in the recorded calculation was 916 correct. The analysis also showed how clustering can invalidate a nominal independent-unit cutoff. These were planning calculations, not an evaluation and not a claim about the current model's true rate. No new independently annotated dataset was collected in this milestone. The distinction between observing 90% and supporting a population floor of 90% remained unresolved at shutdown.

**Primary records in this milestone:**

- [experiments/independent_evidence_planning_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/independent_evidence_planning_v1/PLAN.md)
- [experiments/independent_evidence_planning_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/independent_evidence_planning_v1/README.md)

<a id="milestone-57"></a>

## A.57. Sharing lexical structure inside a compact Transformer

**Integrated:** 2026-12-27T07:13:59-08:00 (PST). **Status:** Pre-fit parameterization. [Commit 7d0295e](https://github.com/maxxie114/sentiment-transformer-experiment/commit/7d0295e2a009c23de7d463c5e0ed59e3378f09cc).

This proposal added a structured lexical-sharing mechanism to the small student and compared correctly aligned features with a rotated assignment. An ordinary student remained essential as a second control. The intended benefit was to share information across related token representations while retaining a standalone Transformer at inference. All conditions began from the designated starts; the study did not swap in a pretrained encoder. The subsequent pilot determines whether this architectural addition helped beyond avoiding the damage caused by deliberately wrong alignment.

**Primary records in this milestone:**

- [experiments/lexical_basis_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/prefit/README.md)
- [experiments/lexical_basis_v1/prefit/lexical-basis/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/prefit/lexical-basis/DESIGN.md)
- [experiments/lexical_basis_v1/prefit/lexical-basis/design_input.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/prefit/lexical-basis/design_input.md)

<a id="milestone-58"></a>

## A.58. Lexical sharing beats rotation, but not by enough over ordinary training

**Integrated:** 2026-12-27T07:19:05-08:00 (PST). **Status:** Screen rejected. [Commit 713472d](https://github.com/maxxie114/sentiment-transformer-experiment/commit/713472d52c57a1c3686ae58a248b91224236dfe0).

Aligned sharing reached 1,851/2,350 correct decisions, versus 1,797 rotated and 1,844 ordinary. The +2.298 pp comparison with rotation looked substantial, but the gain over ordinary was only +0.298 pp, or 7 decisions. The fixed gate required 47 more than each comparator. The rotated model was itself 47 decisions below ordinary, which explains why the primary contrast alone would overstate usefulness. The architecture was not advanced. These are internal fold measurements with inherited segmentation, not a new SST benchmark or proof that lexical information cannot help in a different form.

**Primary records in this milestone:**

- [experiments/lexical_basis_v1/results/COVERAGE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/results/COVERAGE.md)
- [experiments/lexical_basis_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/lexical_basis_v1/results/README.md)

<a id="milestone-59"></a>

## A.59. A lexical teacher contains useful signal beyond the compact student

**Integrated:** 2026-12-27T07:29:25-08:00 (PST). **Status:** Positive diagnostic gate. [Commit 4a9514a](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4a9514afc9c98bb523fe7a6f149c03ba891e8155).

The five-fold comparison fitted plain and log-count-ratio lexical classifiers and examined fixed equal-probability averages with existing student outputs. The ratio classifier alone reached 83.810% across 6,047 roots; ordinary students reached 80.594% across paired decisions; their average reached 82.752%. The average gained +2.158 pp over the student, but the lexical model alone remained stronger. This passed a gate for trying to teach that signal to a single Transformer. It did not establish that distillation would work, and the probability average was an ensemble diagnostic, not the desired standalone model.

**Primary records in this milestone:**

- [experiments/training_lexical_complement_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_lexical_complement_v1/prefit/README.md)
- [experiments/training_lexical_complement_v1/prefit/nb-complement/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_lexical_complement_v1/prefit/nb-complement/DESIGN.md)
- [experiments/training_lexical_complement_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_lexical_complement_v1/results/README.md)

<a id="milestone-60"></a>

## A.60. Nested lexical cross-fitting for a standalone student

**Integrated:** 2026-12-27T07:33:01-08:00 (PST). **Status:** Pre-fit transfer protocol. [Commit 59f6bdc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/59f6bdc906c650b332a5fa29e8d3146dc1ef3ef9).

The proposed solution generated lexical targets through inner cross-fitting inside each outer training roster, then trained a student with those probabilities and human labels. Aligned targets were compared with a matched within-stratum rotation and ordinary training. This targets the lesson from prior controls: useful signal should improve the ordinary model, not merely defeat a broken assignment. The teacher is locally fitted lexical machinery, not the imported neural sentiment teacher from the earlier phases. At inference, only the compact student is needed. The first experiment was a pilot on one previously inspected fold.

**Primary records in this milestone:**

- [experiments/nested_lexical_student_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_student_v1/prefit/README.md)
- [experiments/nested_lexical_student_v1/prefit/nested-student/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_student_v1/prefit/nested-student/DESIGN.md)

<a id="milestone-61"></a>

## A.61. Nested lexical supervision passes the pilot

**Integrated:** 2026-12-27T07:38:06-08:00 (PST). **Status:** Positive internal result. [Commit 5ab90ad](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5ab90ad67a707bc23f84482186c55eadfc0fcf1d).

Aligned targets produced 1,888/2,350 correct decisions, or 80.340%, compared with 1,852 rotated and 1,844 ordinary. Gains were +1.532 pp and +1.872 pp, respectively, with both starts improving and the three fixed criteria passing. This was stronger evidence for trying replication than the earlier lexical-sharing result because it beat both relevant controls. It was still one previously inspected training fold, not independent validation or a release qualification. No high-80 s development score or 90% benchmark should be compared directly with this different query population.

**Primary records in this milestone:**

- [experiments/nested_lexical_student_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_student_v1/results/README.md)

<a id="milestone-62"></a>

## A.62. Replicating across the other four folds

**Integrated:** 2026-12-27T07:45:31-08:00 (PST). **Status:** Pre-fit replication. [Commit 5434751](https://github.com/maxxie114/sentiment-transformer-experiment/commit/5434751dbc3ecc568a87c6356d404b96e2be99ce).

The next protocol expanded the nested lexical comparison to folds 1–4, excluding the pilot from the replication result. Four folds, two starts and three conditions made 24 new student runs. The decision required gains at both pooled starts, at least +1 pp against each control, non-worse log loss and positive effects in at least three folds. This is a replication within the same corpus and structural policy, not independent collection. Defining the gate before these new fits made the subsequent pass meaningful, while leaving broader dependence and upstream segmentation limitations intact.

**Primary records in this milestone:**

- [experiments/nested_lexical_replication_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_replication_v1/prefit/README.md)
- [experiments/nested_lexical_replication_v1/prefit/nr-code/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_replication_v1/prefit/nr-code/DESIGN.md)

<a id="milestone-63"></a>

## A.63. Nested lexical supervision replicates across four folds

**Integrated:** 2026-12-27T08:14:41-08:00 (PST). **Status:** Positive internal replication. [Commit 4b12a90](https://github.com/maxxie114/sentiment-transformer-experiment/commit/4b12a900828208d70007c24751f231642c8a600b).

Aligned students reached 8,054/9,744 correct decisions, or 82.656%, versus 7,953 ordinary at 81.619% and 7,915 rotated at 81.229%. They were ahead in every fold–start comparison against both controls. Gains of +1.037 pp over ordinary and +1.427 pp over rotation passed the fixed rule, although the ordinary-baseline count threshold was exceeded by only 3 decisions. This was a genuine improvement in the tested internal comparison, contrary to the broad impression that the whole night produced no results. It still did not establish 90% independent SST accuracy. The later audits tested how much confidence to place in the gain under structural dependence.

**Primary records in this milestone:**

- [experiments/nested_lexical_replication_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_replication_v1/results/README.md)

<a id="milestone-64"></a>

## A.64. Does the gain mean imitation of one specific lexical rule?

**Integrated:** 2026-12-27T08:22:16-08:00 (PST). **Status:** Cached diagnostic; mechanism qualified. [Commit e224022](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e224022160b532f5096a3fb0729e37a88970c3c1).

The aligned student agreed more often with both the ratio lexical proxy and a plain lexical proxy. Most of its net movement toward the ratio proxy occurred where both lexical rules already agreed. On the 425 sentences where the proxies disagreed, preference for the ratio rule changed sign across starts. This did not establish that the ratio weighting itself was essential. The proxies were outer-fold classifiers, not the actual inner teachers that generated training targets. Their agreement with a student is a correspondence statistic, and following a wrong proxy can increase agreement while reducing accuracy. No new fit or forward pass was performed in this audit.

**Primary records in this milestone:**

- [experiments/nested_lexical_proxy_audit_v1/NEXT.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/NEXT.md)
- [experiments/nested_lexical_proxy_audit_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/PLAN.md)
- [experiments/nested_lexical_proxy_audit_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_lexical_proxy_audit_v1/README.md)

<a id="milestone-65"></a>

## A.65. Keeping target values but changing their ranking

**Integrated:** 2026-12-27T08:25:13-08:00 (PST). **Status:** Pre-fit ordering comparison. [Commit 9ffb2b0](https://github.com/maxxie114/sentiment-transformer-experiment/commit/9ffb2b02482f065bd0ddc7ea7ab831b224ac1c28).

To test whether the particular ratio-based assignment mattered, this design retained the existing target-value multiset while assigning it using a plain lexical ranking. It compared the resulting student against the ratio ordering, rotation and ordinary training. The manipulation had to change enough assignments before a neural comparison was admitted. This was not permission to search many rankings; it was a single fixed follow-up motivated by the proxy audit. Its result belongs to the next milestone.

**Primary records in this milestone:**

- [experiments/nested_plain_rank_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_plain_rank_v1/prefit/README.md)
- [experiments/nested_plain_rank_v1/prefit/rank-code/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_plain_rank_v1/prefit/rank-code/DESIGN.md)

<a id="milestone-66"></a>

## A.66. Plain ranking and ratio ranking essentially tie in observed accuracy

**Integrated:** 2026-12-27T08:29:54-08:00 (PST). **Status:** Negative improvement test. [Commit 1d0c866](https://github.com/maxxie114/sentiment-transformer-experiment/commit/1d0c8662970edacfc3aeef4395048242365610f2).

Plain ordering changed most target assignments yet produced 2,023/2,488 correct decisions against 2,024 for ratio ordering. The main effect was −0.040 pp, with an interval spanning both directions. It was not an equivalence proof: the two students exchanged many individual errors despite nearly identical totals. The plain order still beat rotation and exceeded ordinary by a small uncertain amount, but it did not improve the original nested recipe. No recipe or nominee change followed. The result narrows the mechanism claim without erasing the earlier aligned-target gain.

**Primary records in this milestone:**

- [experiments/nested_plain_rank_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/nested_plain_rank_v1/results/README.md)

<a id="milestone-67"></a>

## A.67. Where does nested supervision help: familiar versus novel word pairs?

**Integrated:** 2026-12-27T08:34:50-08:00 (PST). **Status:** Cached subgroup analysis. [Commit 84b8eda](https://github.com/maxxie114/sentiment-transformer-experiment/commit/84b8eda6ce17768d90fd02d17484e06b24d47b1e).

Training-root sentences were divided by the fraction of adjacent WordPiece pairs absent from fitting data. Aligned targets gained +1.457 pp over ordinary on the less-familiar half and +0.616 pp on the more-familiar half. The difference between these gains had an interval crossing zero. Balanced slices controlled some length and unseen-token differences, but remained retrospective diagnostics. The result showed that the observed gain was not confined to the easiest familiar-pair half; it did not prove a general compositional ability or that novelty caused the gain. Original dev and test were not reopened.

**Primary records in this milestone:**

- [experiments/training_pair_novelty_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/PLAN.md)
- [experiments/training_pair_novelty_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_pair_novelty_v1/README.md)

<a id="milestone-68"></a>

## A.68. Connected components reveal residual structural dependence

**Integrated:** 2026-12-27T08:37:59-08:00 (PST). **Status:** Structural audit and new split design. [Commit 43605a7](https://github.com/maxxie114/sentiment-transformer-experiment/commit/43605a74026e17f1dd0199575c90d375c7b3b2f1).

The audit connected inputs by defined containment and equal-token-multiset rules. Among 4,872 replication query roots,8 had direct fit neighbors and 945 required a removed bridge to connect to fitting data;3,919 were in separate full components. The largest full component contained 4,386 inputs and 436 roots. These observations showed why local phrase purging need not eliminate every defined path through related inputs. A five-block whole-component split was then constructed without fitting new models. It reduced each fit roster to 52,968 rows and assigned components as indivisible groups. This was a stricter engineering definition of separation, not proof of semantic or review-level independence.

**Primary records in this milestone:**

- [experiments/training_component_feasibility_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_feasibility_v1/PLAN.md)
- [experiments/training_component_feasibility_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_feasibility_v1/README.md)

<a id="milestone-69"></a>

## A.69. Checking whether one component explains the replicated gain

**Integrated:** 2026-12-27T08:43:24-08:00 (PST). **Status:** Positive sensitivity result; not new validation. [Commit dfd65e8](https://github.com/maxxie114/sentiment-transformer-experiment/commit/dfd65e85cb07407d85b1c2458b41cd815cc87a89).

The largest component contributed only 3 of the 101 net gains over ordinary. Removing its 368 query roots from the cached comparison left +1.088 pp; omitting any one represented component left a positive effect against both controls. Component resampling also retained positive intervals for these fixed fits. This strengthened the description of the original internal result: it was not driven entirely by one large group. It did not retroactively retrain the students under whole-component exclusion, prove a population minimum effect, or erase the structural paths identified in the preceding audit. Those questions required a new grouped experiment.

**Primary records in this milestone:**

- [experiments/training_component_sensitivity_v1/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_sensitivity_v1/PLAN.md)
- [experiments/training_component_sensitivity_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_component_sensitivity_v1/README.md)

<a id="milestone-70"></a>

## A.70. Whole-component grouping lowers lexical performance

**Integrated:** 2026-12-27T08:50:58-08:00 (PST). **Status:** Diagnostic loss under stricter rosters. [Commit dffd0dc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/dffd0dc11a2e12a8bcf54f9d309cc90727742b3c).

On the same 4,872 historical query roots, the ratio lexical model fell from 83.888% under historical purging to 82.512% under whole-component grouping, a −1.375 pp change. The plain lexical model also declined. On all 6,047 newly grouped query roots, the respective scores were 82.289% and 82.520%; these have a different denominator and should not be subtracted from the narrower historical figures. Both training membership and component structure changed, so the result does not isolate a single cause. It showed that the stricter split was meaningfully different and that optimistic internal performance could not simply be carried forward.

**Primary records in this milestone:**

- [experiments/training_grouped_lexical_v1/prefit/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/prefit/PLAN.md)
- [experiments/training_grouped_lexical_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/prefit/README.md)
- [experiments/training_grouped_lexical_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_lexical_v1/results/README.md)

<a id="milestone-71"></a>

## A.71. Restoring rootless components recovers only part of the loss

**Integrated:** 2026-12-27T08:56:49-08:00 (PST). **Status:** Limited diagnostic recovery. [Commit e50d8b2](https://github.com/maxxie114/sentiment-transformer-experiment/commit/e50d8b2da2fedc06e0b884f7a09d1f983f714786).

The control restored inputs from components that contained no complete sentence root, while retaining the grouped query structure. The ratio classifier gained 17/6,047 decisions, or +0.281 pp, and plain gained 3. On the 4,872-root historical comparison, ratio recovered 19 of 67 lost decisions, or 28.36%, below the predeclared half-recovery target. Thus the reduced amount of unrelated rootless training material did not account for the whole grouped-split deficit under this intervention. These were lexical diagnostics, not new Transformer scores. The final student panel still needed its own execution and evaluation.

**Primary records in this milestone:**

- [experiments/training_rootless_control_v1/prefit/PLAN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/prefit/PLAN.md)
- [experiments/training_rootless_control_v1/prefit/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/prefit/README.md)
- [experiments/training_rootless_control_v1/results/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_rootless_control_v1/results/README.md)

<a id="milestone-72"></a>

## A.72. Full grouped-student preflight: structurally ready, storage blocked

**Integrated:** 2026-12-27T09:01:34-08:00 (PST). **Status:** Engineering preflight; no real fit. [Commit 30daefc](https://github.com/maxxie114/sentiment-transformer-experiment/commit/30daefcdcd11c7f633acd50d1b2cfbdfe4324640).

The planned panel comprised five outer blocks,25 inner teacher partitions, two starts and three conditions, for 30 students. Independent reconstruction checked the component boundaries and all 40 distinct epoch schedules. At this stage no real model was built or scored. Available storage was 1,067,802,624 bytes against an initial requirement of 1,458,500,000, so admission failed. Synthetic timing references could not substitute for current runtime measurements. This chapter must not be read as a training result; it explains the disk and recovery work needed before the later real launch.

**Primary records in this milestone:**

- [experiments/training_grouped_student_preflight_v1/DESIGN.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_preflight_v1/DESIGN.md)
- [experiments/training_grouped_student_preflight_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_preflight_v1/README.md)

<a id="milestone-73"></a>

## A.73. A complete grouped execution adapter

**Integrated:** 2026-12-27T09:08:45-08:00 (PST). **Status:** Synthetic engineering success. [Commit 3a5c1d7](https://github.com/maxxie114/sentiment-transformer-experiment/commit/3a5c1d7ad18034b3b931ebfbf2c5a95983bddea6).

The adapter implemented admission, cross-fitted targets, bounded fitting, recovery, joint freeze, scoring and independent arithmetic checks. A 600-sequence generated fixture exercised 25 synthetic teachers,30 tiny Transformers,360 optimizer steps and interruption after five arms. A separate artificial full-size decision panel tested the statistics at 36,282 decisions. Seventeen deliberately invalid scenarios were rejected. These were useful software tests, not real sentiment results. The original 1,062,786-parameter starts were verified, but the production fit occurred after this source milestone. The earlier synthetic refusal remained in the snapshot and is not the production admission record.

**Primary records in this milestone:**

- [experiments/training_grouped_student_adapter_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_adapter_v1/README.md)
- [experiments/training_grouped_student_adapter_v1/RUNBOOK.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_adapter_v1/RUNBOOK.md)

<a id="milestone-74"></a>

## A.74. Production training completes; cancellation, export and archival delivery

**Integrated:** 2026-12-27T10:40:21-08:00 (PST). **Status:** Completed and archived; accuracy unknown. [Commit ebf62d6](https://github.com/maxxie114/sentiment-transformer-experiment/commit/ebf62d67ba1bbbdd0b63fb111078308b07d82064).

The actual production run fit 25 lexical teachers, generated 264,840 target slots and completed all 30 compact Transformers at 1,104 updates each. Its recorded fit phase ended 2026-12-27 at 18:05:22 UTC, or 10:05:22 PST, after 1,372.799 seconds. The user stopped the program before joint freeze or scoring. Sixteen private recovery returns had been confirmed at the stop, distinct from the later verification of all 30 exported model identities. The final release preserves Safetensors, configuration, tokenizer and matching source. No winner was selected, and no accuracy may be assigned to this panel. PR 78 also recovered seven historical scripts missing from Git history. The archival action preserved results; it did not restart the research objective.

**Primary records in this milestone:**

- [docs/ARCHIVE.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/docs/ARCHIVE.md)
- [experiments/training_grouped_student_archive_v1/README.md](https://github.com/maxxie114/sentiment-transformer-experiment/blob/ebf62d67ba1bbbdd0b63fb111078308b07d82064/experiments/training_grouped_student_archive_v1/README.md)
