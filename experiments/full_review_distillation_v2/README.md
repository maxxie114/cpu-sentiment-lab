# Full-review distillation v2: corrected input scaling

GPU training running. This amendment scales positional inputs to 0.05, the only model change from the [preserved stalled v1](../full_review_distillation_v1/README.md). It restarts the same two matched arms from scratch, with the same 48,870 soft-labeled reviews, 21,694 gold fit reviews and 3,078 validation reviews.

Training-only diagnostics justified the scaling change; their 93.16% figure is not a validation or test score. [Protocol](PROTOCOL.md).
