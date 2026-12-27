source gs-check-env.sh
source depth-allocator.sh
ga_refs=("${gsparents[@]}" --preflight "$PWD/gs-preflight-download" --reader "$PWD/pair-novelty-download" --sparse "$PWD/span-audit-download" --sources "$PWD/pr27/src/cpu_sentiment" --execution "$PWD/fresh")
