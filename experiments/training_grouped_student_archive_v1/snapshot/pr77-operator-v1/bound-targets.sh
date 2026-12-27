source pr77-operator-v1/bound-run.sh
targets=1a6d330482c92b1cd11c09891e6f56c8cf30c3d6b80d330bbd4489ecb9beb571
printf '%s  %s\n' "$targets" "$out/targets.json" | sha256sum --check --status
test "$(cat "$op/targets-01.status")" = 0
bound=(--run "$run" --targets "$targets")
