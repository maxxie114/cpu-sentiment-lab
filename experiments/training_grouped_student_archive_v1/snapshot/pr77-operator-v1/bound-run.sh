source pr77-operator-v1/env-v2.sh
run=03b02fe6832e6b46c9d1c0de701c04901100de64eeed5c4a4279f607b7b38feb
printf '%s  %s\n' "$run" "$out/lock.json" "$ga_protocol" "$out/protocol.json" "$ga_hash" "$ga_zip" d203223f51d0640f7c616524649d609a22c74f149c2f77b79c914e5f3fc5b4c6 "$out/roster.json" | sha256sum --check --status
test "$(cat "$op/lock-01.status")" = 0
