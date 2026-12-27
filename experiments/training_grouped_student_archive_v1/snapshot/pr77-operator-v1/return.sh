set -eo pipefail
umask 077
(cd custody-kit; sha256sum -c --status SHA256SUMS)
test "$(cat pr77-operator-v1/index.pin)" = f559e93cf82c5f78d168ba58d5144ebf46b8413f76e50dfa2af0b18216e0d56e
python -B -u pr77-operator-v1/transport.py "$1"
