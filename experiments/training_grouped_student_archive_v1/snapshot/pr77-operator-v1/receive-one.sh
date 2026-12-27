set -eo pipefail
source pr77-operator-v1/bound-targets.sh
n=$1
name=$2
ref=$3
check_memory
set -C
runstage "witness-$n" witness "${bound[@]}" --arm "$name" --reference-digest "$ref"
