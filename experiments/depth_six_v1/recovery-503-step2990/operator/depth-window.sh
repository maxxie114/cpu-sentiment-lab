#!/bin/bash
set -eo pipefail
source depth-env.sh
exec 9>study-dispatch.lock
flock -n 9 || { echo 'active dispatcher'; exit 1; }
case "$1" in 503|509|521) ;; *) exit 1;; esac
[[ $2 =~ ^([1-9]|1[0-9]|2[0-5])$ ]] || exit 1
test ! -e depth-dev-v1 && test ! -e depth-run-v1/freeze.json && test ! -e "depth-run-v1/arms/$1-depth6/done.json" || { echo 'Already complete or scored'; exit 1; }
python - <<'PY'
from pathlib import Path
import hashlib,json,shutil
r=lambda f:json.loads(f.read_bytes());h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();assert {x.name:h(x) for x in Path('pr27/src/cpu_sentiment').glob('*.py')}==r(Path('teacher-v1/lock.json'))['sources']['pr27_source'];assert h(Path('depth-run-v1/protocol.json'))=='867dafff986f89998faf34a57c022cdff3ec79951dee4588abd72601840ff599';assert h(Path('depth-download-v1.zip'))=='5fb387e097f0b8846566bebcc5051edc0caa9f085b6449732924f2953e776e41';assert shutil.disk_usage('.').free>=8*(1<<30);print('source and storage verified')
PY
echo "BEGIN $(date -u +%FT%TZ) depth6 seed=$1 segments=$2"
"$PY" -u depth-v1/depth_study.py fit "${depth_args[@]}" "${depth_lock[@]}" --seed "$1" --segments "$2"
echo "END $(date -u +%FT%TZ) depth6 seed=$1"
if test -f "depth-run-v1/arms/$1-depth6/done.json"; then sha256sum "depth-run-v1/arms/$1-depth6/done.json"; fi
