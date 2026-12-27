set -eo pipefail
umask 077
source ga-pins.sh
op="$PWD/pr77-operator-v1"
out="$PWD/grouped-student-run-v1"
code="$PWD/gs-adapter-download"
args=("${ga_refs[@]}" --out "$out" --cache "$PWD/teacher-v1" --package "$ga_zip" --package-sha "$ga_hash" --pin "$ga_protocol")
check_memory(){ python -B - <<'PY'
import os,pathlib,shutil
cg=pathlib.Path('/sys/fs/cgroup');m=dict(l.split() for l in (cg/'memory.stat').read_text().splitlines());v=int(m['anon'])+int(m['kernel']);events=dict(l.split() for l in (cg/'memory.events').read_text().splitlines());assert int(events['oom_kill'])==3 and int((cg/'memory.max').read_text())==4294967296 and v<2**31 and os.sched_getaffinity(0)=={0,1};print('memory and affinity pass; anon+kernel',v,'free storage',shutil.disk_usage('.').free)
PY
}
runstage(){
 local name=$1 stage=$2; shift 2; test ! -e "$op/$name.log"; test ! -e "$op/$name.elapsed"; test ! -e "$op/$name.status"; check_memory; date -u; echo "starting $stage; dispatcher $$"; local ec=0
 /usr/bin/time -f '%e s, %M KiB peak RSS, status %x' -o "$op/$name.elapsed" "$PY" -B -u "$code/execute.py" "$stage" "${args[@]}" "$@" >"$op/$name.log" 2>&1 || ec=$?
 echo "$ec" >"$op/$name.status"; tail -18 "$op/$name.log"; cat "$op/$name.elapsed"; date -u; df -B1 .; cat /sys/fs/cgroup/memory.events; return "$ec"
}
