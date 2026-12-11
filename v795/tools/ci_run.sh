#!/bin/sh
# Usage: sh ci_run.sh DATUM K2 T DT NAME NU SECONDS
# Runs (or resumes) one run into out/ and ck/. Exit 0 when finished or checkpointed, else the error code.
set -u
mkdir -p out ck
[ -s "out/$5.json" ] && { echo "$5 already finished"; exit 0; }
python3 -I v795/tools/longtime_v795.py "$1" "$2" "$3" "$4" "out/$5.npz" --nu "$6" \
  --checkpoint "ck/$5.ckpt.npz" --deadline $(( $(date +%s) + $7 )) > "out/$5.json.part" 2>> "out/$5.err"
rc=$?
if [ $rc -eq 0 ]; then mv "out/$5.json.part" "out/$5.json"; rm -f "ck/$5.ckpt.npz"; cat "out/$5.json"; exit 0; fi
rm -f "out/$5.json.part"
[ $rc -eq 3 ] && { echo "$5 checkpointed"; exit 0; }
exit $rc
