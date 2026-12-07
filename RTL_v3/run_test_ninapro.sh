#!/bin/bash
# Phase 4b: NinaPro EMG through 2 and 3 complete v3 chips (tb/test_chip_ninapro.py).
# Run from RTL_v3/.
#   bash run_test_ninapro.sh dry                          no dataset needed: fake DB2 files (tb/fake_db2.py),
#                                                          make_case_v3.py on them, 3 s on 2 chips (~5 min)
#   bash run_test_ninapro.sh tb/cases/ninapro_s1_r3.npz   a real case from Colab: the whole 20.5 s on
#                                                          2 chips (8+4) and 3 chips (4+4+4) (~1-1.5 h)
# Logs go to logs_ninapro/; the summary is printed at the end and kept in logs_ninapro/SUMMARY.
cd "$(dirname "$0")"
L=logs_ninapro
mkdir -p $L
rm -f $L/SUMMARY
run() {   # name, environment settings, command...
  local name=$1; shift; local envs=$1; shift
  printf "%-34s running...  " "$name"
  env $envs "$@" > $L/$name.log 2>&1
  local r="FAIL, see $L/$name.log"
  if grep -q "FAIL=0" $L/$name.log && ! grep -q "FAIL=[1-9]" $L/$name.log; then r="PASS"; fi
  echo "$r"
  echo "$name | $r" >> $L/SUMMARY
  grep -h "BIT-EXACT\|ACCURACY\|WHOLE test" $L/$name.log | sed 's/^.*cocotb.tb *//' | sed 's/^/      /' >> $L/SUMMARY
}
if [ "$1" = "dry" ]; then
  D=$(mktemp -d)
  python3 tb/fake_db2.py --out $D/db2 --subjects 4 > $L/dry_make.log 2>&1
  (cd $D && python3 "$OLDPWD/tb/make_case_v3.py" --data $D/db2 --cache $D/cache --test 2 --rep 3 --share 0.8 --out $D/cases) >> $L/dry_make.log 2>&1
  run dry_fake_2chips_8+4_3s "EMG_SECONDS=3" python3 tb/test_chip_ninapro.py $D/cases/ninapro_s2_r3.npz 2 8+4
  rm -rf $D
else
  C=${1:?give a case file, or "dry"}
  run "$(basename $C .npz)_2chips_8+4" "X=1" python3 tb/test_chip_ninapro.py $C 2 8+4
  run "$(basename $C .npz)_3chips_4+4+4" "X=1" python3 tb/test_chip_ninapro.py $C 3 4+4+4
fi
echo
cat $L/SUMMARY
