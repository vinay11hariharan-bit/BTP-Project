#!/bin/bash
# check_tsmc65.sh - checks the TSMC 65 nm files the scripts use, before the first Genus/Innovus run.
# Prints file names, cell names, pin names and layer directions only (no library contents; TSMC NDA).
# Usage (from asic/syn):  bash check_tsmc65.sh hvt     (high-Vt kit tcbn65gplushvt, LIBRARY=tsmc65hvt)
#                         bash check_tsmc65.sh         (standard-Vt kit tcbn65gplus, LIBRARY=tsmc65)
KIT=tcbn65gplus; [ "$1" = "hvt" ] && KIT=tcbn65gplushvt
find_home() {   # $1 = kit: the first folder that holds its typical library (as tsmc65_paths.tcl does)
    for D in ${TSMC_HOME:-} /vlsi/pdk/tsmc_gp_65_stdio/${1}_200a/TSMCHOME/digital \
             /vlsi/pdk/tsmc/TSMC_Shalabh_Feb26_2014/TSMCHOME/digital; do
        [ -r "$D/Front_End/timing_power_noise/NLDM/${1}_200a/${1}tc.lib" ] && { echo "$D"; return; }
    done
}
D=$(find_home $KIT)
[ -z "$D" ] && { echo "Kit $KIT not found or not readable (id -nG must show tsmc65)"; exit 1; }
echo "== Kit used: $KIT in $D"
NLDM=$D/Front_End/timing_power_noise/NLDM/${KIT}_200a
LEF=$D/Back_End/lef/${KIT}_200a/lef/${KIT}_6lmT2.lef
CAP=$(find_home tcbn65gplus)/Back_End/lef/tcbn65gplus_200a/techfiles/captable
echo
echo "== Files (OK = readable)"
for f in $NLDM/${KIT}tc.lib $NLDM/${KIT}wc.lib $LEF \
         "$CAP/cln65g+_1p06m+alrdl_typical_top2.captable" "$CAP/cln65g+_1p06m+alrdl_rcworst_top2.captable"; do
    if [ -r "$f" ]; then echo "   OK       $f"; else echo "   MISSING  $f"; fi
done
echo
echo "== Typical corner: $(grep -m3 -E "nom_voltage|nom_temperature|nom_process" $NLDM/${KIT}tc.lib | tr -s ' ' | tr '\n' ' ')"
echo "== Slow corner:    $(grep -m3 -E "nom_voltage|nom_temperature|nom_process" $NLDM/${KIT}wc.lib | tr -s ' ' | tr '\n' ' ')"
echo
CG=$(grep -m1 -oE 'cell *\( *"?CKLNQD1[A-Za-z]*"? *\)' $NLDM/${KIT}tc.lib | grep -oE 'CKLNQD1[A-Za-z]*')
echo "== Clock-gating cell: $CG (cell-name suffix '${CG#CKLNQD1}'); its pins (the wrapper uses CP, E, TE, Q):"
awk -v c="$CG" '$0 ~ "cell *\\( *\"?"c"\"? *\\)"{f=1;next} f&&/^ *cell *\(/{exit} f' $NLDM/${KIT}tc.lib \
    | grep -oE 'pin *\( *"?[A-Za-z0-9_]+' | sed 's/.*( *"\?//' | tr '\n' ' '; echo
echo
echo "== Cells in the LEF: fillers, well taps, antenna diode, clock buffers"
for pat in "FILL" "TAP" "ANTENNA" "CKBD4" "CKND4" "DFQD1"; do
    echo "   $pat : $(grep -E "^MACRO ${pat}" $LEF | awk '{print $2}' | tr '\n' ' ')"
done
echo "   macros in total: $(grep -c '^MACRO' $LEF);  site core: $(grep -c '^SITE core' $LEF);  metal layers: $(grep -cE '^LAYER M[0-9]+$' $LEF)"
echo
echo "Done. Paste this whole output to Claude."
