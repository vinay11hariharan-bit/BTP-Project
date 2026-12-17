#!/bin/bash
# check_tsmc65.sh - checks the TSMC 65 nm files the scripts use, before the first Genus/Innovus run.
# Prints file names, cell names, pin names and layer directions only (no library contents; TSMC NDA).
# Usage (from asic/syn):  bash check_tsmc65.sh
for D in ${TSMC_HOME:-} /vlsi/pdk/tsmc_gp_65_stdio/tcbn65gplus_200a/TSMCHOME/digital \
         /vlsi/pdk/tsmc/TSMC_Shalabh_Feb26_2014/TSMCHOME/digital; do
    [ -r "$D/Front_End/timing_power_noise/NLDM/tcbn65gplus_200a/tcbn65gplustc.lib" ] && break
done
echo "== Kit used: $D"
NLDM=$D/Front_End/timing_power_noise/NLDM/tcbn65gplus_200a
LEF=$D/Back_End/lef/tcbn65gplus_200a/lef/tcbn65gplus_6lmT2.lef
CAP=$D/Back_End/lef/tcbn65gplus_200a/techfiles/captable
echo
echo "== Files (OK = readable)"
for f in $NLDM/tcbn65gplustc.lib $NLDM/tcbn65gpluswc.lib $LEF \
         "$CAP/cln65g+_1p06m+alrdl_typical_top2.captable" "$CAP/cln65g+_1p06m+alrdl_rcworst_top2.captable"; do
    if [ -r "$f" ]; then echo "   OK       $f"; else echo "   MISSING  $f"; fi
done
echo
echo "== Typical corner: $(grep -m3 -E "nom_voltage|nom_temperature|nom_process" $NLDM/tcbn65gplustc.lib | tr -s ' ' | tr '\n' ' ')"
echo "== Slow corner:    $(grep -m3 -E "nom_voltage|nom_temperature|nom_process" $NLDM/tcbn65gpluswc.lib | tr -s ' ' | tr '\n' ' ')"
echo
echo "== Pins of the clock-gating cell CKLNQD1 (the wrapper uses CP, E, TE, Q)"
awk '/cell *\( *"?CKLNQD1"? *\)/{f=1} f&&/^ *cell *\(/&&!/CKLNQD1"? *\)/{exit} f' $NLDM/tcbn65gplustc.lib \
    | grep -oE 'pin *\( *"?[A-Za-z0-9_]+' | sed 's/.*( *"\?//' | tr '\n' ' '; echo
echo
echo "== Cells in the LEF: fillers, well taps, antenna diode, decaps"
for pat in "FILL" "TAP" "ANTENNA" "DCAP"; do
    echo "   $pat : $(grep -E "^MACRO ${pat}" $LEF | awk '{print $2}' | tr '\n' ' ')"
done
echo "   macros in total: $(grep -c '^MACRO' $LEF);  site core: $(grep -c '^SITE core' $LEF)"
echo "   power pins of DFQD1: $(awk '/^MACRO DFQD1$/{f=1} f&&/^END DFQD1/{exit} f&&/PIN /{print $2}' $LEF | tr '\n' ' ')"
echo
echo "== Metal directions (the power ring uses M5 and M6)"
awk '/^LAYER M[1-6]$/{l=$2} l&&/DIRECTION/{print "   " l, $2; l=""}' $LEF
echo
echo "== Low-leakage (high-Vt) kit, for a later run"
ls -d /vlsi/pdk/tsmc_gp_65_stdio/tcbn65gplushvt_200a/TSMCHOME/digital/Front_End/timing_power_noise/NLDM/*/tcbn65gplushvttc.lib 2>/dev/null || echo "   tcbn65gplushvttc.lib not found"
echo
echo "Done. Paste this whole output to Claude."
