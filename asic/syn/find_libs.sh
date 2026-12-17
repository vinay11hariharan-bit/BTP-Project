#!/bin/bash
# find_libs.sh - lists the TSMC 65 nm library files on the lab server, so Claude can fill in config.tcl and
# innovus_pnr.tcl. It prints file NAMES and cell NAMES only, never the contents of a library (TSMC NDA).
# Usage:  bash find_libs.sh            (searches /vlsi/pdk; can take a few minutes)
#         bash find_libs.sh /some/dir  (searches another directory, e.g. /vlsi)
ROOT="${1:-/vlsi/pdk}"
ROOT="${ROOT%/}/"   # trailing slash: follow the folder even if it is a symbolic link
echo "== Your groups (tsmc65 must be in the list; if it was just added: log out, log in, start a NEW tmux) =="
id -nG
echo
echo "Searching $ROOT ..."
echo
echo "== 0. Folders whose name mentions TSMC, 65 nm, PDK or ARM (first 4 levels) =="
timeout 300 find "$ROOT" -maxdepth 4 -type d \( -iname "*tsmc*" -o -iname "*65*" -o -iname "*pdk*" -o -iname "*arm*" -o -iname "*artisan*" \) 2>/dev/null | sort | head -60
echo
echo "== 1. Liberty timing/power files of the TSMC 65 nm standard cells (tcbn65*.lib) =="
echo "   GP = tcbn65gplus or tcbn65gp. Corner in the name: tc = typical, wc = worst, bc = best."
LIBS=$(timeout 900 find "$ROOT" \( -iname "tcbn65*.lib" -o -iname "tcbn65*.lib.gz" \) 2>/dev/null | grep -iv "ccs\|ecsm" | sort)
echo "$LIBS" | head -60
echo
echo "== 2. LEF files (cell shapes and the technology, for Innovus) =="
LEFS=$(timeout 900 find "$ROOT" \( -iname "tcbn65*.lef" -o -iname "*65*tech*.lef" -o -iname "*N65*.lef" -o -iname "*9lm*.lef" -o -iname "*_9M*.lef" \) 2>/dev/null | sort)
echo "$LEFS" | head -30
echo
echo "== 3. Parasitic extraction files (for Innovus) =="
timeout 900 find "$ROOT" \( -iname "*qrcTech*" -o -iname "*.captable" -o -iname "*.capTbl" -o -iname "*.tch" \) 2>/dev/null | grep -i "65\|N65\|crn65" | sort | head -30
echo
echo "== 4. Verilog cell models (for the gate-level simulation) =="
timeout 900 find "$ROOT" -iname "tcbn65*.v" 2>/dev/null | sort | head -10
echo
echo "== 5. ARM memory compilers (for the weight memory later) =="
timeout 900 find "$ROOT" -maxdepth 8 -type d \( -iname "*rf_2p*" -o -iname "*rf_sp*" -o -iname "*sram_sp*" -o -iname "*sram_dp*" -o -iname "*memory_compiler*" -o -iname "*memcomp*" \) 2>/dev/null | sort | head -30
echo
# ---- cell names the scripts need, from the first typical-corner GP library found
TC=$(echo "$LIBS" | grep -i "gplus" | grep -i "tc" | grep -iv "hvt\|lvt" | head -1)
[ -z "$TC" ] && TC=$(echo "$LIBS" | grep -i "tc" | grep -iv "hvt\|lvt" | head -1)
echo "== 6. Cell names in $TC =="
if [ -n "$TC" ]; then
    CAT=cat; case "$TC" in *.gz) CAT=zcat;; esac
    $CAT "$TC" | grep -o "^ *cell *( *\"\?[A-Za-z0-9_]*" | sed 's/.*( *"\?//' > /tmp/tsmc_cells_$$.txt
    echo "   cells in the library: $(wc -l < /tmp/tsmc_cells_$$.txt)"
    for pat in "^CKLNQ" "^CKLHQ" "^CKBD" "^CKND" "^FILL" "^DCAP" "^ANTENNA" "^TAP" "^TIE" "^DFQD1$" "^BUFFD1$"; do
        echo "   $pat : $(grep -E "$pat" /tmp/tsmc_cells_$$.txt | tr '\n' ' ')"
    done
    rm -f /tmp/tsmc_cells_$$.txt
    echo "   nominal voltage / temperature: $($CAT "$TC" | grep -m2 -E "nom_voltage|nom_temperature" | tr -s ' ' | tr '\n' ' ')"
fi
echo
echo "== 7. Site and metal layers in the LEF files =="
for f in $(echo "$LEFS" | head -6); do
    echo "   $f: sites [$(grep -E "^SITE " "$f" | awk '{print $2}' | sort -u | tr '\n' ' ')] layers [$(grep -E "^LAYER " "$f" | awk '{print $2}' | tr '\n' ' ')]"
done
echo
echo "Done. Paste this whole output to Claude (it holds only file and cell names)."
