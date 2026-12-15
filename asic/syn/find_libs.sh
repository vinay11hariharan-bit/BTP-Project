#!/bin/bash
# find_libs.sh - lists the TSMC 65 nm library files on the lab server, so you can fill in config.tcl.
# Usage:  bash find_libs.sh            (searches /vlsi; can take a few minutes)
#         bash find_libs.sh /some/dir  (searches another directory)
ROOT="${1:-/vlsi}"
ROOT="${ROOT%/}/"   # trailing slash: follow the folder even if it is a symbolic link
echo "Searching $ROOT ..."
echo
echo "== 0. Folders whose name mentions TSMC, 65 nm, PDK or ARM (first 4 levels) =="
timeout 300 find "$ROOT" -maxdepth 4 -type d \( -iname "*tsmc*" -o -iname "*65*" -o -iname "*pdk*" -o -iname "*arm*" -o -iname "*artisan*" \) 2>/dev/null | sort | head -60
echo
echo "== 1. Liberty timing/power files of the TSMC 65 nm standard cells (tcbn65*.lib) =="
echo "   GP = tcbn65gplus or tcbn65gp. Corner in the name: tc = typical, wc = worst, bc = best."
timeout 900 find "$ROOT" -iname "tcbn65*.lib" -o -iname "tcbn65*.lib.gz" 2>/dev/null | grep -iv "ccs\|ecsm" | sort | head -60
echo
echo "== 2. LEF files (cell shapes, for Innovus later) =="
timeout 900 find "$ROOT" \( -iname "tcbn65*.lef" -o -iname "*65*tech*.lef" -o -iname "*N65*.lef" \) 2>/dev/null | sort | head -20
echo
echo "== 3. Parasitic extraction files (for Innovus later) =="
timeout 900 find "$ROOT" \( -iname "*qrcTech*" -o -iname "*.captable" -o -iname "*.capTbl" \) 2>/dev/null | grep -i "65" | sort | head -20
echo
echo "== 4. ARM memory compilers (for the weight memory later) =="
timeout 900 find "$ROOT" -maxdepth 8 -type d \( -iname "*rf_2p*" -o -iname "*rf_sp*" -o -iname "*sram_sp*" -o -iname "*sram_dp*" -o -iname "*memory_compiler*" -o -iname "*memcomp*" \) 2>/dev/null | sort | head -30
echo
echo "Done. Paste this whole output to Claude."
