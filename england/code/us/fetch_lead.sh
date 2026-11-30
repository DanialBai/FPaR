#!/bin/bash
# Download the DOE LEAD Tool 2022 files for the 50 states and the District of Columbia and keep the two tract files.
# Usage: bash fetch_lead.sh OUT_DIR
# Downloads resume if the script is started again. Each zip is checked before its tract files are extracted.
set -u
out=$1; mkdir -p "$out/zip" "$out/tracts"
base="https://data.openei.org/files/6219"
states="AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY"
for s in $states; do
  z="$out/zip/$s-2022-LEAD-data.zip"
  if [ ! -f "$out/tracts/$s.done" ]; then
    for attempt in 1 2 3 4 5; do
      curl -s -L -C - -m 3600 -A "research-client/1.0" -o "$z" "$base/$s-2022-LEAD-data.zip"
      unzip -tq "$z" >/dev/null 2>&1 && break
      sleep $((attempt * 10))
    done
    if unzip -tq "$z" >/dev/null 2>&1; then
      unzip -o -q -j "$z" "*AMI Census Tracts 2022.csv" "*FPL Census Tracts 2022.csv" -d "$out/tracts" && touch "$out/tracts/$s.done"
      echo "$(date +%H:%M:%S) $s ok $(stat -c %s "$z") bytes"
    else
      echo "$(date +%H:%M:%S) $s FAILED"
    fi
  else
    echo "$s already extracted"
  fi
done
for f in "Data Dictionary 2022.xlsx" "LEAD Tool Census Tracts List 2022.xlsx"; do
  [ -f "$out/$f" ] || curl -s -L -m 600 -A "research-client/1.0" -o "$out/$f" "$base/$(echo "$f" | sed 's/ /%20/g')"
done
echo "done: $(ls "$out/tracts" | grep -c 'AMI Census Tracts') AMI tract files"
