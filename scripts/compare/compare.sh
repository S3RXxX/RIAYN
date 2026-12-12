#!/usr/bin/env bash
# Same-machine comparison: RIAYN vs winner (PiPNN, Rubel) vs 2nd (plain-local-search).
# One process per configuration, wall clock from container start to exit (load + encode + build + write),
# identical limits: 8 CPUs, 9 GB, 8 threads, same input file on the WSL ext4 disk, page cache warmed first.
set -u
ROOT=$HOME/sisap_compare
DATA=$ROOT/data/wiki2m
NAME=wiki2m
OUT=$ROOT/out
CSV=$ROOT/compare_runs.csv
LIMITS="--cpus=8 --memory=9g"
mkdir -p "$OUT"
[ -f "$CSV" ] || echo "method,config,wall_s,exit" > "$CSV"
METHODS=${METHODS:-"riayn winner pls"}

warm() { cat "$DATA/$NAME.h5" > /dev/null; }
timed() {   # method config cmd...
  local m=$1 c=$2; shift 2
  mkdir -p "$OUT/$m/$c"
  warm
  local t0=$(date +%s.%N)
  "$@" > "$OUT/$m/$c/stdout.log" 2>&1
  local rc=$?
  local t1=$(date +%s.%N)
  echo "$m,$c,$(echo "$t1 - $t0" | bc),$rc" | tee -a "$CSV"
}

for M in $METHODS; do
case $M in
riayn)
  for c in s421c8 s321c8 s31c16; do
    timed riayn $c docker run --rm $LIMITS -e OMP_NUM_THREADS=8 -v "$DATA":/data:ro -v "$OUT/riayn/$c":/out \
      riayn:task1 python3 /app/scripts/riayn_task1.py --input /data/$NAME.h5 --config /data/config.json \
      --output /out --threads 8 --only $c
  done ;;
winner)
  i=0
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    c=$(echo "$line" | sed -E 's/.*-cfg_name ([^ ]+).*/\1/')
    mkdir -p "$OUT/winner/$c"; echo "$line" > "$OUT/winner/$c/portfolio.txt"
    timed winner $c docker run --rm $LIMITS -e PARLAY_NUM_THREADS=8 -v "$DATA":/tira-data/input:ro \
      -v "$OUT/winner/$c":/tira-data/output pipnn:rebuilt sh -c "/app/neighbors-pipnn -input /tira-data/input/$NAME.h5 \
      -task_description /tira-data/input/config.json -output /tira-data/output -data_type float -dist_func mips \
      -rsq -rsq_bits 8 -stream_quantize -build_rsq1_panel -query_configs /tira-data/output/portfolio.txt"
    i=$((i+1))
  done < $ROOT/winner/portfolio.task1.txt ;;
pls)
  for c in "qn12_ln2_k96:--qn 12 --ln 2 -k 96" "qn8_ln2_k96:--qn 8 --ln 2 -k 96" "qn12_ln1_k96:--qn 12 --ln 1 -k 96" \
           "qn6_ln2_k64:--qn 6 --ln 2 -k 64" "qn8_ln1_k64:--qn 8 --ln 1 -k 64" "qn4_ln2_k64:--qn 4 --ln 2 -k 64"; do
    lab=${c%%:*}; args=${c#*:}
    timed pls $lab docker run --rm $LIMITS -v "$DATA":/data:ro -v "$OUT/pls/$lab":/out --entrypoint /app/KNN \
      pls:rebuilt /data/$NAME.h5 -o /out/pls-$NAME-$lab.h5 -d $NAME -t 8 $args
  done ;;
esac
done
