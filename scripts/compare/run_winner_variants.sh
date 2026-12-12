cd ~/sisap_compare
while IFS= read -r line; do
  [ -z "$line" ] && continue
  c=$(echo "$line" | sed -E 's/.*-cfg_name ([^ ]+).*/\1/')
  mkdir -p out/winner_var/$c; echo "$line" > out/winner_var/$c/portfolio.txt
  cat data/wiki2m/wiki2m.h5 > /dev/null
  t0=$(date +%s.%N)
  docker run --rm --cpus=8 --memory=9g -e PARLAY_NUM_THREADS=8 -v ~/sisap_compare/data/wiki2m:/tira-data/input:ro \
    -v ~/sisap_compare/out/winner_var/$c:/tira-data/output pipnn:rebuilt sh -c "/app/neighbors-pipnn -input /tira-data/input/wiki2m.h5 \
    -task_description /tira-data/input/config.json -output /tira-data/output -data_type float -dist_func mips \
    -rsq -rsq_bits 8 -stream_quantize -build_rsq1_panel -query_configs /tira-data/output/portfolio.txt" > out/winner_var/$c/stdout.log 2>&1
  t1=$(date +%s.%N); echo "winner_var,$c,$(echo "$t1 - $t0" | bc),$?" | tee -a compare_runs.csv
done < winner_variants.txt
docker run --rm -v ~/sisap_compare:/c riayn:task1 python3 /app/scripts/eval_compare.py /c/data/wiki2m/gold_sample.h5 /c/out/winner_var | tail -7
