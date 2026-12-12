cd ~/sisap_compare
W="-data_type float -dist_func mips -rsq -rsq_bits 8 -stream_quantize -build_rsq1_panel"
for rep in 1 2 3; do
  for c in v_521_nf32; do
    cat data/wiki2m/wiki2m.h5 > /dev/null; t0=$(date +%s.%N)
    docker run --rm --cpus=8 --memory=9g -e PARLAY_NUM_THREADS=8 -v ~/sisap_compare/data/wiki2m:/tira-data/input:ro \
      -v ~/sisap_compare/out/winner_var/$c:/tira-data/output pipnn:rebuilt sh -c "/app/neighbors-pipnn -input /tira-data/input/wiki2m.h5 \
      -task_description /tira-data/input/config.json -output /tira-data/output $W -query_configs /tira-data/output/portfolio.txt" > /dev/null 2>&1
    t1=$(date +%s.%N); echo "rep,winner_$c,$(echo "$t1 - $t0" | bc)" | tee -a repeats.csv
  done
  for c in 01_a_531_nf32; do
    cat data/wiki2m/wiki2m.h5 > /dev/null; t0=$(date +%s.%N)
    docker run --rm --cpus=8 --memory=9g -e PARLAY_NUM_THREADS=8 -v ~/sisap_compare/data/wiki2m:/tira-data/input:ro \
      -v ~/sisap_compare/out/winner/$c:/tira-data/output pipnn:rebuilt sh -c "/app/neighbors-pipnn -input /tira-data/input/wiki2m.h5 \
      -task_description /tira-data/input/config.json -output /tira-data/output $W -query_configs /tira-data/output/portfolio.txt" > /dev/null 2>&1
    t1=$(date +%s.%N); echo "rep,winner_$c,$(echo "$t1 - $t0" | bc)" | tee -a repeats.csv
  done
  for c in f421_3p0 s321c8; do
    mkdir -p out/rep/$c; cat data/wiki2m/wiki2m.h5 > /dev/null; t0=$(date +%s.%N)
    docker run --rm --cpus=8 --memory=9g -e OMP_NUM_THREADS=8 -v ~/sisap_compare/data/wiki2m:/data:ro -v ~/sisap_compare/out/rep/$c:/out \
      riayn:task1 python3 /app/scripts/riayn_task1.py --input /data/wiki2m.h5 --config /data/config.json --output /out --threads 8 --only $c > out/rep/$c/stdout_$rep.log 2>&1
    t1=$(date +%s.%N); echo "rep,riayn_$c,$(echo "$t1 - $t0" | bc)" | tee -a repeats.csv
    docker run --rm -v ~/sisap_compare:/c riayn:task1 python3 /app/scripts/eval_compare.py /c/data/wiki2m/gold_sample.h5 /c/out/rep/$c | sed -n 2p
  done
done
