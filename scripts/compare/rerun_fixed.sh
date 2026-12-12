set -e
cd /mnt/c/Users/User/MIRI/3MIRI/I2R/RIAYN && docker build -q -f docker/riayn.Dockerfile -t riayn:task1 . | tail -1
cd ~/sisap_compare
for c in f421_2p25 f421_2p5 f421_2p75 f421_3p0 f321_3p0 f321_3p25 f321_3p5; do
  mkdir -p out/riayn_fixed/$c; cat data/wiki2m/wiki2m.h5 > /dev/null
  t0=$(date +%s.%N)
  docker run --rm --cpus=8 --memory=9g -e OMP_NUM_THREADS=8 -v ~/sisap_compare/data/wiki2m:/data:ro -v ~/sisap_compare/out/riayn_fixed/$c:/out \
    riayn:task1 python3 /app/scripts/riayn_task1.py --input /data/wiki2m.h5 --config /data/config.json --output /out --threads 8 --only $c \
    > out/riayn_fixed/$c/stdout.log 2>&1
  t1=$(date +%s.%N); echo "riayn_fixed,$c,$(echo "$t1 - $t0" | bc),0" | tee -a compare_runs.csv
done
docker run --rm -v ~/sisap_compare:/c riayn:task1 python3 /app/scripts/eval_compare.py /c/data/wiki2m/gold_sample.h5 /c/out/riayn_fixed | tail -10
