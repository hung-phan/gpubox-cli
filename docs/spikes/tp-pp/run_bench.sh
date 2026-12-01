#!/bin/bash
# usage: run_bench.sh <label> [extra env...]  — torchrun allreduce.py on both workers (2 nodes x 8 ranks)
set -u
label=$1; shift
k="kubectl -n gpubox-test"
mapfile -t W < <($k get pods -o name -l ray.io/node-type=worker | sort)
ip=$($k get ${W[0]} -o jsonpath='{.status.podIP}')
for i in 0 1; do
  $k cp allreduce.py ${W[$i]#pod/}:/tmp/allreduce.py -c ray-worker
done
for i in 0 1; do
  $k exec ${W[$i]} -c ray-worker -- env NCCL_DEBUG=INFO "$@" torchrun --nnodes 2 --nproc-per-node 8 --node-rank $i \
    --master-addr $ip --master-port 29611 /tmp/allreduce.py > out-$label-$i.log 2>&1 &
done
wait
rg -o 'RESULT .*' out-$label-0.log; rg -o 'via NET/[A-Za-z]+' out-$label-0.log | sort | uniq -c | head -3
