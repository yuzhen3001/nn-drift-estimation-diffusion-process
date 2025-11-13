#!/bin/bash
export PYTHONUNBUFFERED=1


# parameters
N_values=(100 200 500 1000 2000 5000)
d_values=(1 2)
K_N_values=(2 4 8 16 32)
s_max_per=0
layer_sizes="[1,16,32,16,1]"
SCRIPT="run_exp.py"
estimator="Ridge"


for N in "${N_values[@]}"; do
    for d in "${d_values[@]}"; do
          for K_N in "${K_N_values[@]}"; do

              cmd="python $SCRIPT \
                  --estimator $estimator \
                  --N $N \
                  --d $d \
                  --s_max_per $s_max_per \
                  --layer_sizes '$layer_sizes' \
                  --K_N $K_N"

              echo "Running: $cmd"
              eval "$cmd"

          done
    done
done

wait
echo "Ridge experiments completed."

