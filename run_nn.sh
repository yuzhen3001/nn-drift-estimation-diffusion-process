#!/bin/bash
export PYTHONUNBUFFERED=1


# parameters
N_values=(100 200 500 1000 2000 5000)
d_values=(1 2 10 50)
s_max_per_values=(0.25 0.5 0.75)
K_N=0
SCRIPT="run_exp.py"
estimator="NN"


for N in "${N_values[@]}"; do
    for d in "${d_values[@]}"; do
          for s_max_per in "${s_max_per_values[@]}"; do

              layer1="[$d, 16, 16, 1]"
              layer2="[$d, 16, 32, 16, 1]"
              layer3="[$d, 16, 32, 32, 16, 1]"

              for layer_sizes in "$layer1" "$layer2" "$layer3"; do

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
done

wait
echo "NN experiments completed."

