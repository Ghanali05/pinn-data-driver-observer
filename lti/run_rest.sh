#!/bin/bash
python3 Train_4_N_MultiNoisy.py > results/Train_4_N_MultiNoisy_out.txt 2>&1
python3 split_exp.py 0 random 6000 500 > results/split_out.txt 2>&1
