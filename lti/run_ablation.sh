#!/bin/bash
# Test 1, single noisy trajectory: reference run and the two loss-term ablations (Section "Choice of loss terms")
python3 Train_4_N.py > results/Train_4_N_out.txt 2>&1
TAG=abl_nocert W_CERT=0 python3 Train_4_N.py > results/abl_nocert_out.txt 2>&1
TAG=abl_nores  W_RES=0  python3 Train_4_N.py > results/abl_nores_out.txt 2>&1
