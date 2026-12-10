#!/bin/bash
python3 Train_5_N.py > results/Train_5_N_out.txt 2>&1
python3 verify_pendulum_math.py > results/verify_pendulum_math_out.txt 2>&1
python3 lipschitz_forms.py > results/lipschitz_forms_out.txt 2>&1
python3 heldout5.py gf1.15,gf1.3 0,1 > results/heldout5_out.txt 2>&1
python3 ic_test.py > results/ic_test_out.txt 2>&1
python3 diag_nn1.py > results/diag_nn1_out.txt 2>&1
