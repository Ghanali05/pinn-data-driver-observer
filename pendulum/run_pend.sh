#!/bin/bash
# the four pendulum networks used in Chapter 4 (gamma = 1.15 gamma* and 1.3 gamma*, seeds 0 and 1)
for gf in 1.15 1.3; do for s in 0 1; do GF=$gf python3 train5.py $s 6000 500 1 gf$gf; done; done
