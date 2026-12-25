"""
all the constants live here so i only change them in one place.
"""

import numpy as np

# breadth threshold for held out evaluation
# pic50 8.0 is roughly ic50 1.5 ug/ml, which is the number i actually meant
BREADTH_PIC50_THRESHOLD = 9.03

# reference point for hypervolume
# in minimization space, needs to be worse (larger) than any achievable point
# training pic50 min is 7.176, so negated f min is -7.176
# using -5.0 gives a safe margin for ood predictions
REF_POINT = np.array([-5.0, -5.0])

# optimization
CVAR_ALPHA = 0.2
NSGA2_POP_SIZE = 50
NSGA2_N_GEN = 15
PANEL_INIT_SIZE = 5
PANEL_FINAL_SIZE = 20

# acquisition function
ACQ_LAMBDA = 0.1
ACQ_N_MC = 32
SUBSAMPLE_TOTAL = 100
SUBSAMPLE_RATIO = (0.5, 0.5, 0.0)  # single point, pwm salt, dms salt

# mutation cap
# track how many mutations a panel virus is from its natural seed
# reject candidates that push it over this
MAX_MUT_FROM_SEED = 15