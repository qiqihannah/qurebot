import numpy as np
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

import utils.QELM_Reservoirs as RES

import numpy as np
from quri_parts.algo.ansatz import TwoLocal
from quri_parts.qiskit.circuit import convert_circuit
import numpy as np
import argparse
import pandas as pd
import pickle
# from qiskit import Aer
from qiskit.quantum_info import random_unitary
from quantumreservoirpy import util
from quantumreservoirpy.reservoirs import Static, Incremental
import os
import math
from qiskit_qulacs import QulacsProvider
from qiskit import transpile
from qiskit.circuit.library import HamiltonianGate
from qiskit.quantum_info import random_unitary


save_path="robotics_results/reservoirs/CNOTReservoir.pkl"
operator_reservoir = convert_circuit(RES.CNOTReservoir(total_size=8,encoder=None, depth=10).get_dynamics_circuit())
with open(save_path, "wb") as f:
    pickle.dump(operator_reservoir, f)

for feature_num in [4,5]:
    save_path=f"robotics_results/reservoirs/IsingHamiltonianReservoir_v{feature_num}.pkl"
    operator_reservoir = convert_circuit(RES.IsingMagTraverseReservoir(total_size=feature_num+1,encoder=None, depth=10).get_dynamics_circuit())
    with open(save_path, "wb") as f:
        pickle.dump(operator_reservoir, f)
    
save_path=f"robotics_results/reservoirs/IsingHamiltonianReservoir.pkl"
operator_reservoir = convert_circuit(RES.IsingMagTraverseReservoir(total_size=8,encoder=None, depth=10).get_dynamics_circuit())
with open(save_path, "wb") as f:
    pickle.dump(operator_reservoir, f)

save_path="robotics_results/reservoirs/RotationReservoir.pkl"
operator_reservoir = convert_circuit(RES.RotationReservoir(total_size=8,encoder=None, depth_v=10).get_dynamics_circuit())
with open(save_path, "wb") as f:
    pickle.dump(operator_reservoir, f)

save_path="robotics_results/reservoirs/ExcitationPreservingReservoir.pkl"
operator_reservoir = convert_circuit(RES.ExcitationPreservingReservoir(total_size=8,encoder=None, depth=10).get_dynamics_circuit())
with open(save_path, "wb") as f:
    pickle.dump(operator_reservoir, f)

save_path="robotics_results/reservoirs/EfficientSU2Reservoir.pkl"
operator_reservoir = convert_circuit(RES.EfficientSU2Reservoir(total_size=8,encoder=None, depth=10).get_dynamics_circuit())
with open(save_path, "wb") as f:
    pickle.dump(operator_reservoir, f)

# with open("robotics_results/reservoirs/EfficientSU2Reservoir.pkl", "rb") as f:
#     reservoir = pickle.load(f)

# print(reservoir)