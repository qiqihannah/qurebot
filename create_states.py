import numpy as np
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
import numpy as np
import numpy as np
import argparse
import pandas as pd
import pickle
from qiskit.quantum_info import random_unitary
from quantumreservoirpy.reservoirs import Static, Incremental
import os
import math
from numpy import arcsin, sqrt
import time
from vanilla_qrc_model_training import get_all_states

class CustomizeUnitary(Incremental):
    def __init__(self, n_qubits, memory=np.inf, backend=None, save_path="robotics_results/reservoirs/IsingHamiltonianReservoir.pkl") -> None: # num_feature controls the dimension of the states array
        super().__init__(n_qubits, memory, backend)
        
        try:
            with open(save_path, "rb") as f:
                self.operator = pickle.load(f)
            print("Loaded existing operator.")
        except FileNotFoundError:
            print("no operators found.")
        # self.operator = random_unitary(2**n_qubits)

    def before(self, circuit):
        circuit.h(circuit.qubits)
        pass

    def during(self, circuit, timestep, reservoirnumber):
        circuit.measure(range(len(timestep)))
        for i in range(len(timestep)):
            theta = 2 * arcsin(sqrt(timestep[i]))
            circuit.ry(theta, i)
        circuit.barrier()
        circuit.append(self.operator, circuit.qubits)
        circuit.barrier()

    def after(self, circuit):
        circuit.measure_all()


class quantum_states:
    def __init__(self, time_seq, res, shots): # num_feature controls the dimension of the states array
        self.time_seq = time_seq
        self.res = res
        self.shots = shots

    def create_states(self):
        states = self.res.run(self.time_seq, shots=self.shots)
        return states

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=int) 
    parser.add_argument('reservoir', type=str)
    parser.add_argument('mode', type=str)
    parser.add_argument('testing_list_num', type=int)
    parser.add_argument('horizon', type=int)
    parser.add_argument('feature_num', type=str)
    args = parser.parse_args()
    run = args.run
    reservoir = args.reservoir
    mode = args.mode
    testing_list_num = args.testing_list_num
    horizon = args.horizon
    feature_num = args.feature_num
    memory = 20 # window size
    root = f"robotics_results/train_test/{feature_num}/omni_odom_x_{mode}_y"+str(horizon)+"_t"+str(testing_list_num)+"overlap.pkl"
    with open(root, "rb") as f:
        time_seq = pickle.load(f)
    shots = 10000 # quantum circuit shots 
    if feature_num[2] == "7":
        res = CustomizeUnitary(n_qubits=int(feature_num[2])+1, memory=memory, save_path="robotics_results/reservoirs/"+reservoir+".pkl")
    else:
        res = CustomizeUnitary(n_qubits=int(feature_num[2])+1, memory=memory, save_path="robotics_results/reservoirs/"+reservoir+f"v_{feature_num[2]}.pkl")
    if mode == "train":
        print("Creating testing states...")
        states = quantum_states(time_seq, res, shots).create_states()
        if not os.path.exists(f"robotics_results/quantum_states/{feature_num}/"+str(run)+"/"):
            os.makedirs(f"robotics_results/quantum_states/{feature_num}/"+str(run)+"/")
        with open(f"robotics_results/quantum_states/{feature_num}/"+str(run)+"/omni_odom_"+reservoir+"_states_y"+str(horizon)+"_t"+str(testing_list_num)+".pkl", "wb") as f:
            pickle.dump(states, f)
    elif mode == "test":
        print("Creating testing states...")
        states = quantum_states(time_seq, res, shots).create_states()
        if not os.path.exists(f"robotics_results/quantum_states/{feature_num}/test/"+str(run)+"/"):
            os.makedirs(f"robotics_results/quantum_states/{feature_num}/test/"+str(run)+"/")
        with open(f"robotics_results/quantum_states/{feature_num}/test/"+str(run)+"/omni_odom_"+reservoir+"_states_y"+str(horizon)+"_t"+str(testing_list_num)+"overlap_test.pkl", "wb") as f:
            pickle.dump(states, f)