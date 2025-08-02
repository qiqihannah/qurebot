import numpy as np
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

import utils.QELM_Encoders as ENC
import utils.QELM_Reservoirs as RES
from sklearn.linear_model import LinearRegression
from utils.Models import QELM

import numpy as np
# from quri_parts.algo.ansatz import TwoLocal
# from quri_parts.qiskit.circuit import convert_circuit
import numpy as np
import argparse
import pandas as pd
import pickle
# from qiskit import Aer
from qiskit.quantum_info import random_unitary
from quantumreservoirpy.reservoirs import Static, Incremental
import os
import math
from numpy import arcsin, sqrt
import time
from vanilla_qrc_model_training import get_all_states
    
def normalize_columnwise_to_one(arrays):
    # Compute column-wise min and max
    min_columns = np.amin(arrays, axis=0)
    max_columns = np.amax(arrays, axis=0)

    # Normalize each array independently using the global column-wise min/max
    normalized_arrays = [
        (array - min_columns) / (max_columns - min_columns)
        for array in arrays
    ]

    return normalized_arrays

def get_seqs(df, feature_columns_used, prediction_columns_used):
    feature_seqs = df[feature_columns_used].to_numpy()
    prediction_seqs = df[prediction_columns_used].to_numpy()
    return feature_seqs, prediction_seqs

def make_sliding_window_random_data(x, y, window_size=20, test_ratio=0.2):
    x_data = []
    y_data = []
    for i in range(len(x) - window_size):
        x_data.append(x[i:i + window_size])
        y_data.append(y[i + window_size])
    x_data = np.array(x_data)
    y_data = np.array(y_data)
    
    return train_test_split(x_data, y_data, test_size=test_ratio, shuffle=True)

def make_sliding_window_four_lists(x, y, window_size=20, test_ratio=0.25):
    x_data = []
    y_data = []
    for i in range(len(x) - window_size):
        x_data.append(x[i:i + window_size])
        y_data.append(y[i + window_size])
    x_data = np.array(x_data)
    y_data = np.array(y_data)
    split_indices = [
        len(x_data) // 4,
        len(x_data) // 2,
        3 * len(x_data) // 4,
        len(x_data)
    ]
    print(split_indices)

    x_data_split = [x_data[:split_indices[0]], 
                    x_data[split_indices[0]:split_indices[1]], 
                    x_data[split_indices[1]:split_indices[2]], 
                    x_data[split_indices[2]:]]

    y_data_split = [y_data[:split_indices[0]], 
                    y_data[split_indices[0]:split_indices[1]], 
                    y_data[split_indices[1]:split_indices[2]], 
                    y_data[split_indices[2]:]]
    
    return x_data_split, y_data_split

def make_sliding_window_ycustom_four_training_lists(x, y, window_size, horizon_size, subset_size):
    split_indices = [
        0,
        subset_size,
        subset_size * 2,
        subset_size * 3,
        len(x)
    ]
    print(split_indices)
    x_data_split = []
    y_data_split = []

    for index in range(4):
        x_data = []
        y_data = []
        for i in range(split_indices[index], split_indices[index+1]):
            # Check if there is enough data for y[i + window_size : i + window_size
            if i + horizon_size + window_size <= split_indices[index+1]:
                x_data.append(x[i:i + window_size])
                y_data.append(y[i + window_size: i + horizon_size + window_size])
            else:
                # Handle the case where y is too short — either skip or pad
                # Option 1: skip (do nothing)
                pass
                # Option 2: pad with zeros (example)
                # pad_len = (i + window_size*2) - len(y)
                # padded_y = np.concatenate([y[i + window_size:], np.zeros((pad_len,2))])
                # y_data.append(padded_y)
        # Append the data for this split to the list
        x_data_split.append(np.array(x_data))
        y_data_split.append(np.array(y_data))
    return x_data_split, y_data_split

def generate_sliding_window_index_ycustom_four_training_lists(x, y, window_size, horizon_size, subset_size):
    split_indices = [
        0,
        subset_size,
        subset_size * 2,
        subset_size * 3,
        len(x)
    ]
    print(split_indices)
    x_index_split = []
    y_index_split = []

    # 把数据集分开，创建训练数据集
    for index in range(4):
        x_data_index = []
        y_data_index = []
        for i in range(split_indices[index], split_indices[index+1]):
            # Check if there is enough data for y[i + window_size : i + window_size
            if i + horizon_size + window_size <= split_indices[index+1]:
                x_data_index.append(range(i,i + window_size))
                y_data_index.append(range(i + window_size, i + horizon_size + window_size))
            else:
                # Handle the case where y is too short — either skip or pad
                # Option 1: skip (do nothing)
                pass
                # Option 2: pad with zeros (example)
                # pad_len = (i + window_size*2) - len(y)
                # padded_y = np.concatenate([y[i + window_size:], np.zeros((pad_len,2))])
                # y_data.append(padded_y)
        # Append the data for this split to the list
        x_index_split.append(np.array(x_data_index))
        y_index_split.append(np.array(y_data_index))
    return x_index_split, y_index_split

def make_sliding_window_ycustom_testing_list_ovoerlap(x, y, window_size, horizon_size, subset_size, testing_list_num):
    x_data = []
    y_data = []
    split_indices = [
        0,
        subset_size,
        subset_size * 2,
        subset_size * 3,
        len(x)
    ]
    for i in range(split_indices[testing_list_num], split_indices[testing_list_num+1]):
        # Check if there is enough data for y[i + window_size : i + window_size*2]
        if i + window_size+horizon_size <= split_indices[testing_list_num+1]:
            x_data.append(x[i:i + window_size])
            y_data.append(y[i + window_size: i + window_size+horizon_size])
        else:
            # Handle the case where y is too short — either skip or pad
            # Option 1: skip (do nothing)
            pass
            # Option 2: pad with zeros (example)
            # pad_len = (i + window_size*2) - len(y)
            # padded_y = np.concatenate([y[i + window_size:], np.zeros((pad_len,2))])
            # y_data.append(padded_y)
    return x_data, y_data

def split_list(lst, chunk_size=1000):
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]

def get_training_list(test_list_num, list_set):
    training_list = []
    for i in list_set:
        if i != test_list_num:
            training_list.append(i)
    return training_list


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('feature_num', type=str)
    args = parser.parse_args()
    feature_num = args.feature_num
    # Create the training data and test data dictionary
    df = pd.read_csv("pal robotics data/omni_odom_data.csv", index_col=0)
    window_size = 20
    for testing_list_num in range(4): # 4-fold cross validation
        for horizon in range(1,6):
            list_set = [0,1,2,3]
            training_list_num = get_training_list(testing_list_num, list_set) # get the training list number from the list set
            if feature_num == "fs7":
                feature_columns_used = ["position_x","position_y", "orientation_z","orientation_w","linear_velocity_x","linear_velocity_y","angular_velocity_z"]
            elif feature_num == "fs5":
                feature_columns_used = ["position_x","position_y", "linear_velocity_x","linear_velocity_y","angular_velocity_z"]
            elif feature_num == "fs4":
                feature_columns_used = ["position_x","position_y", "orientation_z","orientation_w"]
            prediction_columns_used = ["position_x","position_y"]
            subset_size = math.ceil(len(df)/4)
            feature_seqs, prediction_seqs = get_seqs(df, feature_columns_used, prediction_columns_used)
            feature_seqs_nor = normalize_columnwise_to_one(feature_seqs)
            test_ratio = 0.25

            x_data_split, y_data_split = make_sliding_window_ycustom_four_training_lists(
                feature_seqs_nor, prediction_seqs, window_size, horizon, subset_size
            ) 
            x_train = np.concatenate([x_data_split[training_list_num[0]], x_data_split[training_list_num[1]], x_data_split[training_list_num[2]]], axis=0)
            y_train = np.concatenate([y_data_split[training_list_num[0]], y_data_split[training_list_num[1]], y_data_split[training_list_num[2]]], axis=0)
            x_test, y_test = make_sliding_window_ycustom_testing_list_ovoerlap(
                feature_seqs_nor, prediction_seqs, window_size, horizon, subset_size, testing_list_num
            )
            dict_dataset = {
                "x_train": x_train,
                "y_train": y_train,
                "x_test": x_test,
                "y_test": y_test
            }
            print("x_train shape:", len(x_train))
            print("y_train shape:", len(y_train))
            print("x_test shape:", len(x_test))
            print("y_test shape:", len(y_test))

            if not os.path.exists(f"robotics_results/train_test/{feature_num}/"):
                os.makedirs(f"robotics_results/train_test/{feature_num}/")
            with open(f"robotics_results/train_test/{feature_num}/omni_odom_y"+str(horizon)+"_dict_t"+str(testing_list_num)+"overlap.pkl", "wb") as f:
                pickle.dump(dict_dataset, f)

    # inputs for training
    for horizon in range(1,6):
        for testing_file_num in range(4):
            with open(f"robotics_results/train_test/{feature_num}/omni_odom_y{horizon}_dict_t{testing_file_num}overlap.pkl", "rb") as f:
                dict = pickle.load(f)

            x_test = dict["x_train"]
            print(len(x_test))

            with open(f"robotics_results/train_test/{feature_num}/omni_odom_x_train_y{horizon}_t{testing_file_num}overlap.pkl", "wb") as f:
                pickle.dump(x_test, f)
    # inputs for testing
    for horizon in range(1,6):
        for testing_file_num in range(4):
            with open(f"robotics_results/train_test/{feature_num}/omni_odom_y{horizon}_dict_t{testing_file_num}overlap.pkl", "rb") as f:
                dict = pickle.load(f)

            x_test = dict["x_test"]
            print(len(x_test))

            with open(f"robotics_results/train_test/{feature_num}/omni_odom_x_test_y{horizon}_t{testing_file_num}overlap.pkl", "wb") as f:
                pickle.dump(x_test, f)
    

    # 创建chunk
    # horizon = 1
    # for testing_list_num in range(4):
    #     # Load the training data and test data dictionary and split the data
    #     root = f"robotics_results/train_test/{feature_num}/omni_odom_y"+str(horizon)+"_dict_t"+str(testing_list_num)+"overlap.pkl"
    #     with open(root, "rb") as f:
    #         dataset_dict = pickle.load(f)
        
    #     x_train = dataset_dict["x_train"]
    #     y_train = dataset_dict["y_train"]

    #     x_train_chunked = split_list(x_train, chunk_size=1000)
    #     y_train_chunked = split_list(y_train, chunk_size=1000)
    #     print("x_train_chunked shape:", len(x_train_chunked))
    #     print("y_train_chunked shape:", len(y_train_chunked))

    #     # if feature_num == 7:
    #     if not os.path.exists(f"robotics_results/train_test/{feature_num}/"):
    #         os.makedirs(f"robotics_results/train_test/{feature_num}/")
    #     with open(f"robotics_results/train_test/{feature_num}/omni_odom_x_train_y{horizon}_chunked_t{testing_list_num}.pkl", "wb") as f:
    #         pickle.dump(x_train_chunked, f)
    #     else:
    #         if not os.path.exists("robotics_results/train_test/sim_v"+str(feature_num)+"/"):
    #             os.makedirs("robotics_results/train_test/sim_v"+str(feature_num)+"/")
    #         with open(f"robotics_results/train_test/sim_v{feature_num}/omni_odom_x_train_y{horizon}_chunked_t{testing_list_num}.pkl", "wb") as f:
    #             pickle.dump(x_train_chunked, f)

    # 创建subset的state
    # # 接下来需要找那个是一样的可以保留
    # df = pd.read_csv("pal robotics data/omni_odom_data.csv", index_col=0)
    # # testing_list_num = 0
    # feature_num = "sim_v5"
    # list_set = [0,1,2,3]
    # for horizon in range(4,5):
    #     for testing_list_num in range(2,3):
    #         training_list_num = get_training_list(testing_list_num, list_set) # get the training list number from the list set

    #         feature_columns_used = ["position_x","position_y", "orientation_z","orientation_w","linear_velocity_x","linear_velocity_y","angular_velocity_z"]
    #         prediction_columns_used = ["position_x","position_y"]
    #         subset_size = math.ceil(len(df)/4)
    #         feature_seqs, prediction_seqs = get_seqs(df, feature_columns_used, prediction_columns_used)
    #         feature_seqs_nor = normalize_columnwise_to_one(feature_seqs) #注释这句来避免对特征进行归一化
            
    #         window_size = 20
    #         test_ratio = 0.25

    #         x_data_split_cus, y_data_split_cus = generate_sliding_window_index_ycustom_four_training_lists(
    #             feature_seqs_nor, prediction_seqs, window_size, horizon, subset_size
    #         ) # 注释这句来避免对特征进行归一化


    #         x_data_split_1, y_data_split_1 = generate_sliding_window_index_ycustom_four_training_lists(
    #             feature_seqs_nor, prediction_seqs, window_size, 1, subset_size
    #         ) # 注释这句来避免对特征进行归一化

    #         x_index_1 = np.concatenate([x_data_split_1[training_list_num[0]], x_data_split_1[training_list_num[1]], x_data_split_1[training_list_num[2]]], axis=0)
    #         x_index_cus = np.concatenate([x_data_split_cus[training_list_num[0]], x_data_split_cus[training_list_num[1]], x_data_split_cus[training_list_num[2]]], axis=0)
    #         print(len(x_index_1))
    #         print(len(x_index_cus))

    #         indices = [np.where((x_index_1 == row).all(axis=1))[0][0] for row in x_index_cus]
    #         print(len(indices))

    #         reservoirs = ["IsingHamiltonianReservoir"]
    #         for reservoir in reservoirs:
    #             for run in range(10,11):
    #                 root = f"robotics_results/quantum_states/{feature_num}/"+str(run)+"/omni_odom_"+reservoir+"_states_chunk"
    #                 states = get_all_states(11, root, 1, testing_list_num)

    #                 states = [states[i] for i in indices]

    #                 if not os.path.exists(f"robotics_results/quantum_states/{feature_num}/"+str(run)+"/"):
    #                     os.makedirs(f"robotics_results/quantum_states/{feature_num}/"+str(run)+"/")
    #                 with open(f"robotics_results/quantum_states/{feature_num}/"+str(run)+"/omni_odom_"+reservoir+"_states_"+"horizon_"+str(horizon)+"_t"+str(testing_list_num)+".pkl", "wb") as f:
    #                     pickle.dump(states, f)
    
    # 创建subset的多horizon的state
    # feature_num = "sim_v5"
    # for horizon in range(2, 6):
    #     for testing_file_num in range(4):
    #         with open(f"robotics_results/train_test/{feature_num}/omni_odom_y1_dict_t{testing_file_num}overlap.pkl", "rb") as f:
    #             dict1 = pickle.load(f)

    #         x_test1 = dict1["x_test"]
    #         print(len(x_test1))
        
    #         with open(f"robotics_results/train_test/{feature_num}/omni_odom_y{horizon}_dict_t{testing_file_num}overlap.pkl", "rb") as f:
    #             dictcus = pickle.load(f)

    #         x_testcus = dictcus["x_test"]
    #         print(len(x_testcus))
    #         count = 0
    #         for i in range(len(x_testcus)):
    #             if (np.array(x_testcus[i])==np.array(x_test1[i])).all():
    #                 count += 1


    #         reservoir = "IsingHamiltonianReservoir"
    #         for run in range(1, 11):
    #             root = f"robotics_results/quantum_states/{feature_num}/test/{run}/omni_odom_{reservoir}_states_y1_t{testing_file_num}overlap_test.pkl"
    #             with open(root, "rb") as f:
    #                 states = pickle.load(f)
                
    #             testing_states = states[:len(x_testcus)]


    #             with open(f"robotics_results/quantum_states/{feature_num}/test/{run}/omni_odom_{reservoir}_states_y{horizon}_t{testing_file_num}overlap_test.pkl", "wb") as f:
    #                 pickle.dump(testing_states, f)


    