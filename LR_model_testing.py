import pickle
import numpy as np
from hybrid_model_training import NeuralNetwork, LinearRegressionModel, NeuralNetworkNext20, LinearRegressionExpandModel
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import pandas as pd
from LR_model_training import RobotClassicalDataset, LinearRegressionExpandModel, RobotClassicalDatasetNext20
import os
from os import makedirs
import csv
import argparse

def normalize_columnwise_to_one(array, global_min, global_max):

    # Normalize each array independently using the global column-wise min/max
    normalized_array = (array - global_min) / (global_max - global_min)

    normalized_array = np.clip(normalized_array, 0, 1)

    return normalized_array

def read_test_csv_files(file_path, columns):
    return pd.read_csv(file_path, usecols=columns).to_numpy()

# class ShipDatasetTest(Dataset): # change later to combine
#     def __init__(self, inputs, states):
#         self.inputs = inputs
#         self.states = states

#     def __len__(self):
#         return len(self.inputs)

#     def __getitem__(self, idx):
#         # Convert to tensors on the fly
#         x = torch.tensor(self.inputs[idx], dtype=torch.float32)
#         state = torch.tensor(self.states[idx], dtype=torch.float32)

#         return x, state
    
class RobotDatasetTest(Dataset):
    def __init__(self, inputs, states):
        self.inputs = inputs
        self.states = states

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        # Convert to tensors on the fly
        x = torch.tensor(self.inputs[idx], dtype=torch.float32)
        state = torch.tensor(self.states[idx], dtype=torch.float32)

        return x, state
    
# class RobotClassicalDataset(Dataset):
#     def __init__(self, inputs, labels):
#         self.inputs = inputs
#         self.labels = labels

#     def __len__(self):
#         return len(self.inputs)

#     def __getitem__(self, idx):
#         # Convert to tensors on the fly
#         x = torch.tensor(self.inputs[idx], dtype=torch.float32)
#         y = torch.tensor(self.labels[idx], dtype=torch.float32)
#         y = torch.flatten(y)

#         return x, y
    
def get_testing_data(path):
    with open(path, "rb") as f:
        mariner_dict = pickle.load(f)
    x_test = mariner_dict["x_test"]
    y_test = mariner_dict["y_test"]
    x_train = mariner_dict["x_train"]
    y_train = mariner_dict["y_train"]
    return x_test, y_test, x_train, y_train

def predict(model, from_series, res, **kwargs):
    pred_values = []

    states = res.run_testing(from_series, kwargs=kwargs)

    input_dataset = RobotDatasetTest([from_series], [states])
    input_dataloader = torch.utils.data.DataLoader(input_dataset, batch_size=1)
    # pred_state = states.reshape((1, -1))

    for x, state in input_dataloader:
        x = x.to(device)
        state = state.to(device)
        values = model(x, state)

    value_pred = values.cpu().numpy()[0]
    pred_values.append(value_pred)
    print("predictions", pred_values)

    return pred_values

def loss_to_csv(csv_path, run, loss):
    file_exists = os.path.isfile(csv_path)

    with open(csv_path, mode='a', newline='') as file:
        writer = csv.writer(file)

        # Write header only once
        if not file_exists:
            writer.writerow(['run', 'loss'])

        writer.writerow([run, loss])

def test_model(model_path, test_dataset):
    # Load the saved model
    model = LinearRegressionExpandModel(x0.shape[0] * x0.shape[1], 148, y0.shape[0]).to(device)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    # Create a DataLoader for the test dataset
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Evaluate the model
    predictions = []
    actuals = []
    with torch.no_grad():
        for X_input, y in test_dataloader:
            X_input, y = X_input.to(device), y.to(device)
            pred = model(X_input)
            predictions.append(pred.cpu().numpy()[0])
            actuals.append(y.cpu().numpy()[0])

    return predictions, actuals


# memory = 20
# path = "robotics_results/training_test/omni_odom_y20_dict_t0_temp.pkl"
# x_test, y_test = get_testing_data(path)
# device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
# print("set the class")
# model = NeuralNetwork(140, 148).to(device)
# model.load_state_dict(torch.load("robotics_results/model/omni_hybrid_Ising_amplitude_y20_memory20_t0_temp.pth"))
# model.eval()
# predictions_list = []
# with torch.no_grad():
#     for c in range(len(x_test)):
#         initial = x_test[c]
#         res = CustomizeUnitary(n_qubits=8, memory=memory)
#         pred = predict(model=model, from_series=initial, res = res, shots=10000)
#         predictions_list.append(pred)
#     with open("robotics_results/prediction/omni_prediction_hybrid_Ising_amplitude_y20_memory20_t0_temp.pkl", "wb") as f:
#         pickle.dump(predictions_list, f)


#   # Testing the model

# test_path = "robotics_results/training_test/omni_odom_dict_t0.pkl"
# x_test, y_test = get_testing_data(test_path)
# device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
# input_dataset = RobotClassicalDataset(x_test, y_test)
# x0, y0 = input_dataset[0]
# predictions, actuals = test_model("robotics_results/model/omni_LR_Ising_amplitude_memory20_t0.pth", input_dataset)

# # Print predictions and actuals for comparison
# print("Predictions:", predictions)

# print("Actuals:", actuals)

# with open("robotics_results/prediction/omni_prediction_LR_memory20_t0.pkl", "wb") as f:
#     pickle.dump(predictions, f)

# memory = 20
# path = "robotics_results/training_test/mobile_odom_1_dict.pkl"
# x_test, y_test = get_testing_data(path)
# device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
# print("set the class")
# model = NeuralNetwork(140, 148).to(device)
# model.load_state_dict(torch.load("robotics_results/model/hybrid_Ising_amplitude_memory20.pth"))
# model.eval()
# predictions_list = []
# with torch.no_grad():
#     for c in range(len(x_test)):
#         initial = x_test[c]
#         res = CustomizeUnitary(n_qubits=8, memory=memory)
#         pred = predict(model=model, from_series=initial, res = res, shots=10000)
#         predictions_list.append(pred)
#     with open("robotics_results/prediction/prediction_hybrid_Ising_amplitude_memory20.pkl", "wb") as f:
#         pickle.dump(predictions_list, f)

# # predicint the next 20 steps
# memory = 20
# path = "robotics_results/training_test/omni_odom_y20_dict_t0_temp.pkl"
# x_test, y_test = get_testing_data(path)
# device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
# print("set the class")
# model = NeuralNetworkNext20(140, 148).to(device)
# model.load_state_dict(torch.load("robotics_results/model/omni_hybrid_Ising_amplitude_y20_memory20_t0.pth"))
# model.eval()
# predictions_list = []
# with torch.no_grad():
#     for c in range(len(x_test)):
#         initial = x_test[c]
#         res = CustomizeUnitary(n_qubits=8, memory=memory)
#         pred = predict(model=model, from_series=initial, res = res, shots=10000)
#         predictions_list.append(pred)
#     with open("robotics_results/prediction/omni_prediction_hybrid_Ising_amplitude_y20_memory20_t0_temp.pkl", "wb") as f:
#         pickle.dump(predictions_list, f)

parser = argparse.ArgumentParser()
parser.add_argument('horizon', type=str) 
parser.add_argument('feature_num', type=str) 
args = parser.parse_args()
horizon = args.horizon
feature_num = args.feature_num
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
for testing_file_num in range(4):
    for run in range(1,11):
        path = f"robotics_results/train_test/{feature_num}/omni_odom_y"+str(horizon)+"_dict_t"+str(testing_file_num)+"overlap.pkl"
        x_test, y_test, x_train, y_train = get_testing_data(path)
        input_dataset = RobotClassicalDataset(x_test, y_test)
        x0, y0 = input_dataset[0]
        print("x0 shape:", x0.shape)
        print("y0 shape:", y0.shape)
        predictions, actuals = test_model(f"robotics_results/model_train/{feature_num}/LR/y"+str(horizon)+"/t"+str(testing_file_num)+"/omni_odom_LR_y"+str(horizon)+"_t"+str(testing_file_num)+"_run"+str(run)+".pth", input_dataset)

        critorion = nn.MSELoss()
        loss = critorion(torch.tensor(predictions), torch.tensor(actuals))
        print("Loss:", loss.item())


        if not os.path.exists(f"robotics_results/prediction_overlap/{feature_num}/LR/y"+str(horizon)+"/t"+str(testing_file_num)+"/"):
            makedirs(f"robotics_results/prediction_overlap/{feature_num}/LR/y"+str(horizon)+"/t"+str(testing_file_num)+"/")


        with open(f"robotics_results/prediction_overlap/{feature_num}/LR/y"+str(horizon)+"/t"+str(testing_file_num)+"/predictions_omni_odom_LR_y"+str(horizon)+"_t"+str(testing_file_num)+"_run"+str(run)+"_overlap.csv", mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['position_x', 'position_y'])  # Write header
            writer.writerows(predictions)

        loss_to_csv(f"robotics_results/prediction_overlap/{feature_num}/LR/LR_loss_y"+str(horizon)+"_t"+str(testing_file_num)+"overlap.csv", run, loss.item())
