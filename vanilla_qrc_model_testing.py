from create_states import CustomizeUnitary
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
import pandas as pd
import os
from vanilla_qrc_model_training import RobotVqrcDataset, get_states, ReservoirLinearRegressionModel
import torch.nn as nn
import csv

def normalize_columnwise_to_one(array, global_min, global_max):

    # Normalize each array independently using the global column-wise min/max
    normalized_array = (array - global_min) / (global_max - global_min)

    normalized_array = np.clip(normalized_array, 0, 1)

    return normalized_array

def loss_to_csv(csv_path, run, loss):
    file_exists = os.path.isfile(csv_path)

    with open(csv_path, mode='a', newline='') as file:
        writer = csv.writer(file)

        # Write header only once
        if not file_exists:
            writer.writerow(['run', 'loss'])

        writer.writerow([run, loss])

def read_test_csv_files(file_path, columns):
    return pd.read_csv(file_path, usecols=columns).to_numpy()
    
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
    
def get_testing_data(path):
    with open(path, "rb") as f:
        mariner_dict = pickle.load(f)
    x_test = mariner_dict["x_test"]
    y_test = mariner_dict["y_test"]
    return x_test, y_test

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

def test_model(model_path, test_dataset):
    model = ReservoirLinearRegressionModel(s0.shape[0], y0.shape[0]).to(device)
    model.load_state_dict(torch.load(model_path))
    # Load the saved model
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
if __name__ == '__main__':
    # Testing the model
    horizon = 1
    memory = 20 # window size
    reservoirs = ["CNOTReservoir", "IsingHamiltonianReservoir", "EfficientSU2Reservoir", "RotationReservoir"]
    runs = range(1, 11)
    feature_num = "fs7"
    for reservoir in reservoirs:
        for testing_file_num in range(4):
            for run in runs:
                print("Running for reservoir:", reservoir, "and run:", run)
                states = get_states(f"robotics_results/quantum_states/{feature_num}/test/{run}/omni_odom_{reservoir}_states_y{horizon}_t{testing_file_num}overlap_test.pkl")

                test_path = f"robotics_results/train_test/{feature_num}/omni_odom_y{horizon}_dict_t{testing_file_num}overlap.pkl"
                x_test, y_test = get_testing_data(test_path)

                device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
                input_dataset = RobotVqrcDataset(states, y_test)
                s0, y0 = input_dataset[0]

                predictions, actuals = test_model(f"robotics_results/model_train/{feature_num}/vqrc/y{horizon}/t{testing_file_num}/omni_odom_vqrc_{reservoir}_y{horizon}_t{testing_file_num}run{run}.pth", input_dataset)


                critorion = nn.MSELoss()
                loss = critorion(torch.tensor(predictions), torch.tensor(actuals))
                print("Loss:", loss.item())

                if not os.path.exists(f"robotics_results/prediction/{feature_num}/vqrc/y"+str(horizon)+"/t"+str(testing_file_num)+"/"):
                    os.makedirs(f"robotics_results/prediction/{feature_num}/vqrc/y"+str(horizon)+"/t"+str(testing_file_num)+"/")


                with open(f"robotics_results/prediction/{feature_num}/vqrc/y"+str(horizon)+"/t"+str(testing_file_num)+"/predictions_omni_odom_"+reservoir+"_y"+str(horizon)+"_t"+str(testing_file_num)+"_run"+str(run)+".csv", mode='w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow(['position_x', 'position_y'])  # Write header
                    writer.writerows(predictions)

                loss_to_csv(f"robotics_results/prediction/{feature_num}/vqrc/vqrc_loss_"+reservoir+"_y"+str(horizon)+"_t"+str(testing_file_num)+".csv", run, loss.item())

