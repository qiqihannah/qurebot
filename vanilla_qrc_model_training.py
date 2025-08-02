import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import os
import pandas as pd
from torch.utils.data import DataLoader
import pickle
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import clear_output
# from torch.utils.tensorboard import SummaryWriter
# writer = SummaryWriter()
import csv
import argparse

    
def normalize_columnwise_to_one(arrays):
    # Stack arrays along a new axis to find global min and max per column
    stacked = np.vstack(arrays)

    # Compute column-wise min and max
    global_min = np.amin(stacked, axis=0)
    global_max = np.amax(stacked, axis=0)

    # Normalize each array independently using the global column-wise min/max
    normalized_arrays = [
        (array - global_min) / (global_max - global_min)
        for array in arrays
    ]

    return normalized_arrays

def log_run_to_csv(csv_path, run, train_loss, val_loss, saved_epoch):
    file_exists = os.path.isfile(csv_path)

    with open(csv_path, mode='a', newline='') as file:
        writer = csv.writer(file)

        # Write header only once
        if not file_exists:
            writer.writerow(['run', 'train_loss', 'val_loss', 'saved_epoch'])

        writer.writerow([run, train_loss, val_loss, saved_epoch])

def get_states(root):
    with open(root, "rb") as f:
        states = pickle.load(f)
    return states

def get_all_states(total_file, root, memory, testing_file_num):
    all_lists = []
    for c in range(total_file):
        root_states = root + str(c) + "memory_" + str(memory) + "_t" + str(testing_file_num) + ".pkl"
        all_lists.append(get_states(root_states))
    xstates = [item for lst in all_lists for item in lst]
    return xstates

def load_data_ori(control_seq, state_seq, memory):
    # state_seq = normalize_columnwise_to_one(state_seq)
    # control_seq = normalize_columnwise_to_one(control_seq)
    series_splitted = []
    target_splitted = []
    for file_num in range(len(control_seq)):
        sample_begin = 0
        control_one_seq = control_seq[file_num]
        state_one_seq = state_seq[file_num]
        while True:
            if sample_begin + memory >= len(state_one_seq):
                break
            else:
                control_column_values = control_one_seq[sample_begin + 1: sample_begin + memory + 1]
                state_column_values = state_one_seq[sample_begin: sample_begin + memory]
                input_sample = np.hstack((state_column_values, control_column_values))
                series_splitted.append(input_sample)
                target_splitted.append(state_one_seq[sample_begin + memory])
                sample_begin += 1
    return series_splitted, target_splitted


def read_csv_files(folder_path, columns):
    csv_files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
    dataframes = []

    for file in csv_files:
        file_path = os.path.join(folder_path, file)
        dataframes.append(pd.read_csv(file_path, usecols=columns).to_numpy())
    return dataframes

def get_training_data(path):
    with open(path, "rb") as f:
        mariner_dict = pickle.load(f)
    x_train = mariner_dict["x_train"]
    y_train = mariner_dict["y_train"]
    return x_train, y_train
    

class RobotVqrcDataset(Dataset):
    def __init__(self, states, labels):
        self.states = states
        self.labels = labels
        

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        # Convert to tensors on the float
        state = torch.tensor(self.states[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        y = torch.flatten(y)

        return state, y
    
class RobotDatasetNext20(Dataset):
    def __init__(self, inputs, labels, states):
        self.inputs = inputs
        self.labels = labels
        self.states = states

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        # Convert to tensors on the flyb
        x = torch.tensor(self.inputs[idx], dtype=torch.float32)
        state = torch.tensor(self.states[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        y = torch.flatten(y)

        return x, state, y
    
class RobotClassicalDataset(Dataset):
    def __init__(self, inputs, labels):
        self.inputs = inputs
        self.labels = labels

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        # Convert to tensors on the fly
        x = torch.tensor(self.inputs[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)

        return x, y
    
class RobotClassicalDatasetNext20(Dataset):
    def __init__(self, inputs, labels):
        self.inputs = inputs
        self.labels = labels

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        # Convert to tensors on the fly
        x = torch.tensor(self.inputs[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        y = torch.flatten(y)

        return x, y
    
def train(dataloader, model, loss_fn, optimizer):
    size = len(input_dataloader.dataset)
    model.train()
    for batch, (X_input, state, y) in enumerate(dataloader):
        optimizer.zero_grad()
        X_input, state, y = X_input.to(device), state.to(device), y.to(device)
        # print(y)
        # Compute prediction error
        pred = model(X_input, state)
        loss = loss_fn(pred, y)
        
        # Backpropagation
        loss.backward()
        optimizer.step()

        # if batch % 100 == 0:
        loss, current = loss.item(), (batch + 1) * len(X_input)
        print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def train_model(dataloader, model, loss_fn, optimizer, epochs):
    best_val_loss = float('inf')
    best_model_weights = None
    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        size = len(input_dataloader.dataset)
        model.train()
        for batch, (X_input, state, y) in enumerate(dataloader):
            optimizer.zero_grad()
            X_input, state, y = X_input.to(device), state.to(device), y.to(device)
            # print(y)
            # Compute prediction error
            pred = model(X_input, state)
            loss = loss_fn(pred, y)
            
            # Backpropagation
            loss.backward()
            optimizer.step()

            if loss.item() < best_val_loss:
                best_val_loss = loss.item()
                best_model_weights = model.state_dict().copy()
                print("Model saved with loss:", best_val_loss)

            if batch % 100 == 0:
                loss_value, current = loss.item(), (batch + 1) * len(X_input)
                print(f"loss: {loss_value:>7f}  [{current:>5d}/{size:>5d}]")
            
    if best_model_weights is not None:
        torch.save(best_model_weights, "robotics_results/model/omni_hybrid_Ising_amplitude_y20_memory20_t1.pth")
    else:
        print("No model weights were saved during training.")

def train_LR(dataloader, model, loss_fn, optimizer):
    size = len(input_dataloader.dataset)
    model.train()
    for batch, (X_input, y) in enumerate(dataloader):
        optimizer.zero_grad()
        X_input, y = X_input.to(device), y.to(device)
        # Compute prediction error
        pred = model(X_input)
        loss = loss_fn(pred, y)
        
        # Backpropagation
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X_input)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def train_Reservoir_model(input_dataloader, val_dataloader, model, loss_fn, optimizer, epochs):
    best_val_loss = float('inf')
    best_train_loss = float('inf')
    best_epoch = 0
    best_model_weights = None
    train_losses = []
    val_losses = []
    patience = 5
    model.train()
    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        total_loss = 0
        for X_batch, y_batch in input_dataloader:
            optimizer.zero_grad()
            state, y = X_batch.to(device), y_batch.to(device)
            # Compute prediction error
            pred = model(state)
            loss = loss_fn(pred, y)
            
            # Backpropagation
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * X_batch.size(0)
        
        total_loss = total_loss / len(input_dataloader.dataset)
        print(f"Training loss: {total_loss:>7f}")
        train_losses.append(total_loss)

            # if loss.item() < best_val_loss:
            #     best_val_loss = loss.item()
            #     best_model_weights = model.state_dict().copy()
            #     print("Model saved with loss:", best_val_loss)

            # if batch % 1000 == 0:
            #     loss, current = loss.item(), (batch + 1) * len(state)
            #     print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
            #     # writer.add_scalar("Loss/train", loss, batch)
        
        # Validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for X_val_batch, y_val_batch in val_dataloader:
                outputs_val = model(X_val_batch)
                loss_val = loss_fn(outputs_val, y_val_batch)
                total_val_loss += loss_val.item() * X_val_batch.size(0)

        total_val_loss /= len(val_dataloader.dataset)
        print(f"Validating loss: {total_val_loss:>7f}")
 
        if total_val_loss < best_val_loss:
            counter = 0
            best_epoch = t + 1
            best_val_loss = total_val_loss
            best_train_loss = total_loss
            best_model_weights = model.state_dict().copy()
            print("Model saved with loss:", best_val_loss)
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping triggered at epoch {t+1}. The best model was saved at epoch {best_epoch}.")
                break
        
        val_losses.append(total_val_loss)
        
    
    return train_losses, val_losses, best_train_loss, best_val_loss, best_model_weights, best_epoch


# Define model
class NeuralNetwork(nn.Module):
    def __init__(self, x_dim, state_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_weight = nn.Sequential(
            nn.Linear(x_dim,1),
            nn.Sigmoid()
        )
        self.linear_input = nn.Linear(x_dim, state_dim)
        self.linear_target = nn.Linear(state_dim, 2)

    def forward(self, x, state):
        x = self.flatten(x)
        input_l = torch.relu(self.linear_input(x)) # to ensure positive values
        w = self.linear_weight(x)
        comb_ls = w*input_l + (1-w)*state
        target = self.linear_target(comb_ls)
        return target

# Define model
class NeuralNetworkNext20(nn.Module):
    def __init__(self, x_dim, state_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_weight = nn.Sequential(
            nn.Linear(x_dim,1),
            nn.Sigmoid()
        )
        self.linear_input = nn.Linear(x_dim, state_dim)
        self.linear_target = nn.Linear(state_dim, 20*2)

    def forward(self, x, state):
        x = self.flatten(x)
        input_l = torch.relu(self.linear_input(x))
        w = self.linear_weight(x)
        comb_ls = w*input_l + (1-w)*state
        target = self.linear_target(comb_ls)
        return target

# Define a simple linear regression model
class LinearRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearRegressionModel, self).__init__()
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        x = self.flatten(x)
        return self.linear(x)
    
# Define a simple linear regression model
class  LinearRegressionExpandModel(nn.Module):
    def __init__(self, input_dim, state_dim, output_dim):
        super(LinearRegressionExpandModel, self).__init__()
        self.flatten = nn.Flatten()
        self.linear_expand = nn.Linear(input_dim, state_dim)
        self.linear = nn.Linear(state_dim, output_dim)

    def forward(self, x):
        x = self.flatten(x)
        exp_x = torch.relu(self.linear_expand(x))
        target = self.linear(exp_x)

        return target
    
    
# Define a simple linear regression model
class ReservoirLinearRegressionModel(nn.Module):
    def __init__(self, state_dim, output_dim):
        super(ReservoirLinearRegressionModel, self).__init__()
        self.linear = nn.Linear(state_dim, output_dim)

    def forward(self, x):
        return self.linear(x)





if __name__ == '__main__':
    # Train Quantum Reservior Computing model
    parser = argparse.ArgumentParser()
    parser.add_argument('testing_file_num', type=int) 
    args = parser.parse_args()
    testing_file_num = args.testing_file_num
    horizon = args.horizon
    feature_num = "fs7"
    horizon = 1
    reservoirs = ["CNOTReservoir", "IsingHamiltonianReservoir", "EfficientSU2Reservoir", "RotationReservoir"]
    for reservoir in reservoirs:
        for run in range(1, 11):
            print("Running for reservoir:", reservoir, "and run:", run)
            root = f"robotics_results/quantum_states/{feature_num}/"+str(run)+"/omni_odom_"+reservoir+"_states_horizon_"+str(horizon)+"_t" + str(testing_file_num) + ".pkl"
            with open(root, "rb") as f:
                states = pickle.load(f)
            validation_size = int(len(states) * 0.15)
            path = f"robotics_results/train_test/{feature_num}/omni_odom_y{horizon}_dict_t{testing_file_num}.pkl"
            x_train, y_train = get_training_data(path)
            input_dataset = RobotVqrcDataset(states[:-validation_size], y_train[:-validation_size])
            validation_dataset = RobotVqrcDataset(states[-validation_size:], y_train[-validation_size:])
            
            input_dataloader = torch.utils.data.DataLoader(input_dataset, batch_size=32, shuffle=False)
            val_dataloader = torch.utils.data.DataLoader(validation_dataset, batch_size=32, shuffle=False)

            s0, y0 = input_dataset[0]
            loss_fn = nn.MSELoss()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = ReservoirLinearRegressionModel(s0.shape[0], y0.shape[0]).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

            epochs = 500
            train_losses, val_losses, best_train_loss, best_val_loss, best_model_weights, best_epoch = train_Reservoir_model(input_dataloader, val_dataloader, model, loss_fn, optimizer, epochs)

            if best_model_weights is not None:
                if not os.path.exists("robotics_results/model_train/"+feature_num+"/vqrc/y"+str(horizon)+"/t"+str(testing_file_num)+"/"):
                    os.makedirs("robotics_results/model_train/"+feature_num+"/vqrc/y"+str(horizon)+"/t"+str(testing_file_num)+"/")
                torch.save(best_model_weights, "robotics_results/model_train/"+feature_num+"/vqrc/y"+str(horizon)+"/t"+str(testing_file_num)+"/omni_odom_vqrc_"+reservoir+"_y"+str(horizon)+"_t"+str(testing_file_num)+"run"+str(run)+".pth")
            else:
                print("No model weights were saved during training.")
            
            log_run_to_csv(f"robotics_results/model_train/{feature_num}/vqrc/vqrc_{reservoir}_log_y{horizon}_t{testing_file_num}.csv", run, best_train_loss, best_val_loss, best_epoch)