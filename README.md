# QuReBot: Quantum Machine Learning-based Test Oracle for Autonomous Mobile Robots

## Abstract
Robots are increasingly becoming part of our daily lives, interacting with both the environment and humans to perform their tasks. The software of such robots often undergoes upgrades, for example, to add new functionalities, fix bugs, or delete obsolete functionalities. As a result, regression testing of robot software becomes necessary. However, determining the expected correct behavior of robots (i.e., a test oracle) is challenging due to the potentially unknown environments in which the robots must operate. To address this challenge, machine learning (ML)-based test oracles present a viable solution. This paper reports on the development of a test oracle to support regression testing of autonomous mobile robots built by PAL Robotics (Spain), using quantum machine learning (QML), which enables faster training and the construction of more precise test oracles. Specifically, we propose a hybrid framework, QuReBot, that combines both quantum reservoir computing (QRC) and a simple neural network, inspired by residual connection, to predict the expected behavior of a robot. Results show that QRC alone fails to converge in our case, yielding high prediction error. In contrast, QuReBot converges and achieves 15% reduction of prediction error compared to the classical neural network baseline. Finally, we further examine QuReBot under different configurations and offer practical guidance on optimal settings to support future robot software testing.

## Overview
<img src="image/overview.png" width="800">

This repository contains code for producing results of running QuReBot and two baseline approaches (i.e., QRC-Only and Skip-Only).

All results presented in the paper are all saved in the **robotics_results** folder. Specifically, the **robotics_results/prediction** contains all detailed MSE values reported in RQ0, RQ1, and RQ2. The boxplot of MSE values of QRC-Only are presented in *robotics_results/prediction/RQ0.png*. Log information of training all models are saved in **robotics_results/model_train**. 

## Data Access
Due to confidentiality agreements and to protect proprietary information from *PAL Robotics*, we are unable to share:

- The original robotic dataset used in this project

- The measured quantum vectors and trained models derived from that dataset

We appreciate your understanding. For research purposes, you may contact us to discuss potential alternatives or simulated datasets, if applicable.


## Installation of running the code
We use [Qiskit](https://qiskit.org/) as a quantum framework. We use qreservoirpy for running QRC algorithm. We use pytorch to train our models.

The following steps should guarantee to have a working installation:
* Install Anaconda. You can download Anaconda for your OS from [https://www.anaconda.com/](https://www.anaconda.com/)
* Create the environment with *environment.yml* file with name *qreservoirpy*
    ```
    conda env create -f environment.yml
    ```
    
## Running our code

The approach can be run as follows.

First, you need to activate the conda environment:

```
conda activate qreservoirpy
```

Here we give instructions of running three approaches. Note that in our repo, we name our approach as hybrid, we name QRC-Only as vanilla_qrc (vqrc), we name Skip-Only as LR

First, we need to split the data into training and testing datasets. We save them in .pkl files in *robotics_results* folder. We can specify the name of features by replace feature_num by fs4, fs5, or fs7.
```
python train_test_split.py {feature_num}
```

All reservoir circuits used in our paper are saved under *robotics_results/reservoirs*. Users can also generate with different random seeds by running
```
python save_reservoir.py
```

To run hybrid and vqrc, we need to first collect measurement vectors by QRC evolution. Particulally, each quantum circuit is run with 10,000 shots. {run} specifies the number of repeatition in the experiment. {reservoir} specifies the reservoir circuit to use. {mode} is either "train" or "test". {testing_list_num} shows the number of fold in 4-fold cross validation. {horizon} ranges from 1 to 5. Those vectors will be saved in *robotics_results* folder.
```
python create_states.py {run}, {reservoir}, {mode}, {testing_list_num}, {horizon}, {feature_num}
```

Then, we can first train the hybrid model. This file will train the hybrid model of all 10 runs and four folds, together with all horizons with the specified feature set. Models and log information will be saved in *robotics_results/model_train/hybrid* folder. The model is trained based on IsingHamiltonianReservoir.
```
python hybrid_model_training.py {feature_num}
```

Then, with the trained model, we can evaluate on the testing dataset. This file will train the hybrid model of all 10 runs and four folds, together with specified horizons and the feature set. The predicting results will be saved under *robotics_results/prediction/hybrid*.
```
python hybrid_model_training.py {horizon} {feature_num}
```

Similarly, users can train the LR model with models saved in *robotics_results/model_train/LR*
```
python LR_model_training.py {feature_num}
```

Users can also evaluate the LR model with trained models. Prediction results are saved in *robotics_results/model_train/LR*.
```
python LR_model_training.py {horizon} {feature_num}
```
Users can train varc with the following command. This file runs vqrc with all reservoir, with horizon=1 and fs7. Models are saved in *robotics_results/model_train/vqrc*
```
python vanilla_qrc_model_training.py {testing_list_number}
```
Users can evaluate the trained model with testing dataset. The prediction results will be saved in *robotics_results/model_train/vqrc*.
```
python vanilla_qrc_model_training.py
```