from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np
from numpy.typing import NDArray
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit import (
    QuantumCircuit,
)

from quri_parts.circuit import (
    ImmutableLinearMappedParametricQuantumCircuit,
    LinearMappedParametricQuantumCircuit,
)

class Encoder(ABC):
    """Base class for encoders."""

    @abstractmethod
    def get_circuit(self, input_vect: NDArray[np.double]) -> QuantumCircuit:
        ...

    @abstractmethod
    def __len__(self) -> int:
        ...

    @abstractmethod
    def get_feature_num(self) -> int:
        ...

    @abstractmethod
    def print_circuit(self) -> None:
        ...

class Reservoir(ABC):
    """Base class for reservoirs."""

    @abstractmethod
    def get_dynamics_circuit(self) -> QuantumCircuit:
        ...

    @abstractmethod
    def compile(self, input_vec) -> None:
        ...

    @abstractmethod
    def __len__(self) -> int:
        ...

    @abstractmethod
    def print_circuit(self) -> None:
        ...

    @abstractmethod
    def print_full_circuit(self) -> None:
        ...


TrainTestSplit = Tuple[
    NDArray[np.double], NDArray[np.double], NDArray[np.double], NDArray[np.double]
]
"""
@private
Type alias for a train test split."""


class Dataset(ABC):
    """Base class for datasets."""

    @abstractmethod
    def get_train_test(self, test_size: float) -> TrainTestSplit:
        ...