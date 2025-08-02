import numpy as np
from qiskit import transpile
from qiskit.circuit.library import UnitaryGate, ExcitationPreserving, EfficientSU2
from qiskit.quantum_info import random_unitary
from quri_parts.qiskit.circuit import circuit_from_qiskit

from utils.abstract_classes import Reservoir, Encoder
from quri_parts.circuit import QuantumCircuit
from qiskit.circuit import QuantumCircuit as QiskitCircuit
from quri_parts.circuit.utils.circuit_drawer import draw_circuit
from quri_parts.circuit import (
    ImmutableLinearMappedParametricQuantumCircuit,
    LinearMappedParametricQuantumCircuit,
)

class CNOTReservoir(Reservoir):
    r"""The CNOT class simulates a reservoir with CNOT dynamics.
    The reservoir is made up of CNOT gates in a cyclic
    entangling structure.

    The reservoir structure is:
    .. math:: \prod_{l=1}^d \text{C-Phase}_{N,1} \prod_{i=1}^{n-1} \text{C-Phase}_{i,i+1}
    """

    encoder: Encoder
    """
    @private
    The encoder used to encode the input data into a quantum state"""

    total_size: int
    """
    @private
    The total number of qubits in the reservoir"""

    depth: int
    """
    @private
    The depth of the reservoir"""

    dynamics_circuit: QuantumCircuit
    """
    @private
    The circuit representing the reservoir dynamics"""

    def __init__(
        self,
        total_size: int,
        encoder: Encoder,
        depth: int,
    ) -> None:
        r"""Initialises the reservoir with the correct number of qubits
        given an encoder.

        Parameters
        ----------
        encoder : Encoder, optional
            An encoder object to be used in tandem with the reservoir.
        depth : int
            Depth of the reservoir.
        """

        self.encoder = encoder
        self.enc_qubit_num = total_size
        self.total_size = total_size
        self.depth = depth
        self.dynamics_circuit = self.get_dynamics_circuit()

    def get_dynamics_circuit(self) -> QuantumCircuit:
        """Constructs a random dynamics circuit"""
        circuit = QuantumCircuit(self.total_size)
        for _ in range(self.depth):
            for i in range(self.total_size - 1):
                circuit.add_CNOT_gate(i, i + 1)
            if self.total_size > 1:
                circuit.add_CNOT_gate(self.total_size - 1, 0)
        return circuit

    def compile(self, input_vec):
        """Compiles the full circuit (encoder+reservoir) into one circuit for execution"""
        circuit = self.encoder.get_circuit(input_vec)
        return circuit.combine(self.dynamics_circuit.freeze())


    def __len__(self) -> int:
        """Returns the number of qubits in the reservoir"""
        return self.total_size

    def print_circuit(self) -> None:
        """Prints the circuit diagram of the reservoir"""
        draw_circuit(self.dynamics_circuit.freeze())

    def print_full_circuit(self) -> None:
        circuit = self.compile(np.random.uniform(size=self.encoder.feature_num))
        draw_circuit(circuit.freeze())

class HarrRandomReservoir(Reservoir):
    r"""The HarrRandomReservoir class simulates a reservoir with a random unitary as dynamics.
    The reservoir is made up of a single unitary sampled from the haar measure.
    """

    encoder: Encoder
    """
    @private
    The encoder used to encode the input data into a quantum state"""

    total_size: int
    """
    @private
    The total number of qubits in the reservoir"""

    depth: int
    """
    @private
    The depth of the reservoir"""

    dynamics_circuit: QuantumCircuit
    """
    @private
    The circuit representing the reservoir dynamics"""

    def __init__(
        self,
        total_size: int,
        encoder: Encoder,
        depth: int,
    ) -> None:
        r"""Initialises the reservoir with the correct number of qubits
        given an encoder.

        Parameters
        ----------
        encoder : Encoder, optional
            An encoder object to be used in tandem with the reservoir.
        depth : int
            Depth of the reservoir.
        """

        self.encoder = encoder
        self.enc_qubit_num = total_size
        self.total_size = total_size
        self.depth = depth
        self.dynamics_circuit = self.get_dynamics_circuit()

    def get_dynamics_circuit(self) -> QuantumCircuit:
        """Constructs a random dynamics circuit"""
        circuit = QiskitCircuit(self.total_size)
        # Add random unitary matrix gate
        harr_random_matrix = random_unitary(2 ** self.total_size)
        circuit.append(UnitaryGate(harr_random_matrix), list(range(self.total_size)))
        circuit = circuit_from_qiskit(transpile(circuit, basis_gates=["rx", 'ry', 'rz', 'sx', 'cz', 'x', 'id'], optimization_level=3))
        return circuit.get_mutable_copy()

    def compile(self, input_vec):
        """Compiles the full circuit (encoder+reservoir) into one circuit for execution"""
        circuit = self.encoder.get_circuit(input_vec)
        return circuit.combine(self.dynamics_circuit.freeze())

    def __len__(self) -> int:
        """Returns the number of qubits in the reservoir"""
        return self.total_size

    def print_circuit(self) -> None:
        """Prints the circuit diagram of the reservoir"""
        draw_circuit(self.dynamics_circuit.freeze())

    def print_full_circuit(self) -> None:
        circuit = self.compile(np.random.uniform(size=self.encoder.feature_num))
        draw_circuit(circuit.freeze())

class IsingMagTraverseReservoir(Reservoir):
    r"""The IsingMagTraverseReservoir class simulates a reservoir with Ising Hamiltonian dynamics.
        The reservoir is made up of a single ising hamiltonian with random coefficients.

        The reservoir structure is:
        .. math:: U_{\text{Ising}} = \exp(-i H t)

        where

        .. math:: H = \sum_{j=1}^N a_j X_j + \sum_{j=1}^N \sum_{k=1}^{j-1} J_{jk} Z_j Z_k


        Where coefficients :math:`J` and :math:`a` are randomly sampled from the uniform distribution.
        """

    encoder: Encoder
    """
    @private
    The encoder used to encode the input data into a quantum state"""

    total_size: int
    """
    @private
    The total number of qubits in the reservoir"""

    depth: int
    """
    @private
    The depth of the reservoir"""

    dynamics_circuit: QuantumCircuit
    """
    @private
    The circuit representing the reservoir dynamics"""

    def __init__(
        self,
        total_size: int,
        encoder: Encoder,
        depth: int,
    ) -> None:
        r"""Initialises the reservoir with the correct number of qubits
        given an encoder.

        Parameters
        ----------
        encoder : Encoder, optional
            An encoder object to be used in tandem with the reservoir.
        depth : int
            Depth of the reservoir.
        """

        self.encoder = encoder
        self.enc_qubit_num = total_size
        self.total_size = total_size
        self.depth = depth
        self.dynamics_circuit = self.get_dynamics_circuit()

    def get_dynamics_circuit(self) -> QuantumCircuit:
        """Constructs a random dynamics circuit"""
        qc = QiskitCircuit(self.total_size)
        for i in range(self.total_size):  # i runs 0 to nqubit-1
            Jx = -1.0 + 2.0 * np.random.rand()  # random number in -1~1
            qc.rx(Jx, i)
            for j in range(i + 1, self.total_size):
                J_ij = -1.0 + 2.0 * np.random.rand()
                qc.rzz(J_ij, i, j)

        circuit = circuit_from_qiskit(transpile(qc, basis_gates=["rx", 'ry', 'rz', 'sx', 'cz', 'x', 'id'], optimization_level=3))
        return circuit.get_mutable_copy()

    def compile(self, input_vec):
        """Compiles the full circuit (encoder+reservoir) into one circuit for execution"""
        circuit = self.encoder.get_circuit(input_vec)
        return circuit.combine(self.dynamics_circuit.freeze())

    def __len__(self) -> int:
        """Returns the number of qubits in the reservoir"""
        return self.total_size

    def print_circuit(self) -> None:
        """Prints the circuit diagram of the reservoir"""
        draw_circuit(self.dynamics_circuit.freeze())

    def print_full_circuit(self) -> None:
        circuit = self.compile(np.random.uniform(size=self.encoder.feature_num))
        draw_circuit(circuit.freeze())

class RotationReservoir(Reservoir):
    r"""The RandomReservoir class simulates a reservoir with random dynamics.
    The reservoir is made up of random rotations and CZ gates in a cyclic
    entangling structure.

    The reservoir structure is:
    .. math:: \prod_{l=1}^d W V(\mathbf{k}_l, \mathbf{\theta}_l)

    with

    .. math:: W = \text{C-Phase}_{N,1} \times \prod_{i=1}^{n-1} \text{C-Phase}_{i,i+1}

    and

    .. math:: V(\mathbf{k}_l, \mathbf{\theta}_l) = \prod_{i=1}^n R_{k_i^l}(\theta_i^l)

    Where :math:`R_{k_i^l}(\theta_i^l)` is a rotation of the :math:`i`th qubit by an angle :math:`\theta_i^l`
    about the :math:`k_i^l = x, y` or :math:`z` axis.
    """
    total_size: int

    encoder: Encoder
    """
    @private
    The encoder used to encode the input data into a quantum state"""

    total_size: int
    """
    @private
    The total number of qubits in the reservoir"""

    depth_v: int
    """
    @private
    The depth of the reservoir"""

    dynamics_circuit: QuantumCircuit
    """
    @private
    The circuit representing the reservoir dynamics"""

    def __init__(
        self,
        total_size: int,
        encoder: Encoder,
        depth_v: int,
    ) -> None:
        r"""Initialises the reservoir with the correct number of qubits
        given an encoder.

        Parameters
        ----------
        encoder : Encoder, optional
            An encoder object to be used in tandem with the reservoir.
        depth : int
            Depth of the reservoir.
        """
        self.encoder = encoder
        self.enc_qubit_num = total_size
        self.total_size = total_size
        self.depth_v = depth_v
        self.dynamics_circuit = self.get_dynamics_circuit()


    def get_dynamics_circuit(self) -> QuantumCircuit: # call this to get the reservoir circuit
        """Constructs a random dynamics circuit"""
        circuit = QuantumCircuit(self.total_size)
        for _ in range(self.depth_v):
            for i in range(self.total_size):
                choice = np.random.choice([0, 1, 2])
                if choice == 0:
                    circuit.add_RX_gate(i, np.random.rand() * 2 * np.pi)
                elif choice == 1:
                    circuit.add_RY_gate(i, np.random.rand() * 2 * np.pi)
                elif choice == 2:
                    circuit.add_RZ_gate(i, np.random.rand() * 2 * np.pi)
            for i in range(self.total_size - 1):
                circuit.add_CZ_gate(i, i + 1)
            if self.total_size > 1:
                circuit.add_CZ_gate(self.total_size - 1, 0)
        return circuit

    def compile(self, input_vec):
        """Compiles the full circuit (encoder+reservoir) into one circuit for execution"""
        circuit = self.encoder.get_circuit(input_vec)
        return circuit.combine(self.dynamics_circuit.freeze())

    def __len__(self) -> int:
        """Returns the number of qubits in the reservoir"""
        return self.total_size

    def print_circuit(self) -> None:
        """Prints the circuit diagram of the reservoir"""
        draw_circuit(self.dynamics_circuit.freeze())

    def print_full_circuit(self) -> None:
        circuit = self.compile(np.random.uniform(size=self.encoder.feature_num))
        draw_circuit(circuit.freeze())

class ExcitationPreservingReservoir(Reservoir):
    """
        The ExcitationPreserving circuit is designed to maintain the population ratios of
        the states ∣00⟩, ∣01⟩+∣10⟩, and ∣11⟩. It achieves this by employing specific
        two-qubit interactions.

        This circuit utilizes gates that operate on pairs of qubits with interactions defined
        as follows:

        For the mode 'fsim', the interaction is represented by the matrix:

            ⎡ 1          0                  0                 0            ⎤
            ⎢ 0   cos(θ/2)  -i*sin(θ/2)       0            ⎥
            ⎢ 0  -i*sin(θ/2)   cos(θ/2)       0            ⎥
            ⎢ 0          0                  0    e^(-iϕ)   ⎥

        For the mode 'iswap', the interaction is similar but with e^(-iϕ) = 1, leading to the matrix:

            ⎡ 1          0                  0                 0            ⎤
            ⎢ 0   cos(θ/2)  -i*sin(θ/2)       0            ⎥
            ⎢ 0  -i*sin(θ/2)   cos(θ/2)       0            ⎥
            ⎢ 0          0                  0             1   ⎥

        These interactions ensure that the circuit preserves the excitation number, meaning
        the total number of excitations (i.e., the number of qubits in the ∣1⟩ state)
        remains constant throughout the evolution.
    """


    encoder: Encoder
    """
    @private
    The encoder used to encode the input data into a quantum state"""

    total_size: int
    """
    @private
    The total number of qubits in the reservoir"""

    depth: int
    """
    @private
    The depth of the reservoir"""

    dynamics_circuit: QuantumCircuit
    """
    @private
    The circuit representing the reservoir dynamics"""

    def __init__(
        self,
        total_size: int,
        encoder: Encoder,
        depth: int,
        mode: str = 'fsim',
        entanglement: str = 'reverse_linear'
    ) -> None:
        r"""Initialises the reservoir with the correct number of qubits
        given an encoder.

        Parameters
        ----------
        encoder : Encoder, optional
            An encoder object to be used in tandem with the reservoir.
        depth : int
            Depth of the reservoir.
        mode : {'fsim', 'iswap'}, optional
            default to fsim
        entanglement : {‘full’, ‘linear’, ‘reverse_linear’, ‘pairwise’, ‘circular’, or ‘sca’}, optional
            default to reverse_linear
        """

        self.encoder = encoder
        self.enc_qubit_num = total_size
        self.total_size = total_size
        self.depth = depth
        self.mode = mode
        self.entanglement = entanglement
        self.dynamics_circuit = self.get_dynamics_circuit()


    def get_dynamics_circuit(self) -> QuantumCircuit:
        """Constructs a random dynamics circuit"""
        circuit = ExcitationPreserving(self.total_size, reps=self.depth, insert_barriers=False,entanglement=self.entanglement,mode=self.mode,flatten=True)
        circuit = circuit.assign_parameters([np.random.rand() * 2 * np.pi for _ in range(circuit.num_parameters)])
        circuit = circuit_from_qiskit(transpile(circuit, basis_gates=["rx", 'ry', 'rz', 'sx', 'cz', 'x', 'id'], optimization_level=3))
        return circuit.get_mutable_copy()

    def compile(self, input_vec):
        """Compiles the full circuit (encoder+reservoir) into one circuit for execution"""
        circuit = self.encoder.get_circuit(input_vec)
        return circuit.combine(self.dynamics_circuit.freeze())

    def __len__(self) -> int:
        """Returns the number of qubits in the reservoir"""
        return self.total_size

    def print_circuit(self) -> None:
        """Prints the circuit diagram of the reservoir"""
        draw_circuit(self.dynamics_circuit.freeze())

    def print_full_circuit(self) -> None:
        circuit = self.compile(np.random.uniform(size=self.encoder.feature_num))
        draw_circuit(circuit.freeze())

class EfficientSU2Reservoir(Reservoir):
    """
    The EfficientSU2 circuit consists of layers of single qubit operations spanned by SU(2) and CX
    entanglements. This is a heuristic pattern that can be used to prepare trial wave functions for
    variational quantum algorithms or classification circuit for machine learning.
    """


    encoder: Encoder
    """
    @private
    The encoder used to encode the input data into a quantum state"""

    total_size: int
    """
    @private
    The total number of qubits in the reservoir"""

    depth: int
    """
    @private
    The depth of the reservoir"""

    dynamics_circuit: QuantumCircuit
    """
    @private
    The circuit representing the reservoir dynamics"""

    def __init__(
        self,
        total_size: int,
        encoder: Encoder,
        depth: int,
        entanglement: str = 'reverse_linear'
    ) -> None:
        r"""Initialises the reservoir with the correct number of qubits
        given an encoder.

        Parameters
        ----------
        encoder : Encoder, optional
            An encoder object to be used in tandem with the reservoir.
        depth : int
            Depth of the reservoir.
        entanglement : {‘full’, ‘linear’, ‘reverse_linear’, ‘pairwise’, ‘circular’, or ‘sca’}, optional
            default to reverse_linear
        """

        
        self.encoder = encoder
        self.enc_qubit_num = total_size
        self.total_size = total_size
        self.depth = depth
        self.entanglement = entanglement
        self.dynamics_circuit = self.get_dynamics_circuit()

    def get_dynamics_circuit(self) -> QuantumCircuit:
        """Constructs a random dynamics circuit"""
        circuit = EfficientSU2(self.total_size, reps=self.depth, insert_barriers=False,entanglement=self.entanglement)
        circuit = circuit.assign_parameters([np.random.rand() * 2 * np.pi for _ in range(circuit.num_parameters)])
        circuit = circuit_from_qiskit(transpile(circuit, basis_gates=["rx", 'ry', 'rz', 'sx', 'cz', 'x', 'id'], optimization_level=3))
        return circuit.get_mutable_copy()

    def compile(self, input_vec):
        """Compiles the full circuit (encoder+reservoir) into one circuit for execution"""
        circuit = self.encoder.get_circuit(input_vec)
        return circuit.combine(self.dynamics_circuit.freeze())

    def __len__(self) -> int:
        """Returns the number of qubits in the reservoir"""
        return self.total_size

    def print_circuit(self) -> None:
        """Prints the circuit diagram of the reservoir"""
        draw_circuit(self.dynamics_circuit.freeze())

    def print_full_circuit(self) -> None:
        circuit = self.compile(np.random.uniform(size=self.encoder.feature_num))
        draw_circuit(circuit.freeze())