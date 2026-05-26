import signal
from dataclasses import dataclass

import cirq
import numpy as np

signal.signal(signal.SIGPIPE, signal.SIG_DFL)


def entangler(a: cirq.Qid, b: cirq.Qid) -> cirq.Circuit:
    return cirq.Circuit(
        cirq.H(b),
        cirq.CX(b, a),
    )


@dataclass
class ClassicalMessage:
    msg_bit: int
    a_bit: int


class Alice:
    def __init__(self, a: cirq.Qid):
        self.a = a

    def encode_and_measure(self, msg: cirq.Qid) -> cirq.Circuit:
        return cirq.Circuit(
            cirq.CX(msg, self.a),
            cirq.H(msg),
            cirq.measure(msg, key="msg"),
            cirq.measure(self.a, key="a"),
        )


class Bob:
    def __init__(self, b: cirq.Qid):
        self.b = b

    def decode(self, message: ClassicalMessage) -> cirq.Circuit:
        ops = []
        if message.a_bit:
            ops.append(cirq.X(self.b))
        if message.msg_bit:
            ops.append(cirq.Z(self.b))
        return cirq.Circuit(ops)


def run_once(
    msg: cirq.Qid,
    alice: Alice,
    bob: Bob,
    prepare: cirq.Circuit,
) -> np.ndarray:
    sim = cirq.Simulator()
    qubit_order = [msg, alice.a, bob.b]

    state = sim.simulate(prepare, qubit_order=qubit_order).final_state_vector
    state = sim.simulate(
        entangler(alice.a, bob.b),
        qubit_order=qubit_order,
        initial_state=state,
    ).final_state_vector

    alice_result = sim.simulate(
        alice.encode_and_measure(msg),
        qubit_order=qubit_order,
        initial_state=state,
    )
    state = alice_result.final_state_vector
    message = ClassicalMessage(
        msg_bit=int(alice_result.measurements["msg"][0]),
        a_bit=int(alice_result.measurements["a"][0]),
    )

    return sim.simulate(
        bob.decode(message),
        qubit_order=qubit_order,
        initial_state=state,
    ).final_state_vector


def main():
    msg, a, b = cirq.LineQubit.range(3)
    alice = Alice(a)
    bob = Bob(b)
    qubit_order = [msg, alice.a, bob.b]
    sim = cirq.Simulator()
    rng = np.random.RandomState(42)

    runs = 200
    successes = 0
    for _ in range(runs):
        u = cirq.testing.random_unitary(2, random_state=rng)
        print(u)
        prepare = cirq.Circuit(cirq.MatrixGate(u).on(msg))

        state = run_once(msg, alice, bob, prepare)

        verify = cirq.Circuit(
            cirq.MatrixGate(u.conj().T).on(bob.b),
            cirq.measure(bob.b, key="b"),
        )
        result = sim.simulate(verify, qubit_order=qubit_order, initial_state=state)
        if int(result.measurements["b"][0]) == 0:
            successes += 1

    print(f"{successes}/{runs} teleportations matched input")


if __name__ == "__main__":
    main()
