import cirq
import numpy as np
import qsimcirq


def main():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.H(q0),
        cirq.CX(q0, q1),
        cirq.measure(q0, q1, key="m"),
    )

    simulator = qsimcirq.QSimSimulator()
    result = simulator.run(circuit, repetitions=30)

    samples = result.measurements["m"]
    np.random.shuffle(samples)
    for sample in samples:
        print(f"|{sample[0]}{sample[1]}>")


if __name__ == "__main__":
    main()
