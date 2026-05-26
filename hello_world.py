import cirq
import qsimcirq


def main():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(
        cirq.X(q),
        cirq.measure(q, key="m"),
    )

    simulator = qsimcirq.QSimSimulator()
    result = simulator.run(circuit, repetitions=1)
    print(f"Measured: |{result.measurements['m'][0][0]}>")


if __name__ == "__main__":
    main()
