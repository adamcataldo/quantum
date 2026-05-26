import cirq
import qsimcirq


def main():
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(
        cirq.H(q),
        cirq.measure(q, key="m"),
    )

    simulator = qsimcirq.QSimSimulator()
    result = simulator.run(circuit, repetitions=1000)

    counts = result.histogram(key="m")
    zeros = counts[0]
    ones = counts[1]
    print(f"0s: {zeros}")
    print(f"1s: {ones}")


if __name__ == "__main__":
    main()
