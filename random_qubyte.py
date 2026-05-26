import cirq
import qsimcirq


def main():
    qubits = cirq.LineQubit.range(8)
    circuit = cirq.Circuit(
        [cirq.H(q) for q in qubits],
        cirq.measure(*qubits, key="m"),
    )

    repetitions = 10_000
    simulator = qsimcirq.QSimSimulator()
    result = simulator.run(circuit, repetitions=repetitions)

    counts = result.histogram(
        key="m",
        fold_func=lambda bits: int("".join(str(b) for b in bits), 2),
    )

    most_byte, most_count = max(counts.items(), key=lambda kv: kv[1])
    least_byte, least_count = min(
        ((b, counts.get(b, 0)) for b in range(256)),
        key=lambda kv: kv[1],
    )

    def pct(c: int) -> str:
        return f"{100 * c / repetitions:.2f}%"

    print(f"Most sampled:  0x{most_byte:02X} ({most_byte:3d})  "
          f"-> {most_count} ({pct(most_count)})")
    print(f"Least sampled: 0x{least_byte:02X} ({least_byte:3d})  "
          f"-> {least_count} ({pct(least_count)})")


if __name__ == "__main__":
    main()
