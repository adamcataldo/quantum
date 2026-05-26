import cirq
import qsimcirq


x, y = cirq.LineQubit.range(2)

f_00 = cirq.Circuit()                               # I ⊕ I
f_01 = cirq.Circuit([cirq.CNOT(x, y)])              # CX
f_10 = cirq.Circuit([cirq.CNOT(x, y), cirq.X(y)])   # CX -> (I ⊕ X)
f_11 = cirq.Circuit([cirq.X(y)])                    # I ⊕ X


def is_balanced(f: cirq.Circuit) -> bool:
    circuit = cirq.Circuit()
    circuit.append(cirq.X(y))                # I ⊕ X
    circuit.append([cirq.H(x), cirq.H(y)])   # H ⊕ H
    circuit += f
    circuit.append(cirq.H(x))                # H ⊕ I
    circuit.append(cirq.measure(x, key='x'))
    result = qsimcirq.QSimSimulator().run(circuit, repetitions=1)
    return bool(result.measurements['x'][0][0])


if __name__ == "__main__":
    cases = [
        ("f_00", f_00, False),
        ("f_01", f_01, True),
        ("f_10", f_10, True),
        ("f_11", f_11, False),
    ]
    print(f"  {'name':>4} | {'expected':>8} | {'got':>5} | ok")
    print("  " + "-" * 32)
    for name, f, expected in cases:
        got = is_balanced(f)
        ok = "yes" if got == expected else "NO"
        print(f"  {name:>4} | {str(expected):>8} | {str(got):>5} | {ok}")
