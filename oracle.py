import cirq


def oracle(f, n: int) -> cirq.Circuit:
    """Build Uf|x>|y> = |x>|y ⊕ f(x)> from a classical f: bool^n -> bool.

    One multi-controlled-X per minterm (each input row where f == 1).
    A control on bit i is conditioned on a_i, so negated variables
    become |0>-controls via control_values.
    """
    x = cirq.LineQubit.range(n)        # input register
    y = cirq.LineQubit(n)              # target / ancilla
    circuit = cirq.Circuit()

    for a in range(2 ** n):
        bits = [(a >> (n - 1 - i)) & 1 for i in range(n)]  # a_1 .. a_n
        if f(bits):
            circuit.append(
                cirq.X(y).controlled_by(*x, control_values=bits)
            )

    return circuit


if __name__ == "__main__":
    # example: f(x1,x2,x3) = 1 on rows 011 and 110
    truth_ones = {(0, 1, 1), (1, 1, 0)}
    f = lambda bits: tuple(bits) in truth_ones
    n = 3

    x = cirq.LineQubit.range(n)
    y = cirq.LineQubit(n)
    uf = oracle(f, n)

    print(f"  {'x':>5} | f(x) | y'")
    print("  " + "-" * 22)
    for a in range(2 ** n):
        bits = [(a >> (n - 1 - i)) & 1 for i in range(n)]
        circuit = cirq.Circuit()
        circuit.append(cirq.X(q) for q, b in zip(x, bits) if b)  # prepare |x>
        circuit += uf
        circuit.append(cirq.measure(y, key="y"))
        got = int(cirq.Simulator().run(circuit).measurements["y"][0][0])
        print(f"  {''.join(map(str, bits)):>5} | {int(f(bits)):>4} | {got}")
