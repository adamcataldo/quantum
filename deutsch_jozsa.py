import itertools
import random

import cirq
import qsimcirq

from oracle import oracle


def deutsch_jozsa(oracle: cirq.Circuit, n: int) -> bool:
    """Return True if the oracle's f: bool^n -> bool is balanced, False if constant.

    Promise: f is either constant or balanced. One oracle query suffices.
    Measuring the input register gives |0..0> iff f is constant.
    """
    x = cirq.LineQubit.range(n)              # input register (matches oracle.py)
    y = cirq.LineQubit(n)                     # target / ancilla

    circuit = cirq.Circuit()
    circuit.append(cirq.X(y))                # target -> |1>
    circuit.append(cirq.H.on_each(*x, y))    # H^(n+1): inputs uniform, y -> |->
    circuit += oracle                        # phase kickback: (-1)^f(x)
    circuit.append(cirq.H.on_each(*x))       # H^n on inputs
    circuit.append(cirq.measure(*x, key="x"))

    result = qsimcirq.QSimSimulator().run(circuit, repetitions=1)
    return bool(any(result.measurements["x"][0]))  # any 1 -> balanced


def random_balanced(n: int):
    """A random balanced f: exactly half of the 2^n inputs map to 1."""
    inputs = list(itertools.product((0, 1), repeat=n))
    ones = set(random.sample(inputs, 2 ** (n - 1)))
    return lambda bits: int(tuple(bits) in ones)


if __name__ == "__main__":
    n = 3
    cases = [
        ("constant 0", lambda bits: 0, False),
        ("constant 1", lambda bits: 1, False),
        ("balanced #1", random_balanced(n), True),
        ("balanced #2", random_balanced(n), True),
    ]
    print(f"  {'name':>11} | {'expected':>8} | {'got':>5} | ok")
    print("  " + "-" * 40)
    for name, f, expected in cases:
        got = deutsch_jozsa(oracle(f, n), n)
        ok = "yes" if got == expected else "NO"
        print(f"  {name:>11} | {str(expected):>8} | {str(got):>5} | {ok}")
