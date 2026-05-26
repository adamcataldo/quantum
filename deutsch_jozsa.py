import itertools
import random

import cirq
import qsimcirq

from oracle import oracle


def core(oracle: cirq.Circuit, n: int) -> list[bool]:
    """Run the shared phase-kickback circuit; return the measured input register.

    X(y), H^(n+1) (inputs uniform, target -> |->), Uf (phase kickback
    (-1)^f(x)), H^n on inputs, then measure. Bit i corresponds to x[i],
    with x[0] the most significant (matching oracle.py).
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
    return [bool(b) for b in result.measurements["x"][0]]


def deutsch_jozsa(oracle: cirq.Circuit, n: int) -> bool:
    """Return True if the oracle's f: bool^n -> bool is balanced, False if constant.

    Promise: f is either constant or balanced. One oracle query suffices.
    Measuring the input register gives |0..0> iff f is constant.
    """
    return bool(any(core(oracle, n)))        # any 1 -> balanced


def bernstein_vazirani(oracle: cirq.Circuit, n: int) -> int:
    """Recover the secret s where f(x) = s . x (mod 2), in one oracle query.

    The shared circuit measures the input register directly as s; bit i is
    x[i] with x[0] most significant, matching oracle.py's bit ordering.
    """
    bits = core(oracle, n)
    return int("".join(str(int(b)) for b in bits), 2)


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

    # Bernstein-Vazirani: recover the secret s from f(x) = s . x (mod 2).
    s_bits = [0, 1, 1]                        # s = 011 (== 3)
    s = int("".join(map(str, s_bits)), 2)
    f = lambda bits: sum(a & b for a, b in zip(s_bits, bits)) & 1
    got = bernstein_vazirani(oracle(f, n), n)
    print()
    print(f"  Bernstein-Vazirani: s = {''.join(map(str, s_bits))} ({s})")
    ok = "yes" if got == s else "NO"
    print(f"  recovered = {got:03b} ({got}) | ok: {ok}")
