import collections
import math
import random

import cirq
import qsimcirq

from oracle import oracle


def diffuser(x):
    """Grover diffusion operator: reflection about the uniform superposition.

    H^n then a phase flip about |0..0> (X^n, multi-controlled-Z, X^n) then H^n.
    Equals 2|s><s| - I up to a global phase, where |s> is the uniform state.
    """
    yield cirq.H.on_each(*x)
    yield cirq.X.on_each(*x)
    if len(x) == 1:
        yield cirq.Z(x[0])                   # flip phase of |0> (after the X)
    else:
        yield cirq.Z(x[-1]).controlled_by(*x[:-1])  # flip phase of |0..0>
    yield cirq.X.on_each(*x)
    yield cirq.H.on_each(*x)


def grover(oracle: cirq.Circuit, n: int, num_marked: int = 1,
           repetitions: int = 100) -> int:
    """Search for a marked input using the bit-flip oracle from oracle.py.

    The ancilla y is prepared in |-> so the bit-flip Uf acts as a phase
    oracle (-1)^f(x) via kickback -- the same trick deutsch_jozsa.core uses.
    Runs the optimal ~(pi/4)*sqrt(N/M) Grover iterations, then returns the
    most frequently measured input over `repetitions` shots. Bit x[0] is the
    most significant, matching oracle.py's ordering.
    """
    x = cirq.LineQubit.range(n)              # input register (matches oracle.py)
    y = cirq.LineQubit(n)                     # target / ancilla

    N = 2 ** n
    # Optimal count: (2r+1)*theta ~ pi/2 with theta = arcsin(sqrt(M/N)).
    # round(pi/(4*theta) - 1/2) -- exact near the peak, unlike pi/4*sqrt(N/M),
    # which overshoots for small N (e.g. M=2, N=8 wants 1 iteration, not 2).
    theta = math.asin(math.sqrt(num_marked / N))
    iterations = max(1, round(math.pi / (4 * theta) - 0.5))

    circuit = cirq.Circuit()
    circuit.append(cirq.X(y))                # target -> |1>
    circuit.append(cirq.H.on_each(*x, y))    # inputs uniform, y -> |->
    for _ in range(iterations):
        circuit += oracle                    # phase flip (-1)^f(x)
        circuit.append(diffuser(x))          # invert about the mean
    circuit.append(cirq.measure(*x, key="x"))

    result = qsimcirq.QSimSimulator().run(circuit, repetitions=repetitions)
    counts = collections.Counter(
        int("".join(str(int(b)) for b in row), 2)
        for row in result.measurements["x"]
    )
    return counts.most_common(1)[0][0]


def marked_oracle(marked):
    """A classical f: bool^n -> bool that is 1 exactly on the marked inputs."""
    targets = {tuple(t) for t in marked}
    return lambda bits: int(tuple(bits) in targets)


if __name__ == "__main__":
    n = 3
    N = 2 ** n

    print(f"  Grover search over N = {N} items (n = {n} qubits)\n")

    # Single marked item: try every possible target and confirm we find it.
    print(f"  {'marked':>8} | {'found':>6} | ok")
    print("  " + "-" * 26)
    for a in range(N):
        bits = [(a >> (n - 1 - i)) & 1 for i in range(n)]
        f = marked_oracle([bits])
        got = grover(oracle(f, n), n, num_marked=1)
        ok = "yes" if got == a else "NO"
        print(f"  {a:0{n}b} ({a}) | {got:0{n}b} | {ok}")

    # Multiple marked items: pick a random pair, recover one of them.
    pair = random.sample(range(N), 2)
    marked_bits = [[(a >> (n - 1 - i)) & 1 for i in range(n)] for a in pair]
    f = marked_oracle(marked_bits)
    got = grover(oracle(f, n), n, num_marked=len(pair))
    ok = "yes" if got in pair else "NO"
    print()
    print(f"  two marked: {{{pair[0]:0{n}b}, {pair[1]:0{n}b}}} "
          f"({pair[0]}, {pair[1]})")
    print(f"  recovered = {got:0{n}b} ({got}) | in set: {ok}")
