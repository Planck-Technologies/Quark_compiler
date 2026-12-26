"""OpenQASM 2.0 import and export.

Supported: registers, the common qelib1 gates, user-defined gates, measure,
reset, barrier, `if` and register broadcasting. `opaque` is rejected.
Single-qubit gates are imported up to global phase.
"""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import NoReturn

from quark_compiler.circuit import Circuit
from quark_compiler.gate import SPECS, Condition, Gate, GateType, shared_gate

# Limits that keep a small malicious file from exhausting time or memory.
_MAX_EXPANSION_DEPTH = 100
_MAX_REGISTER_SIZE = 1_000_000
_MAX_OPERATIONS = 5_000_000
_MAX_CONDITION_BITS = 1000

_TOKEN = re.compile(
    r"""(?P<skip>\s+|//[^\n]*)
    |(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
    |(?P<name>[A-Za-z_]\w*)
    |(?P<string>"[^"\n]*")
    |(?P<symbol>->|==|[-+*/^(){}\[\];,])""",
    re.VERBOSE,
)

_FUNCTIONS: dict[str, Callable[[float], float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "ln": math.log,
    "sqrt": math.sqrt,
}

# Strings are matched so that comments are only found outside of them.
_COMMENT = re.compile(r'"[^"\n]*"|//[^\n]*')

# QASM name -> (gate type, number of controls), for gates that map to one Gate.
_DIRECT: dict[str, tuple[GateType, int]] = {
    "h": (GateType.H, 0),
    "x": (GateType.X, 0),
    "y": (GateType.Y, 0),
    "z": (GateType.Z, 0),
    "s": (GateType.S, 0),
    "sdg": (GateType.SDG, 0),
    "t": (GateType.T, 0),
    "tdg": (GateType.TDG, 0),
    "rx": (GateType.RX, 0),
    "ry": (GateType.RY, 0),
    "rz": (GateType.RZ, 0),
    "swap": (GateType.SWAP, 0),
    "cx": (GateType.CNOT, 1),
    "cy": (GateType.Y, 1),
    "cz": (GateType.Z, 1),
    "ch": (GateType.H, 1),
    "crx": (GateType.RX, 1),
    "cry": (GateType.RY, 1),
    "crz": (GateType.RZ, 1),
    "cu1": (GateType.CU1, 1),
    "ccx": (GateType.CNOT, 2),
    "cswap": (GateType.SWAP, 1),
    "c3x": (GateType.CNOT, 3),
    "c4x": (GateType.CNOT, 4),
}
_EXPORT_NAMES = {signature: name for name, signature in _DIRECT.items()}
_EXPORT_NAMES |= {
    (GateType.X, controls): _EXPORT_NAMES[GateType.CNOT, controls]
    for controls in range(1, 5)
}

# Other names for the gates above.
_ALIASES = {"CX": "cx", "p": "rz", "u1": "rz", "cp": "cu1"}

# Statements that `if` cannot be applied to.
_NOT_CONDITIONAL = {"if", "include", "qreg", "creg", "gate", "opaque", "barrier"}

# Statements that can change the meaning of later ones.
_DECLARATIONS = {"include", "qreg", "creg", "gate"}

# Gates that need several operations: name -> (parameters, qubits).
_COMPOSITE = {
    "id": (0, 1),
    "u0": (1, 1),
    "u2": (2, 1),
    "u3": (3, 1),
    "u": (3, 1),
    "U": (3, 1),
    "sx": (0, 1),
    "sxdg": (0, 1),
    "rzz": (1, 2),
    "rxx": (1, 2),
    "csx": (0, 2),
    "cu3": (3, 2),
}


class QasmError(ValueError):
    """Raised for invalid or unsupported OpenQASM."""


@dataclass(frozen=True, slots=True)
class _Token:
    """A piece of the source: its kind, text and line number."""

    kind: str
    text: str
    line: int


@dataclass(frozen=True, slots=True)
class _Call:
    """One operation in a gate body, with unevaluated parameters.

    The definition is the one in force when the body was written, or None for a
    built-in gate, so later definitions cannot change or recurse into it.
    """

    name: _Token
    definition: "_Definition | None"
    parameters: list[list[_Token]]
    qubits: list[_Token]


@dataclass(frozen=True, slots=True)
class _Definition:
    """A user-defined gate."""

    parameters: list[str]
    qubits: list[str]
    body: list[_Call]


def _tokenize(source: str) -> list[_Token]:
    """Splits the source into tokens, ending with an "end" token."""
    tokens, position, line = [], 0, 1
    while position < len(source):
        match = _TOKEN.match(source, position)
        if match is None:
            raise QasmError(f"line {line}: unexpected character {source[position]!r}")
        if match.lastgroup != "skip":
            tokens.append(_Token(match.lastgroup or "", match.group(), line))
        line += match.group().count("\n")
        position = match.end()
    tokens.append(_Token("end", "end of file", line))
    return tokens


class _Expression:
    """Evaluates a parameter expression."""

    def __init__(self, tokens: list[_Token], variables: dict[str, float]) -> None:
        """Prepares to evaluate tokens, given the values of the gate's parameters."""
        self._tokens = [*tokens, _Token("end", "end of expression", tokens[-1].line)]
        self._variables = variables
        self._index = 0

    def evaluate(self) -> float:
        """Evaluates the whole expression."""
        line = self._tokens[0].line
        try:
            value = self._sum()
        except (ArithmeticError, ValueError, TypeError, RecursionError) as error:
            if isinstance(error, QasmError):
                raise
            raise QasmError(f"line {line}: cannot evaluate expression") from error
        if self._peek().kind != "end":
            self._fail(self._peek())
        if isinstance(value, complex) or not math.isfinite(value):
            raise QasmError(f"line {line}: parameter is not a finite real number")
        return value

    @staticmethod
    def _fail(token: _Token) -> NoReturn:
        """Raises an error about an unexpected token."""
        raise QasmError(f"line {token.line}: unexpected {token.text!r} in expression")

    def _peek(self) -> _Token:
        """The next token, without consuming it."""
        return self._tokens[self._index]

    def _accept(self, *symbols: str) -> str | None:
        """Consumes the next token and returns it if it is one of the symbols."""
        token = self._peek()
        if token.kind == "symbol" and token.text in symbols:
            self._index += 1
            return token.text
        return None

    def _sum(self) -> float:
        """Parses terms joined by + and -."""
        value = self._product()
        while symbol := self._accept("+", "-"):
            right = self._product()
            value = value + right if symbol == "+" else value - right
        return value

    def _product(self) -> float:
        """Parses factors joined by * and /."""
        value = self._unary()
        while symbol := self._accept("*", "/"):
            right = self._unary()
            value = value * right if symbol == "*" else value / right
        return value

    def _unary(self) -> float:
        """Parses signs and powers. Powers bind tighter and group to the right."""
        if self._accept("-"):
            return -self._unary()
        if self._accept("+"):
            return self._unary()
        base = self._atom()
        if self._accept("^"):
            return float(base) ** self._unary()
        return base

    def _parenthesized(self) -> float:
        """Parses the rest of an expression after an opening parenthesis."""
        value = self._sum()
        if not self._accept(")"):
            self._fail(self._peek())
        return value

    def _atom(self) -> float:
        """Parses a number, name, function call or parenthesized expression."""
        if self._accept("("):
            return self._parenthesized()
        token = self._peek()
        self._index += 1
        if token.kind == "number":
            return float(token.text)
        if token.kind == "name":
            if token.text in self._variables:
                return self._variables[token.text]
            if token.text == "pi":
                return math.pi
            if token.text in _FUNCTIONS and self._accept("("):
                return _FUNCTIONS[token.text](self._parenthesized())
        self._fail(token)


def _u3(theta: float, phi: float, lam: float, qubit: int) -> list[Gate]:
    """U3 as rotations, leaving out the ones that are the identity."""
    gates = [
        Gate(GateType.RZ, (qubit,), angle=lam),
        Gate(GateType.RY, (qubit,), angle=theta),
        Gate(GateType.RZ, (qubit,), angle=phi),
    ]
    return [gate for gate in gates if not gate.is_identity]


def _composite(name: str, params: list[float], qubits: list[int]) -> list[Gate]:
    """Expands a `_COMPOSITE` gate."""
    match name:
        case "id" | "u0":
            return []
        case "u2":
            return _u3(math.pi / 2, *params, qubits[0])
        case "u3" | "u" | "U":
            return _u3(*params, qubits[0])
        case "sx":
            return [Gate(GateType.RX, (qubits[0],), angle=math.pi / 2)]
        case "sxdg":
            return [Gate(GateType.RX, (qubits[0],), angle=-math.pi / 2)]
    a, b = qubits
    cnot = Gate(GateType.CNOT, (b,), (a,))
    if name == "csx":
        h = Gate(GateType.H, (b,))
        return [h, Gate(GateType.CU1, (b,), (a,), angle=math.pi / 2), h]
    if name == "cu3":  # As defined in qelib1.
        theta, phi, lam = params
        return [
            Gate(GateType.RZ, (a,), angle=(lam + phi) / 2),
            Gate(GateType.RZ, (b,), angle=(lam - phi) / 2),
            cnot,
            *_u3(-theta / 2, 0, -(phi + lam) / 2, b),
            cnot,
            *_u3(theta / 2, phi, 0, b),
        ]
    interaction = [cnot, Gate(GateType.RZ, (b,), angle=params[0]), cnot]
    if name == "rzz":
        return interaction
    basis_change = [Gate(GateType.H, (a,)), Gate(GateType.H, (b,))]
    return [*basis_change, *interaction, *basis_change]


class _Parser:
    """Builds a circuit from tokens."""

    def __init__(self, source: str) -> None:
        """Prepares to parse a source file."""
        self._tokens = _tokenize(source)
        self._index = 0
        self._qregs: dict[str, range] = {}
        self._cregs: dict[str, range] = {}
        self._definitions: dict[str, _Definition] = {}
        self._gates: list[Gate] = []
        self._operations = 0

    def parse(self) -> Circuit:
        """Parses the whole program."""
        self._header()
        while self._peek().kind != "end":
            self._statement()
        return self._circuit()

    @classmethod
    def parse_repetitive(cls, source: str) -> Circuit:
        """Parses a program, but every different statement only once.

        This is much faster for large programs. It accepts the same programs as
        `parse`, but its errors have wrong line numbers.
        """
        if "//" in source:
            source = _COMMENT.sub(
                lambda match: "" if match[0].startswith("/") else match[0], source
            )
        parser = cls("")
        # The gates and the number of operations of statements that were parsed since
        # the last declaration. Their meaning cannot change until the next one.
        known: dict[str, tuple[list[Gate], int]] = {}
        *pieces, rest = source.split(";")
        started = False  # Whether the header was parsed.
        definition: list[str] = []  # The pieces of an incomplete gate definition.
        depth = 0  # The number of braces that are open in it.
        for piece in pieces:
            statement = known.get(piece) if not definition else None
            if statement is not None:
                parser._gates += statement[0]
                parser._count_operations(parser._peek(), statement[1])
                continue
            depth += piece.count("{") - piece.count("}")
            definition.append(piece)
            if depth > 0:
                continue
            text = ";".join(definition) + ";"
            definition, depth = [], 0
            parser._tokens, parser._index = _tokenize(text), 0
            if not started:
                parser._header()
                started = True
            start, operations = len(parser._gates), parser._operations
            declares = "{" in text or parser._peek().text in _DECLARATIONS
            while parser._peek().kind != "end":
                parser._statement()
            if declares:
                known.clear()
            else:
                known[piece] = parser._gates[start:], parser._operations - operations
        parser._tokens, parser._index = _tokenize(";".join([*definition, rest])), 0
        if not started:
            parser._header()
        while parser._peek().kind != "end":
            parser._statement()
        return parser._circuit()

    def _header(self) -> None:
        """Parses the optional version."""
        if self._peek().text == "OPENQASM":
            self._next()
            version = self._next()
            if version.text not in {"2", "2.0"}:
                self._fail(version, f"unsupported OpenQASM version {version.text}")
            self._expect(";")

    def _circuit(self) -> Circuit:
        """The circuit of all statements so far."""
        num_qubits = sum(len(r) for r in self._qregs.values())
        num_clbits = sum(len(r) for r in self._cregs.values())
        # The indices were checked against the registers.
        return Circuit(num_qubits, num_clbits)._with_valid_gates(self._gates)

    # Token helpers

    @staticmethod
    def _fail(token: _Token, message: str) -> NoReturn:
        """Raises an error at the line of a token."""
        raise QasmError(f"line {token.line}: {message}")

    def _peek(self) -> _Token:
        """The next token, without consuming it."""
        return self._tokens[self._index]

    def _next(self) -> _Token:
        """Consumes and returns the next token."""
        token = self._tokens[self._index]
        if token.kind != "end":
            self._index += 1
        return token

    def _accept(self, text: str) -> bool:
        """Consumes the next token if it has the given text."""
        if self._peek().text == text:
            self._index += 1
            return True
        return False

    def _expect(self, text: str) -> None:
        """Consumes the next token, which must have the given text."""
        token = self._next()
        if token.text != text:
            self._fail(token, f"expected {text!r}, got {token.text!r}")

    def _name(self) -> _Token:
        """Consumes a name."""
        token = self._next()
        if token.kind != "name":
            self._fail(token, f"expected a name, got {token.text!r}")
        return token

    def _integer(self, max_digits: int = 9) -> int:
        """Consumes a non-negative integer."""
        token = self._next()
        if token.kind != "number" or not token.text.isdigit():
            self._fail(token, f"expected an integer, got {token.text!r}")
        if len(token.text) > max_digits:
            self._fail(token, "integer is too large")
        return int(token.text)

    def _names(self) -> list[_Token]:
        """Consumes a comma-separated list of names."""
        names = [self._name()]
        while self._accept(","):
            names.append(self._name())
        return names

    def _count_operations(self, token: _Token, count: int = 1) -> None:
        """Limits the total number of operations."""
        self._operations += count
        if self._operations > _MAX_OPERATIONS:
            self._fail(token, f"more than {_MAX_OPERATIONS} operations")

    # Statements

    def _statement(self) -> None:
        """Parses one statement."""
        token = self._name()
        match token.text:
            case "if":
                self._conditional(token)
            case "include":
                if self._next().text != '"qelib1.inc"':
                    self._fail(token, 'only "qelib1.inc" can be included')
                self._expect(";")
            case "qreg":
                self._register(self._qregs)
            case "creg":
                self._register(self._cregs)
            case "gate":
                self._definition()
            case "barrier":
                self._barrier(token)
            case "opaque" | "OPENQASM":
                self._fail(token, f"{token.text!r} is not supported here")
            case _:
                self._operation(token)

    def _operation(self, token: _Token) -> None:
        """Parses a statement that can be conditional."""
        match token.text:
            case "measure":
                self._measure(token)
            case "reset":
                qubits = self._argument(self._qregs)
                self._expect(";")
                self._count_operations(token, len(qubits))
                self._gates.extend(Gate(GateType.RESET, (q,)) for q in qubits)
            case _:
                self._application(token)

    def _conditional(self, token: _Token) -> None:
        """Parses `(creg == value) operation;` after `if`."""
        self._expect("(")
        name = self._name()
        register = self._cregs.get(name.text)
        if register is None:
            self._fail(name, f"unknown classical register {name.text!r}")
        if not 0 < len(register) <= _MAX_CONDITION_BITS:
            self._fail(name, f"conditions need 1 to {_MAX_CONDITION_BITS} bits")
        self._expect("==")
        value = self._integer(max_digits=_MAX_CONDITION_BITS)
        self._expect(")")
        operation = self._name()
        if operation.text in _NOT_CONDITIONAL:
            self._fail(operation, f"{operation.text!r} cannot be conditional")
        start = len(self._gates)
        self._operation(operation)
        gates = self._gates[start:]
        del self._gates[start:]
        if value.bit_length() > len(register):
            return  # The register can never have this value.
        if any(gate.clbit in register for gate in gates[:-1]):
            # The first results would change the condition for the others.
            self._fail(token, "a condition on several of its own measurements")
        condition = Condition(register, value)
        self._gates.extend(
            gate
            if gate.gate_type is GateType.BARRIER
            else gate.conditioned_on(condition)
            for gate in gates
        )

    def _register(self, registers: dict[str, range]) -> None:
        """Parses a register declaration after its keyword."""
        name = self._name()
        if name.text in self._qregs or name.text in self._cregs:
            self._fail(name, f"register {name.text!r} is already defined")
        self._expect("[")
        size = self._integer()
        start = sum(len(r) for r in registers.values())
        if start + size > _MAX_REGISTER_SIZE:
            self._fail(name, f"more than {_MAX_REGISTER_SIZE} bits")
        registers[name.text] = range(start, start + size)
        self._expect("]")
        self._expect(";")

    def _argument(self, registers: dict[str, range]) -> range:
        """Parses `reg` or `reg[i]` into the indices it covers."""
        name = self._name()
        register = registers.get(name.text)
        if register is None:
            self._fail(name, f"unknown register {name.text!r}")
        if not self._accept("["):
            return register
        index = self._integer()
        self._expect("]")
        if index >= len(register):
            self._fail(name, f"index {index} is out of range for {name.text!r}")
        return register[index : index + 1]

    def _arguments(self) -> list[range]:
        """Parses comma-separated qubit arguments up to the semicolon."""
        arguments = [self._argument(self._qregs)]
        while self._accept(","):
            arguments.append(self._argument(self._qregs))
        self._expect(";")
        return arguments

    def _measure(self, token: _Token) -> None:
        """Parses a measurement of a qubit or a whole register."""
        source = self._argument(self._qregs)
        self._expect("->")
        destination = self._argument(self._cregs)
        self._expect(";")
        if len(source) != len(destination):
            self._fail(token, "measure needs registers of the same size")
        self._count_operations(token, len(source))
        for qubit, clbit in zip(source, destination, strict=True):
            self._gates.append(Gate(GateType.MEASURE, (qubit,), clbit=clbit))

    def _barrier(self, token: _Token) -> None:
        """Parses a barrier."""
        qubits = tuple(q for argument in self._arguments() for q in argument)
        if len(set(qubits)) != len(qubits):
            self._fail(token, "repeated qubit")
        self._count_operations(token, len(qubits))
        if qubits:
            self._gates.append(Gate(GateType.BARRIER, qubits))

    def _application(self, name: _Token) -> None:
        """Parses a gate application, repeating it over registers."""
        parameters = [_Expression(p, {}).evaluate() for p in self._parameters()]
        arguments = self._arguments()
        sizes = {len(a) for a in arguments if len(a) != 1}
        if len(sizes) > 1:
            self._fail(name, "registers in one operation must have the same size")
        for i in range(sizes.pop() if sizes else 1):
            qubits = [a[0] if len(a) == 1 else a[i] for a in arguments]
            if len(set(qubits)) != len(qubits):
                self._fail(name, "repeated qubit")
            if (len(parameters), len(qubits)) != self._signature(name):
                self._fail(name, f"wrong arguments for {name.text!r}")
            definition = self._definitions.get(name.text)
            self._apply(name, definition, parameters, qubits)

    def _parameters(self) -> list[list[_Token]]:
        """Parses an optional parenthesized list into unevaluated expressions."""
        if not self._accept("(") or self._accept(")"):
            return []
        parameters: list[list[_Token]] = [[]]
        depth = 0
        while True:
            token = self._next()
            if token.kind == "end" or token.text in {";", "{", "}"}:
                self._fail(token, "unclosed parameter list")
            if depth == 0 and token.text in {",", ")"}:
                if not parameters[-1]:
                    self._fail(token, "missing parameter")
                if token.text == ")":
                    return parameters
                parameters.append([])
                continue
            depth += (token.text == "(") - (token.text == ")")
            parameters[-1].append(token)

    # Gate definitions

    def _definition(self) -> None:
        """Parses a gate definition."""
        name = self._name()
        parameters: list[str] = []
        if self._accept("(") and not self._accept(")"):
            parameters = [t.text for t in self._names()]
            self._expect(")")
        qubits = [t.text for t in self._names()]
        self._expect("{")
        body: list[_Call] = []
        while not self._accept("}"):
            operation = self._name()
            definition = self._definitions.get(operation.text)
            call = _Call(operation, definition, self._parameters(), self._names())
            self._expect(";")
            if operation.text == "barrier":
                expected = (0, len(call.qubits))
            else:
                expected = self._signature(operation)
            if (len(call.parameters), len(call.qubits)) != expected:
                self._fail(operation, f"wrong arguments for {operation.text!r}")
            used = [q.text for q in call.qubits]
            if len(set(used)) != len(used) or not set(used) <= set(qubits):
                self._fail(operation, "unknown or repeated qubit")
            body.append(call)
        if len(set(qubits)) != len(qubits) or len(set(parameters)) != len(parameters):
            self._fail(name, "repeated name in gate definition")
        if name.text in self._definitions:
            self._fail(name, f"gate {name.text!r} is already defined")
        self._definitions[name.text] = _Definition(parameters, qubits, body)

    def _signature(self, name: _Token) -> tuple[int, int]:
        """The number of parameters and qubits a gate takes."""
        definition = self._definitions.get(name.text)
        if definition is not None:
            return len(definition.parameters), len(definition.qubits)
        text = _ALIASES.get(name.text, name.text)
        if text in _DIRECT:
            gate_type, controls = _DIRECT[text]
            spec = SPECS[gate_type]
            return int(spec.parametric), controls + (spec.num_targets or 1)
        if text in _COMPOSITE:
            return _COMPOSITE[text]
        self._fail(name, f"unknown gate {name.text!r}")

    def _apply(
        self,
        name: _Token,
        definition: _Definition | None,
        parameters: list[float],
        qubits: list[int],
        depth: int = 0,
    ) -> None:
        """Appends the gates for one operation whose arguments were checked."""
        self._count_operations(name)
        if definition is None:
            self._apply_builtin(
                _ALIASES.get(name.text, name.text), parameters, tuple(qubits)
            )
            return
        if depth >= _MAX_EXPANSION_DEPTH:
            self._fail(name, "gate definitions are nested too deeply")
        variables = dict(zip(definition.parameters, parameters, strict=True))
        wires = dict(zip(definition.qubits, qubits, strict=True))
        for call in definition.body:
            called_qubits = [wires[q.text] for q in call.qubits]
            if call.name.text == "barrier":
                self._gates.append(Gate(GateType.BARRIER, tuple(called_qubits)))
                continue
            values = [_Expression(p, variables).evaluate() for p in call.parameters]
            self._apply(call.name, call.definition, values, called_qubits, depth + 1)

    def _apply_builtin(
        self, name: str, parameters: list[float], qubits: tuple[int, ...]
    ) -> None:
        """Adds the gates for a built-in operation."""
        if name in _COMPOSITE:
            self._gates.extend(_composite(name, parameters, list(qubits)))
            return
        gate_type, controls = _DIRECT[name]
        angle = parameters[0] if parameters else None
        self._gates.append(
            shared_gate(gate_type, qubits[controls:], qubits[:controls], angle)
        )


def from_qasm(source: str) -> Circuit:
    """Parses an OpenQASM 2.0 program.

    Registers are flattened into one qubit range and one classical bit range, in
    the order they are declared.

    Args:
        source: The program text.

    Returns:
        The circuit, equivalent up to global phase.

    Raises:
        QasmError: If the program is invalid or uses an unsupported feature.
    """
    try:
        return _Parser.parse_repetitive(source)
    except QasmError:
        # This raises the error again, with the right line number.
        return _Parser(source).parse()


class _ClassicalNames:
    """Divides the classical bits into registers and names them.

    OpenQASM 2.0 can only compare whole registers, so every condition needs one.
    """

    def __init__(self, circuit: Circuit) -> None:
        """Finds the registers.

        Raises:
            QasmError: If two conditions use bits that overlap but are not equal.
        """
        compared = {gate.condition.clbits for gate in circuit if gate.condition}
        registers: list[range] = []
        end = 0
        for register in sorted(compared, key=lambda bits: (bits.start, bits.stop)):
            if register.start < end:
                raise QasmError("conditions on overlapping bits cannot be exported")
            if register.start > end:
                registers.append(range(end, register.start))
            registers.append(register)
            end = register.stop
        if end < circuit.num_clbits:
            registers.append(range(end, circuit.num_clbits))
        single = len(registers) == 1
        self.registers = {
            register: "c" if single else f"c{i}" for i, register in enumerate(registers)
        }
        self.bits = [
            f"{name}[{i}]" for r, name in self.registers.items() for i in range(len(r))
        ]


def _export_gate(gate: Gate, names: _ClassicalNames) -> str:
    """Writes one gate as an OpenQASM statement."""
    if gate.condition is not None:
        register = names.registers[gate.condition.clbits]
        operation = _export_gate(gate.operation, names)
        return f"if({register}=={gate.condition.value}) {operation}"
    qubits = ", ".join(f"q[{q}]" for q in (*gate.controls, *gate.target_qubits))
    if gate.clbit is not None:
        return f"measure {qubits} -> {names.bits[gate.clbit]};"
    if not gate.is_unitary:
        return f"{gate.gate_type.value.lower()} {qubits};"
    name = _EXPORT_NAMES.get((gate.gate_type, len(gate.controls)))
    angle = gate.angle
    if name is None and gate.spec.phase and len(gate.controls) == 1:
        name, angle = "cu1", gate.effective_angle  # Controlled S and T.
    if name is None:
        raise QasmError(f"{gate} has no OpenQASM 2.0 equivalent; decompose it first")
    return f"{name}({angle!r}) {qubits};" if angle is not None else f"{name} {qubits};"


def to_qasm(circuit: Circuit) -> str:
    """Writes a circuit as an OpenQASM 2.0 program.

    Args:
        circuit: The circuit to export.

    Raises:
        QasmError: If a gate cannot be written with qelib1 gates, or if conditions
            use overlapping parts of the classical bits.
    """
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";']
    if circuit.num_qubits:
        lines.append(f"qreg q[{circuit.num_qubits}];")
    names = _ClassicalNames(circuit)
    lines.extend(f"creg {name}[{len(r)}];" for r, name in names.registers.items())
    lines.extend(_export_gate(gate, names) for gate in circuit)
    return "\n".join(lines) + "\n"
