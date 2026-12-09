"""The whitelisted arithmetic evaluator behind BC_MathExpression.

The expression is parsed with `ast` and only a fixed set of node types and functions is
walked; anything else is a ValueError. The caller resolves what the language cannot know on
its own: size_of(value, name, attr) gives name.width / name.height of an input, and
widget_value(owner, attr) gives Owner.attr, another node's widget.

An integer power, left shift or round that would build a number past MAX_INT_BITS is refused
before it runs: it is one C-level call that ComfyUI's Cancel cannot stop (9**9**9 runs for
minutes). iif evaluates only the branch its condition picks, and / or stop at the value that
decides. The result is a finite number a FLOAT can hold; anything else, a division by zero and
an overflow included, is a ValueError naming the expression.
"""

import ast
import math
import operator
import random

# the largest integer an operation may build; a FLOAT holds about 1024 bits
MAX_INT_BITS = 4096


def _check_bits(bits, what):
    if bits > MAX_INT_BITS:
        raise OverflowError(f"{what} gives an integer of about {bits:.0f} bits; the limit is {MAX_INT_BITS}")


def _power(base, exponent):
    if isinstance(base, int) and isinstance(exponent, int) and exponent > 0 and abs(base) > 1:
        _check_bits(exponent * math.log2(abs(base)), "a power")
    return operator.pow(base, exponent)


def _lshift(value, count):
    if isinstance(value, int) and isinstance(count, int) and count > 0 and value != 0:
        _check_bits(value.bit_length() + count, "a left shift")
    return operator.lshift(value, count)


def _round(value, ndigits=None):
    # an int rounded to -n digits is computed through 10 ** n
    if isinstance(value, int) and isinstance(ndigits, int) and ndigits < 0:
        _check_bits(-ndigits * math.log2(10), "round()")
    return round(value, ndigits)


BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _power,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: _lshift,
    ast.RShift: operator.rshift,
}

UNARY_OPS = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Invert: operator.invert,
    ast.Not: lambda a: 0 if a else 1,
}

COMPARE_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
}

# name -> (min args, max args or None, callable; None: iif, whose branches are evaluated lazily)
FUNCTIONS = {
    "min": (1, None, min),
    "max": (1, None, max),
    "abs": (1, 1, abs),
    "round": (1, 2, _round),
    "int": (1, 1, int),
    "float": (1, 1, float),
    "pow": (2, 2, _power),
    "sqrt": (1, 1, math.sqrt),
    "floor": (1, 1, math.floor),
    "ceil": (1, 1, math.ceil),
    "randomint": (2, 2, lambda a, b: random.randint(int(a), int(b))),
    "randomchoice": (1, None, lambda *args: random.choice(args)),
    "iif": (3, 3, None),
}

# Functions whose result changes between runs with the same arguments.
VOLATILE_FUNCTIONS = ("randomint", "randomchoice")

INPUT_NAMES = ("a", "b", "c")


def _number(value, what):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    raise ValueError(f"{what} is not a number")


class Evaluator:
    def __init__(self, inputs, size_of, widget_value):
        self.inputs = inputs
        self.size_of = size_of
        self.widget_value = widget_value

    def visit(self, node):
        if isinstance(node, ast.Expression):
            return self.visit(node.body)
        if isinstance(node, ast.Constant):
            return _number(node.value, f"constant {node.value!r}")
        if isinstance(node, ast.BinOp):
            op = BIN_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"operator not allowed: {type(node.op).__name__}")
            return op(self.visit(node.left), self.visit(node.right))
        if isinstance(node, ast.UnaryOp):
            op = UNARY_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"operator not allowed: {type(node.op).__name__}")
            return op(self.visit(node.operand))
        if isinstance(node, ast.BoolOp):  # stops at the value that decides, as Python's and / or
            decides = not isinstance(node.op, ast.And)  # and: the first false value; or: the first true one
            for value in node.values:
                if bool(self.visit(value)) == decides:
                    return 1 if decides else 0
            return 0 if decides else 1
        if isinstance(node, ast.Compare):
            left = self.visit(node.left)
            for op, comparator in zip(node.ops, node.comparators):
                fn = COMPARE_OPS.get(type(op))
                if fn is None:
                    raise ValueError(f"comparison not allowed: {type(op).__name__}")
                right = self.visit(comparator)
                if not fn(left, right):
                    return 0
                left = right
            return 1
        if isinstance(node, ast.Name):
            if node.id not in INPUT_NAMES:
                raise ValueError(f"unknown name: {node.id}")
            value = self.inputs.get(node.id)
            if value is None:
                raise ValueError(f"input {node.id} is not connected")
            if isinstance(value, (int, float)):
                return _number(value, node.id)
            raise ValueError(f"{node.id} is an IMAGE/LATENT; use {node.id}.width or {node.id}.height")
        if isinstance(node, ast.Attribute):
            if not isinstance(node.value, ast.Name):
                raise ValueError("only name.attribute is allowed")
            owner = node.value.id
            if owner in INPUT_NAMES:
                if node.attr not in ("width", "height"):
                    raise ValueError(f"{owner}.{node.attr}: only width and height are available")
                value = self.inputs.get(owner)
                if value is None:
                    raise ValueError(f"input {owner} is not connected")
                return self.size_of(value, owner, node.attr)
            return _number(self.widget_value(owner, node.attr), f"{owner}.{node.attr}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                name = getattr(node.func, "id", type(node.func).__name__)
                raise ValueError(f"function not allowed: {name}")
            if node.keywords:
                raise ValueError("keyword arguments are not allowed")
            lo, hi, fn = FUNCTIONS[node.func.id]
            n = len(node.args)
            if n < lo or (hi is not None and n > hi):
                expected = f"{lo}" if hi == lo else (f"{lo} or more" if hi is None else f"{lo} to {hi}")
                raise ValueError(f"{node.func.id}() takes {expected} argument(s), got {n}")
            if fn is None:  # iif: the condition, then only the branch it picks
                return self.visit(node.args[1] if self.visit(node.args[0]) else node.args[2])
            return fn(*[self.visit(arg) for arg in node.args])
        raise ValueError(f"not allowed in an expression: {type(node).__name__}")


def _parse(expression):
    """The expression's AST, or None when it is blank."""
    text = (expression or "").replace("\r", "").replace("\n", " ").strip()
    if not text:
        return None
    try:
        return ast.parse(text, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"cannot parse expression: {e.msg}") from None


def is_volatile(expression):
    """True when the result can differ between runs with the same inputs: a
    random function, or another node's widget (Title.widget), which is not
    part of the Math Expression node's cache signature. A blank or unparsable
    expression is not volatile; evaluate() raises the parse error."""
    try:
        tree = _parse(expression)
    except ValueError:
        return False
    for node in ast.walk(tree) if tree is not None else ():
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in VOLATILE_FUNCTIONS:
            return True
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id not in INPUT_NAMES:
            return True
    return False


def evaluate(expression, inputs, size_of, widget_value):
    """The expression's value: an int, or a finite float; an int a FLOAT cannot hold, a result that is
    not finite, a division by zero or an overflow is a ValueError naming the expression."""
    tree = _parse(expression)
    if tree is None:
        return 0
    text = expression.strip()
    try:
        result = Evaluator(inputs or {}, size_of, widget_value).visit(tree)
        if isinstance(result, bool):
            result = int(result)
        if not isinstance(result, (int, float)):
            raise ValueError("expression did not produce a number")
        if not math.isfinite(float(result)):
            raise ValueError(f"Math Expression {text!r} gives {result}, not a finite number")
    except ArithmeticError as e:  # ZeroDivisionError, OverflowError (_check_bits' too)
        raise ValueError(f"Math Expression {text!r}: {e}") from None
    return result
