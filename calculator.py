"""
Scientific Calculator — FastAPI Backend
========================================
Run with:

    pip install fastapi uvicorn
    uvicorn main:app --reload --port 8000

Endpoints:
    POST /calculate     — evaluate an expression or named operation
    GET  /history       — get session calculation history
    DELETE /history     — clear history
    POST /memory        — memory operations (store/recall/clear/subtract)
    GET  /constants     — list all built-in constants
    GET  /health        — health check
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Any
import math, statistics, re
from functools import reduce
from collections import deque

app = FastAPI(title="Scientific Calculator API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory session state ──────────────────────────────────────────────────
_history: deque = deque(maxlen=100)
_memory: float = 0.0

# ── Pydantic Models ──────────────────────────────────────────────────────────
class CalcRequest(BaseModel):
    expression: Optional[str] = None
    operation: Optional[str] = None
    args: Optional[List[Any]] = []
    angle_mode: Optional[str] = "deg"   # "deg" or "rad"

class MemoryRequest(BaseModel):
    action: str   # store | subtract | recall | clear
    value: Optional[float] = 0.0

class CalcResponse(BaseModel):
    result: Any
    expression: str
    status: str = "ok"

# ── Math helpers ─────────────────────────────────────────────────────────────
M = math

def to_rad(x, mode): return M.radians(x) if mode == "deg" else x
def to_deg(x, mode): return M.degrees(x) if mode == "rad" else x

def _gcd(*nums): return reduce(M.gcd, (int(n) for n in nums))
def _lcm(*nums):
    def lcm2(a, b): return abs(a * b) // M.gcd(a, b)
    return reduce(lcm2, (int(n) for n in nums))

def _factorial(n):
    n = int(n)
    if n < 0: raise ValueError("Factorial undefined for negative numbers")
    return M.factorial(n)

def _fibonacci(n):
    n = int(n)
    if n < 0: raise ValueError("n must be non-negative")
    a, b, seq = 0, 1, []
    for _ in range(n): seq.append(a); a, b = b, a + b
    return seq

def _is_prime(n):
    n = int(n)
    if n < 2: return False
    if n < 4: return True
    if n % 2 == 0 or n % 3 == 0: return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0: return False
        i += 6
    return True

def _prime_factors(n):
    n, factors = int(n), []
    d = 2
    while d * d <= n:
        while n % d == 0: factors.append(d); n //= d
        d += 1
    if n > 1: factors.append(n)
    return factors

def _ncr(n, r): return M.comb(int(n), int(r))
def _npr(n, r): return M.perm(int(n), int(r))

# ── Expression evaluator ─────────────────────────────────────────────────────
def evaluate_expression(expr: str, angle_mode: str = "deg") -> Any:
    e = re.sub(r'(\d+\.?\d*)d\b', lambda m: str(M.radians(float(m.group(1)))), expr)

    sin_fn  = (lambda x: M.sin(M.radians(x))) if angle_mode == "deg" else M.sin
    cos_fn  = (lambda x: M.cos(M.radians(x))) if angle_mode == "deg" else M.cos
    tan_fn  = (lambda x: M.tan(M.radians(x))) if angle_mode == "deg" else M.tan
    asin_fn = (lambda x: M.degrees(M.asin(x))) if angle_mode == "deg" else M.asin
    acos_fn = (lambda x: M.degrees(M.acos(x))) if angle_mode == "deg" else M.acos
    atan_fn = (lambda x: M.degrees(M.atan(x))) if angle_mode == "deg" else M.atan

    safe_ns = {
        "__builtins__": {},
        "math": M,
        "pi": M.pi, "e": M.e, "tau": M.tau,
        "phi": (1 + M.sqrt(5)) / 2, "inf": M.inf,
        "sqrt": M.sqrt, "cbrt": lambda x: M.copysign(abs(x)**(1/3), x),
        "sin": sin_fn, "cos": cos_fn, "tan": tan_fn,
        "asin": asin_fn, "acos": acos_fn, "atan": atan_fn,
        "sinh": M.sinh, "cosh": M.cosh, "tanh": M.tanh,
        "log": M.log10, "log10": M.log10, "log2": M.log2, "ln": M.log,
        "exp": M.exp, "abs": abs, "ceil": M.ceil, "floor": M.floor,
        "fact": _factorial, "pow": M.pow,
    }
    e = e.replace("^", "**")
    try:
        result = eval(e, safe_ns)
        return round(result, 12) if isinstance(result, float) else result
    except Exception as ex:
        raise ValueError(f"Invalid expression: {ex}")

# ── Named operations dispatcher ──────────────────────────────────────────────
def dispatch(operation: str, args: list, angle_mode: str) -> tuple:
    """Returns (result, expression_string)"""
    a = args
    op = operation.lower()

    ops = {
        # arithmetic
        "add":        lambda: (a[0]+a[1],          f"{a[0]} + {a[1]}"),
        "subtract":   lambda: (a[0]-a[1],          f"{a[0]} - {a[1]}"),
        "multiply":   lambda: (a[0]*a[1],          f"{a[0]} × {a[1]}"),
        "divide":     lambda: (a[0]/a[1],          f"{a[0]} ÷ {a[1]}") if a[1] != 0 else (_ for _ in ()).throw(ValueError("Division by zero")),
        "power":      lambda: (a[0]**a[1],         f"{a[0]} ^ {a[1]}"),
        "modulo":     lambda: (a[0]%a[1],          f"{a[0]} % {a[1]}"),
        "floordiv":   lambda: (int(a[0]//a[1]),    f"{a[0]} // {a[1]}"),
        # roots/exp
        "sqrt":       lambda: (M.sqrt(a[0]),        f"√{a[0]}"),
        "cbrt":       lambda: (M.copysign(abs(a[0])**(1/3), a[0]), f"∛{a[0]}"),
        "exp":        lambda: (M.exp(a[0]),         f"e^{a[0]}"),
        "nth_root":   lambda: (a[0]**(1/a[1]),      f"{a[1]}th_root({a[0]})"),
        # logs
        "log10":      lambda: (M.log10(a[0]),       f"log₁₀({a[0]})"),
        "ln":         lambda: (M.log(a[0]),         f"ln({a[0]})"),
        "log2":       lambda: (M.log2(a[0]),        f"log₂({a[0]})"),
        "logn":       lambda: (M.log(a[0], a[1]),   f"log_{a[1]}({a[0]})"),
        # trig
        "sin":        lambda: (M.sin(to_rad(a[0], angle_mode)),  f"sin({a[0]}{angle_mode})"),
        "cos":        lambda: (M.cos(to_rad(a[0], angle_mode)),  f"cos({a[0]}{angle_mode})"),
        "tan":        lambda: (M.tan(to_rad(a[0], angle_mode)),  f"tan({a[0]}{angle_mode})"),
        "asin":       lambda: (to_deg(M.asin(a[0]), angle_mode), f"asin({a[0]})"),
        "acos":       lambda: (to_deg(M.acos(a[0]), angle_mode), f"acos({a[0]})"),
        "atan":       lambda: (to_deg(M.atan(a[0]), angle_mode), f"atan({a[0]})"),
        # hyperbolic
        "sinh":       lambda: (M.sinh(a[0]),        f"sinh({a[0]})"),
        "cosh":       lambda: (M.cosh(a[0]),        f"cosh({a[0]})"),
        "tanh":       lambda: (M.tanh(a[0]),        f"tanh({a[0]})"),
        # rounding
        "abs":        lambda: (abs(a[0]),           f"|{a[0]}|"),
        "ceil":       lambda: (M.ceil(a[0]),        f"⌈{a[0]}⌉"),
        "floor":      lambda: (M.floor(a[0]),       f"⌊{a[0]}⌋"),
        "round":      lambda: (round(a[0], int(a[1]) if len(a)>1 else 2), f"round({a[0]})"),
        # number theory
        "factorial":  lambda: (_factorial(a[0]),    f"{int(a[0])}!"),
        "gcd":        lambda: (_gcd(*a),            f"gcd{tuple(a)}"),
        "lcm":        lambda: (_lcm(*a),            f"lcm{tuple(a)}"),
        "fibonacci":  lambda: (_fibonacci(a[0]),    f"fib({int(a[0])})"),
        "is_prime":   lambda: (_is_prime(a[0]),     f"isPrime({int(a[0])})"),
        "prime_factors": lambda: (_prime_factors(a[0]), f"primeFactors({int(a[0])})"),
        # combinatorics
        "ncr":        lambda: (_ncr(a[0], a[1]),    f"C({int(a[0])},{int(a[1])})"),
        "npr":        lambda: (_npr(a[0], a[1]),    f"P({int(a[0])},{int(a[1])})"),
        # statistics
        "mean":       lambda: (statistics.mean(a),       f"mean({a})"),
        "median":     lambda: (statistics.median(a),     f"median({a})"),
        "mode":       lambda: (statistics.mode(a),       f"mode({a})"),
        "stddev":     lambda: (statistics.stdev(a),      f"stddev({a})"),
        "variance":   lambda: (statistics.variance(a),   f"variance({a})"),
        "sum":        lambda: (sum(a),                   f"sum({a})"),
        # conversions
        "deg_to_rad": lambda: (M.radians(a[0]),     f"{a[0]}° → rad"),
        "rad_to_deg": lambda: (M.degrees(a[0]),     f"{a[0]} rad → °"),
        "c_to_f":     lambda: (a[0]*9/5+32,         f"{a[0]}°C → °F"),
        "f_to_c":     lambda: ((a[0]-32)*5/9,       f"{a[0]}°F → °C"),
        "c_to_k":     lambda: (a[0]+273.15,         f"{a[0]}°C → K"),
        "k_to_c":     lambda: (a[0]-273.15,         f"{a[0]}K → °C"),
    }

    if op not in ops:
        raise ValueError(f"Unknown operation '{operation}'")

    result, expr_str = ops[op]()
    if isinstance(result, float):
        result = round(result, 12)
    return result, expr_str

# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/")
def home():
    return {"message": "Scientific Calculator API Running"}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "Scientific Calculator API v2"
    }

@app.get("/constants")
def constants():
    return {
        "pi": math.pi,
        "e": math.e,
        "tau": math.tau,
        "phi": (1 + math.sqrt(5))/2,
        "inf": "Infinity"
    }

@app.post("/calculate", response_model=CalcResponse)
def calculate(req: CalcRequest):
    global _history
    try:
        if req.expression:
            result = evaluate_expression(req.expression, req.angle_mode)
            expr_str = req.expression
        elif req.operation:
            result, expr_str = dispatch(req.operation, req.args or [], req.angle_mode)
        else:
            raise HTTPException(status_code=400, detail="Provide 'expression' or 'operation'")

        entry = {"expression": expr_str, "result": result}
        _history.appendleft(entry)
        return CalcResponse(result=result, expression=expr_str)

    except (ValueError, ZeroDivisionError, OverflowError) as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Calculation error: {e}")

@app.get("/history")
def get_history():
    return {"history": list(_history), "count": len(_history)}

@app.delete("/history")
def clear_history():
    global _history
    _history.clear()
    return {"status": "cleared"}

@app.post("/memory")
def memory_op(req: MemoryRequest):
    global _memory
    if req.action == "store":    _memory += req.value
    elif req.action == "subtract": _memory -= req.value
    elif req.action == "clear":  _memory = 0.0
    elif req.action == "recall": pass
    else: raise HTTPException(status_code=400, detail="action must be store|subtract|recall|clear")
    return {"memory": _memory, "action": req.action}
