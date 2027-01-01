from collections.abc import Callable
from typing import NamedTuple
import argparse
import sys

type TestFn = Callable[[], int]
class Test(NamedTuple):
    name: str
    hook: TestFn
TESTS: list[Test] = []

def register_test(name: str) -> Callable[[TestFn], TestFn]:
    def decorator(func: TestFn) -> TestFn:
        test = Test(name, func)
        TESTS.append(test)
        return func
    return decorator

@register_test("fdtd")
def test_fdtd() -> int:
    from .test_fdtd import test
    return test()

@register_test("cpml")
def test_cpml() -> int:
    from .test_cpml import test
    return test()

@register_test("electrostatic")
def test_electrostatic() -> int:
    from .test_electrostatic import test
    return test()

@register_test("dielectric_loss")
def test_dielectric_loss() -> int:
    from .test_dielectric_loss import test
    return test()

@register_test("copper_loss")
def test_copper_loss() -> int:
    from .test_copper_loss import test
    return test()

@register_test("equations")
def test_equations() -> int:
    from .test_equation_refs import test
    return test()

@register_test("pitfalls")
def test_pitfalls() -> int:
    from .test_pitfall_refs import test
    return test()

@register_test("designs")
def test_designs() -> int:
    from .test_design_refs import test
    return test()

@register_test("validation")
def test_validation() -> int:
    from .test_validation_refs import test
    return test()

@register_test("doc_paths")
def test_doc_paths() -> int:
    from .test_doc_paths import test
    return test()

@register_test("doc_links")
def test_doc_links() -> int:
    from .test_doc_links import test
    return test()

def main() -> int:
    DEFAULT_TESTS = [test.name for test in TESTS]
    parser = argparse.ArgumentParser(
        description="Run all proof tests",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-n", "--name", nargs="+", default=DEFAULT_TESTS, choices=DEFAULT_TESTS)
    args = parser.parse_args()

    def print_header(name: str) -> None:
        header = f"=== RUNNING TEST: {name} ==="
        print("="*len(header))
        print(header)
        print("="*len(header))

    total_errors = 0
    tests = set(args.name)
    for (name, hook) in TESTS:
        if not name in tests:
            continue
        print_header(name)
        total_errors += hook()
        print("\n")

    return 0 if total_errors == 0 else 1

if __name__ == "__main__":
    sys.exit(main())