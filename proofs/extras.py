import sympy as sp

# Find sub expressions containing sp.Indexed and replace it with the expression while substituting with any altered indices
def replace_indexed_with_expr(expr: sp.Expr, old: sp.Indexed, new: sp.Expr) -> sp.Expr:
    def assert_indices_correct(indices: list[sp.Expr]) -> None:
        expected_indices = old.indices
        total_dims = len(expected_indices)
        assert len(indices) == total_dims, f"Expected indices in form [i,j,k] but got {indices} with {len(indices)} total indices"
        for dim, (expected_index, given_index) in enumerate(zip(expected_indices, indices)):
            symbols = given_index.free_symbols
            assert len(symbols) == 1, f"Expected index {given_index} in dimension {dim} to have a single free symbol"
            symbol = list(symbols)[0]
            assert expected_index == symbol, f"Expected index {given_index} in dimension {dim} to be the same as expected index {expected_index}"

    def query(sub_expr: sp.Expr) -> bool:
        if not isinstance(sub_expr, sp.Indexed): return False
        if sub_expr.base != old.base: return False
        return True

    def value(sub_expr: sp.Indexed) -> sp.Expr:
        assert_indices_correct(sub_expr.indices)
        subs = { old_index: new_index for (old_index, new_index) in zip(old.indices, sub_expr.indices) }
        return new.subs(subs)
    return expr.replace(query, value)

def expand_and_cancel(expr: sp.Expr) -> sp.Expr:
    expr = sp.expand(expr)
    terms = sp.Add.make_args(expr)
    expr = sp.Add(*[sp.cancel(term) for term in terms])
    return expr

# useful for simplifying LHS = 0 without needing to do sp.Eq(LHS, 0)
def remove_common_denominator(expr: sp.Expr) -> sp.Expr:
    expr = sp.together(expr)
    expr = sp.cancel(expr)
    numerator, denominator = sp.fraction(expr)
    return sp.expand(numerator)
