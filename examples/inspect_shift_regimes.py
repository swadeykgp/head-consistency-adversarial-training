"""Print the built-in shift regimes and their parameters."""
from hcat_cd import ordinary_regime, activated_regime, extrapolated_regime, composite_regime

for title, regime in [
    ("ordinary", ordinary_regime()),
    ("activated", activated_regime()),
    ("extrapolated", extrapolated_regime()),
    ("composite", composite_regime()),
]:
    print(f"\n[{title}]")
    for name, specs in regime.items():
        print(name, "->", specs)
