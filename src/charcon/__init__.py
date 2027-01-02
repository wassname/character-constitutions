import os

if os.environ.get("BEARTYPE"):  # `just smoke`: check charcon's type hints on every call
    from beartype.claw import beartype_this_package
    beartype_this_package()
