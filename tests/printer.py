from types import FunctionType

def print_wrapper(func: FunctionType):
    print(f"Running test {func.__name__}.")

    def test_run(self, *func_args, **func_kwargs):
        return func(self, *func_args, **func_kwargs)

    return test_run