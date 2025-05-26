import time
from functools import wraps

def track_time(func):
    @wraps(func)
    def wrapper(*args, **kwargs):

        start_time = time.time()
        result = func(*args, **kwargs) # Execute the function
        elapsed_time = time.time() - start_time # Calculate elapsed time

        print(f"{func.__name__} took {elapsed_time:.4f} seconds\n\n")
        return result
    return wrapper