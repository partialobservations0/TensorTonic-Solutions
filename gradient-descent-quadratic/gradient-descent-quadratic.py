def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    # Write code here
    # grad: 2ax + b
    x = float(x0)
    for _ in range(steps):
        x = x - lr*(2*a*x + b)
    return x


    
    import numpy as np 
    sol = np.zeros(steps+1,dtype=np.float32)
    sol[0] = x0
    for i in range(1,steps+1):
        sol[i] = sol[i-1] - (lr * ((2 * a * sol[i-1]) + b))
    return float(sol[-1])
    