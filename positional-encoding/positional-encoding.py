import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    # positional encodings are added on top of embedding dims or scores
    # so for each token we want a vector the size of embeddin here d_model

    # here we want for i if even use sin(pos/base^{2i / d})

    def get_entry(pos, i, base, d_model):
        if i % 2 == 0:
            return np.sin( (pos)  /  (base ** (2 * (i //2) / d_model) ) )
        else:
            return np.cos( (pos)  /  (base ** (2 * (i //2) / d_model) ) )
    
    sol = np.zeros((seq_len, d_model), dtype=np.float32)
    for pos in range(seq_len):
        for i in range(d_model):
            sol[pos,i] = get_entry(pos, i, base, d_model)
    return sol

    #odd = base ** (np.arange(1, d_model, 2) / d_model)
    #even = base ** (np.arange(2, d_model, 2) / d_model)

    #denom = np.sort(np.concatenate([odd, even]))

    #pos = np.arange(0,seq_len)

    