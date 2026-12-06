import numpy as np

def autoencoder(x: list, W_enc: list, b_enc: list, W_dec: list, b_dec: list) -> dict:
    """
    Returns a dictionary of lists: encoded, decoded.
    """
    x = np.array(x)
    W_enc = np.array(W_enc)
    b_enc = np.array(b_enc)

    z = np.dot(W_enc, x) + b_enc
    z = np.maximum(0, z) # RELU

    W_dec = np.array(W_dec)
    b_dec = np.array(b_dec)
    
    z_hat = np.dot(W_dec, z) + b_dec
    x_hat = 1.0 / (1.0 + np.exp(-1*z_hat))

    encoded = list(z) # [v for v in z]
    decoded = list(x_hat) #[v for v in x_hat]
    return {"encoded": encoded, "decoded": decoded}
