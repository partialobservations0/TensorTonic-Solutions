import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    if not seqs: return np.zeros((0,0), dtype=int)
    # Your code here
    if max_len is None:
        max_len = max([len(l) for l in seqs])

    for i,l in enumerate(seqs):
        if len(l) > max_len:
            seqs[i] = l[:max_len]
        elif len(l) < max_len:
            l = l + [pad_value] * (max_len - len(l))
            seqs[i] = l
    return np.array(seqs)