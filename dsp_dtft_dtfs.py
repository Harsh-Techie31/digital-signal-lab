"""
Digital Signal Processing (DSP) - DTFT and DTFS implementations
This file contains code for:
1. DTFT (Discrete Time Fourier Transform)
2. DTFS (Discrete Time Fourier Series)

Keywords: digital signal processing, dtft, dtfs
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# DTFT Implementation
# ---------------------------------------------------------
def dtft(x, n, w=None):
    """
    Compute the Discrete Time Fourier Transform (DTFT) of a signal.
    
    Parameters:
        x : list or numpy array
            Input discrete signal values.
        n : list or numpy array
            Corresponding time indices of signal.
        w : list or numpy array (optional)
            Frequency range (in radians). Default: -pi to pi.
            
    Returns:
        Xw : numpy array
            DTFT values for each frequency in w.
        w : numpy array
            Frequency axis.
    """
    if w is None:
        w = np.linspace(-np.pi, np.pi, 512)  # Default frequency range
    
    Xw = []
    for omega in w:
        val = np.sum(x * np.exp(-1j * omega * n))
        Xw.append(val)
    return np.array(Xw), w


# ---------------------------------------------------------
# DTFS Implementation
# ---------------------------------------------------------
def dtfs(x, N):
    """
    Compute the Discrete Time Fourier Series (DTFS) coefficients.
    
    Parameters:
        x : list or numpy array
            Input periodic sequence (one period).
        N : int
            Fundamental period of the signal.
            
    Returns:
        Xk : numpy array
            DTFS coefficients of the signal.
    """
    n = np.arange(N)
    Xk = []
    for k in range(N):
        coef = np.sum(x * np.exp(-1j * 2 * np.pi * k * n / N)) / N
        Xk.append(coef)
    return np.array(Xk)


# ---------------------------------------------------------
# Example Usage (for testing/demo)
# ---------------------------------------------------------
if __name__ == "__main__":
    # Example signal: x[n] = {1,2,3,4}, defined on n = 0..3
    n = np.arange(4)
    x = np.array([1, 2, 3, 4])

    # DTFT
    Xw, w = dtft(x, n)
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(w, np.abs(Xw))
    plt.title("DTFT Magnitude")
    plt.xlabel("Frequency (rad)")
    plt.ylabel("|X(w)|")
    plt.subplot(1,2,2)
    plt.plot(w, np.angle(Xw))
    plt.title("DTFT Phase")
    plt.xlabel("Frequency (rad)")
    plt.ylabel("∠X(w)")
    plt.tight_layout()
    plt.show()

    # DTFS
    N = 4
    Xk = dtfs(x, N)
    k = np.arange(N)
    plt.stem(k, np.abs(Xk), use_line_collection=True)
    plt.title("DTFS Coefficients Magnitude")
    plt.xlabel("k")
    plt.ylabel("|X[k]|")
    plt.show()
