#function for linear data generation
import numpy as np
def generate_linear_data(n=100):
    x = np.random.random((n, 2))
    y=(x[:,0]+x[:,1]>0).astype(int)
    return x,y


def generate_xor_data(n=200):
    x = np.random.random((n, 2))
    y=((x[:,0]>0)^(x[:,1]>0)).astype(int)
    return x,y
