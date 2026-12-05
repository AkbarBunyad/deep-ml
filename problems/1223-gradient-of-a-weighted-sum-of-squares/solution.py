import torch
import numpy as np

def grad_wss(w_list, x_list):
    """Build w (requires_grad) and x from lists, compute
    loss = 0.5 * sum((w * x)**2), backward, return w.grad
    as a list of floats rounded to 4 decimals.
    """
    w_list = torch.tensor(w_list, requires_grad=True)
    x_list = torch.tensor(x_list, requires_grad=False)

    L = 0.5 * (w_list * x_list) ** 2
    L.sum().backward()

    return np.round(w_list.grad.numpy(), 4).tolist()