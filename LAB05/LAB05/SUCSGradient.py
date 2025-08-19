# Optimization for Engineers - Dr.Johannes Hild
# scaled unit central simplex gradient

# Purpose: Approximates gradient of f on a scaled unit central simplex

# Input Definition:
# f: objective class with methods .objective()
# x: column vector in R ** n(domain point)
# h: simplex edge length
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# grad_f_h: simplex gradient
# stenFail: 0 by default, but 1 if stencil failure shows up

# Required files:
# < none >

# Test cases:
# myObjective = multidimensionalObjective()
# x = np.array([[1.02614],[0],[0],[0],[0],[0],[0],[0]], dtype=float)
# h = 1.0e-6
# myGradient = SUCSGradient(myObjective, x, h)
# should return
# myGradient close to [[0],[0],[0],[0],[0],[0],[0],[0]]


import numpy as np


def matrnr():
    # set your matriculation number here
    matrnr = 23379405
    return matrnr


def SUCSGradient(f, x: np.array, h: float, verbose=0):

    if verbose: # print information
        print('Start SUCSGradient...') # print start

    grad_f_h = x.copy() # initialize simplex gradient of f

   
    n = x.shape[0]  #n= number of dimensions
   
    for j in range(n):#for j in range of n
        ej = np.zeros_like(x)  # compute unit vector
        ej[j, 0] = 1#set jth component to 1

        deltafsh = f.objective(x + h * ej)  # compute δ(f : Sh)
        deltafrh = f.objective(x - h * ej)  # compute δ(f : Rh)

        grad_f_h[j, 0] = (deltafsh - deltafrh) / (2 * h)  #compute scaled unit central simplex gradient
   

    if verbose: # print information
        print('SUCSGradient terminated with gradient =', grad_f_h) # print termination

    return grad_f_h


def SUCSStencilFailure(f, x: np.array, h: float, verbose=0):

    if verbose: # print information
        print('Check for SUCSStencilFailure...') # print start of check

    stenFail = 1 # initialize stencil failure with true

    
    fx = f.objective(x)  #compute f(x*)
    n = x.shape[0]  #compute dimension

    for j in range(n):#for j in range of n
        ej = np.zeros_like(x)  #compute unit vector
        ej[j, 0] = 1#set jth component to 1

        fx1 = f.objective(x + h * ej)  #compute f(x + h*ej)
        fx2 = f.objective(x - h * ej)  #compute f(x - h*ej)

        if fx1 < fx or fx2 < fx:  # if f(x*) greater than fx1 or fx2 set no stencil failure
            stenFail = 0  # no stencil failure
            break  #termminate 

    
    if verbose: # print information
        print('SUCSStencilFailure check returns ', stenFail) # print termination

    return stenFail
