# Optimization for Engineers - Dr.Johannes Hild
# Wolfe-Powell line search

# Purpose: Find t to satisfy f(x+t*d)<=f(x) + t*sigma*gradf(x).T@d
# and gradf(x+t*d).T@d >= rho*gradf(x).T@d

# Input Definition:
# f: objective class with methods .objective() and .gradient()
# x: column vector in R ** n(domain point)
# d: column vector in R ** n(search direction)
# sigma: value in (0, 1 / 2), marks quality of decrease. Default value: 1.0e-3
# rho: value in (sigma, 1), marks quality of steepness. Default value: 1.0e-2
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# t: t is set, such that t satisfies both Wolfe - Powell conditions

# Required files:
# < none >

# Test cases:
# p = np.array([[0], [1]])
# myObjective = simpleValleyObjective(p)
# x = np.array([[-1.01], [1]])
# d = np.array([[1], [1]])
# sigma = 1.0e-3
# rho = 1.0e-2
# t = WolfePowellSearch(myObjective, x, d, sigma, rho, 1)
# should return t=1

# p = np.array([[0], [1]])
# myObjective = simpleValleyObjective(p)
# x = np.array([[-1.2], [1]])
# d = np.array([[0.1], [1]])
# sigma = 1.0e-3
# rho = 1.0e-2
# t = WolfePowellSearch(myObjective, x, d, sigma, rho, 1)
# should return t=16

# p = np.array([[0], [1]])
# myObjective = simpleValleyObjective(p)
# x = np.array([[-0.2], [1]])
# d = np.array([[1], [1]])
# sigma = 1.0e-3
# rho = 1.0e-2
# t = WolfePowellSearch(myObjective, x, d, sigma, rho, 1)
# should return t=0.25

import numpy as np


def matrnr():
    # set your matriculation number here
    matrnr = 23379405
    return matrnr


def WolfePowellSearch(f, x: np.array, d: np.array, sigma=1.0e-3, rho=1.0e-2, verbose=0):
    fx = f.objective(x) # store objective
    gradx = f.gradient(x) # store gradient
    descent = gradx.T @ d # store descent value

    if descent >= 0: # if not a descent direction
        raise TypeError('descent direction check failed!')

    if sigma <= 0 or sigma >= 0.5: # if sigma is out of range
        raise TypeError('range of sigma is wrong!')

    if rho <= sigma or rho >= 1: # if rho does not fit to sigma
        raise TypeError('range of rho is wrong!')

    if verbose: # print information
        print('Start WolfePowellSearch...') # print start

    t = 1 # initial step size guess

    def W1(t):#define first wolfpowell first condition WP1
     return f.objective(x+t*d)<=(fx+t*sigma*descent)#first wolpowell condition
    def W2(t):# define second wolfpowell second condition WP2
     return f.gradient(x+t*d).T@d>=rho*descent#second wolfpowell condition
    if W1(t)==False:#check for first wolfpowell first condition,if fails do backtracking
        t=t/2 #t reduced to t/2 if condition fails
        while W1(t)==False:#t reduced to t/2 if condition fails
            t=t/2#t reduced to t/2
        tmin=t#choose t minus to be t 
        tplus=2*t#choose t plus to be 2t
        
    elif W2(t)==True:#if WP1 and WP2 satisfied choose t
        return t
    else:#else do front tracking
        t=2*t# choose t to be 2t
        while W1(t)==True:#if w1 true choose t as follows
            t=2*t#t set to 2t
        tmin=t/2# tminus to be t/2 
        tplus=t#tplus to be t
        

    t=tmin#choose t to be tminus
    while W2(t)==False:#if WP2 fails do refining
        t=(tmin+tplus)/2#t=(tminus + tplus)/2
        if W1(t)==True:#if WP1  true tminus is t
            tmin=t#tminus is t
        else:#else tplus is t
            tplus=t# tplus=t

    t=tmin
    

    if verbose: # print information
        xt = x + t * d # store solution point
        fxt = f.objective(xt) # get its objective
        gradxt = f.gradient(xt) # get its gradient
        print('WolfePowellSearch terminated with t=', t) # print terminatin and step size
        print('Wolfe-Powell: ', fxt, '<=', fx+t*sigma*descent, ' and ', gradxt.T @ d, '>=', rho*descent) # print Wolfe-Powell checks

    return t
