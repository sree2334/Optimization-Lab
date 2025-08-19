# Optimization for Engineers - Dr.Johannes Hild
# projected Wolfe-Powell line search

# Purpose: Find t to satisfy f(P(x+t*d))<f(x) + sigma*gradf(x).T@(P(x+t*d)-x) with P(x+t*d)-x being a descent direction
# and in addition but only if x+t*d is inside the feasible set gradf(x+t*d).T@d >= rho*gradf(x).T@d

# Input Definition:
# f: objective class with methods .objective() and .gradient()
# P: box projection class with method .project()
# x: column vector in R ** n(domain point)
# d: column vector in R ** n(search direction)
# sigma: value in (0, 1 / 2), marks quality of decrease. Default value: 1.0e-3
# rho: value in (sigma, 1), marks quality of steepness. Default value: 1.0e-2
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# t: t is set to the biggest 2**m, such that 2**m satisfies the projected sufficient decrease condition
# and in addition if x+t*d is inside the feasible set, the second Wolfe-Powell condition holds

# Required files:
# <none>

# Test cases:
# p = np.array([[0], [1]])
# myObjective = simpleValleyObjective(p)
# a = np.array([[-2], [1]])
# b = np.array([[2], [2]])
# eps = 1.0e-6
# myBox = projectionInBox(a, b, eps)
# x = np.array([[1], [1]])
# d = np.array([[-1.99], [0]])
# sigma = 0.5
# rho = 0.75
# t = projectedBacktrackingSearch(myObjective, myBox, x, d, sigma, rho, 1)
# should return t = 0.5

import numpy as np


def matrnr():
    # set your matriculation number here
    matrnr = 23379405
    return matrnr


def projectedBacktrackingSearch(f, P, x: np.array, d: np.array, sigma=1.0e-4, rho=1.0e-2, verbose=0):
    xp = P.project(x) # initialize with projected starting point
    fx = f.objective(xp) # get current objective
    gradx = f.gradient(xp) # get current gradient
    descent = gradx.T @ d # descent direction check value

    if descent >= 0: # if not a descent direction
        raise TypeError('descent direction check failed!')

    if sigma <= 0 or sigma >= 0.5: # if sigma is out of range
        raise TypeError('range of sigma is wrong!')

    if rho <= sigma or rho >= 1: # if rho does not fit to sigma
        raise TypeError('range of rho is wrong!')

    if verbose: # print information
        print('Start projectedBacktracking...') # print start

    t = 1 # starting guess for t

    def W1(t):#define w1(t)
        xt=P.project(xp+t*d)#compute projected new point
        fxt=f.objective(xt)#compute f(P(xp+t*d))
        check1=gradx.T@(xt-xp)<0#check if ∇f(xk)T(P(xk + tdk) − xk) < 0 
        check2=fxt<=fx+sigma*(gradx.T@(xt-xp))#check for sufficinet decrease condition
        return check1 and check2#check if both holds
    def W2(t):#define w2(t)
        xt=P.project(xp+t*d)#compute projected new point
        
        gradfxt=f.gradient(xt)#compute f(P(xp+t*d))

        return gradfxt.T@d>=rho*(gradx.T@d) or not np.allclose(xt,xp+t*d)#check for sufficient steepness condition
    if W1(t)==False:#if W1 false do backtracking
        t=t/2#choose t=t/2
        while W1(t)==False:#if w1 false
            t=t/2#choose t=t/2
        tmin=t#set t-=t
        tplus=2*t#set t+=2t
        
    elif W2(t)==True:#if W2 holds 
        return t#choose t
    else:#else do front tracking
        t=2*t#else choose t=2t
        while W1(t)==True and np.allclose(P.project(xp+t*d),xp+t*d):#while w1 holds and P(xk + tkdk) == xk + tkdk
            t=2*t#choose 2t
        tmin=t/2#choose t- to be t/2
        tplus=t#choose t+ to be t
        

    t=tmin#choose t=t-
    while W2(t)==False:#if W2 false do refining
        t=(tplus+tmin)/2#t=(t++t-)/2
        if W1(t)==True:#if W1 true
            tmin=t#choose t-=t
        else:
            tplus=t#else t+=t
    
    t=tmin#choose t=t-


    if verbose: # print verbose information
        xt = P.project(x + t * d) # get x+td for found step size t
        fxt = f.objective(xt) # get objective value at this point
        print('projectedBacktracking terminated with t=', t) # print termination
        print('Sufficient decrease: ', fxt, '<=', fx+t*sigma*descent) # print result of sufficient decrease check

    return t
