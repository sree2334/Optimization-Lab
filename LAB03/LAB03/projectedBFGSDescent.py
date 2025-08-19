# Optimization for Engineers - Dr.Johannes Hild
# projected BFGS descent

# Purpose: Find xmin to satisfy norm(xmin - P(xmin - gradf(xmin)))<=eps
# Iteration: x_k = P(x_k + t_k * d_k)
# d_k is the reduced BFGS direction. If a descent direction check fails, d_k is set to steepest descent and the BFGS matrix is reset.
# t_k results from projected backtracking

# Input Definition:
# f: objective class with methods .objective() and .gradient()
# P: box projection class with method .project() and .activeIndexSet()
# x0: column vector in R ** n(domain point)
# eps: tolerance for termination. Default value: 1.0e-3
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# xmin: column vector in R ** n(domain point)

# Required files:
# d = PrecCGSolver(A,b) from PrecCGSolver.py
# t = projectedBacktrackingSearch(f, P, x, d) from projectedBacktrackingSearch.py

# Test cases:
# p = np.array([[1], [1]])
# myObjective = simpleValleyObjective(p)
# a = np.array([[1], [1]])
# b = np.array([[2], [2]])
# myBox = projectionInBox(a, b)
# x0 = np.array([[2], [2]], dtype=float)
# eps = 1.0e-3
# xmin = projectedBFGSDescent(myObjective, myBox, x0, eps, 1)
# should return xmin close to [[1],[1]]

import numpy as np
import projectedBacktrackingSearch as PB
import PrecCGSolver as PCG


def matrnr():
    # set your matriculation number here
    matrnr = 23379405
    return matrnr


def projectedBFGSDescent(f, P, x0: np.array, eps=1.0e-3, verbose=0):

    if eps <= 0: # check for positive eps
        raise TypeError('range of eps is wrong!')

    if verbose: # print information
        print('Start projectedBFGSDescent...') # print start

    countIter = 0 # counter for number of loop iterations
    xp = P.project(x0) # initialize with projected starting point

    
    
    n=xp.shape[0]#get the vector dimension
    Hk=np.eye(n)#initial hessian approximation to be I
    Ak=P.activeIndexSet(xp)## initial active index set A(xp)
    gradx = f.gradient(xp) # get gradient
    stationarity = np.linalg.norm(xp - P.project(xp - gradx))#get stationarity
    while stationarity>eps:#while stationarity>epsilon
       
        dk=PCG.PrecCGSolver(Hk,-gradx)#Solve Hkdk = −∇f(xk)
        if not gradx.T@dk<0:#if dk is not descend direction
            dk=-gradx#use steepest descend
            Hk=np.eye(n)#set Hk=I
        tk=PB.projectedBacktrackingSearch(f,P,xp,dk,sigma=1.0e-4, rho=1.0e-2, verbose=1)#calculate stepsize tk
        xplus=P.project(xp+tk*dk)#set x+ as P(xk + tkdk)
        Aplus=P.activeIndexSet(xplus)#compute A+
        if not np.array_equal(Aplus,Ak):#if Ak not equal to A+
            Hk[Aplus, :] = np.eye(n)[Aplus, :]#reduce Hk with A+
            Hk[:,Aplus] = np.eye(n)[:,Aplus]#reduce Hk with A+
        else:#else
            deltagk=f.gradient(xplus)-gradx#compute ∆gk
            deltaxk=xplus-xp#compute ∆xk
            if deltagk.T@deltaxk<=eps**2:#check curvature condition
                Hk=np.eye(n)#set Hk=I in case of curvature failure
            else:#else update
                Hk=Hk+(deltagk@deltagk.T)/(deltagk.T@deltaxk)-(Hk@deltaxk)@((Hk@deltaxk).T)/(deltaxk.T@Hk@deltaxk)#BFGS update formula
                Hk[Aplus, :] = np.eye(n)[Aplus, :]#reduce Hk with A+
                Hk[:,Aplus] = np.eye(n)[:,Aplus]#reduce Hk with A+

        xp=xplus#update xk
        gradx = f.gradient(xp)#update gradient
        stationarity = np.linalg.norm(xp - P.project(xp - gradx))#update stationarity
        Ak=Aplus#update Ak
        countIter += 1#increment iteration counter by 1

    

    

    if verbose: # print information
        gradx = f.gradient(xp) # get gradient
        stationarity = np.linalg.norm(xp - P.project(xp - gradx)) # get stationarity
        print('projectedBFGSDescent terminated after ', countIter, ' steps with stationarity =', np.linalg.norm(stationarity)) # print termination

    return xp
