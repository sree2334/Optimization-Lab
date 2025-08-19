# Optimization for Engineers - Dr.Johannes Hild
# inexact Newton CG

# Purpose: Find xmin to satisfy norm(gradf(xmin))<=eps
# Iteration: x_k = x_k + t_k * d_k
# d_k starts as a steepest descent step and then CG steps are used to improve the descent direction until negative curvature is detected or a full Newton step is made.
# t_k results from Wolfe-Powell

# Input Definition:
# f: objective class with methods .objective() and .gradient()
# x0: column vector in R ** n(domain point)
# eps: tolerance for termination. Default value: 1.0e-3
# verbose: bool, if set to true, verbose information is displayed

# Output Definition:
# xmin: column vector in R ** n(domain point)

# Required files:
# dA = directionalHessApprox(f, x, d) from directionalHessApprox.py
# t = WolfePowellSearch(f, x, d) from WolfePowellSearch.py

# Test cases:
# myObjective = noHessianObjective()
# x0 = np.array([[-0.01], [0.01]])
# xmin = inexactNewtonCG(myObjective, x0, 1.0e-6, 1)
# should return
# xmin close to [[0.26],[-0.21]]

import numpy as np
import WolfePowellSearch as WP
import directionalHessApprox as DHA

def matrnr():
    # set your matriculation number here
    matrnr =23379405
    return matrnr


def inexactNewtonCG(f, x0: np.array, eps=1.0e-3, verbose=0):

    if eps <= 0: # check for positive eps
        raise TypeError('range of eps is wrong!')

    if verbose: # print information
        print('Start inexactNewtonCG...') # print start

    countIter = 0 # counter for number of loop iterations
    xk = x0 # initialize starting iteration

  
    grad_norm=np.linalg.norm(f.gradient(xk))#compute norm of gradient of function
    eta_k=np.min([0.5,np.sqrt(grad_norm)])*grad_norm#compute eta
    while np.linalg.norm(f.gradient(xk))>eps:#iterate till norm of  gradient below tolerance
        xj=xk.copy()#choose xj to be xk
        rj=f.gradient(xk)#choose residual to be gradient
        dj=-rj#choose  initial  direction to be steepest descend
        while np.linalg.norm(rj)>eta_k:#while ||rj||>eta execute CG steps
            dA=DHA.directionalHessApprox(f, xk, dj)#approximate dA with hessian(f(xk))dj using directionalhessapprox
            roj=dj.T@dA#compute curvature
            if roj<=(eps*(np.linalg.norm(dj))**2):#in case of curvature fail break the loop
                break
            tj=(np.linalg.norm(rj))**2/roj#compute tj
            xj=xj+tj*dj#update xj
            rold=rj#store old residual 
            rj=rold+tj*dA#update residual
            betaj=((np.linalg.norm(rj))**2)/((np.linalg.norm(rold))**2)#compute betaj
            dj=-rj+betaj*dj#update search direction
        if not np.array_equal(xj,xk):#if xj and xk are not equal 
            dk=xj-xk#compute dk=xj-xk
        else:
            dk=-f.gradient(xk)#else dk=-gradient(f(xk))
        tk=WP.WolfePowellSearch(f, xk, dk)#calculate a step size tk for f at xk in direction dk with WP  line search
        xk=xk+tk*dk#update xk
        grad_norm=np.linalg.norm(f.gradient(xk))#update the norm of gradient
        eta_k=np.min([0.5,np.sqrt(grad_norm)])*grad_norm#update eta_k
        countIter=countIter+1#increment iteration counter by 1


   
    
    if verbose: # print information
        stationarity = np.linalg.norm(f.gradient(xk)) # store stationarity value
        print('inexactNewtonCG terminated after ', countIter, ' steps with norm of gradient =', stationarity) # print termination with stationarity value

    return xk
