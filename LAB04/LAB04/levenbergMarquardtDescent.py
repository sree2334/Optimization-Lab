# Optimization for Engineers - Dr.Johannes Hild
# Levenberg-Marquardt descent

# Purpose: Find pmin to satisfy norm(jacobian_R.T @ R(pmin))<=eps

# Input Definition:
# R: error vector class with methods .residual() and .jacobian()
# p0: column vector in R**n (parameter point), starting point.
# eps: positive value, tolerance for termination. Default value: 1.0e-4.
# alpha0: positive value, starting value for damping. Default value: 1.0e-3.
# beta: positive value bigger than 1, scaling factor for alpha. Default value: 100.
# verbose: bool, if set to true, verbose information is displayed.

# Output Definition:
# pmin: column vector in R**n (parameter point)

# Required files:
# d = PrecCGSolver(A,b) from PrecCGSolver.py

# Test cases:
# p0 = np.array([[180],[0]], dtype=float)
# myObjective =  simpleValleyObjective(p0)
# xk = np.array([[[0], [0]], [[1], [2]]], dtype=float)
# fk = np.array([[2], [3]], dtype=float)
# myErrorVector = leastSquaresModel(myObjective, xk, fk)
# eps = 1.0e-4
# alpha0 = 1.0e-3
# beta = 100
# pmin = levenbergMarquardtDescent(myErrorVector, p0, eps, alpha0, beta, 1)
# should return pmin close to [[1], [1]]

import numpy as np
import PrecCGSolver as PCG


def matrnr():
    # set your matriculation number here
    matrnr = 23379405
    return matrnr


def levenbergMarquardtDescent(R, p0: np.array, eps=1.0e-4, alpha0=1.0e-3, beta=100, verbose=0):
    if eps <= 0: # check for positive eps
        raise TypeError('range of eps is wrong!')

    if alpha0 <= 0: # check for positive alpha0
        raise TypeError('range of alpha0 is wrong!')

    if beta <= 1: # check for sufficiently large beta
        raise TypeError('range of beta is wrong!')

    if verbose: # print information
        print('Start levenbergMarquardtDescent...') # print start

    countIter = 0 # counter for loop iterations

    
    p=p0#Set pk = p0 
    alphak=alpha0#set αk = α0
    
    while np.linalg.norm(R.jacobian(p).T @ R.residual(p))>eps:# While ||J(pk).⊤*R(pk)|| > ε
        C=R.jacobian(p).T@R.jacobian(p)#compute C= J(pk).⊤J(pk)
        I=np.eye(C.shape[0])#get corresponding identity matrix
        A=C+alphak*I#compute A=J(pk)T*J(pk) + αkI
        gradp=R.jacobian(p).T@R.residual(p)#compute gradp=J(pk)⊤*R(pk)
        dk=PCG.PrecCGSolver(A,-gradp)#solve for dk with CG solver

        
        if (1/2)*(R.residual(p+dk).T@R.residual(p+dk))<(1/2)*R.residual(p).T@R.residual(p):#evaluate objective function
            p=p+dk#Accept pk+1 = pk + dk  
            alphak=alpha0#reset αk = α0
        else:#else
            alphak=beta*alphak#increase αk =βαk

        countIter +=1     # Increment iteration counter  


    
    if verbose: # print information
        gradp = R.jacobian(p).T @ R.residual(p) # store final gradient
        print('levenbergMarquardtDescent terminated after ', countIter, ' steps with norm of gradient =', np.linalg.norm(gradp)) # print termination and gradient information

    return p
