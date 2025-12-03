import numpy as np
import cvxpy as cp 
import modules.binaryEntropy as bE 
import modules.BB84EveInformationAnalytical as stdBB84 
        

def sdpSolution(QBER):
    dim = 2 
    rho = {}
    rho[0] = {0 : np.array([[1,0],[0,0]]), 1 : 1/2*np.array([[1, 1],[ 1,1]])}
    rho[1] = {0 : np.array([[0,0],[0,1]]), 1 : 1/2*np.array([[1,-1],[-1,1]])}    

    #Initialize G matrices 
    G = {}
    for b in range(dim):
        G[b]={}
        for c in range(dim):
            G[b][c]={}
            for y in range(dim): 
                G[b][c][y]={}
                for z in range(dim):
                    G[b][c][y][z] = cp.Variable((dim,dim),complex=True)

    ct = []

    # G matrices must be positive definite
    for b in range(dim):
        for c in range (dim):
            for y in range(dim):
                for z in range(dim):
                    ct += [G[b][c][y][z] >> 0]

    # sum_b G_bcyz = sum_b G_bcy'z
    for c in range (dim):
        for z in range(dim):
            for y in range(dim):
                for yy in range(dim):
                    if (yy != y):
                        ct += [sum([G[b][c][y][z] for b in range(dim)]) == sum([G[b][c][yy][z] for b in range(dim)])]

    # sum_c G_bcyz = sum_c G_bcyz'
    for b in range (dim):
        for y in range(dim):
            for z in range(dim):
                for zz in range(dim):
                    if (zz != z) : 
                        ct +=  [sum([G[b][c][y][z] for c in range(dim)]) == sum([G[b][c][y][zz] for c in range(dim)])]

    #sum_bc G_bcyz = I 
    for y in range(dim):
        for z in range(dim):
            ct += [sum([G[b][c][y][z] for c in range(dim) for b in range(dim)]) == np.identity(dim)]

    # Calculate QBER
    QBERCalculated = 0.0
    for c in range(dim):
        for x_0 in range(dim):
            for x_1 in range(dim):
                for b in range(dim):
                    if b != x_0: 
                        QBERCalculated += 1/4*cp.real(cp.trace(rho[x_0][x_1]@G[b][c][x_1][x_1]))
    ct+= [QBERCalculated == QBER]

    # Calculate Q_E
    Q_E = 0.0 
    for b in range(dim):
        for x_0 in range(dim):
            for x_1 in range(dim):
                for c in range(dim):
                    if c != x_0:  
                        Q_E += 1/4*cp.real(cp.trace(rho[x_0][x_1]@G[b][c][x_1][x_1]))

    obj = cp.Minimize(Q_E)
    prob = cp.Problem(obj,ct)
    return prob.solve(verbose=True)

#Generate data at different QBER values 
Q_B = 0.0
Q_E = sdpSolution(Q_B)
keyrateNumerical = bE.binaryEntropy(Q_E)-bE.binaryEntropy(Q_B)
keyrateAnalytical = 1 - bE.binaryEntropy(Q_B) -stdBB84.EvesMutualInformationAnalytical(Q_B)
print('The analytical key rate is:', keyrateAnalytical,'. The numerical key Rate is:',keyrateNumerical)