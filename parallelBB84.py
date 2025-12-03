import numpy as np
import cvxpy as cp 
import modules.binaryEntropy as bE 

def sdpSolution(QBER0,QBER1):
    dim = 2 
    rho = {}
    rho[0] = {0 : np.array([[1,0],[0,0]]), 1 : 1/2*np.array([[1, 1],[ 1,1]])}
    rho[1] = {0 : np.array([[0,0],[0,1]]), 1 : 1/2*np.array([[1,-1],[-1,1]])}    

    #Initialize G matrices 
    G = []
    for b0 in range(dim):
        G += [[]]
        for b1 in range(dim):
            G[b0] += [[]]
            for c in range(dim):
                G[b0][b1] += [[]]
                for y0 in range(dim): 
                    G[b0][b1][c] += [[]]
                    for y1 in range(dim):
                        G[b0][b1][c][y0] += [[]]
                        for z0 in range(dim):
                            G[b0][b1][c][y0][y1] += [[]]
                            for z1 in range(dim):
                                G[b0][b1][c][y0][y1][z0] += [cp.Variable((dim**2,dim**2),complex=True)]
    ct = []

    # G matrices must be positive definite
    for b0 in range(dim):
        for b1 in range(dim):
            for c in range(dim):
                for y0 in range(dim):
                    for y1 in range(dim):
                        for z0 in range(dim):
                            for z1 in range(dim):
                                ct += [G[b0][b1][c][y0][y1][z0][z1] >> 0]
                                ct += [G[b0][b1][c][y0][y1][z0][z1].H == G[b0][b1][c][y0][y1][z0][z1]]

    # sum_b0 G_y0 = sum_b0 G_y0'
    for b1 in range(dim):
        for c in range(dim):
            for y0 in range(dim):
                for yy0 in range(dim):
                    if (yy0 != y0):
                        for y1 in range(dim):
                            for z0 in range(dim):
                                for z1 in range(dim):
                                    ct += [sum([G[b0][b1][c][y0][y1][z0][z1] for b0 in range(dim)]) == sum([G[b0][b1][c][yy0][y1][z0][z1] for b0 in range(dim)])]

    # sum_b1 G_y1 = sum_b0 G_y1'
    for b0 in range(dim):
        for c in range(dim):
            for y0 in range(dim):
                for y1 in range(dim):
                    for yy1 in range(dim):
                        if (yy1 != y1):
                            for z0 in range(dim):
                                for z1 in range(dim):
                                    ct += [sum([G[b0][b1][c][y0][y1][z0][z1] for b1 in range(dim)]) == sum([G[b0][b1][c][y0][yy1][z0][z1] for b1 in range(dim)])]

    # sum_c G_z = sum_b0 G_z'
    for b0 in range(dim):
        for b1 in range(dim):
            for y0 in range(dim):
                for y1 in range(dim):
                    for z0 in range(dim):
                        for zz0 in range(dim):
                            for z1 in range(dim):
                                for zz1 in range(dim):
                                    if z0 != zz0 or z1 != zz1:
                                        ct += [sum([G[b0][b1][c][y0][y1][z0][z1] for c in range(dim)]) == sum([G[b0][b1][c][y0][y1][zz0][zz1] for c in range(dim)])]

    #sum_b0b1c G = I 
    for y0 in range(dim):
        for y1 in range(dim):
            for z0 in range(dim):
                for z1 in range(dim):
                    ct += [sum([G[b1][b0][c][y0][y1][z0][z1]  for b0 in range(dim) for b1 in range(dim) for c in range(dim)]) == np.identity(dim**2)]

    # ----------------------- QBER0 ----------------------------------------------
    QBER0calculated = 0.0
    for x0 in range(dim):
        for x1 in range(dim):
            for x2 in range(dim):
                for b0 in range(dim):
                    if b0 != x0:
                        for b1 in range(dim):
                            for c in range(dim):
                                QBER0calculated += 1/8*cp.real(cp.trace(np.kron(rho[x0][x2],rho[x0][x1])@G[b0][b1][c][x1][x2][x1][x2]))
    ct+= [QBER0calculated == QBER0]

    # ---------------------------QBER1--------------------------------------------
    QBER1calculated = 0.0
    for x0 in range(dim):
        for x1 in range(dim):
            for x2 in range(dim):
                for b0 in range(dim):
                    for b1 in range(dim):
                        if b1 != x0:
                            for c in range(dim):
                                QBER1calculated += 1/8*cp.real(cp.trace(np.kron(rho[x0][x2],rho[x0][x1])@G[b0][b1][c][x1][x2][x1][x2]))
    ct+= [QBER1calculated == QBER1]

    # Calculate QAE
    Q_E = 0.0 
    for x0 in range(dim):
        for x1 in range(dim):
            for x2 in range(dim):
                for b0 in range(dim):
                    for b1 in range(dim):
                        for c in range(dim):
                            if c != x0:
                                Q_E += 1/8*cp.real(cp.trace(np.kron(rho[x0][x2],rho[x0][x1])@G[b0][b1][c][x1][x2][x1][x2]))


    obj = cp.Minimize(Q_E)
    prob = cp.Problem(obj,ct)
    return prob.solve(verbose=True)

#Generate data at different Q_B1 and Q_B2 values 
Q_B1 = 0.0
Q_B2 = 0.0
Q_E = sdpSolution(Q_B1,Q_B2)
keyrateNumerical = np.min([bE.binaryEntropy(Q_E)-bE.binaryEntropy(Q_B1),bE.binaryEntropy(Q_E)-bE.binaryEntropy(Q_B2)])
print('The numerical key Rate is:',keyrateNumerical)