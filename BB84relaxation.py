import numpy as np
import cvxpy as cp 
import modules.binaryEntropy as bE 
import modules.blockMomentMatrixBuilder as mb 

def sdpSolution(QBER,epsilon):
    dim = 2 
    rho = {}
    rho[0] = {0 : np.array([[1,0],[0,0]]), 1 : 1/2*np.array([[1, 1],[ 1,1]])}
    rho[1] = {0 : np.array([[0,0],[0,1]]), 1 : 1/2*np.array([[1,-1],[-1,1]])} 

    #Empty list to store the operators 
    rhoT = []
    G = []
    #List to store all sampled monomials
    S = []
    #Ancilla variable 
    cc = 1

    # Structure first order monomials
    for x0 in range(dim):
        rhoT += [[]]
        for x1 in range(dim):
            rhoT[x0] += [cc]
            S += [cc]
            cc += 1

    for b in range(dim):
        G += [[]]
        for c in range(dim):
            G[b] += [[]]
            for y in range(dim):
                G[b][c] += [[]]
                for z in range(dim):
                    G[b][c][y] += [cc]
                    S += [cc]
                    cc += 1

    # Projectors
    rank_1 = []
    # Here could add rhoT as projectors 
    
    #Set up Orthogonal relations
    orthogonal = [] 
    [blockMomentMatrix,variableList,ct] = mb.MomentMatrixBuilder(S,rank_1,orthogonal,dim)

    #----------------- Constraints-------------------------------------------------------------- 
    #Tr(rhoT_x0x1 rhoT_xx0xx1 <= 1)
    for x0 in range(dim):
        for x1 in range(dim):
            for xx0 in range(dim):
                for xx1 in range(dim):
                    ct+= [cp.real(cp.trace(variableList[rhoT[x0][x1]][rhoT[xx0][xx1]])) <= 1]

    # Tr(rhoT_x0x1 rho_x0x1) >= 1 -epsilon 
    for x0 in range(dim):
        for x1 in range(dim):
            ct += [ cp.real(cp.trace(variableList[0][rhoT[x0][x1]] @ rho[x0][x1])) >= 1-epsilon]

    # Tr(rho) = 1 
    for x0 in range(dim):
        for x1 in range(dim):
            ct += [ cp.real(cp.trace(variableList[0][rhoT[x0][x1]])) == 1]

    #sum_bc G_bcyz = I, normalization 
    for y in range (dim):
        for z in range(dim):
            for s in range(len(variableList)):
                ct += [sum([variableList[s][G[b][c][y][z]] for b in range(dim) for c in range(dim)]) == variableList[s][0]]
                ct += [sum([variableList[G[b][c][y][z]][s] for b in range(dim) for c in range(dim)]) == variableList[0][s]]

    # sum_b G_bcyz = sum_b G_bcy'z
    for c in range (dim):
        for z in range(dim):
            for y in range(dim):
                for yy in range(dim):
                    if yy != y:
                        for s in range(len(variableList)):
                            ct += [ sum([variableList[s][G[b][c][y][z]] for b in range(dim)]) == sum([variableList[s][G[b][c][yy][z]] for b in range(dim)])]
                            ct += [ sum([variableList[G[b][c][y][z]] [s]for b in range(dim)]) == sum([variableList[G[b][c][yy][z]][s] for b in range(dim)]) ]
                        
    # sum_c G_bcyz = sum_c G_bcyz'
    for b in range (dim):
        for z in range(dim):
            for y in range(dim):
                for zz in range(dim):
                    if zz != z:
                        for s in range(len(variableList)):
                            ct += [ sum([variableList[s][G[b][c][y][z]] for c in range(dim)]) == sum([variableList[s][G[b][c][y][zz]] for c in range(dim)]) ]
                            ct += [ sum([variableList[G[b][c][y][z]][s] for c in range(dim)]) == sum([variableList[G[b][c][y][zz]][s] for c in range(dim)]) ]
                                
    #QBER
    QBERcalculated = 0.0
    for c in range(dim):
        for x0 in range(dim):
            for x1 in range(dim):
                for b in range(dim):
                    if b != x0: 
                        QBERcalculated += 1/4*cp.real(cp.trace(variableList[G[b][c][x1][x1]][rhoT[x0][x1]]))
    ct+= [QBERcalculated == QBER]

    #Q_E 
    Q_E = 0.0 
    for b in range(dim):
        for x0 in range(dim):
            for x1 in range(dim):
                for c in range(dim):
                    if c != x0:  
                        Q_E += 1/4*cp.real(cp.trace(variableList[G[b][c][x1][x1]][rhoT[x0][x1]]))

    
    obj = cp.Minimize(Q_E)
    prob = cp.Problem(obj,ct)
    return prob.solve(verbose = True)

#Generate data at different QBER and Epsilon values 
Q_B = 0.0
epsilon = 0
Q_E = sdpSolution(Q_B,0)
keyrateNumerical = bE.binaryEntropy(Q_E)-bE.binaryEntropy(Q_B)
print('The numerical key Rate is:',keyrateNumerical)