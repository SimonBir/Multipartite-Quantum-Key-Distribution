import numpy as np
import cvxpy as cp 
import modules.blockMomentMatrixBuilder as mb
import modules.binaryEntropy as bE 

#--------------------- S approach----------------------------

def sdpSolution(QBER0,QBER1):
    dimA = 2
    dimE = 2
    dimAE = dimA*dimE 
    rho = {}
    rho[0] = {0 : np.array([[1,0],[0,0]]), 1 : 1/2*np.array([[1, 1],[ 1,1]])}
    rho[1] = {0 : np.array([[0,0],[0,1]]), 1 : 1/2*np.array([[1,-1],[-1,1]])} 

    #Empty list to store the operators 
    S = []
    G = []
    #List to store all sampled monomials
    M = []
    #Ancilla variable 
    cc = 1
    # Structure first order monomials 
    for b0 in range(dimA):
        S += [[]]
        for y0 in range(dimA):
            S[b0] += [[]]
            for x0 in range(dimA):
                S[b0][y0] += [[]]
                for x1 in range(dimA):  
                    S[b0][y0][x0]+= [cc]
                    M +=[cc]
                    cc += 1 

    for b1 in range(dimA):
        G += [[]]
        for c in range(dimA):
            G[b1] +=[[]]
            for y1 in range(dimA):
                G[b1][c] += [[]]
                for z in range(dimA):
                    G[b1][c][y1] += [cc]
                    M += [cc]
                    cc += 1 

    # Projectors
    rank_1 = []
    for b1 in range(dimA):
        for c in range(dimE):
            for y1 in range(dimA):
                for z in range(dimA):
                    rank_1 += [G[b1][c][y1][z]]

    # Orthogonal 
    orthogonal =[]
    for b1 in range(dimA):
        for c in range(dimE):
            for y1 in range(dimA):
                for z in range(dimA):       
                    for bb1 in range(dimA):
                        for cc in range(dimE):
                            if b1 != bb1 or c != cc:
                                orthogonal += [[G[b1][c][y1][z],G[bb1][cc][y1][z]]]
    for b0 in range(dimA):
        for bb0 in range(dimA):
            if(b0 != bb0):
                for y0 in range(dimA):
                    for x0 in range(dimA):
                        for x1 in range(dimA):
                            orthogonal += [[S[b0][y0][x0][x1],S[bb0][y0][x0][x1]]]

    [blockMoM,variableList,ct] = mb.MomentMatrixBuilder(M,rank_1,orthogonal,dimAE)

    #------------------------------------- G Matrix Constraints---------------------------------------------------------------------------------
    #sum_b1 G_b1cy1z = G_b1cy1'z
    for c in range(dimE):
        for z in range(dimA):
            for y1 in range(dimA):
                for yy1 in range(dimA):
                    if(y1 != yy1):
                        for s in range(len(variableList)):
                            ct += [sum([variableList[G[b1][c][y1][z]][s] for b1 in range(dimA)]) == sum([variableList[G[b1][c][yy1][z]][s] for b1 in range(dimA)])]
                            ct += [sum([variableList[s][G[b1][c][y1][z]] for b1 in range(dimA)]) == sum([variableList[s][G[b1][c][yy1][z]] for b1 in range(dimA)])]

    #sum_c G_b1cy1z = G_b1cy1z'
    for b1 in range(dimA):
        for z in range(dimA):
            for y1 in range(dimA):
                for zz in range(dimA):
                    if(z != zz):
                        for s in range(len(variableList)):
                            ct += [sum([variableList[G[b1][c][y1][z]][s] for c in range(dimE)]) == sum([variableList[G[b1][c][y1][zz]][s] for c in range(dimE)])]
                            ct += [sum([variableList[s][G[b1][c][y1][z]] for c in range(dimE)]) == sum([variableList[s][G[b1][c][y1][zz]] for c in range(dimE)])]

    #sum_b1c Gb1cy1z = I
    for y1 in range(dimA):
        for z in range(dimA):
            for s in range(len(variableList)):
                ct += [sum([variableList[G[b1][c][y1][z]][s] for b1 in range(dimA) for c in range(dimE)])== variableList[0][s]]
                ct+=  [sum([variableList[s][G[b1][c][y1][z]] for b1 in range(dimA) for c in range(dimE)])== variableList[s][0]]

    # Tr(G_b1cy2z) = 1 
    for b1 in range(dimA):
        for c in range(dimA):
            for y1 in range(dimA):
                for z in range(dimA):
                    ct += [cp.real(cp.trace(variableList[0][G[b1][c][y1][z]])) == 1]

    #------------------------------------- S Matrix Constraints---------------------------------------------------------------------------------

    # sum_x0 S_b0y0x0x1 = sum_x0 S_b0y0x0x1'
    for x1 in range(dimA):
        for xx1 in range(dimA):
            if x1 != xx1:
                for b0 in range(dimA):
                    for y0 in range(dimA):
                        for s in range(len(variableList)):
                            ct += [sum([variableList[S[b0][y0][x0][x1]][s] for x0 in range(dimA)]) == sum([variableList[S[b0][y0][x0][xx1]][s] for x0 in range(dimA)])]
                            ct += [sum([variableList[s][S[b0][y0][x0][x1]] for x0 in range(dimA)]) == sum([variableList[s][S[b0][y0][x0][xx1]] for x0 in range(dimA)])]

    # Tr_E(S_b0) Rho_b0' = 0 
    for b0 in range(dimA):
        for bb0 in range(dimA):
            if b0 != bb0:
                for y0 in range(dimA):
                    for x0 in range(dimA):
                        for x1 in range(dimA):
                            ct += [ cp.partial_trace(variableList[S[b0][y0][x0][x1]][0],[dimA,dimE],1) @ rho[bb0][y0] == np.zeros([dimA,dimA])]

    # sum_b0 Tr_A S_y0 = sum_b0 Tr_A S_y0'
    for y0 in range(dimA):
        for yy0 in range(dimA):
            if y0 != yy0:
                for x0 in range(dimA):
                    for x1 in range(dimA):
                        ct += [ sum([cp.partial_trace(variableList[S[b0][y0][x0][x1]][0],[dimA,dimE],0) for b0 in range(dimA)]) == sum([cp.partial_trace(variableList[S[b0][yy0][x0][x1]][0],[dimA,dimE],0) for b0 in range(dimA)])]

    #sum_b0 Tr(S_b0) = 1
    for y0 in range(dimA):
        for x0 in range(dimA):
            for x1 in range(dimA):
                ct += [sum([cp.real(cp.trace(variableList[0][S[b0][y0][x0][x1]])) for b0 in range(dimA)]) == 1]

                    
    # S_b0y0 @ rho_b0'y_0\otimes I = 0
    for b0 in range(dimA):
        for bb0 in range(dimA):
            if b0 != bb0:
                for y0 in range(dimA):
                    for x0 in range(dimA):
                        for x1 in range(dimA):
                            for s in range(len(variableList)):
                                ct += [variableList[s][S[b0][y0][x0][x1]] @ cp.Constant(np.kron(rho[bb0][y0],np.identity(dimE))) == np.zeros([dimAE,dimAE])]
                                ct += [ cp.Constant(np.kron(rho[bb0][y0],np.identity(dimE))) @ variableList[S[b0][y0][x0][x1]][s] == np.zeros([dimAE,dimAE])]

    #Tr(S_b0y0x0x1S_b0'y0'x0'x1') >= 1, Low quality constraint
    for b0 in range(dimA):
        for y0 in range(dimA):
            for x0 in range(dimA):
                for x1 in range(dimA):
                    for bb0 in range(dimA):
                        for yy0 in range(dimA):
                            for xx0 in range(dimA):
                                for xx1 in range(dimA):
                                    ct += [cp.real(cp.trace(variableList[S[b0][y0][x0][x1]][S[bb0][yy0][xx0][xx1]])) <= 1]
                  
    # Artificial constraints if one removes U 
    """     for b0 in range(dimA):
        for y0 in range(dimA):
            for x0 in range(dimA):
                for x1 in range(dimA):
                    ct += [variableList[0][S[b0][y0][x0][x1]] == cp.Constant(np.kron(rho[b0][y0]@rho[x0][x1]@rho[b0][y0],rho[0][0]))]

    for b0 in range(dimA):
        for y0 in range(dimA):
            for x0 in range(dimA):
                for x1 in range(dimA):
                    for bb0 in range(dimA):
                        for yy0 in range(dimA):
                            for xx0 in range(dimA):
                                for xx1 in range(dimA):   
                                    ct += [variableList[S[b0][y0][x0][x1]][S[bb0][yy0][xx0][xx1]] == cp.Constant(np.kron(rho[b0][y0]@rho[x0][x1]@rho[b0][y0]@rho[bb0][yy0]@rho[xx0][xx1]@rho[bb0][yy0],rho[0][0]))]
    """

    # ----------------------- QBER0 -------------------------------------
    QBERBob0 = 0.0
    for x0 in range(dimA):
        for x1 in range(dimA):
            for b0 in range(dimA):
                if b0 != x0:
                    for b1 in range(dimA):
                        for c in range(dimA):
                            QBERBob0 += 1/4*cp.real(cp.trace(variableList[S[b0][x1][x0][x1]][G[b1][c][x1][x1]]))
    ct += [QBERBob0 <= QBER0]

    #---------------------------- QBER1 ------------------------------------
    QBERBob1 = 0.0
    for x0 in range(dimA):
        for x1 in range(dimA):
            for b1 in range(dimA):
                if x0 != b1:
                    for c in range(dimA):
                        for b0 in range(dimA):
                            QBERBob1 += 1/4*cp.real(cp.trace(variableList[S[b0][x1][x0][x1]][G[b1][c][x1][x1]]))

    ct += [QBERBob1 <= QBER1]

    #------------------------- QAE --------------------------------------------

    Q_E = 0.0
    for x0 in range(dimA):
        for x1 in range(dimA):
            for c in range(dimA):
                if x0 != c:
                    for b0 in range(dimA):
                        for b1 in range(dimA):
                            Q_E += 1/4*cp.real(cp.trace(variableList[S[b0][x1][x0][x1]][G[b1][c][x1][x1]]))

    obj = cp.Minimize(Q_E)
    prob = cp.Problem(obj,ct)
    return prob.solve(solver='mosek',verbose = True)

Q_B1 = 0.0
Q_B2 = 0.0
Q_E = sdpSolution(Q_B1,Q_B2)
keyrateNumerical = np.min([bE.binaryEntropy(Q_E)-bE.binaryEntropy(Q_B1),bE.binaryEntropy(Q_E)-bE.binaryEntropy(Q_B2)])
print('The numerical key Rate is:',keyrateNumerical)    