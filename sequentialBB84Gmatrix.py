import numpy as np
import cvxpy as cp 
import modules.binaryEntropy as bE 

def sdpSolution(QBERBob0, QBERBob1):
        dim = 2 
        rho = {}
        rho[0] = {0 : np.array([[1,0],[0,0]]), 1 : 1/2*np.array([[1, 1],[ 1,1]])}
        rho[1] = {0 : np.array([[0,0],[0,1]]), 1 : 1/2*np.array([[1,-1],[-1,1]])}    

        #Initialize G matrices 
        G = {}
        variableList = []
        for b0 in range(dim):
            G[b0]={}
            for b1 in range(dim):
                G[b0][b1]={}
                for c in range(dim):
                    G[b0][b1][c]={}
                    for y0 in range(dim): 
                        G[b0][b1][c][y0]={}
                        for y1 in range(dim):
                            G[b0][b1][c][y0][y1] = {}
                            for z in range(dim):
                                G[b0][b1][c][y0][y1][z] = cp.Variable((dim,dim),complex=True)
                                variableList += [G[b0][b1][c][y0][y1][z]]

        ct = []

        #G matrices must be positive definite
        for b0 in range(dim):
            for b1 in range(dim):
                for c in range(dim):
                    for y0 in range(dim): 
                        for y1 in range(dim):
                            for z in range(dim):
                                ct += [G[b0][b1][c][y0][y1][z] >> 0]
                                ct += [G[b0][b1][c][y0][y1][z].H == G[b0][b1][c][y0][y1][z]]

        #sum_b1 G_b0b1cy0y1z = sum_b1 G_b0b1cy0y1'z
        for b0 in range(dim):
            for c in range(dim):
                for y0 in range(dim):
                    for y1 in range(dim):
                        for z in range(dim):
                            for yy1 in range(dim):
                                if (y1 != yy1):
                                    ct += [sum([G[b0][b1][c][y0][y1][z] for b1 in range(dim)]) == sum([G[b0][b1][c][y0][yy1][z] for b1 in range(dim)])]

        # sum_c G_b0b1cy0y1z = sum_c G_b0b1cy0y1z'
        for b0 in range (dim):
            for b1 in range(dim):
                for y0 in range(dim):
                    for y1 in range(dim):
                        for z in range(dim):
                            for zz in range(dim):
                                if (zz != z) : 
                                    ct += [sum([G[b0][b1][c][y0][y1][z] for c in range(dim)]) == sum([G[b0][b1][c][y0][y1][zz] for c in range(dim)])]

        #sum_b0b1c G_b0b1cy0y1z = I 
        for y0 in range(dim):
            for y1 in range(dim):
                for z in range(dim):
                    ct += [sum([G[b0][b1][c][y0][y1][z] for b0 in range(dim) for b1 in range(dim) for c in range(dim)]) == np.identity(dim)]

        #**********************QBER*****************************
        #----------------bob0----------------------------------
        QBERcalculatedBob0 = 0.0  
        for b0 in range(dim):
            for b1 in range(dim):
                for c in range(dim):
                    for x0 in range (dim):
                        for x1 in range(dim):
                            if(b0 !=  x0):
                                QBERcalculatedBob0 += 1/4*cp.real(cp.trace(rho[x0][x1]@G[b0][b1][c][x1][x1][x1]))

        ct += [QBERcalculatedBob0 == QBERBob0]

        #---------bob1------------
        QBERcalculatedBob1 = 0.0
        for b0 in range(dim):
            for b1 in range(dim):
                for c in range(dim):
                    for x0 in range (dim):
                        for x1 in range(dim):
                            if (b1 != x0):
                                QBERcalculatedBob1 += 1/8*cp.real(cp.trace(rho[x0][x1]@G[b0][b1][c][x1][x1][x1]))
            
        ct += [QBERcalculatedBob1 == QBERBob1] 
        
        # ************** QAE **************************
        Q_E = 0.0
        for x0 in range(dim):
            for x1 in range(dim):
                for b0 in range(dim):
                    for b1 in range(dim):
                        for c in range(dim):
                            if c != x0: 
                                Q_E += 1/4*cp.real(cp.trace(rho[x0][x1]@G[b0][b1][c][x1][x1][x1]))


        obj = cp.Minimize(Q_E)
        prob = cp.Problem(obj,ct)
        return prob.solve(solver='mosek',verbose = True)
    

#Generate data at different Q_B1 and Q_B2 values 
Q_B1 = 0.0
Q_B2 = 0.0
Q_E = sdpSolution(Q_B1,Q_B2)
keyrateNumerical = np.min([bE.binaryEntropy(Q_E)-bE.binaryEntropy(Q_B1),bE.binaryEntropy(Q_E)-bE.binaryEntropy(Q_B2)])
print('The numerical key Rate is:',keyrateNumerical)