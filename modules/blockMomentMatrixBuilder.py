import numpy as np
import cvxpy as cp 
def MomentMatrixBuilder(S,rank_1,orthogonal,dim):
    #We'll assume all operators in S are PSD and so also Hermitian 
    size = len(S) + 1 
    variableList = []
    for i in range(size):
        variableList += [[]]
        for j in range(size):
            variableList[i] += [cp.Variable((dim,dim),complex=True)]

    # variableList[0][0] = identity
    variableList[0][0] = np.identity(dim)

    # Operators are  hermitian
    for i in range(size):
        variableList[i][0] = variableList[0][i] #needed? 

    #Rank 1 operators
    for i in range(len(rank_1)):
        variableList[rank_1[i]][rank_1[i]] = variableList[0][rank_1[i]]
    
    #Orthogonal 
    for i in range(len(orthogonal)):
        if len(orthogonal[i])>2:
            raise Exception("Orthogonal must come in pairs")
        
        variableList[orthogonal[i][0]][orthogonal[i][1]] = np.zeros([dim,dim])
        variableList[orthogonal[i][1]][orthogonal[i][0]] = np.zeros([dim,dim])

    blockMoM = cp.bmat(variableList)

    ct = []
    # Block matrix is positive definite
    ct += [blockMoM >> 0]
    ct += [blockMoM.H == blockMoM]

    # Diagonal blocks are postive definite 
    for i in range(1,size):
        #ct += [variableList[i][i].H == variableList[i][i]]  
        ct += [variableList[i][i] >> 0]      

    # All Operators are positive semi definite
    for i in range(1,size):
        ct += [variableList[0][i].H == variableList[0][i]]
        ct += [variableList[0][i] >> 0] 

    #Tr(AB) >= 0 if A and B PSD
    for i in range(1,size):
        for j in range(1,size):
            ct += [cp.real(cp.trace(variableList[i][j])) >= 0.0]
            ct += [cp.imag(cp.trace(variableList[i][j])) == 0.0]

    # Trace is cyclical and all matrices are PSD
    for i in range(size):
        for j in range(size):
            ct += [cp.trace(variableList[i][j]) == cp.trace(variableList[j][i])]

    return [blockMoM,variableList,ct] 