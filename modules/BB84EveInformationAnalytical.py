import numpy as np 

def EvesMutualInformationAnalytical(QBER):
    return 1/2*Phi(2*(varPhi(QBER)))

def varPhi(x):
    return np.sqrt(x*(1-x))
    
def Phi(x):
    return (1+x)*np.log2(1+x)+(1-x)*np.log2(1-x)