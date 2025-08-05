# trains a given model

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import LBFGS
import matplotlib.pyplot as plt
import numpy as np
import math
import pandas as pd
parser = argparse.ArgumentParser(description="parserarg")
parser.add_argument("--funky", type = int, help="Do funky alpha")
parser.add_argument("--GA", type = int, help = "Do GA")
parser.add_argument("--PW", type = int, help = "Do PW")
parser.add_argument("--file", type = str, help = "What to write to")
parser.add_argument("--label", type = str, help = "Label")
parser.add_argument("--recorder", type = str, help = "where to record")
args = parser.parse_args()
with open(args.recorder, "a") as file:
    file.write("\n")
class Generator(nn.Module):
    def __init__(self):  
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(4, 16), # takes in x, y, z, (t-t0)
            nn.Tanh(), # PINNs like tanh over relu
            nn.Linear(16, 8),
            nn.Tanh(),
            nn.Linear(8, 4) # returns u', v', w', p'
        )
    def forward(self, x):
        return self.main(x)

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(8,16), #takes in 30 params that Generator also recived, plus the 29 of either real or generated
            nn.Tanh(), #PINNs like tanh over relu 
            nn.Linear(16,8),
            nn.Tanh(),
            nn.Linear(8,1),
            nn.Sigmoid() # returns a probability of the data being real or generated
        )
    def forward(self, x):
        return self.main(x)

class DiscriminatorLoss(nn.Module): 
    def __init__(self):
        super(DiscriminatorLoss, self).__init__()
    def forward(self, probr, probg):
        #0 is fake, 1 is real
        real_loss = -torch.log(probr).sum()  # Loss for real samples
        fake_loss = -torch.log((1 - probg)).sum()  # Loss for fake samples
        return real_loss + fake_loss

class GeneratorLoss(nn.Module): 
    def __init__(self):
        super(GeneratorLoss, self).__init__()
    def forward(self, probabilities):
            #Punishment from the discrimnator
            #0 is fake, 1 is real- when discriminator says 0, massive loss, but when discriminator says 1, no loss is added
        lg = -torch.log(probabilities).sum()
        return lg

df = pd.read_csv('../../Data/AnalysisData/training5x5.csv')
input = df[['x', 'y', 'z', 't']]
output = df[['u', 'v', 'w', 'p']]
#input.head()

input_tensor = torch.tensor(input.values, dtype=torch.float32)
output_tensor = torch.tensor(output.values, dtype=torch.float32)
#print(input_tensor[0])

tester = pd.read_csv('../../Data/AnalysisData/testing5x5.csv')
testinput = tester[['x','y','z','t']]
testoutput = tester[['u','v','w','p']]
testinput_tensor = torch.tensor(testinput.values, dtype=torch.float32)
testoutput_tensor = torch.tensor(testoutput.values, dtype=torch.float32)

class PhysicsLossGen(nn.Module):
    def __init__(self):
        super(PhysicsLossGen, self).__init__()
    #note: eventually incorprate different reynolds number data in, that way model doesn't fit to singular reynolds number
    def forward(self, datar, dataf, model, omeg, alpha): #data is a tensor of everything 
        lr = torch.mean((dataf - datar) ** 2)
        contloss_list = []
        xloss_list = []
        yloss_list = []
        zloss_list = []
        Re = 20000 #Reynolds number, calculated by UL/v, and U and L are non dimensionalized to 1, v has been non dimensionalized to 5e-5
        for i in range(len(datar)):
            jacobian = torch.autograd.functional.jacobian(model, dataf[i])
            contloss_list.append((jacobian[0][0] + jacobian[1][1] + jacobian[2][2]) ** 2)
            xhess = torch.autograd.functional.hessian(lambda x :model(x)[0], dataf[i])
            yhess = torch.autograd.functional.hessian(lambda x :model(x)[1], dataf[i])
            zhess = torch.autograd.functional.hessian(lambda x :model(x)[2], dataf[i])
            xloss_list.append(
                omeg[i] * (jacobian[0][3] + dataf[i][0] * jacobian[0][0] + 
                dataf[i][1] * jacobian[0][1] + dataf[i][2] * jacobian[0][2] + jacobian[3][0] 
                - 1/Re * (xhess[0][0] + xhess[1][1] + xhess[1][1])) ** 2
                )
            yloss_list.append(
                omeg[i] * (jacobian[1][3] + dataf[i][0] * jacobian[1][0] + 
                dataf[i][1] * jacobian[1][1] + dataf[i][2] * jacobian[1][2] + jacobian[3][1]
                - 1/Re * (yhess[0][0] + yhess[1][1] + yhess[2][2])) ** 2
                )
            zloss_list.append(omeg[i] * (jacobian[2][3] + dataf[i][0] * jacobian[2][0] + 
            dataf[i][1] * jacobian[2][1] + dataf[i][2] * jacobian[2][2] + jacobian[3][2] 
            - 1/Re * (zhess[0][0] + zhess[1][1] + zhess[2][2])) ** 2
        )
        xloss_tensor = torch.tensor(xloss_list, requires_grad= True)
        countloss_tensor = torch.tensor(contloss_list, requires_grad= True)
        yloss_tensor = torch.tensor(yloss_list, requires_grad= True)
        zloss_tensor = torch.tensor(zloss_list, requires_grad= True)
        return alpha * lr + (1-alpha) * (countloss_tensor.sum() + xloss_tensor.sum() + yloss_tensor.sum() + zloss_tensor.sum() )

def update_weights(dataf, datar, e,q, epsln,omeg):
    betas = []
    for i in range(len(omeg)):
        if(torch.mean((dataf[i] - datar) ** 2)*4 <= e):
            betas.append(1)
        else:
            betas.append(-1)
    rho = 0
    c = 0
    for i in range(len(betas)):
        if(betas[i] == -1):
            rho = rho + omeg[i]
            c = c + 1
    alpha = -q*math.log((1-0.999)/0.999)
    if (c !=0) and (rho < (0.999)) and (rho > 0.001):
        alpha = -q*math.log((1-rho)/rho)
    elif (c!=0) and  (rho < 0.001):
        alpha = -q*math.log((1-0.001)/0.001)
    terminate = False
    if ((alpha < epsln)): # No more hard to learn points
        #print(alpha)
        terminate = True
    sums = 0
    for i in range(len(betas)):
        omeg[i] = omeg[i]* math.exp(-alpha*betas[i])
        sums = sums + omeg[i]
    for i in range(len(betas)):
        omeg[i] = omeg[i]/sums
    return omeg, terminate 

def phyloss(dataf, model):
    contloss_list = []
    xloss_list = []
    yloss_list = []
    zloss_list = []
    Re = 20000
    for i in range(len(dataf)):
            jacobian = torch.autograd.functional.jacobian(model, dataf[i])
            contloss_list.append((jacobian[0][0] + jacobian[1][1] + jacobian[2][2]) ** 2)
            xhess = torch.autograd.functional.hessian(lambda x :model(x)[0], dataf[i])
            yhess = torch.autograd.functional.hessian(lambda x :model(x)[1], dataf[i])
            zhess = torch.autograd.functional.hessian(lambda x :model(x)[2], dataf[i])
            xloss_list.append(1/len(dataf) * (jacobian[0][3] + dataf[i][0] * jacobian[0][0] + 
                                                dataf[i][1] * jacobian[0][1] + dataf[i][2] * jacobian[0][2] 
                                                + jacobian[3][0] - 1/Re * (
                                                    xhess[0][0] + xhess[1][1] + xhess[1][1]
                                                )) ** 2)
            yloss_list.append(1/len(dataf) * (jacobian[1][3] + dataf[i][0] * jacobian[1][0] + 
                                                dataf[i][1] * jacobian[1][1] + dataf[i][2] * jacobian[1][2] 
                                                + jacobian[3][1] - 1/Re * (
                                                    yhess[0][0] + yhess[1][1] + yhess[2][2]
                                                )) ** 2)
            zloss_list.append(1/len(dataf) * (jacobian[2][3] + dataf[i][0] * jacobian[2][0] + 
                                                dataf[i][1] * jacobian[2][1] + dataf[i][2] * jacobian[2][2] 
                                                + jacobian[3][2] - 1/Re * (
                                                    zhess[0][0] + zhess[1][1] + zhess[2][2]
                                                )) ** 2)
    xloss_tensor = torch.tensor(xloss_list, requires_grad= True)
    countloss_tensor = torch.tensor(contloss_list, requires_grad= True)
    yloss_tensor = torch.tensor(yloss_list, requires_grad= True)
    zloss_tensor = torch.tensor(zloss_list, requires_grad= True)
    return countloss_tensor.sum() + xloss_tensor.sum() + yloss_tensor.sum() + zloss_tensor.sum()

def rmse(y_true, y_pred):
    return torch.sqrt(torch.mean((y_pred - y_true) ** 2))
print("Starting Training")
generator = Generator()
discriminator = Discriminator()
device = torch.device('cuda')
generator = generator.to(device)
discriminator = discriminator.to(device)
physloss = PhysicsLossGen()
physloss = physloss.to(device)
dloss = DiscriminatorLoss()
dloss = dloss.to(device)
ganloss = GeneratorLoss()
ganloss = ganloss.to(device)
input_tensor      = input_tensor.to(device)
output_tensor     = output_tensor.to(device)
testinput_tensor  = testinput_tensor.to(device)
testoutput_tensor = testoutput_tensor.to(device)
lrate = 0.01
opt_G = torch.optim.Adam(generator.parameters(), lr=lrate)
opt_G2 = torch.optim.LBFGS(generator.parameters(), lr=lrate, max_iter=20)
opt_D = torch.optim.Adam(discriminator.parameters(), lr=7 * lrate)
lr_scheduler = torch.optim.lr_scheduler.StepLR(opt_G, step_size=30, gamma=0.875)
epochs = 50
alpha = 0.1
omeg = [1/len(input_tensor) for i in range(len(input_tensor))]
pw = args.PW
vals = []
pvals = []
ga = args.GA
e = 0.1
funky = False
for i in range(epochs):
    if ga == 1: 
        opt_D.zero_grad()
        with torch.no_grad():
            fake_u_detach = generator(input_tensor) 
        fake_inputs_detach = torch.cat([input_tensor, fake_u_detach], dim = 1)
        real_inputs = torch.cat([input_tensor, output_tensor], dim = 1)
        probf = discriminator(fake_inputs_detach)
        probr = discriminator(real_inputs)
        loss_D = dloss(probr, probf)
        loss_D.backward()
        opt_D.step()
        opt_G.zero_grad()
        probf2 = discriminator(fake_inputs_detach)
        loss_gan = ganloss(probf2)
        loss_gan.backward()
        opt_G.step()
    def closure():
        opt_G2.zero_grad()
        dataf = generator(input_tensor)
        loss_G2 = physloss.forward(datar = output_tensor, dataf = dataf, model =generator, omeg = omeg, alpha = alpha)
        loss_G2.backward()
        return loss_G2
    dataf = generator(input_tensor)
    opt_G2.step(closure)
    if pw == 1:
        omeg, terminate = update_weights(dataf, output_tensor, e, 0.5, -50, omeg)
    e = rmse(testoutput_tensor, generator(testinput_tensor))
    vals.append(e)
    pvals.append(phyloss(dataf, generator))
    e = 1.25 * e
    if (args.funky == 1):
        if (i%30 == 0 and i!=0):
            alpha = alpha * 0.8
    if not funky:
        e = 0.1
    else:
        lr_scheduler.step()
    if (i%5 == 0):
        print(f"After {i} epochs, the rmse on the training dataset is {rmse(output_tensor, generator(input_tensor))} the rmse on the testing dataset is {rmse(testoutput_tensor, generator(testinput_tensor))}")
torch.save(generator.state_dict(), args.file)
clean_rvals = []
clean_rvals = clean_rvals + [
        v.detach().cpu().item() if isinstance(v, torch.Tensor) else float(v)
        for v in vals
    ]
clean_pvals = []
clean_pvals = clean_pvals + [
        v.detach().cpu().item() if isinstance(v, torch.Tensor) else float(v)
        for v in pvals
    ]
#failsafe
print(clean_rvals)
print(clean_pvals)
#end failsafe
r = str(clean_rvals)
p = str(clean_pvals)
with open(args.recorder, "a") as file:
    file.write(args.label)
    file.write("\n")
    file.write(r)
    file.write("\n")
    file.write("Phyloss\n")
    file.write(p)
    file.write("\n")

