# generates confidence intervals

import argparse
import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn as nn
parser = argparse.ArgumentParser(description="parserarg")
parser.add_argument("--size", type = int, help = "How large it is", default = 75)
parser.add_argument("--model", type = str, help = "Which model to use", default = "models/GA.pth")
parser.add_argument("--dataset", type=str, help="Which dataset to pull data from", default="data/testing5x5.csv")
parser.add_argument("--CL", type = float, help = "Confidence Level", default = 0.95)
parser.add_argument(
    "--device",
    type=str,
    choices=["auto", "cuda", "mps", "cpu"],
    default="auto",
    help="‘auto’ picks mps on macOS, cuda on Windows/Linux, else CPU"
)
parser.add_argument("--file", type = str, help = "-", default = "data/confidence.txt")
args = parser.parse_args()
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
def rmse(y_true, y_pred):
    return torch.sqrt(torch.mean((y_pred - y_true) ** 2))
def phyloss(dataf, model):
    contloss_list = []
    xloss_list = []
    yloss_list = []
    zloss_list = []
    Re = 20000
    jacobian = torch.autograd.functional.jacobian(model, dataf)
    contloss_list.append(1/len(dataf)*(jacobian[0][0] + jacobian[1][1] + jacobian[2][2]) ** 2)
    xhess = torch.autograd.functional.hessian(lambda x :model(x)[0], dataf)
    yhess = torch.autograd.functional.hessian(lambda x :model(x)[1], dataf)
    zhess = torch.autograd.functional.hessian(lambda x :model(x)[2], dataf)
    xloss_list.append(1/len(dataf) * (jacobian[0][3] + dataf[0] * jacobian[0][0] + 
                                        dataf[1] * jacobian[0][1] + dataf[2] * jacobian[0][2] 
                                        + jacobian[3][0] - 1/Re * (
                                            xhess[0][0] + xhess[1][1] + xhess[1][1]
                                        )) ** 2)
    yloss_list.append(1/len(dataf) * (jacobian[1][3] + dataf[0] * jacobian[1][0] + 
                                        dataf[1] * jacobian[1][1] + dataf[2] * jacobian[1][2] 
                                        + jacobian[3][1] - 1/Re * (
                                            yhess[0][0] + yhess[1][1] + yhess[2][2]
                                        )) ** 2)
    zloss_list.append(1/len(dataf) * (jacobian[2][3] + dataf[0] * jacobian[2][0] + 
                                        dataf[1] * jacobian[2][1] + dataf[2] * jacobian[2][2] 
                                        + jacobian[3][2] - 1/Re * (
                                            zhess[0][0] + zhess[1][1] + zhess[2][2]
                                        )) ** 2)
    xloss_tensor = torch.tensor(xloss_list, requires_grad= True)
    countloss_tensor = torch.tensor(contloss_list, requires_grad= True)
    yloss_tensor = torch.tensor(yloss_list, requires_grad= True)
    zloss_tensor = torch.tensor(zloss_list, requires_grad= True)
    return countloss_tensor.sum() + xloss_tensor.sum() + yloss_tensor.sum() + zloss_tensor.sum()
df = pd.read_csv(args.dataset)
df = df.sample(n = args.size)
input = df[['x', 'y', 'z', 't']]
output = df[['u', 'v', 'w', 'p']]

if args.device == "auto":
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
else:
    device = torch.device(args.device)
print(f"Using device: {device}")

input_tensor = torch.tensor(input.values, dtype=torch.float32)
input_tensor = input_tensor.to(device)
output_tensor = torch.tensor(output.values, dtype=torch.float32)
output_tensor = output_tensor.to(device)
model = Generator()
state_dict = torch.load(args.model, map_location=device)
model.load_state_dict(state_dict)
model = model.to(device)
rse = []
phyl = []
for i in range(args.size):
    k = model(input_tensor[i])
    rse.append(rmse(output_tensor[i], k).item())
    phyl.append(phyloss(k, model).detach().item())
rmean = np.mean(rse)
pmean = np.mean(phyl)
rsem = stats.sem(rse)
psem = stats.sem(phyl)
rci = stats.t.interval(args.CL, df=args.size-1, loc=rmean, scale=rsem)
pci = stats.t.interval(args.CL, df=args.size-1, loc=pmean, scale=psem)
with open(args.file, "a") as F:
    F.write(str(rci))
    F.write("\n")
    F.write(str(pci))
    F.write("\n")