# runs everything: trains all 8 models, generates confidence intervals

# DON'T TOUCH NOTHING CHANGED NOTHING WORKS

'''
import subprocess
with open("data/rmses.txt", "w") as Fi:
    Fi.write("")
with open("data/CI.txt", "w") as Fi:
    Fi.write("GA, PW, Funky\n")
for G in range(2):
    for P in range(2):
        for F in range(2):
            if ((G == 0) and (P==0) and (F==0)):
                continue
            print(f"{G} {P} {F}")
            label = []
            if(G == 1):
                label.append("GA")
            if(P == 1):
                label.append("PW")
            if (F==1):
                label.append("Funky")
            if(len(label) == 0):
                label.append("PINN")
            label = '_'.join(label)
            label = label + "2"
            with open("CI2.txt","a") as Fi:
                if(G==0):
                    Fi.write("F")
                else:
                    Fi.write("T")
                if(P==0):
                    Fi.write("F")
                else:
                    Fi.write("T")
                if(F==0):
                    Fi.write("F")
                else:
                    Fi.write("T")
                Fi.write("\n")
            f = label + ".pth"
            subprocess.run(["python", "train.py","--funky", str(F), "--GA", str(G), "--PW", str(P), "--file", f, "--label", label,"--recorder", "data/rmses.txt"])
            subprocess.run(["python", "bootstrap.py", "--model", f, "--file", "CI2.txt"])
subprocess.run(["python", "plotter.py", "--fread", "CI2.txt", "--rw", "rmse_CI2.png", "-pw", "phyloss_CI2.png"])
'''