import matplotlib.pyplot as plt
import numpy as np
upper_r = np.array([])
lower_r = np.array([])
meanr = np.array([])
upper_p = np.array([])
lower_p = np.array([])
meanp = np.array([])
labels = np.array([])
label = ['GA', 'PW', 'Funky']
i = 0
j = 0
with open("CI.txt", "r") as F:
    for line in F:
        line = line.strip()
        if(j%3 == 1):
            stuff = []
            for i in range(len(line)):
                if line[i] == 'T':
                    stuff.append(label[i])
            st = '_'.join(stuff)
            if st == "":
                st = "PINN"
            labels = np.append(labels, st)
        if line[0] != '(':
            j = j + 1
            continue
        content = line[1:-1] 
        a, b = content.split(',')
        a = float(a.strip())
        b= float(b.strip())
        if(i%2 == 0):
            meanr = np.append(meanr,(a+b)/2)
            upper_r = np.append(upper_r,b)
            lower_r = np.append(lower_r,a)
        else:
            meanp = np.append(meanp,(a+b)/2)
            upper_p = np.append(upper_p,b)
            lower_p = np.append(lower_p,a)
        i = i+1
        j = j + 1
yerr_r = np.vstack((meanr - lower_r, upper_r - meanr))
plt.errorbar(labels, meanr, yerr=yerr_r, fmt='o', capsize=5, color='black', markersize=6)
plt.xticks(labels, rotation=-45)
plt.savefig("rmse_CI.png")
#plt.show()
yerr_p = np.vstack((meanp - lower_p, upper_p - meanp))
plt.errorbar(labels, meanp, yerr=yerr_p, fmt='o', capsize=5, color='black', markersize=6)
plt.xticks(labels, rotation=-45)
plt.savefig("physloss_CI.png")
