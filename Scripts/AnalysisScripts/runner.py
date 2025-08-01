import subprocess
subprocess.run(["python", "train.py", "--funky", "--PW" ,"--file", "funky_PW.pth", "--label", "No GA"])
print("First test complete")
subprocess.run(["python", "train.py", "--funky", "--GA", "--file", "funky_GA.pth", "--label", "No PW"])
print("Second test complete")
subprocess.run(["python", "train.py", "--funky", "--file", "funky_PINN.pth", "--label", "Just Funky"])
print("Third test complete")
subprocess.run(["python", "train.py", "--PW", "--file", "PW.pth", "--label", "Only PW"])
print("Fourth test complete")