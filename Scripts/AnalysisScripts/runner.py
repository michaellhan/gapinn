import subprocess
subprocess.run(["python", "train.py", "--PW", "--file", "PW.pth", "--label", "Only PW"])
print("First test complete")
subprocess.run(["python", "train.py", "--GA", "--file", "GA.pth", "--label", "Only Ga"])