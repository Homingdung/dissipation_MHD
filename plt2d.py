import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("output/data.csv")

plt.plot(df["t"], df["energy"], label="Energy")
plt.plot(df["t"], df["mean_sq_potential"], label="Mean square potential")
plt.plot(df["t"], df["cross_helicity"], label="cross helicity")

plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
#plt.grid(True)

plt.savefig("output/monitor.png", dpi=300)
plt.show()

