# Import Libraries
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import pandas as pd
import seaborn as sns

# 1. Load the WiFi 7 Kaggle Dataset
csv_path = '/content/dataset_WIFI7.csv'
df = pd.read_csv(csv_path)

# Automatically locate the S11 column (case-insensitive)
s11_cols = [col for col in df.columns if 's11' in col.lower()]
if not s11_cols:
  raise ValueError(
      f'Could not find an S11 column. Available columns: {list(df.columns)}'
  )

s11_col = s11_cols[0]
print(f"Using column '{s11_col}' for S11 return loss (dB).")

# 2. Convert S11 (dB) into Effective Channel-to-Noise Ratio (CNR)
# N is number of antenna/frequency subchannels to allocate power across
N = 10
s11_db = df[s11_col].dropna().values[:N]

# Convert S11 from dB to linear reflection coefficient squared: |Gamma|^2 = 10^(S11_dB / 10)
reflection_coeff_sq = 10 ** (s11_db / 10.0)

# Clip values slightly below 1.0 to avoid zero/negative efficiency
reflection_coeff_sq = np.clip(reflection_coeff_sq, 0.0, 0.999)

# Mismatch efficiency (fraction of power actually transmitted): 1 - |S11|^2
transmission_efficiency = 1.0 - reflection_coeff_sq

# Assume normalized receiver noise power (N_0 = 0.01 W) to get CNR
noise_power = 0.01
cnr = transmission_efficiency / noise_power

# 3. Water-Filling via Quadratic Programming (QP)
P_total = 5.0  # Total WiFi 7 transmit power budget (Watts)
P_max_per_channel = 1.5  # Max power allowed per subchannel/antenna (Watts)

p = cp.Variable(N)
inverse_cnr = 1.0 / cnr

# QP Objective: Minimize 0.5 * ||p + 1/CNR||_2^2
objective = cp.Minimize(0.5 * cp.sum_squares(p + inverse_cnr))

constraints = [p >= 0, p <= P_max_per_channel, cp.sum(p) == P_total]

problem = cp.Problem(objective, constraints)
problem.solve(solver=cp.OSQP)

# 4. Display Allocation Results
if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
  water_level = p.value + inverse_cnr

  results = pd.DataFrame({
      'Subchannel/Design': range(1, N + 1),
      'S11 (dB)': np.round(s11_db, 2),
      'Tx Efficiency (%)': np.round(transmission_efficiency * 100, 2),
      'Inverse_CNR': np.round(inverse_cnr, 5),
      'Allocated_Power (W)': np.round(p.value, 4),
      'Water_Level': np.round(water_level, 5),
  })

  print(f'\nSolver Status: {problem.status}')
  print(f'Total Power Allocated: {np.sum(p.value):.4f} W / {P_total} W\n')
  print(results.to_string(index=False))
else: 
  print(f'Optimization failed with status: {problem.status}')

# 5. Plot the Allocation
print(f'~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
# Configure plot style
sns.set_theme(style="whitegrid")
plt.figure(figsize=(8, 5))

# Plot Allocated Power vs CNR
sns.scatterplot(
    x=cnr,
    y=p.value,
    s=100,
    color='blue',
    marker='o',
    label='Allocated Power'
)

plt.title('Allocated Power vs. Channel-to-Noise Ratio (CNR)')
plt.xlabel('Channel-to-Noise Ratio (CNR)')
plt.ylabel('Allocated Power (W)')
plt.xlim(left=0)
plt.ylim(-0.1, P_max_per_channel + 0.2)
plt.legend()
plt.tight_layout()
plt.show()
