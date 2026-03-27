import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv('temperature_data.csv')
df = df.dropna(subset=['TMAX'])

y = df['TMAX'].values
t = np.arange(1, len(y) + 1)

# Build M matrix
# Each row is [t², t, 1] for one day
ones = np.ones(len(t))
M = np.column_stack([t**2, t, ones])

# Solve (M^T M)x = M^T b
MTM = M.T @ M
MTb = M.T @ y
x = np.linalg.solve(MTM, MTb)

A, B, C = x
print("Least Squares Solution:")
print(f"A = {A:.4f}")
print(f"B = {B:.4f}")
print(f"C = {C:.4f}")
print(f"\nBest fit parabola: y = {A:.4f}t² + {B:.4f}t + {C:.4f}")

# Verify with numpy polyfit regression
print("\nVerification (numpy.polyfit regression):")
coeffs_verify = np.polyfit(t, y, 2) # 2 = degree of polynomial
A_v, B_v, C_v = coeffs_verify
print(f"A = {A_v:.4f}")
print(f"B = {B_v:.4f}")
print(f"C = {C_v:.4f}")
print(f"\nBest fit parabola: y = {A_v:.4f}t² + {B_v:.4f}t + {C_v:.4f}")

# Finding R²
y_hat = M @ x
r2 = r2_score(y, y_hat)
print(f"R² = {r2:.3f}")

# Plot
plt.figure(figsize=(12, 5))
plt.scatter(t, y, s=4, color='steelblue', alpha=0.5, label='Daily High Temp (°F)')
plt.plot(t, y_hat, color='red', linewidth=2, label=f'Least Squares Parabola (R²={r2:.3f})')
plt.xlabel('Day of Year')
plt.ylabel('Temperature (F)')
plt.title('NYC Daily High Temperatures 2024: Least Squares Parabola Fit')
plt.legend()
plt.tight_layout()
plt.savefig('nyc_temp_fit.png', dpi=150)
plt.show()