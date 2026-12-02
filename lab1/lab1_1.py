
import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt

plt.rcParams['axes.grid'] = True

x1 = np.linspace(0, 10, 100)

triMF = fuzz.trimf(x1, [2, 4, 9])
trapMF = fuzz.trapmf(x1, [1, 3, 5, 7])

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].plot(x1, triMF)
axes[1].plot(x1, trapMF)

axes[0].set_title('Triangular MF')
axes[1].set_title('Trapezoid MF')

for ax in axes:
    ax.set_xlabel('x')
    ax.set_ylabel('Membership degree')
    ax.set_ylim(-0.05, 1.05)

plt.tight_layout()
plt.savefig('lab1_1.png', dpi=300)

plt.show()


# 2.

x2 = np.linspace(-40, 40, 100)

gauss = fuzz.gaussmf(x2, 13, 7)

gauss21 = fuzz.gauss2mf(x2, -4, 1, 6, 3)
gauss22 = fuzz.gauss2mf(x2, 13, 6, 23, 5)
gauss23 = fuzz.gauss2mf(x2, 4, 4, 6, 4)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].plot(x2, gauss, label="Gaussian MF")

axes[1].plot(x2, gauss21, label="[-4, 1, 6, 3]")
axes[1].plot(x2, gauss22, label="[13, 6, 23, 5]")
axes[1].plot(x2, gauss23, label="[4, 4, 6, 4]")

axes[0].set_title("Gaussian MF")
axes[1].set_title("Gaussian two-combined MF")

for ax in axes:
    ax.set_xlabel("x")
    ax.set_ylabel("Membership degree")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.savefig("lab1_2.png", dpi=300)
plt.show()

# 3

x3 = np.linspace(-5, 15, 200)

bellMF = fuzz.gbellmf(x3, 3, 2, 5)

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(x3, bellMF, label="a=3, b=2, c=5")

ax.set_title("Generalized Bell MF")
ax.set_xlabel("x")
ax.set_ylabel("Membership degree")
ax.set_ylim(-0.05, 1.05)
ax.legend()
ax.grid(True)

plt.tight_layout()
plt.savefig("lab1_3.png", dpi=300)
plt.show()


# 4

x4 = np.linspace(-10, 10, 200)

sigMF = fuzz.sigmf(x4, 0, 1)

dsigMF = fuzz.dsigmf(x4, -4, 2, 4, 2)

psigMF = fuzz.psigmf(x4, -4, 2, 4, -0.8)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].plot(x4, sigMF)
axes[1].plot(x4, dsigMF)
axes[2].plot(x4, psigMF)

axes[0].set_title("Sigmoid MF")
axes[1].set_title("Difference of Sigmoid MFs")
axes[2].set_title("Product of Sigmoid MFs")

for ax in axes:
    ax.set_xlabel("x")
    ax.set_ylabel("Membership degree")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True)

plt.tight_layout()
plt.savefig("lab1_4.png", dpi=300)
plt.show()


# 5

x5 = np.linspace(0, 20, 200)

zMF = fuzz.zmf(x5, 4, 12)

piMF = fuzz.pimf(x5, 2, 6, 12, 17)

sMF = fuzz.smf(x5, 6, 14)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].plot(x5, zMF)
axes[1].plot(x5, piMF)
axes[2].plot(x5, sMF)

axes[0].set_title("Z-shaped MF")
axes[1].set_title("PI-shaped MF")
axes[2].set_title("S-shaped MF")

for ax in axes:
    ax.set_xlabel("x")
    ax.set_ylabel("Membership degree")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True)

plt.tight_layout()
plt.savefig("lab1_5.png", dpi=300)
plt.show()


# 6

x6 = np.linspace(0, 20, 200)

A = fuzz.gaussmf(x6, 7, 3)
B = fuzz.gaussmf(x6, 13, 3)

intersectionMF = np.fmin(A, B)
unionMF = np.fmax(A, B)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].plot(x6, A, "--", label="Set A")
axes[0].plot(x6, B, "--", label="Set B")
axes[0].plot(x6, intersectionMF, linewidth=2,
             label="Intersection (AND)")

axes[1].plot(x6, A, "--", label="Set A")
axes[1].plot(x6, B, "--", label="Set B")
axes[1].plot(x6, unionMF, linewidth=2,
             label="Union (OR)")

axes[0].set_title("Min Operation (AND)")
axes[1].set_title("Max Operation (OR)")

for ax in axes:
    ax.set_xlabel("x")
    ax.set_ylabel("Membership degree")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.savefig("lab1_6.png", dpi=300)
plt.show()


# 7

probIntersectionMF = A * B
probUnionMF = A + B - A * B

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].plot(x6, A, "--", label="Set A")
axes[0].plot(x6, B, "--", label="Set B")
axes[0].plot(x6, probIntersectionMF, linewidth=2,
             label="Probabilistic AND")

axes[1].plot(x6, A, "--", label="Set A")
axes[1].plot(x6, B, "--", label="Set B")
axes[1].plot(x6, probUnionMF, linewidth=2,
             label="Probabilistic OR")

axes[0].set_title("Probabilistic Intersection (AND)")
axes[1].set_title("Probabilistic Union (OR)")

for ax in axes:
    ax.set_xlabel("x")
    ax.set_ylabel("Membership degree")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.savefig("lab1_7.png", dpi=300)
plt.show()


# 8

complementMF = 1 - A

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(x6, A, "--", label="Set A")
ax.plot(x6, complementMF, linewidth=2,
        label="Complement (NOT A)")

ax.set_title("Fuzzy Set Complement (NOT)")
ax.set_xlabel("x")
ax.set_ylabel("Membership degree")
ax.set_ylim(-0.05, 1.05)
ax.legend()
ax.grid(True)

plt.tight_layout()
plt.savefig("lab1_8.png", dpi=300)
plt.show()
