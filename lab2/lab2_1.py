
import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt

plt.rcParams["axes.grid"] = True

# 1

def y_function(x):
    return np.cos(x) / x - np.sin(x) / x**2


def z_function(x, y):
    return np.sin(x / 2) + y * np.sin(x)


x_values = np.linspace(0.1, 5, 1000)

y_values = y_function(x_values)
z_values = z_function(x_values, y_values)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].plot(x_values, y_values)
axes[0].set_title("Y-function")
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")

axes[1].plot(x_values, z_values)
axes[1].set_title("Z-function")
axes[1].set_xlabel("x")
axes[1].set_ylabel("z")

plt.tight_layout()
plt.savefig("lab2_1.png", dpi=300)
plt.show()

# Var

print("X range:", x_values.min(), x_values.max())
print("Y range:", y_values.min(), y_values.max())
print("Z range:", z_values.min(), z_values.max())



# 2

# Input variable ranges
x_min, x_max = x_values.min(), x_values.max()
y_min, y_max = y_values.min(), y_values.max()

# Calculate the output range for all combinations
# of independent input variables

X_grid, Y_grid = np.meshgrid(
    np.linspace(x_min, x_max, 500),
    np.linspace(y_min, y_max, 500)
)

Z_grid = z_function(X_grid, Y_grid)

z_min, z_max = Z_grid.min(), Z_grid.max()

# Membership function centers
x_centers = np.linspace(x_min, x_max, 6)
y_centers = np.linspace(y_min, y_max, 6)
z_centers = np.linspace(z_min, z_max, 9)

# Universes of discourse
x_universe = np.linspace(x_min, x_max, 1000)
y_universe = np.linspace(y_min, y_max, 1000)
z_universe = np.linspace(z_min, z_max, 1000)


# Function for creating triangular MFs
def create_triangular_mfs(universe, centers):

    step = centers[1] - centers[0]

    membership_functions = []

    for center in centers:

        mf = fuzz.trimf(
            universe,
            [center - step, center, center + step]
        )

        membership_functions.append(mf)

    return np.array(membership_functions)


# Create membership functions
x_triMF = create_triangular_mfs(
    x_universe, x_centers
)

y_triMF = create_triangular_mfs(
    y_universe, y_centers
)

z_triMF = create_triangular_mfs(
    z_universe, z_centers
)


# Visualization
fig, axes = plt.subplots(3, 1, figsize=(12, 12))

for i, mf in enumerate(x_triMF):
    axes[0].plot(
        x_universe, mf, label=f"mx{i + 1}"
    )

for i, mf in enumerate(y_triMF):
    axes[1].plot(
        y_universe, mf, label=f"my{i + 1}"
    )

for i, mf in enumerate(z_triMF):
    axes[2].plot(
        z_universe, mf, label=f"mz{i + 1}"
    )

axes[0].set_title(
    "X Triangular Membership Functions"
)

axes[1].set_title(
    "Y Triangular Membership Functions"
)

axes[2].set_title(
    "Z Triangular Membership Functions"
)

axes[0].set_xlabel("x")
axes[1].set_xlabel("y")
axes[2].set_xlabel("z")

for ax in axes:

    ax.set_ylabel("Membership degree")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper center", ncol=9)
    ax.grid(True)

plt.tight_layout()
plt.savefig("lab2_2.png", dpi=300)
plt.show()


# Output variable ranges
print("\nVARIABLE RANGES")

print(f"X range: [{x_min:.6f}; {x_max:.6f}]")
print(f"Y range: [{y_min:.6f}; {y_max:.6f}]")
print(f"Z range: [{z_min:.6f}; {z_max:.6f}]")


# Membership function centers
print("\nMEMBERSHIP FUNCTION CENTERS")

print("X centers:", x_centers)
print("Y centers:", y_centers)
print("Z centers:", z_centers)

# 3

# Table of function values
value_table = np.zeros((6, 6))

# Table of output membership function indices
rule_table = np.zeros((6, 6), dtype=int)

for j, y_center in enumerate(y_centers):
    for i, x_center in enumerate(x_centers):

        # Calculate reference function value
        z_value = z_function(x_center, y_center)

        value_table[j, i] = z_value

        # Calculate membership degrees
        membership_degrees = [
            fuzz.interp_membership(z_universe, mf, z_value)
            for mf in z_triMF
        ]

        # Select output membership function
        rule_table[j, i] = np.argmax(membership_degrees) + 1


# ---------- PREPARE TABLE DATA ----------

# Numeric value table
value_table_data = []

value_header = ["y / x"] + [f"{x:.3f}" for x in x_centers]
value_table_data.append(value_header)

for j, y_center in enumerate(y_centers):
    row = [f"{y_center:.3f}"] + [f"{value_table[j, i]:.3f}" for i in range(6)]
    value_table_data.append(row)

# Rule term table
rule_table_data = []

rule_header = ["y / x"] + [f"mx{i+1}" for i in range(6)]
rule_table_data.append(rule_header)

for j in range(6):
    row = [f"my{j+1}"] + [f"mz{rule_table[j, i]}" for i in range(6)]
    rule_table_data.append(row)


# ---------- SAVE TABLES AS IMAGE ----------

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

axes[0].axis("off")
axes[1].axis("off")

table1 = axes[0].table(
    cellText=value_table_data,
    loc="center",
    cellLoc="center"
)

table1.auto_set_font_size(False)
table1.set_fontsize(9)
table1.scale(1.2, 1.6)

axes[0].set_title(
    "Table 2.2 – Values of Output Function z(x, y)",
    fontsize=12,
    pad=20
)

table2 = axes[1].table(
    cellText=rule_table_data,
    loc="center",
    cellLoc="center"
)

table2.auto_set_font_size(False)
table2.set_fontsize(10)
table2.scale(1.2, 1.8)

axes[1].set_title(
    "Table 2.3 – Correspondence of Input and Output Terms",
    fontsize=12,
    pad=20
)

plt.tight_layout()
plt.savefig("lab2_3_tables.png", dpi=300, bbox_inches="tight")
plt.show()


# ---------- GENERATE FUZZY RULES ----------

fuzzy_rules = []

rule_number = 1

for j in range(6):
    for i in range(6):

        rule_text = (
            f"{rule_number}. IF x is mx{i + 1} "
            f"AND y is my{j + 1} "
            f"THEN z is mz{rule_table[j, i]}"
        )

        fuzzy_rules.append(rule_text)
        rule_number += 1


# ---------- SAVE FUZZY RULES AS IMAGE ----------

fig, ax = plt.subplots(figsize=(16, 12))
ax.axis("off")

left_column = "\n".join(fuzzy_rules[:18])
right_column = "\n".join(fuzzy_rules[18:])

ax.text(
    0.02, 0.98, left_column,
    transform=ax.transAxes,
    fontsize=10,
    va="top",
    ha="left",
    family="monospace"
)

ax.text(
    0.52, 0.98, right_column,
    transform=ax.transAxes,
    fontsize=10,
    va="top",
    ha="left",
    family="monospace"
)

ax.set_title(
    "Figure 2.3 – Fuzzy Rule Base (36 Rules)",
    fontsize=14,
    pad=20
)

plt.tight_layout()
plt.savefig("lab2_3_rules.png", dpi=300, bbox_inches="tight")
plt.show()

# 4

z_model_tri = []

for x_val, y_val in zip(x_values, y_values):

    # Membership degrees for input x
    x_degrees = [
        fuzz.interp_membership(x_universe, mf, x_val)
        for mf in x_triMF
    ]

    # Membership degrees for input y
    y_degrees = [
        fuzz.interp_membership(y_universe, mf, y_val)
        for mf in y_triMF
    ]

    # Aggregated output membership function
    aggregated_output = np.zeros_like(z_universe)

    # Mamdani inference based on 36 rules
    for j in range(6):
        for i in range(6):

            activation = min(x_degrees[i], y_degrees[j])

            output_mf_index = rule_table[j, i] - 1
            clipped_output = np.fmin(
                activation,
                z_triMF[output_mf_index]
            )

            aggregated_output = np.fmax(
                aggregated_output,
                clipped_output
            )

    # Defuzzification
    if np.sum(aggregated_output) == 0:
        z_out = 0
    else:
        z_out = fuzz.defuzz(
            z_universe,
            aggregated_output,
            "centroid"
        )

    z_model_tri.append(z_out)

z_model_tri = np.array(z_model_tri)

# Relative error calculation
relative_error_tri = (
    np.abs((z_values + 1) - (z_model_tri + 1)) /
    np.abs(z_values + 1)
) * 100

mean_relative_error_tri = np.mean(relative_error_tri)

print("\nTRIANGULAR MODEL RESULTS")
print(f"Mean relative error: {mean_relative_error_tri:.6f} %")


# ---------- VISUALIZATION ----------

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Real and modeled functions
axes[0].plot(
    x_values, z_values,
    label="Reference z(x, y)",
    linewidth=2
)

axes[0].plot(
    x_values, z_model_tri,
    label="Fuzzy model (triangular MF)",
    linestyle="--",
    linewidth=2
)

axes[0].set_title(
    "Reference and Fuzzy Modeled Function"
)

axes[0].set_xlabel("x")
axes[0].set_ylabel("z")
axes[0].legend()
axes[0].grid(True)

# Relative error
axes[1].plot(
    x_values,
    relative_error_tri,
    label="Relative error (%)"
)

axes[1].set_title(
    "Relative Modeling Error"
)

axes[1].set_xlabel("x")
axes[1].set_ylabel("Error, %")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("lab2_4_triangular_model.png", dpi=300)
plt.show()


# ---------- SAVE ERROR TABLE AS IMAGE ----------

sample_indices = np.linspace(
    0,
    len(x_values) - 1,
    15,
    dtype=int
)

error_table_data = [["x", "Reference z", "Modeled z", "Relative error, %"]]

for idx in sample_indices:
    error_table_data.append([
        f"{x_values[idx]:.3f}",
        f"{z_values[idx]:.6f}",
        f"{z_model_tri[idx]:.6f}",
        f"{relative_error_tri[idx]:.6f}"
    ])

fig, ax = plt.subplots(figsize=(12, 6))
ax.axis("off")

table = ax.table(
    cellText=error_table_data,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.2, 1.6)

ax.set_title(
    "Table 2.4 – Sample Results of Triangular Fuzzy Modeling",
    fontsize=12,
    pad=20
)

plt.tight_layout()
plt.savefig("lab2_4_triangular_table.png", dpi=300, bbox_inches="tight")
plt.show()

# 5. 

# ---------- CREATE MEMBERSHIP FUNCTIONS ----------

def create_trapezoidal_mfs(universe, centers):

    step = centers[1] - centers[0]

    membership_functions = []

    for center in centers:

        mf = fuzz.trapmf(
            universe,
            [
                center - step,
                center - 0.25 * step,
                center + 0.25 * step,
                center + step
            ]
        )

        membership_functions.append(mf)

    return np.array(membership_functions)


x_trapMF = create_trapezoidal_mfs(
    x_universe, x_centers
)

y_trapMF = create_trapezoidal_mfs(
    y_universe, y_centers
)

z_trapMF = create_trapezoidal_mfs(
    z_universe, z_centers
)


# ---------- VISUALIZATION OF MEMBERSHIP FUNCTIONS ----------

fig, axes = plt.subplots(3, 1, figsize=(12, 12))

for i, mf in enumerate(x_trapMF):
    axes[0].plot(
        x_universe, mf, label=f"mx{i + 1}"
    )

for i, mf in enumerate(y_trapMF):
    axes[1].plot(
        y_universe, mf, label=f"my{i + 1}"
    )

for i, mf in enumerate(z_trapMF):
    axes[2].plot(
        z_universe, mf, label=f"mz{i + 1}"
    )

axes[0].set_title(
    "X Trapezoidal Membership Functions"
)

axes[1].set_title(
    "Y Trapezoidal Membership Functions"
)

axes[2].set_title(
    "Z Trapezoidal Membership Functions"
)

axes[0].set_xlabel("x")
axes[1].set_xlabel("y")
axes[2].set_xlabel("z")

for ax in axes:

    ax.set_ylabel("Membership degree")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper center", ncol=9)
    ax.grid(True)

plt.tight_layout()
plt.savefig("lab2_5_trapezoidal_mf.png", dpi=300)
plt.show()


# ---------- RULE BASE GENERATION ----------

rule_table_trap = np.zeros((6, 6), dtype=int)

for j, y_center in enumerate(y_centers):

    for i, x_center in enumerate(x_centers):

        z_value = z_function(x_center, y_center)

        membership_degrees = [
            fuzz.interp_membership(
                z_universe, mf, z_value
            )
            for mf in z_trapMF
        ]

        rule_table_trap[j, i] = (
            np.argmax(membership_degrees) + 1
        )


# ---------- RULE TABLE VISUALIZATION ----------

rule_table_trap_data = [
    ["y / x"] + [f"mx{i + 1}" for i in range(6)]
]

for j in range(6):

    rule_table_trap_data.append(
        [f"my{j + 1}"] +
        [
            f"mz{rule_table_trap[j, i]}"
            for i in range(6)
        ]
    )

fig, ax = plt.subplots(figsize=(12, 5))

ax.axis("off")

table = ax.table(
    cellText=rule_table_trap_data,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.1, 1.8)

ax.set_title(
    "Trapezoidal Membership Function Rule Table",
    fontsize=14,
    pad=20
)

plt.tight_layout()

plt.savefig(
    "lab2_5_trapezoidal_rules.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------- MAMDANI FUZZY INFERENCE ----------

z_model_trap = []

for x_val, y_val in zip(x_values, y_values):

    x_degrees = [
        fuzz.interp_membership(
            x_universe, mf, x_val
        )
        for mf in x_trapMF
    ]

    y_degrees = [
        fuzz.interp_membership(
            y_universe, mf, y_val
        )
        for mf in y_trapMF
    ]

    aggregated_output = np.zeros_like(z_universe)

    for j in range(6):

        for i in range(6):

            activation = min(
                x_degrees[i],
                y_degrees[j]
            )

            output_mf_index = (
                rule_table_trap[j, i] - 1
            )

            clipped_output = np.fmin(
                activation,
                z_trapMF[output_mf_index]
            )

            aggregated_output = np.fmax(
                aggregated_output,
                clipped_output
            )

    # Centroid defuzzification

    if np.sum(aggregated_output) == 0:

        z_out = 0

    else:

        z_out = fuzz.defuzz(
            z_universe,
            aggregated_output,
            "centroid"
        )

    z_model_trap.append(z_out)

z_model_trap = np.array(z_model_trap)


# ---------- ERROR CALCULATION ----------

relative_error_trap = (
    np.abs(z_values - z_model_trap) /
    np.abs(z_values + 1)
) * 100

mean_relative_error_trap = np.mean(
    relative_error_trap
)

print("\nTRAPEZOIDAL MODEL RESULTS")

print(
    f"Mean relative error: "
    f"{mean_relative_error_trap:.6f} %"
)


# ---------- MODEL VISUALIZATION ----------

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

axes[0].plot(
    x_values,
    z_values,
    label="Reference z(x, y)",
    linewidth=2
)

axes[0].plot(
    x_values,
    z_model_trap,
    label="Fuzzy model (trapezoidal MF)",
    linestyle="--",
    linewidth=2
)

axes[0].set_title(
    "Reference and Trapezoidal Fuzzy Model"
)

axes[0].set_xlabel("x")
axes[0].set_ylabel("z")
axes[0].legend()
axes[0].grid(True)


# Relative error graph

axes[1].plot(
    x_values,
    relative_error_trap,
    label="Relative error (%)"
)

axes[1].axhline(
    mean_relative_error_trap,
    linestyle="--",
    color="red",
    label=f"Mean error: {mean_relative_error_trap:.4f}%"
)

axes[1].set_title(
    "Relative Modeling Error"
)

axes[1].set_xlabel("x")
axes[1].set_ylabel("Error, %")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    "lab2_5_trapezoidal_model.png",
    dpi=300
)

plt.show()


# ---------- ERROR TABLE VISUALIZATION ----------

sample_indices = np.linspace(
    0,
    len(x_values) - 1,
    15,
    dtype=int
)

error_table_trap_data = [
    ["x", "Reference z", "Modeled z", "Relative error, %"]
]

for idx in sample_indices:

    error_table_trap_data.append([
        f"{x_values[idx]:.3f}",
        f"{z_values[idx]:.6f}",
        f"{z_model_trap[idx]:.6f}",
        f"{relative_error_trap[idx]:.6f}"
    ])

error_table_trap_data.append([
    "Mean error",
    "-",
    "-",
    f"{mean_relative_error_trap:.6f}"
])

fig, ax = plt.subplots(figsize=(12, 7))

ax.axis("off")

table = ax.table(
    cellText=error_table_trap_data,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.1, 1.5)

ax.set_title(
    "Results of Trapezoidal Fuzzy Modeling",
    fontsize=14,
    pad=20
)

plt.tight_layout()

plt.savefig(
    "lab2_5_trapezoidal_table.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# 6. Fuzzy Modeling with Gaussian Membership Functions

# ---------- CREATE MEMBERSHIP FUNCTIONS ----------

def create_gaussian_mfs(universe, centers):

    step = centers[1] - centers[0]
    sigma = step / 2

    membership_functions = []

    for center in centers:

        mf = fuzz.gaussmf(
            universe,
            center,
            sigma
        )

        membership_functions.append(mf)

    return np.array(membership_functions)


x_gaussMF = create_gaussian_mfs(
    x_universe, x_centers
)

y_gaussMF = create_gaussian_mfs(
    y_universe, y_centers
)

z_gaussMF = create_gaussian_mfs(
    z_universe, z_centers
)


# ---------- MEMBERSHIP FUNCTION VISUALIZATION ----------

fig, axes = plt.subplots(3, 1, figsize=(12, 12))

for i, mf in enumerate(x_gaussMF):
    axes[0].plot(
        x_universe, mf, label=f"mx{i + 1}"
    )

for i, mf in enumerate(y_gaussMF):
    axes[1].plot(
        y_universe, mf, label=f"my{i + 1}"
    )

for i, mf in enumerate(z_gaussMF):
    axes[2].plot(
        z_universe, mf, label=f"mz{i + 1}"
    )

axes[0].set_title(
    "X Gaussian Membership Functions"
)

axes[1].set_title(
    "Y Gaussian Membership Functions"
)

axes[2].set_title(
    "Z Gaussian Membership Functions"
)

axes[0].set_xlabel("x")
axes[1].set_xlabel("y")
axes[2].set_xlabel("z")

for ax in axes:

    ax.set_ylabel("Membership degree")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper center", ncol=9)
    ax.grid(True)

plt.tight_layout()

plt.savefig(
    "lab2_6_gaussian_mf.png",
    dpi=300
)

plt.close()


# ---------- RULE BASE GENERATION ----------

rule_table_gauss = np.zeros((6, 6), dtype=int)

for j, y_center in enumerate(y_centers):

    for i, x_center in enumerate(x_centers):

        z_value = z_function(x_center, y_center)

        membership_degrees = [
            fuzz.interp_membership(
                z_universe, mf, z_value
            )
            for mf in z_gaussMF
        ]

        rule_table_gauss[j, i] = (
            np.argmax(membership_degrees) + 1
        )


# ---------- RULE TABLE VISUALIZATION ----------

rule_table_gauss_data = [
    ["y / x"] + [f"mx{i + 1}" for i in range(6)]
]

for j in range(6):

    rule_table_gauss_data.append(
        [f"my{j + 1}"] +
        [
            f"mz{rule_table_gauss[j, i]}"
            for i in range(6)
        ]
    )

fig, ax = plt.subplots(figsize=(12, 5))

ax.axis("off")

table = ax.table(
    cellText=rule_table_gauss_data,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.1, 1.8)

ax.set_title(
    "Gaussian Membership Function Rule Table",
    fontsize=14,
    pad=20
)

plt.tight_layout()

plt.savefig(
    "lab2_6_gaussian_rules.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ---------- MAMDANI FUZZY INFERENCE ----------

z_model_gauss = []

for x_val, y_val in zip(x_values, y_values):

    x_degrees = [
        fuzz.interp_membership(
            x_universe, mf, x_val
        )
        for mf in x_gaussMF
    ]

    y_degrees = [
        fuzz.interp_membership(
            y_universe, mf, y_val
        )
        for mf in y_gaussMF
    ]

    aggregated_output = np.zeros_like(z_universe)

    for j in range(6):

        for i in range(6):

            activation = min(
                x_degrees[i],
                y_degrees[j]
            )

            output_mf_index = (
                rule_table_gauss[j, i] - 1
            )

            clipped_output = np.fmin(
                activation,
                z_gaussMF[output_mf_index]
            )

            aggregated_output = np.fmax(
                aggregated_output,
                clipped_output
            )

    # Centroid defuzzification

    if np.sum(aggregated_output) == 0:

        z_out = 0

    else:

        z_out = fuzz.defuzz(
            z_universe,
            aggregated_output,
            "centroid"
        )

    z_model_gauss.append(z_out)

z_model_gauss = np.array(z_model_gauss)


# ---------- ERROR CALCULATION ----------

relative_error_gauss = (
    np.abs(z_values - z_model_gauss) /
    np.abs(z_values + 1)
) * 100

mean_relative_error_gauss = np.mean(
    relative_error_gauss
)

print("\nGAUSSIAN MODEL RESULTS")

print(
    f"Mean relative error: "
    f"{mean_relative_error_gauss:.6f} %"
)


# ---------- MODEL VISUALIZATION ----------

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

axes[0].plot(
    x_values,
    z_values,
    label="Reference z(x, y)",
    linewidth=2
)

axes[0].plot(
    x_values,
    z_model_gauss,
    label="Fuzzy model (Gaussian MF)",
    linestyle="--",
    linewidth=2
)

axes[0].set_title(
    "Reference and Gaussian Fuzzy Model"
)

axes[0].set_xlabel("x")
axes[0].set_ylabel("z")
axes[0].legend()
axes[0].grid(True)


# Relative error graph

axes[1].plot(
    x_values,
    relative_error_gauss,
    label="Relative error (%)"
)

axes[1].axhline(
    mean_relative_error_gauss,
    linestyle="--",
    color="red",
    label=f"Mean error: {mean_relative_error_gauss:.4f}%"
)

axes[1].set_title(
    "Relative Modeling Error"
)

axes[1].set_xlabel("x")
axes[1].set_ylabel("Error, %")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    "lab2_6_gaussian_model.png",
    dpi=300
)

plt.close()


# ---------- ERROR TABLE VISUALIZATION ----------

sample_indices = np.linspace(
    0,
    len(x_values) - 1,
    15,
    dtype=int
)

error_table_gauss_data = [
    ["x", "Reference z", "Modeled z", "Relative error, %"]
]

for idx in sample_indices:

    error_table_gauss_data.append([
        f"{x_values[idx]:.3f}",
        f"{z_values[idx]:.6f}",
        f"{z_model_gauss[idx]:.6f}",
        f"{relative_error_gauss[idx]:.6f}"
    ])

error_table_gauss_data.append([
    "Mean error",
    "-",
    "-",
    f"{mean_relative_error_gauss:.6f}"
])

fig, ax = plt.subplots(figsize=(12, 7))

ax.axis("off")

table = ax.table(
    cellText=error_table_gauss_data,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.1, 1.5)

ax.set_title(
    "Results of Gaussian Fuzzy Modeling",
    fontsize=14,
    pad=20
)

plt.tight_layout()

plt.savefig(
    "lab2_6_gaussian_table.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nBlock 6 completed successfully.")


# 7. Comparative Analysis of Fuzzy Models

# ---------- COMPARISON DATA ----------

model_names = [
    "Triangular",
    "Trapezoidal",
    "Gaussian"
]

mean_errors = np.array([
    mean_relative_error_tri,
    mean_relative_error_trap,
    mean_relative_error_gauss
])

max_errors = np.array([
    np.max(relative_error_tri),
    np.max(relative_error_trap),
    np.max(relative_error_gauss)
])

model_colors = [
    "tab:blue",
    "tab:orange",
    "tab:green"
]

# Determine the most accurate model

best_model_index = np.argmin(mean_errors)

best_model_name = model_names[best_model_index]

best_model_error = mean_errors[best_model_index]


# ---------- COMPARISON OF MODELED FUNCTIONS ----------

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

axes[0].plot(
    x_values,
    z_values,
    color="black",
    linewidth=2.5,
    label="Reference function"
)

axes[0].plot(
    x_values,
    z_model_tri,
    color=model_colors[0],
    linestyle="--",
    label="Triangular MF"
)

axes[0].plot(
    x_values,
    z_model_trap,
    color=model_colors[1],
    linestyle="--",
    label="Trapezoidal MF"
)

axes[0].plot(
    x_values,
    z_model_gauss,
    color=model_colors[2],
    linestyle="--",
    label="Gaussian MF"
)

axes[0].set_title(
    "Comparison of Fuzzy Models"
)

axes[0].set_xlabel("x")
axes[0].set_ylabel("z")
axes[0].legend()
axes[0].grid(True)


# ---------- COMPARISON OF RELATIVE ERRORS ----------

axes[1].plot(
    x_values,
    relative_error_tri,
    color=model_colors[0],
    label="Triangular MF"
)

axes[1].plot(
    x_values,
    relative_error_trap,
    color=model_colors[1],
    label="Trapezoidal MF"
)

axes[1].plot(
    x_values,
    relative_error_gauss,
    color=model_colors[2],
    label="Gaussian MF"
)

axes[1].set_title(
    "Comparison of Relative Modeling Errors"
)

axes[1].set_xlabel("x")
axes[1].set_ylabel("Relative error, %")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    "lab2_7_model_comparison.png",
    dpi=300
)

plt.close()


# ---------- MEAN ERROR BAR CHART ----------

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    model_names,
    mean_errors,
    color=model_colors,
    width=0.55
)

ax.bar_label(
    bars,
    fmt="%.4f%%",
    padding=5,
    fontsize=11
)

ax.set_title(
    "Mean Relative Error Comparison"
)

ax.set_xlabel("Membership function type")
ax.set_ylabel("Mean relative error, %")

ax.set_ylim(
    0,
    np.max(mean_errors) * 1.25 + 0.01
)

ax.grid(axis="y", alpha=0.3)
ax.grid(axis="x", visible=False)

plt.tight_layout()

plt.savefig(
    "lab2_7_error_comparison.png",
    dpi=300
)

plt.close()


# ---------- SUMMARY TABLE ----------

comparison_table_data = [
    [
        "MF type",
        "Rules",
        "Mean error, %",
        "Max error, %"
    ]
]

for i in range(3):

    comparison_table_data.append([
        model_names[i],
        "36",
        f"{mean_errors[i]:.6f}",
        f"{max_errors[i]:.6f}"
    ])

fig, ax = plt.subplots(figsize=(12, 4))

ax.axis("off")

table = ax.table(
    cellText=comparison_table_data,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.1, 2)

# Format header

for column in range(4):

    table[(0, column)].set_facecolor("#DCE6F1")

    table[(0, column)].set_text_props(
        weight="bold"
    )

# Highlight the best model

for column in range(4):

    table[
        (best_model_index + 1, column)
    ].set_facecolor("#D9EAD3")

ax.set_title(
    "Comparative Analysis of Fuzzy Models",
    fontsize=14,
    pad=20
)

ax.text(
    0.5,
    0.1,
    f"Best model: {best_model_name}\n"
    f"Mean relative error: {best_model_error:.6f}%",
    transform=ax.transAxes,
    ha="center",
    va="center",
    fontsize=12,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "lab2_7_summary_table.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ---------- FINAL RESULTS ----------

print("\nCOMPARATIVE ANALYSIS")

for name, error in zip(model_names, mean_errors):

    print(f"{name}: {error:.6f}%")

print(f"\nBest model: {best_model_name}")
print(f"Minimum mean error: {best_model_error:.6f}%")

print("\nBlock 7 completed successfully.")


# 8. Reduced Fuzzy Rule Base Analysis

# ---------- DIAGONAL RULES ----------

diagonal_rules = [(i, i) for i in range(6)]

full_rule_count = 36
reduced_rule_count = len(diagonal_rules)

rule_reduction = (
    1 - reduced_rule_count / full_rule_count
) * 100


# ---------- REDUCED RULE TABLE ----------

fig, ax = plt.subplots(figsize=(12, 6))

ax.axis("off")

reduced_rule_data = [
    ["y / x"] + [f"mx{i + 1}" for i in range(6)]
]

for j in range(6):

    row = [f"my{j + 1}"]

    for i in range(6):

        if i == j:
            row.append(f"mz{rule_table[j, i]}")
        else:
            row.append("-")

    reduced_rule_data.append(row)

table = ax.table(
    cellText=reduced_rule_data,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.1, 2)

# Highlight diagonal rules

for i in range(6):

    table[(i + 1, i + 1)].set_facecolor("#DCE6F1")

    table[(i + 1, i + 1)].set_text_props(
        weight="bold"
    )

ax.set_title(
    "Reduced Triangular Rule Base: 6 Diagonal Rules",
    fontsize=14,
    pad=20
)

plt.tight_layout()

plt.savefig(
    "lab2_8_diagonal_rules.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ---------- REDUCED MAMDANI MODEL ----------

def reduced_fuzzy_model(x_mfs, y_mfs, z_mfs, rules):

    model_results = []

    for x_val, y_val in zip(x_values, y_values):

        x_degrees = [
            fuzz.interp_membership(
                x_universe, mf, x_val
            )
            for mf in x_mfs
        ]

        y_degrees = [
            fuzz.interp_membership(
                y_universe, mf, y_val
            )
            for mf in y_mfs
        ]

        aggregated_output = np.zeros_like(
            z_universe
        )

        # Use only six diagonal rules

        for j, i in diagonal_rules:

            activation = min(
                x_degrees[i],
                y_degrees[j]
            )

            output_index = rules[j, i] - 1

            clipped_output = np.fmin(
                activation,
                z_mfs[output_index]
            )

            aggregated_output = np.fmax(
                aggregated_output,
                clipped_output
            )

        # Defuzzification

        if np.sum(aggregated_output) == 0:

            z_out = np.nan

        else:

            z_out = fuzz.defuzz(
                z_universe,
                aggregated_output,
                "centroid"
            )

        model_results.append(z_out)

    return np.array(model_results)


# ---------- TEST ALL THREE MODELS ----------

z_reduced_tri = reduced_fuzzy_model(
    x_triMF,
    y_triMF,
    z_triMF,
    rule_table
)

z_reduced_trap = reduced_fuzzy_model(
    x_trapMF,
    y_trapMF,
    z_trapMF,
    rule_table_trap
)

z_reduced_gauss = reduced_fuzzy_model(
    x_gaussMF,
    y_gaussMF,
    z_gaussMF,
    rule_table_gauss
)


# ---------- ERROR AND COVERAGE ----------

def evaluate_reduced_model(model_results):

    valid_mask = np.isfinite(model_results)

    coverage = np.mean(valid_mask) * 100

    errors = np.full(
        len(z_values),
        np.nan
    )

    errors[valid_mask] = (
        np.abs(
            z_values[valid_mask] -
            model_results[valid_mask]
        ) /
        np.abs(z_values[valid_mask] + 1)
    ) * 100

    if np.any(valid_mask):

        mean_error = np.nanmean(errors)

    else:

        mean_error = np.nan

    return errors, mean_error, coverage


(
    reduced_error_tri,
    reduced_mean_tri,
    coverage_tri
) = evaluate_reduced_model(z_reduced_tri)

(
    reduced_error_trap,
    reduced_mean_trap,
    coverage_trap
) = evaluate_reduced_model(z_reduced_trap)

(
    reduced_error_gauss,
    reduced_mean_gauss,
    coverage_gauss
) = evaluate_reduced_model(z_reduced_gauss)


# ---------- MODEL COMPARISON ----------

reduced_models = [
    z_reduced_tri,
    z_reduced_trap,
    z_reduced_gauss
]

full_models = [
    z_model_tri,
    z_model_trap,
    z_model_gauss
]

reduced_errors = [
    reduced_mean_tri,
    reduced_mean_trap,
    reduced_mean_gauss
]

coverage_values = [
    coverage_tri,
    coverage_trap,
    coverage_gauss
]


fig, axes = plt.subplots(3, 1, figsize=(14, 15))

for i, ax in enumerate(axes):

    ax.plot(
        x_values,
        z_values,
        color="black",
        linewidth=2,
        label="Reference function"
    )

    ax.plot(
        x_values,
        full_models[i],
        linestyle="--",
        color="tab:blue",
        label="Full model (36 rules)"
    )

    ax.plot(
        x_values,
        reduced_models[i],
        color="tab:red",
        linewidth=2,
        label="Reduced model (6 rules)"
    )

    ax.set_title(
        f"{model_names[i]} MF | "
        f"Coverage: {coverage_values[i]:.2f}%"
    )

    ax.set_xlabel("x")
    ax.set_ylabel("z")
    ax.legend()
    ax.grid(True)

plt.tight_layout()

plt.savefig(
    "lab2_8_reduced_models.png",
    dpi=300
)

plt.close()


# ---------- COVERAGE COMPARISON ----------

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    model_names,
    coverage_values,
    color=model_colors,
    width=0.55
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5,
    fontsize=11
)

ax.set_title(
    "Input Coverage of Reduced Fuzzy Models"
)

ax.set_ylabel("Coverage, %")
ax.set_ylim(0, 115)

ax.grid(axis="y", alpha=0.3)
ax.grid(axis="x", visible=False)

plt.tight_layout()

plt.savefig(
    "lab2_8_coverage.png",
    dpi=300
)

plt.close()


# ---------- SUMMARY TABLE ----------

reduced_summary_data = [
    [
        "MF type",
        "Full error, %",
        "Reduced error, %",
        "Coverage, %"
    ]
]

for i in range(3):

    reduced_summary_data.append([
        model_names[i],
        f"{mean_errors[i]:.6f}",
        (
            f"{reduced_errors[i]:.6f}"
            if np.isfinite(reduced_errors[i])
            else "N/A"
        ),
        f"{coverage_values[i]:.2f}"
    ])

fig, ax = plt.subplots(figsize=(14, 5))

ax.axis("off")

table = ax.table(
    cellText=reduced_summary_data,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.1, 2)

for column in range(4):

    table[(0, column)].set_facecolor("#DCE6F1")

    table[(0, column)].set_text_props(
        weight="bold"
    )

ax.set_title(
    "Full and Reduced Rule Base Comparison",
    fontsize=14,
    pad=20
)

ax.text(
    0.5,
    0.1,
    f"Rules: {full_rule_count} -> "
    f"{reduced_rule_count}\n"
    f"Rule base reduction: {rule_reduction:.2f}%",
    transform=ax.transAxes,
    ha="center",
    va="center",
    fontsize=12
)

plt.tight_layout()

plt.savefig(
    "lab2_8_summary_table.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ---------- FINAL RESULTS ----------

print("\nREDUCED RULE BASE ANALYSIS")

print(f"Full rule base: {full_rule_count}")
print(f"Reduced rule base: {reduced_rule_count}")
print(f"Rule reduction: {rule_reduction:.2f}%")

for i in range(3):

    print(f"\n{model_names[i]}")

    print(
        f"Full mean error: "
        f"{mean_errors[i]:.6f}%"
    )

    print(
        f"Reduced mean error: "
        f"{reduced_errors[i]:.6f}%"
    )

    print(
        f"Coverage: "
        f"{coverage_values[i]:.2f}%"
    )

print("\nBlock 8 completed successfully.")

