from firedrake import *
from mpi4py import MPI
import csv
import os
import numpy as np


def scross(x, y):
    return x[0]*y[1] - x[1]*y[0]


def vcross(x, y):
    return as_vector([x[1]*y, -x[0]*y])


def scurl(x):
    return x[1].dx(0) - x[0].dx(1)


def vcurl(x):
    return as_vector([x.dx(1), -x.dx(0)])


def acurl(x):
    return as_vector([
                     x[2].dx(1),
                     -x[2].dx(0),
                     x[1].dx(0) - x[0].dx(1)
                  ])

def v_grad(x):
    return as_vector([-x.dx(1), x.dx(0)])

def div_u(u):
    return norm(div(u), "L2")

def div_B(B):
    return norm(div(B), "L2")

def energy_uB(u, A):
    return 0.5 * assemble(inner(u, u) * dx + S * inner(vcurl(A), vcurl(A)) * dx)

def helicity_c(u, A):
    # 2D cross helicity: int u . B dx = int u . curl(A) dx
    return assemble(inner(u, vcurl(A)) * dx)

def compute_A(A):
    return assemble(inner(A, A) * dx)

# solver parameter
ICNTL_14 = 5000
tele_reduc_fac = int(MPI.COMM_WORLD.size/4)
if tele_reduc_fac < 1:
    tele_reduc_fac = 1

lu = {
    "mat_type": "aij",
    "snes_type": "newtonls",
    "snes_monitor": None,
    "snes_rtol": 1e-10,
    "snes_atol": 1e-10,
    "ksp_type": "preonly",
    "pc_type": "telescope",
    "pc_telescope_reduction_factor": tele_reduc_fac,
    "pc_telescope_subcomm_type": "contiguous",
    "telescope_pc_type": "lu",
    "telescope_pc_factor_mat_solver_type": "mumps",
    "telescope_pc_factor_mat_mumps_icntl_14": ICNTL_14,
}
sp = lu


# physical paramters
nu    = Constant(0)
eta   = Constant(0)
S     = Constant(1)
theta = Constant(1)   # ideal run -> theta=0 so the (u x B, ut x B) friction term vanishes

# time paramter
dt = Constant(0.1)
T = 10
t = Constant(0)

# space parameter
baseN = 32
k = 1
ic = "sp"   # Biskamp-Welter 1989 sinusoidal pair
mesh = PeriodicUnitSquareMesh(baseN, baseN)
mesh.coordinates.dat.data_with_halos[:] = 2 * pi * mesh.coordinates.dat.data_with_halos

x, y = SpatialCoordinate(mesh)

# spatial discretization
Q  = FunctionSpace(mesh, "CG",      k)
Vd = FunctionSpace(mesh, "RT",      k)
Vc = FunctionSpace(mesh, "N1curl",  k)
Vn = FunctionSpace(mesh, "DG",      k-1)

Z = MixedFunctionSpace([Vd, Vn, Q, Q, Vd, Q])
z       = Function(Z)
z_test  = TestFunction(Z)
z_prev  = Function(Z)

(u,  P,  w,  A,  B,  j ) = split(z)
(ut, Pt, wt, At, Bt, jt) = split(z_test)
(up, Pp, wp, Ap, Bp, jp) = split(z_prev)

u_avg = (u + up)/2
A_avg = (A + Ap)/2
B_avg = B
P_avg = P
j_avg = j
w_avg = w

F =(
    # u
      inner((u - up)/dt, ut) * dx
    - inner(vcross(u_avg, w_avg), ut) * dx                        # advection
    - inner(P_avg, div(ut)) * dx
    + nu * inner(vcurl(w_avg), ut) * dx
    + S  * inner(vcross(B_avg, j_avg), ut) * dx                   # Lorentz
    + theta * inner(scross(u_avg, B_avg), scross(ut, B_avg)) * dx  # magnetic friction
    # p
    - inner(div(u), Pt) * dx
    # w
    + inner(w_avg, wt) * dx
    - inner(u_avg, vcurl(wt)) * dx
    # A
    + inner((A - Ap)/dt, At) * dx
    + eta * inner(j_avg, At) * dx
    - inner(scross(u_avg, B_avg), At) * dx
    # B = curl A
    + inner(B, Bt) * dx
    - inner(vcurl(A_avg), Bt) * dx
    # j = curl B
    + inner(j_avg, jt) * dx
    - inner(B_avg, vcurl(jt)) * dx
)

# ---- initial condition: "sp" (Biskamp-Welter 1989) ----------------------
phi = cos(x + 1.4) + cos(y + 0.5)
psi = cos(2*x + 2.3) + cos(y + 4.1)

u_init = v_grad(psi)
w_init = scurl(u_init)
B_init = v_grad(phi)
A_init = -phi
j_init = scurl(B_init)

# Project u_init, B_init into RT s.t. div = 0 (Lagrange-multiplier formulation).
def project_div_free(field):
    Zp = MixedFunctionSpace([Vd, Vn])
    zp = Function(Zp)
    (Bv, p) = split(zp)
    L = (0.5 * inner(Bv, Bv) * dx
         - inner(field, Bv) * dx
         - inner(p, div(Bv)) * dx)
    Fp = derivative(L, zp, TestFunction(Zp))
    spp = {
        "mat_type": "nest",
        "snes_type": "ksponly",
        "ksp_max_it": 1000,
        "ksp_type": "minres",
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "additive",
        "fieldsplit_pc_type": "cholesky",
        "fieldsplit_pc_factor_mat_solver_type": "mumps",
        "ksp_atol": 1.0e-10,
        "ksp_rtol": 1.0e-10,
        "ksp_convergence_test": "skip",
    }
    gamma = Constant(1e5)
    Up = 0.5 * (inner(Bv, Bv)
                + inner(div(Bv) * gamma, div(Bv))
                + inner(p * (1/gamma), p)) * dx
    Jp = derivative(derivative(Up, zp), zp)
    solve(Fp == 0, zp, Jp=Jp, solver_parameters=spp,
          options_prefix="div_free_projection")
    return zp.subfunctions[0]

u_init_proj = project_div_free(u_init)
B_init_proj = project_div_free(B_init)

z_prev.sub(0).assign(u_init_proj)            # u   in Vd
z_prev.sub(2).interpolate(w_init)            # w   in Q
z_prev.sub(3).interpolate(A_init)            # A   in Q
z_prev.sub(4).assign(B_init_proj)            # B   in Vd
z_prev.sub(5).interpolate(j_init)            # j   in Q

z.assign(z_prev)

# ---- solver --------------------------------------------------------------
bcs = None   # periodic mesh
problem = NonlinearVariationalProblem(F, z, bcs)
solver  = NonlinearVariationalSolver(problem, solver_parameters=sp,
                                     options_prefix="mhd2d")

# ---- output --------------------------------------------------------------
out_dir = "output"
if mesh.comm.rank == 0:
    os.makedirs(out_dir, exist_ok=True)

data_csv = os.path.join(out_dir, "data.csv")
fieldnames = ["t", "energy", "cross_helicity", "mean_sq_potential",
              "divu", "divB"]

if mesh.comm.rank == 0:
    with open(data_csv, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

# ---- param.txt -----------------------------------------------------------
def write_params_file(path, params):
    order_groups = [
        ("# initial condition", ["ic"]),
        ("# time parameters",   ["t_initial", "dt", "T", "n_steps"]),
        ("# space parameters",  ["mesh_type", "domain", "baseN", "nref", "k",
                                 "Vd.dim", "Vc.dim", "Q.dim", "Vn.dim", "Z.dim",
                                 "dofs_per_core"]),
        ("# physical parameters", ["nu", "eta", "S", "theta"]),
        ("# solver",            ["snes_type", "snes_rtol", "snes_atol",
                                 "ksp_type", "pc_type", "telescope_factor"]),
        ("# bcs",               ["bcs"]),
        ("# output",            ["output_dir", "data_csv"]),
    ]
    with open(path, "w") as f:
        f.write("# =============================\n")
        f.write("# Numerical Experiment Parameters\n")
        f.write("# =============================\n\n")
        for title, keys in order_groups:
            f.write(title + "\n")
            for key in keys:
                f.write(f"{key}: {params[key]}\n")
            f.write("\n")

if mesh.comm.rank == 0:
    params = {
        "ic":               ic,
        "t_initial":        float(t),
        "dt":               float(dt),
        "T":                float(T),
        "n_steps":          int(round(float(T)/float(dt))),
        "mesh_type":        "PeriodicUnitSquareMesh",
        "domain":           "[0, 2pi] x [0, 2pi] periodic square",
        "baseN":            baseN,
        "nref":             0,
        "k":                k,
        "Vd.dim":           Vd.dim(),
        "Vc.dim":           Vc.dim(),
        "Q.dim":            Q.dim(),
        "Vn.dim":           Vn.dim(),
        "Z.dim":            Z.dim(),
        "dofs_per_core":    Z.dim() / max(1, COMM_WORLD.size),
        "nu":               float(nu),
        "eta":              float(eta),
        "S":                float(S),
        "theta":            float(theta),
        "snes_type":        sp["snes_type"],
        "snes_rtol":        sp["snes_rtol"],
        "snes_atol":        sp["snes_atol"],
        "ksp_type":         sp["ksp_type"],
        "pc_type":          f"{sp['pc_type']} (mumps LU via telescope)",
        "telescope_factor": sp["pc_telescope_reduction_factor"],
        "bcs":              "periodic (None)",
        "output_dir":       out_dir,
        "data_csv":         data_csv,
    }
    write_params_file(os.path.join(out_dir, "param.txt"), params)

# ---- diagnostics ---------------------------------------------------------
def compute_row(zfn, tval):
    u_  = zfn.subfunctions[0]
    A_  = zfn.subfunctions[3]
    B_  = zfn.subfunctions[4]
    return {
        "t":                 float(tval),
        "energy":            float(energy_uB(u_, A_)),
        "cross_helicity":    float(helicity_c(u_, A_)),
        "mean_sq_potential": float(compute_A(A_)),
        "divu":              float(div_u(u_)),
        "divB":              float(div_B(B_)),
    }

# baseline at t = 0
row = compute_row(z, float(t))
if mesh.comm.rank == 0:
    with open(data_csv, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
    print(row, flush=True)

# ---- time loop -----------------------------------------------------------
GREEN = "\033[1;37;32m%s\033[0m"
while float(t) < float(T) - 1.0e-10:
    t.assign(t + dt)
    if mesh.comm.rank == 0:
        print(GREEN % f"Solving for t = {float(t):.4f}, dt = {float(dt)}, "
                      f"T = {float(T)}, k = {k}, baseN = {baseN}, "
                      f"nu = {float(nu)}, eta = {float(eta)}", flush=True)
    solver.solve()
    row = compute_row(z, float(t))
    if mesh.comm.rank == 0:
        with open(data_csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)
        print(row, flush=True)
    z_prev.assign(z)
