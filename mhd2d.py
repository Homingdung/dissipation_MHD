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


# experiment selector
ic = "decay"   # "sp" Biskamp-Welter 1989 ideal pair; "ozt" Orszag-Tang-like dissipative;
              # "decay" 2D MHD decaying turbulence (random-ring IC)

if ic == "sp":
    # ideal Biskamp-Welter sinusoidal-pair run
    nu    = Constant(0)
    eta   = Constant(0)
    S     = Constant(1)
    theta = Constant(1)   # set 0 to disable (u x B, ut x B) magnetic-friction term
    dt    = Constant(0.1)
    T     = 10
    baseN = 32
    k     = 1
elif ic == "ozt":
    # Orszag-Tang-like: Biskamp-Welter IC with physical viscosity / resistivity
    nu    = Constant(0)
    eta   = Constant(0)
    S     = Constant(1)
    theta = Constant(1)
    dt    = Constant(0.1)
    T     = 20.0
    baseN = 100
    k     = 1
elif ic == "decay":
    # 2D MHD decaying turbulence: <B^2> ~ t^-1, ell ~ t^1/2 in selective-decay regime.
    # <A^2> is the rugged invariant -- a stiff test of the scheme.
    nu    = Constant(0)
    eta   = Constant(0)
    S     = Constant(1)
    theta = Constant(1)
    dt    = Constant(0.1)
    T     = 100.0
    baseN = 64
    k     = 1
    # random-ring IC parameters (Hatori 1984; Biskamp-Welter 1989)
    decay_seed    = 42
    decay_k_peak  = 4
    decay_k_width = 2
    decay_amp     = 0.1
else:
    raise ValueError(f"unknown ic: {ic!r}")

t = Constant(0)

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

# ---- initial condition --------------------------------------------------
if ic == "decay":
    # Random-ring IC peaked at k = k_peak (Hatori 1984; Biskamp-Welter 1989).
    # psi -> u via v_grad; phi -> A = -phi, B = v_grad(phi). Reproducible via seed.
    rng_decay = np.random.default_rng(decay_seed)
    psi = Constant(0.0)
    phi = Constant(0.0)
    kmax_int = int(decay_k_peak + decay_k_width / 2)
    for kx in range(0, kmax_int + 1):
        for ky in range(-kmax_int, kmax_int + 1):
            if kx == 0 and ky <= 0:
                continue
            kmod = float(np.hypot(kx, ky))
            if abs(kmod - decay_k_peak) > decay_k_width / 2:
                continue
            ph_p = float(rng_decay.uniform(0, 2 * np.pi))
            ph_a = float(rng_decay.uniform(0, 2 * np.pi))
            a_k  = decay_amp / kmod
            psi = psi + Constant(a_k) * cos(Constant(kx)*x + Constant(ky)*y + Constant(ph_p))
            phi = phi + Constant(a_k) * cos(Constant(kx)*x + Constant(ky)*y + Constant(ph_a))
else:
    # "sp" / "ozt": Biskamp-Welter 1989 sinusoidal pair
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
spectrum_csv = os.path.join(out_dir, "spectrum_all.csv")
pvd_path = os.path.join(out_dir, "solution.pvd")
fieldnames = ["t", "energy", "cross_helicity", "mean_sq_potential",
              "divu", "divB"]

if mesh.comm.rank == 0:
    with open(data_csv, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

# rename subfunctions for readable VTK field names
z.subfunctions[0].rename("u")
z.subfunctions[2].rename("w")
z.subfunctions[3].rename("A")
z.subfunctions[4].rename("B")
z.subfunctions[5].rename("j")
pvd = VTKFile(pvd_path)

# ---- param.txt -----------------------------------------------------------
def write_params_file(path, params):
    order_groups = [
        ("# initial condition", ["ic"]),
        ("# time parameters",   ["t_initial", "dt", "T", "n_steps"]),
        ("# space parameters",  ["mesh_type", "domain", "baseN", "nref", "k",
                                 "Vd.dim", "Vc.dim", "Q.dim", "Vn.dim", "Z.dim",
                                 "dofs_per_core"]),
        ("# physical parameters", ["nu", "eta", "S", "theta"]),
        ("# decay IC parameters", ["decay_seed", "decay_k_peak",
                                   "decay_k_width", "decay_amp"]),
        ("# solver",            ["snes_type", "snes_rtol", "snes_atol",
                                 "ksp_type", "pc_type", "telescope_factor"]),
        ("# bcs",               ["bcs"]),
        ("# output",            ["output_dir", "data_csv", "spectrum_csv", "pvd"]),
    ]
    with open(path, "w") as f:
        f.write("# =============================\n")
        f.write("# Numerical Experiment Parameters\n")
        f.write("# =============================\n\n")
        for title, keys in order_groups:
            present = [k for k in keys if k in params]
            if not present:
                continue
            f.write(title + "\n")
            for key in present:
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
        "spectrum_csv":     spectrum_csv,
        "pvd":              pvd_path,
    }
    if ic == "decay":
        params.update({
            "decay_seed":     decay_seed,
            "decay_k_peak":   decay_k_peak,
            "decay_k_width":  decay_k_width,
            "decay_amp":      decay_amp,
        })
    write_params_file(os.path.join(out_dir, "param.txt"), params)

# ---- spectrum ------------------------------------------------------------
def spectrum_and_save(u, B, A, tval,
                      save_dir=out_dir,
                      aggregate_filename="spectrum_all.csv"):
    """2D shell-averaged spectra of u, B, A and cross-helicity at time tval,
    appended to <save_dir>/<aggregate_filename> on rank 0."""
    rank = mesh.comm.rank
    N = baseN

    xs = np.linspace(0, 2 * np.pi, N, endpoint=False)
    ys = np.linspace(0, 2 * np.pi, N, endpoint=False)
    points = np.array([[xs[i], ys[j]] for i in range(N) for j in range(N)])

    u_at = np.array(u.at(points, tolerance=1e-10))
    B_at = np.array(B.at(points, tolerance=1e-10))
    A_at = np.array(A.at(points, tolerance=1e-10))

    E_u_physical = 0.5 * float(assemble(inner(u, u) * dx))
    E_B_physical = 0.5 * float(assemble(inner(B, B) * dx))

    if rank != 0:
        return

    u_vals = u_at.reshape(N, N, 2)
    B_vals = B_at.reshape(N, N, 2)
    A_vals = A_at.reshape(N, N)

    norm_factor = float(N) ** 4

    uhat_x = np.fft.fftn(u_vals[:, :, 0])
    uhat_y = np.fft.fftn(u_vals[:, :, 1])
    Bhat_x = np.fft.fftn(B_vals[:, :, 0])
    Bhat_y = np.fft.fftn(B_vals[:, :, 1])
    Ahat   = np.fft.fftn(A_vals)

    kx = np.fft.fftfreq(N, d=2*np.pi/N) * 2*np.pi
    ky = np.fft.fftfreq(N, d=2*np.pi/N) * 2*np.pi
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K = np.sqrt(KX**2 + KY**2)

    E_u_k     = 0.5 * (np.abs(uhat_x)**2 + np.abs(uhat_y)**2) / norm_factor
    E_B_k     = 0.5 * (np.abs(Bhat_x)**2 + np.abs(Bhat_y)**2) / norm_factor
    E_A_k     = 0.5 *  np.abs(Ahat)**2                         / norm_factor
    H_cross_k = np.real(uhat_x * np.conj(Bhat_x)
                       + uhat_y * np.conj(Bhat_y))             / norm_factor

    kmax = int(np.max(K)) + 1
    E_u, E_B, E_A, H_cross = (np.zeros(kmax) for _ in range(4))
    for kk in range(kmax):
        mask = (K >= kk) & (K < kk + 1)
        E_u[kk]     = np.sum(E_u_k[mask])
        E_B[kk]     = np.sum(E_B_k[mask])
        E_A[kk]     = np.sum(E_A_k[mask])
        H_cross[kk] = np.sum(H_cross_k[mask])

    print(f"[spectrum check] E_u spectral={np.sum(E_u):.6e}, "
          f"physical={E_u_physical:.6e}", flush=True)
    print(f"[spectrum check] E_B spectral={np.sum(E_B):.6e}, "
          f"physical={E_B_physical:.6e}", flush=True)

    agg_path = os.path.join(save_dir, aggregate_filename)
    file_exists = os.path.exists(agg_path)
    with open(agg_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["t", "k", "E_u", "E_B", "E_A", "H_cross", "E_total"])
        for kk in range(1, kmax):
            writer.writerow([float(tval), int(kk),
                             float(E_u[kk]), float(E_B[kk]),
                             float(E_A[kk]), float(H_cross[kk]),
                             float(E_u[kk] + E_B[kk])])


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

pvd.write(z.subfunctions[0], z.subfunctions[2], z.subfunctions[3],
          z.subfunctions[4], z.subfunctions[5], time=float(t))

if ic != "sp":
    spectrum_and_save(z.subfunctions[0], z.subfunctions[4],
                      z.subfunctions[3], float(t))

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
    pvd.write(z.subfunctions[0], z.subfunctions[2], z.subfunctions[3],
              z.subfunctions[4], z.subfunctions[5], time=float(t))
    if ic != "sp":
        spectrum_and_save(z.subfunctions[0], z.subfunctions[4],
                          z.subfunctions[3], float(t))
    z_prev.assign(z)
