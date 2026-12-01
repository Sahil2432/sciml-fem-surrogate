import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import skfem as fem
from skfem.models.elasticity import linear_elasticity, lame_parameters


def solve_plate_with_hole(nx=45, ny=45, length=2.0, radius=0.5, E=210e3, nu=0.3, traction=100.0):
    """
    Solve 2D plane-strain linear elasticity on a quarter-plate [0, L]x[0, L]
    with a circular cutout of radius R at (0, 0) under uniform x-traction (MPa).
    """
    # 1. Build structured mesh and carve out the circular hole
    xs = np.linspace(0.0, length, nx)
    ys = np.linspace(0.0, length, ny)
    m_full = fem.MeshTri.init_tensor(xs, ys)

    cx, cy = m_full.p[:, m_full.t].mean(axis=1)
    keep = (cx**2 + cy**2) >= radius**2

    # Prune unused nodes so the stiffness matrix is non-singular
    used_nodes, inv = np.unique(m_full.t[:, keep], return_inverse=True)
    mesh = fem.MeshTri(m_full.p[:, used_nodes], inv.reshape(3, -1))

    # 2. Define vector P1 finite element basis & assemble stiffness matrix K
    e_vec = fem.ElementVector(fem.ElementTriP1())
    basis = fem.Basis(mesh, e_vec)
    lam, mu = lame_parameters(E, nu)
    K = fem.asm(linear_elasticity(lam, mu), basis)

    # 3. Apply uniform tensile traction on the right edge (x = length)
    right_facets = mesh.facets_satisfying(lambda x: np.isclose(x[0], length))
    fbasis = fem.FacetBasis(mesh, e_vec, facets=right_facets)

    @fem.LinearForm
    def right_traction(v, w):
        return traction * v[0]

    f = fem.asm(right_traction, fbasis)

    # 4. Symmetry boundary conditions: u_x = 0 on x = 0, u_y = 0 on y = 0
    dofs_x = basis.get_dofs(lambda x: np.isclose(x[0], 0.0)).nodal["u^1"]
    dofs_y = basis.get_dofs(lambda x: np.isclose(x[1], 0.0)).nodal["u^2"]
    D = np.concatenate([dofs_x, dofs_y])

    # 5. Solve K u = f
    u = fem.solve(*fem.condense(K, f, D=D))
    u_x = u[basis.nodal_dofs[0]]
    u_y = u[basis.nodal_dofs[1]]

    # 6. Compute von Mises stress at quadrature points and L2-project to nodes
    basis_s = fem.Basis(mesh, fem.ElementTriP1())
    uh = basis.interpolate(u)

    eps_xx = uh.grad[0, 0]
    eps_yy = uh.grad[1, 1]
    eps_xy = 0.5 * (uh.grad[0, 1] + uh.grad[1, 0])
    tr_eps = eps_xx + eps_yy

    s_xx = 2.0 * mu * eps_xx + lam * tr_eps
    s_yy = 2.0 * mu * eps_yy + lam * tr_eps
    s_xy = 2.0 * mu * eps_xy
    s_zz = lam * tr_eps  # plane strain

    vm_qp = np.sqrt(
        0.5 * ((s_xx - s_yy) ** 2 + (s_yy - s_zz) ** 2 + (s_zz - s_xx) ** 2)
        + 3.0 * s_xy**2
    )

    @fem.BilinearForm
    def mass(u_s, v_s, w):
        return u_s * v_s

    @fem.LinearForm
    def rhs_vm(v_s, w):
        return w.vm * v_s

    M = fem.asm(mass, basis_s)
    b = fem.asm(rhs_vm, basis_s, vm=vm_qp)
    von_mises = fem.solve(M, b)

    return mesh, u_x, u_y, von_mises


if __name__ == "__main__":
    mesh, u_x, u_y, von_mises = solve_plate_with_hole()

    os.makedirs("Data", exist_ok=True)
    df = pd.DataFrame(
        {
            "x": mesh.p[0],
            "y": mesh.p[1],
            "u_x": u_x,
            "u_y": u_y,
            "von_mises_MPa": von_mises,
        }
    )
    out_csv = "Data/fem_plate_hole.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} FEM nodes to {out_csv}")
    print(f"Peak von Mises stress: {von_mises.max():.2f} MPa (SCF ~ {von_mises.max()/100.0:.2f})")

    # Visualize stress concentration around the hole
    triang = mtri.Triangulation(mesh.p[0], mesh.p[1], mesh.t.T)
    fig, ax = plt.subplots(figsize=(6, 5))
    tcf = ax.tricontourf(triang, von_mises, levels=30, cmap="jet")
    ax.set_aspect("equal")
    ax.set_title("FEM Ground Truth: Quarter-Plate with Hole (von Mises MPa)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    plt.colorbar(tcf, ax=ax, label="von Mises Stress (MPa)")
    plt.tight_layout()
    plt.savefig("fem_ground_truth.png", dpi=150)
    print("Saved fem_ground_truth.png")