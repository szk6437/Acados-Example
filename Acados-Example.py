import numpy as np
import casadi as ca
import scipy.linalg
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel

def create_double_integrator_model() -> AcadosModel:
    """Defines the CasADi model for a double integrator system."""
    model = AcadosModel()
    model.name = 'double_integrator'

    # Define symbolic variables
    x1 = ca.SX.sym('x1')
    x2 = ca.SX.sym('x2')
    x = ca.vertcat(x1, x2)
    
    u = ca.SX.sym('u')
    
    xdot1 = ca.SX.sym('xdot1')
    xdot2 = ca.SX.sym('xdot2')
    xdot = ca.vertcat(xdot1, xdot2)

    # Explicit dynamics: dx1/dt = x2, dx2/dt = u
    f_expl = ca.vertcat(x2, u)
    f_impl = xdot - f_expl

    model.f_expl_expr = f_expl
    model.f_impl_expr = f_impl
    model.x = x
    model.xdot = xdot
    model.u = u

    return model

def setup_and_run_mpc():
    # 1. Initialize OCP
    ocp = AcadosOcp()
    ocp.model = create_double_integrator_model()

    nx = ocp.model.x.size()[0]
    nu = ocp.model.u.size()[0]
    ny = nx + nu
    ny_e = nx
    
    N_horizon = 20
    T_horizon = 2.0

    # 2. Define Cost (Quadratic Tracking)
    ocp.cost.cost_type = 'LINEAR_LS'
    ocp.cost.cost_type_e = 'LINEAR_LS'

    # Weighting matrices
    Q = np.diag([10.0, 1.0])
    R = np.diag([0.1])
    P = Q  # Terminal cost weight

    ocp.cost.W = scipy.linalg.block_diag(Q, R)
    ocp.cost.W_e = P

    # State and input mapping
    ocp.cost.Vx = np.zeros((ny, nx))
    ocp.cost.Vx[:nx, :] = np.eye(nx)
    ocp.cost.Vu = np.zeros((ny, nu))
    ocp.cost.Vu[nx:, :] = np.eye(nu)
    ocp.cost.Vx_e = np.eye(nx)

    # Initial reference (will be updated in the simulation loop)
    ocp.cost.yref = np.zeros(ny)
    ocp.cost.yref_e = np.zeros(ny_e)

    # 3. Define Constraints
    ocp.constraints.x0 = np.array([0.0, 0.0])
    
    # Input bounds
    u_max = 5.0
    ocp.constraints.lbu = np.array([-u_max])
    ocp.constraints.ubu = np.array([u_max])
    ocp.constraints.idxbu = np.array([0])

    # 4. Solver Options
    ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_OSQP'
    ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
    ocp.solver_options.integrator_type = 'ERK'
    ocp.solver_options.nlp_solver_type = 'SQP_RTI' # Real-Time Iteration
    ocp.solver_options.tf = T_horizon
    ocp.solver_options.N_horizon = N_horizon

    # 5. Create Solver
    acados_solver = AcadosOcpSolver(ocp, json_file='acados_ocp.json')

    # 6. Simulation Loop
    N_sim = 50
    x_current = np.array([0.0, 0.0])
    
    # Target reference we want the system to track
    x_target = np.array([2.0, 0.0]) 
    yref_target = np.concatenate((x_target, np.zeros(nu)))

    print(f"Starting simulation. Initial state: {x_current} | Target: {x_target}")

    for i in range(N_sim):
        # Update initial state constraint
        acados_solver.set(0, "lbx", x_current)
        acados_solver.set(0, "ubx", x_current)

        # Update reference trajectory for the horizon
        for j in range(N_horizon):
            acados_solver.set(j, "yref", yref_target)
        acados_solver.set(N_horizon, "yref", x_target)

        # Solve OCP
        status = acados_solver.solve()
        if status != 0:
            print(f"Acados returned status {status} at step {i}.")

        # Get control input
        u_opt = acados_solver.get(0, "u")
        
        # Simulate system (using the optimal input to step forward)
        # Note: In a real scenario, this would be an AcadosSimSolver or the real plant
        x_current = acados_solver.get(1, "x") 

        print(f"Step {i:02d} | x: [{x_current[0]:.3f}, {x_current[1]:.3f}] | u: {u_opt[0]:.3f}")

if __name__ == '__main__':
    setup_and_run_mpc()