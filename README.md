# Linear MPC Tracking with OSQP

This repository demonstrates the implementation of a Model Predictive Control (MPC) tracking problem using the [Acados](https://github.com/acados/acados) software package. The project focuses on real-time optimal control for a linear double integrator system, formulated with a quadratic tracking cost and solved via the OSQP solver using partial condensing.

## Project Overview
The objective is to regulate the state of a double integrator to a target reference while strictly adhering to input constraints. 

**Key Technical Features:**
* **Framework:** Acados (Python Interface)
* **Solver:** `PARTIAL_CONDENSING_OSQP`
* **Hessian Approximation:** Gauss-Newton
* **Integrator:** Explicit Runge-Kutta (ERK)
* **NLP Solver:** Real-Time Iteration (SQP_RTI)

## Prerequisites and Installation (macOS)

Because `acados_template` acts as a wrapper for highly optimized C libraries, it cannot be installed via a standard `pip install`.
