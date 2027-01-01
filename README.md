# Overview of fsi
We describe a setting of a nonlinear fluid-structure interaction problem and the corresponding solution process in the finite element software package deal.II. The fluid equations are transformed via the ALE mapping (Arbitrary Lagrangian Eulerian framework) to a reference configuration and these are coupled with the structure equations by a monolithic solution algorithm. To construct the ALE mapping, we use a biharmonic equation. Finite differences are used for temporal discretization. The derivation is realized in a general manner that serves for different time stepping schemes. Spatial discretization is based on a Galerkin finite element scheme. The nonlinear system is solved by a Newton method. Using this approach, the Jacobian matrix is constructed by exact computation of the directional derivatives. Therein, the linear systems are either solved with UMFPACK (2011 - 2026) or also via MUMPS in a parallel fashion (since Jan 2027). The implementation using the software library package deal.II serves for the computation of different fluid-structure configurations. Specifically, our geometry data are taken from the fluid-structure benchmark configuration that was proposed in 2006 in the DFG project Fluid-Structure Interaction I: Modelling, Simulation, Optimisation. Our results show that this implementation using deal.II is able to produce comparable findings. 

# Fluid-Structure-Interaction in deal.II (9.7.0) - fsi

This github version is based on 

https://media.archnumsoft.org/10305/

https://doi.org/10.11588/ans.2013.1.10305 

and solves the fluid-structure interaction benchmark problems FSI 1,2,3.

The underlying open-source software library is 

https://www.dealii.org

The latest tested version of this code is based on deal.II version 9.7.0 (Jan 2027)

# Files, installing and running
This repository contains several cc files with the entire implementation (by default the CMakeLists compile step-fsi.cc only), a parameter file (.prm) and also mesh files (.inp). They can be run as standard tutorial examples in the deal.II library. The output is written into *.vtk files for visualization. Also txt files as log of the terminal output are added to compare the results.

## UMFPACK compile and run
```
$ make release
$ make
$ ./step.fsi parameters_FSI_1_2_3_benchmarks.prm
```

## MUMPS compile and run
```
$ make release
$ make
$ mpirun -np [number proc] ./step-fsi parameters_FSI_1_2_3_benchmarks.prm
```

# Credit and citation

If you use this code, older versions, or parts, it would be nice to give credit. A bibtex entry is

@article{Wi13_fsi_with_deal,<br/>
   author = {T. Wick},<br/>
   title = {Solving Monolithic Fluid-Structure Interaction Problems in Arbitrary 
            {L}agrangian {E}ulerian Coordinates with the deal.{II} Library},
   journal = {Archive of Numerical Software},<br/>
   year = {2013},<br/>
   volume = {1},<br/>
   pages = {1-19},<br/>
   url = "https://media.archnumsoft.org/10305/",<br/>
   doi = "https://doi.org/10.11588/ans.2013.1.10305" <br/>
}
