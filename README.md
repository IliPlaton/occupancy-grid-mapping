# Occupancy Grid Mapping with Known Poses in MuJoCo

## Project Overview
This repository contains a full implementation of an occupancy-grid mapping stack developed for a small four-wheeled car operating within the MuJoCo physics engine simulator. Operating under the assumption of perfectly known global poses, the navigation node processes incoming laser ranges to reconstruct a 2D spatial representation of an enclosed workspace containing structural wall barriers that outline the letters "UOC".

The architecture transitions from memory-light discrete binary layers to fully robust probabilistic updates, concluding with a navigation-ready safety inflation topology.

---

## Algorithmic Architecture and Core Tasks

### 1. Binary Occupancy Mapping
**Discrete Grid Construction:** Discretizes workspace structures by evaluating raw laser beam reflections against defined spatial arrays.
**Integer Bresenham Ray Tracing:** Implements a fully optimized integer-only Bresenham line-stepping algorithm to trace consecutive configurations across shallow and steep octants without floating-point interpolation.
**Workspace Clearances:** Cells traversed along the ray path are mapped directly as free boundaries, while valid obstacle reflections trigger an immediate occupied assignment.

### 2. Probabilistic Log-Odds Mapping
**Logarithmic Accumulation:** Prevents early measurement noise from permanently corrupting map cells by utilizing a continuous probabilistic log-odds update system. Traversed fields reduce total log-odds indices by $l_{free}$, while definite obstacle hits accumulate an $l_{occ}$ scale factor.
**Sigmoid Probability Mapping:** Transforms unbounded logarithmic values using a numerical sigmoid conversion scaled to standard map ranges, ensuring that repeated observations solidify structural bounds while random measurement anomalies clear dynamically.

### 3. Obstacle Safety Inflation
**Meters-to-Grid Inflation:** Computes vehicle radius thresholds combined with strict safety margins to expand raw coordinate footprints into cell dimensions.
**Corridor Reduction Matrix:** Sweeps the array to copy surrounding blocks outwards, replacing open navigation pathways near structural surfaces with safe buffer barriers to protect physical chassis limits during high-speed exploration.

---

## File Structure
* `mapping.py`: Core ROS2 node housing integer grid traces, binary matrix assignments, log-odds filters, and map erosion configurations.
* `CS_475__Assignment_4.pdf`: Final engineering report detailing runtime frequencies, surface area metrics, and comparative evaluation logs across multi-stage exploration runs.