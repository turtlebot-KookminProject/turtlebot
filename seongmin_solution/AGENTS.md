# User workflow preferences

- Work in seongmin_solution unless the user explicitly requests another area.
- Never push to GitHub, create a remote PR, or publish changes unless the user explicitly requests that action for the current work. Earlier push requests do not authorize automatic future pushes.
- Preserve experiment history and continue exNNN_r numbering.
- For the current marker-size rollout, record the robot RGB sensor topic; do not substitute top-view GUI footage.

- Record both RViz and actual robot RGB videos for future rollouts.

- For random-layout trials, randomize deployment position and heading with an independent seed; record the seed and pose as evaluation data, never as a policy localization hint.
