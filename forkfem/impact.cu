// Launch exactly one thread. The contact patch has at most four nodes.
// Read the old displacements before leapfrog writes the next plate state.
extern "C" __global__ void hertz_kick(
    const double dt, const double *inv_mass, const double *u, double *half,
    double *ball, const int count, const int *nodes, const double *weights,
    const double hertz, const double ball_mass, const double overlap_guard)
{
    double center = 0.;
    for (int i = 0; i < count; ++i)
        center += weights[i] * u[3 * nodes[i] + 2];
    const double delta = center - ball[0];
    // Preserve violations between host samples, even if the bodies separate.
    if (delta > overlap_guard || !isfinite(delta)) {
        ball[2] = 1.;
        return;
    }
    const double force = delta > 0. ? hertz * delta * sqrt(delta) : 0.;

    // The transpose of the displacement interpolation scatters the load.
    for (int i = 0; i < count; ++i) {
        const int node = nodes[i];
        half[3 * node + 2] -= dt * inv_mass[node] * (weights[i] * force);
    }
    ball[1] += dt * force / ball_mass;
    ball[0] += dt * ball[1];
}
