// One thread owns one global displacement component. Read old u, write new u.
// Eight adjacency slots per node, indexed by its local corner. No atomic scatter.
extern "C" __global__ void leapfrog(
    const int ndof, const double dt, const int *adj, const int *conn,
    const double *K, const double *inv_mass,
    const double *u, double *half, double *next)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= ndof) return;
    const int node = row / 3;
    const int axis = row % 3;
    if (inv_mass[node] == 0.) {
        next[row] = 0.;
        half[row] = 0.;
        return;
    }
    double force = 0.;
    for (int corner = 0; corner < 8; ++corner) {
        const int cell = adj[corner * (ndof / 3) + node];
        if (cell < 0) continue;
        const double *r = K + 24 * (3 * corner + axis);
        double f = 0.;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const double *v = u + 3 * conn[8 * cell + j];
            f += r[3 * j] * v[0] + r[3 * j + 1] * v[1] + r[3 * j + 2] * v[2];
        }
        force += f;
    }
    const double new_half = half[row] - dt * inv_mass[node] * force;
    half[row] = new_half;
    next[row] = u[row] + dt * new_half;
}
