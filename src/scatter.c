#include <mpi.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

enum { W = 4, P = W * W, TAG = 75 };

static int count(int r) {
    return r % W ? W - r % W : P - r;
}

static int parent(int r) {
    return r % W ? r - 1 : r - W;
}

static int children(int r, int right_first, int dst[2]) {
    int n = 0;

    if (r % W == 0 && r + W < P) dst[n++] = r + W;
    if (r % W < W - 1) dst[n++] = r + 1;

    if (n == 2 && right_first) {
        dst[0] = r + 1;
        dst[1] = r + W;
    }

    return n;
}

static int32_t scatter(int r, const int32_t *input, int right_first) {
    int32_t buf[P];

    if (r == 0)
        memcpy(buf, input, sizeof buf);
    else
        MPI_Recv(buf, count(r), MPI_INT32_T, parent(r), TAG, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);

    int32_t own = buf[0];
    int dst[2], n = children(r, right_first, dst);

    for (int i = 0; i < n; ++i) {
        int d = dst[i];
        MPI_Ssend(buf + (d - r), count(d), MPI_INT32_T, d, TAG, MPI_COMM_WORLD);
    }

    return own;
}

static int trace(int right_first) {
    int arrival[P] = {0}, end = 0;

    for (int r = 0; r < P; ++r) {
        int dst[2], n = children(r, right_first, dst), t = arrival[r];

        for (int i = 0; i < n; ++i) {
            int d = dst[i], bytes = 4 * count(d);
            arrival[d] = t + 100 + bytes;
            printf("edge %d %d bytes=%d start=%d finish=%d\n",
                   r, d, bytes, t, arrival[d]);
            t = arrival[d];
        }

        if (t > end) end = t;
        printf("rank=%d delivery=%d done=%d\n", r, arrival[r], t);
    }

    return end;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int r, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != P || argc != 2 ||
        (strcmp(argv[1], "down") && strcmp(argv[1], "right"))) {
        if (!r) fprintf(stderr, "Usage: mpiexec -n 16 ./scatter down|right\n");
        MPI_Finalize();
        return 1;
    }

    int right = !strcmp(argv[1], "right");
    int32_t input[P], got[P];
    if (!r)
        for (int i = 0; i < P; ++i) input[i] = 17 * i - 75;

    int32_t value = scatter(r, input, right);

    MPI_Gather(&value, 1, MPI_INT32_T, got, 1, MPI_INT32_T, 0, MPI_COMM_WORLD);

    int ok = 1;
    if (!r) {
        int time = trace(right);

        for (int i = 0; i < P; ++i) {
            printf("block %d expected=%" PRId32 " got=%" PRId32 "\n", i, input[i], got[i]);
            if (input[i] != got[i]) ok = 0;
        }

        printf("order=%s time=%d check=%s\n", argv[1], time, ok ? "OK" : "FAIL");
    }

    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return !ok;
}
